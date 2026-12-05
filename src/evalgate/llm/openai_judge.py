"""DeepEval judge backed by Ollama (native structured outputs) or any OpenAI-compatible
server (Groq, Gemini, vLLM, ...).

Schema-bound calls are constrained to the verdict schema (Ollama `format`, OpenAI-style
`response_format: json_schema`), so even small local models return parseable verdicts. Temperature 0
and a fixed seed make local judging close to deterministic, which shrinks the noise band.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from pydantic import BaseModel, ValidationError

from evalgate.config import Pricing
from evalgate.llm.providers import json_schema_format, openai_async_client, openai_sync_client, sampling_kwargs
from evalgate.models import ProviderSettings

JUDGE_MAX_TOKENS = 4096

# Rate-limited hosted judges (Groq free tier: ~8k tokens/min). One request in flight per
# provider, and 429s wait for the server's retry hint instead of failing the metric.
SERIAL_PROVIDERS = {"groq", "gemini"}
MAX_RATE_LIMIT_RETRIES = 12
_async_gates: dict[str, asyncio.Semaphore] = {}  # key: provider + event loop
_sync_gates: dict[str, threading.Semaphore] = {}
# A per-day limit (Groq: tokens or requests per day) won't clear by waiting a minute: fail
# fast so the gate reports INCONCLUSIVE in minutes instead of retrying until the job times out.
_DAILY = re.compile(r"per day|\((?:TPD|RPD)\)", re.I)
_exhausted: dict[str, str] = {}


class JudgeQuotaExhausted(RuntimeError):
    pass


def _check_daily(provider: str, err: Exception) -> None:
    msg = str(err)
    if _DAILY.search(msg):
        # quote only the limit and the wait; the raw error also names the account/organization,
        # and this text ends up in a public PR comment
        kind = "requests" if re.search(r"requests per day|\(RPD\)", msg, re.I) else "tokens"
        limit = re.search(r"Limit (\d+)", msg)
        wait = re.search(r"try again in ([\dhms.]+)", msg)
        _exhausted[provider] = (f"{provider} daily {kind} quota exhausted"
                                + (f" (limit {limit.group(1)}/day" if limit else "")
                                + (f", next capacity in {wait.group(1)}" if wait else "")
                                + (")" if limit else "")
                                + ". Re-run later, or set the EVAL_JUDGE repo variable to off.")
        raise JudgeQuotaExhausted(_exhausted[provider]) from err


def _retry_after(err: Exception) -> float:
    resp = getattr(err, "response", None)
    hdr = resp.headers.get("retry-after") if resp is not None else None
    if hdr:
        try:
            return min(60.0, float(hdr) + 0.5)
        except ValueError:
            pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(err))
    if m:
        return min(60.0, int(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5)
    return 10.0


async def _acall(provider: str, fn, **req):
    import openai

    key = f"{provider}:{id(asyncio.get_running_loop())}"  # semaphores are bound to one event loop
    gate = _async_gates.setdefault(key, asyncio.Semaphore(1 if provider in SERIAL_PROVIDERS else 64))
    for attempt in range(MAX_RATE_LIMIT_RETRIES):
        async with gate:
            if provider in _exhausted:
                raise JudgeQuotaExhausted(_exhausted[provider])
            try:
                return await fn(**req)
            except openai.RateLimitError as e:
                _check_daily(provider, e)
                if attempt == MAX_RATE_LIMIT_RETRIES - 1:
                    raise
                # wait while holding the gate, so queued calls don't all retry into the same window
                await asyncio.sleep(_retry_after(e))


def _call(provider: str, fn, **req):
    import openai

    gate = _sync_gates.setdefault(provider, threading.Semaphore(1 if provider in SERIAL_PROVIDERS else 64))
    for attempt in range(MAX_RATE_LIMIT_RETRIES):
        with gate:
            if provider in _exhausted:
                raise JudgeQuotaExhausted(_exhausted[provider])
            try:
                return fn(**req)
            except openai.RateLimitError as e:
                _check_daily(provider, e)
                if attempt == MAX_RATE_LIMIT_RETRIES - 1:
                    raise
                time.sleep(_retry_after(e))


def _strip(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    start, end = t.find("{"), t.rfind("}")
    return t[start:end + 1] if start >= 0 and end > start else t


class OpenAICompatJudge(DeepEvalBaseLLM):
    def __init__(self, model: str, settings: ProviderSettings, pricing: Pricing | None = None):
        self.model_id = model
        self.settings = settings
        self.pricing = pricing or Pricing({})
        self.cost_usd = 0.0
        self.calls = 0
        self._lock = threading.Lock()
        super().__init__(model)

    def load_model(self) -> Any:
        return None  # clients are created lazily (and cached) per provider

    def get_model_name(self) -> str:
        return f"{self.settings.provider}:{self.model_id}"

    def supports_temperature(self) -> bool:
        return True

    def supports_structured_outputs(self) -> bool:
        return True

    def supports_log_probs(self) -> bool:
        return False

    # -- requests -------------------------------------------------------------------------

    def _req(self, prompt: str, schema: type[BaseModel] | None, json_mode: bool = False) -> dict[str, Any]:
        req: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": JUDGE_MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
            **sampling_kwargs(self.settings),
        }
        if self.settings.extra_body:
            req["extra_body"] = dict(self.settings.extra_body)
        if schema is not None:
            if json_mode:
                req["response_format"] = {"type": "json_object"}
                req["messages"][0]["content"] += (
                    "\n\nReturn only a JSON object matching this JSON Schema:\n" + json.dumps(schema.model_json_schema())
                )
            else:
                fmt = json_schema_format(schema.__name__, schema.model_json_schema())
                fmt["json_schema"]["strict"] = False  # deepeval schemas aren't all strict-mode compatible
                req["response_format"] = fmt
        return req

    def _account(self, resp: Any) -> str:
        u = resp.usage
        cost = self.pricing.cost(self.model_id, input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                                 output_tokens=getattr(u, "completion_tokens", 0) or 0)
        with self._lock:
            self.cost_usd += cost
            self.calls += 1
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError("judge output truncated (max_tokens)")
        return choice.message.content or ""

    @staticmethod
    def _parse(text: str, schema: type[BaseModel]) -> BaseModel:
        return schema.model_validate_json(_strip(text))

    # -- Ollama native path (schema-constrained decoding) ---------------------------------

    def _native_kwargs(self, schema: type[BaseModel] | None) -> dict[str, Any]:
        return {"schema": schema.model_json_schema() if schema is not None else None,
                "temperature": self.settings.temperature, "seed": self.settings.seed,
                "max_tokens": JUDGE_MAX_TOKENS, "base_url": self.settings.base_url}

    def _native_finish(self, res: Any, schema: type[BaseModel] | None) -> Any:
        cost = self.pricing.cost(self.model_id, input_tokens=res.prompt_tokens, output_tokens=res.completion_tokens)
        with self._lock:
            self.cost_usd += cost
            self.calls += 1
        if res.finish == "length":
            raise RuntimeError("judge output truncated (max_tokens)")
        return self._parse(res.text, schema) if schema is not None else res.text

    def generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any) -> Any:
        if self.settings.provider == "ollama":
            from evalgate.llm.ollama_native import chat

            res = chat(self.model_id, [{"role": "user", "content": prompt}], **self._native_kwargs(schema))
            return self._native_finish(res, schema)
        import openai

        client = openai_sync_client(self.settings)
        try:
            text = self._account(_call(self.settings.provider, client.chat.completions.create, **self._req(prompt, schema)))
        except openai.BadRequestError:
            if schema is None:
                raise
            text = self._account(_call(self.settings.provider, client.chat.completions.create, **self._req(prompt, schema, json_mode=True)))
        if schema is None:
            return text
        try:
            return self._parse(text, schema)
        except ValidationError:
            text = self._account(_call(self.settings.provider, client.chat.completions.create, **self._req(prompt, schema, json_mode=True)))
            return self._parse(text, schema)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any) -> Any:
        if self.settings.provider == "ollama":
            from evalgate.llm.ollama_native import achat

            res = await achat(self.model_id, [{"role": "user", "content": prompt}], **self._native_kwargs(schema))
            return self._native_finish(res, schema)
        import openai

        client = openai_async_client(self.settings)
        try:
            text = self._account(await _acall(self.settings.provider, client.chat.completions.create, **self._req(prompt, schema)))
        except openai.BadRequestError:
            if schema is None:
                raise
            text = self._account(await _acall(self.settings.provider, client.chat.completions.create, **self._req(prompt, schema, json_mode=True)))
        if schema is None:
            return text
        try:
            return self._parse(text, schema)
        except ValidationError:
            text = self._account(await _acall(self.settings.provider, client.chat.completions.create, **self._req(prompt, schema, json_mode=True)))
            return self._parse(text, schema)
