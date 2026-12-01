"""DeepEval judge backed by Ollama (native structured outputs) or any OpenAI-compatible
server (Groq, Gemini, vLLM, ...).

Schema-bound calls are constrained to the verdict schema (Ollama `format`, OpenAI-style
`response_format: json_schema`), so even small local models return parseable verdicts. Temperature 0
and a fixed seed make local judging close to deterministic, which shrinks the noise band.
"""

from __future__ import annotations

import json
import threading
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from pydantic import BaseModel, ValidationError

from evalgate.config import Pricing
from evalgate.llm.providers import json_schema_format, openai_async_client, openai_sync_client, sampling_kwargs
from evalgate.models import ProviderSettings

JUDGE_MAX_TOKENS = 4096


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
        client = openai_sync_client(self.settings)
        text = self._account(client.chat.completions.create(**self._req(prompt, schema)))
        if schema is None:
            return text
        try:
            return self._parse(text, schema)
        except ValidationError:
            text = self._account(client.chat.completions.create(**self._req(prompt, schema, json_mode=True)))
            return self._parse(text, schema)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any) -> Any:
        if self.settings.provider == "ollama":
            from evalgate.llm.ollama_native import achat

            res = await achat(self.model_id, [{"role": "user", "content": prompt}], **self._native_kwargs(schema))
            return self._native_finish(res, schema)
        client = openai_async_client(self.settings)
        text = self._account(await client.chat.completions.create(**self._req(prompt, schema)))
        if schema is None:
            return text
        try:
            return self._parse(text, schema)
        except ValidationError:
            text = self._account(await client.chat.completions.create(**self._req(prompt, schema, json_mode=True)))
            return self._parse(text, schema)
