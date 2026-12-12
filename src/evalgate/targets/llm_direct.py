"""Target that calls an LLM directly with the versioned prompt, mirroring the app's own call.

Providers:
  * ollama: native /api/chat with `format: <schema>` (schema-constrained decoding),
    temperature + seed for deterministic decoding
  * groq / gemini / openai_compat: OpenAI-compatible chat.completions with a JSON-schema
    response_format
  * anthropic: Claude Messages API with structured outputs and explicit effort

This is what gates prompt/model PRs before the Code Review Assistant has a deployable
service: the PR's prompt files + config/models.yaml are exactly what gets evaluated.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from evalgate import paths
from evalgate.config import Prompt, load_prompt
from evalgate.diffutil import number_diff
from evalgate.llm.client import schema_for_structured_output, try_json
from evalgate.models import GoldenCase, RunConfig, TargetOutput


@lru_cache(maxsize=8)
def _prompt(prompts_dir: str, name: str, version: str) -> Prompt:
    return load_prompt(Path(prompts_dir), name, version)


@lru_cache(maxsize=2)
def _review_schema(path: str) -> dict[str, Any]:
    return schema_for_structured_output(json.loads(Path(path).read_text(encoding="utf-8")))


def render_user_message(template: str, case: GoldenCase) -> str:
    ctx = ""
    if case.input.context_files:
        parts = [f"File: {f.path}\n```\n{f.content}\n```" for f in case.input.context_files]
        ctx = "Context files (unchanged code around the diff):\n" + "\n\n".join(parts) + "\n\n"
    # str.replace, not str.format: diffs are full of braces.
    return (
        template.replace("{pr_description}", case.input.pr_description or "(none)")
        .replace("{language}", case.input.language)
        .replace("{context_section}", ctx)
        .replace("{diff_numbered}", number_diff(case.input.diff) if case.input.diff.strip() else "(empty diff)")
        .replace("{diff}", case.input.diff if case.input.diff.strip() else "(empty diff)")
    )


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()


class LLMDirectTarget:
    name = "llm_direct"

    def __init__(self, prompts_dir: Path | None = None, schema_path: Path | None = None):
        self.prompts_dir = prompts_dir or paths.PROMPTS_DIR
        self.schema_path = schema_path or paths.REVIEW_SCHEMA

    def _messages(self, case: GoldenCase, config: RunConfig) -> tuple[str, str]:
        prompt = _prompt(str(self.prompts_dir), config.prompt_name, config.prompt_version)
        return prompt.system, render_user_message(prompt.user_template, case)

    def schema(self) -> dict[str, Any]:
        return _review_schema(str(self.schema_path))

    def schema_errors(self, parsed: dict[str, Any] | None) -> list[str]:
        if parsed is None:
            return ["output is not valid JSON"]
        from jsonschema import Draft202012Validator

        return [f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}"
                for e in Draft202012Validator(self.schema()).iter_errors(parsed)][:5]

    async def run(self, case: GoldenCase, config: RunConfig, repeat: int = 0) -> TargetOutput:
        if config.provider == "anthropic":
            return await self._run_anthropic(case, config)  # structured outputs are guaranteed
        call = self._run_ollama if config.provider == "ollama" else self._run_openai_compat
        out = await call(case, config, repeat)
        # Like a production app: if the JSON fails validation, retry with the errors (bounded).
        # Retries are recorded and gated (format_retry_rate), so they can't hide a regression.
        for _ in range(int(config.target_options.get("format_retries", 1))):
            if out.stop_reason != "end_turn":
                break
            errors = self.schema_errors(out.parsed)
            if not errors:
                break
            fix = await call(case, config, repeat, repair=(out.raw_text, errors))
            fix.format_retries = out.format_retries + 1
            fix.latency_ms = round(out.latency_ms + fix.latency_ms, 1)
            fix.input_tokens += out.input_tokens
            fix.output_tokens += out.output_tokens
            out = fix
        return out

    @staticmethod
    def _repair_turns(repair: tuple[str, list[str]] | None) -> list[dict[str, str]]:
        if not repair:
            return []
        previous, errors = repair
        return [{"role": "assistant", "content": previous},
                {"role": "user", "content": "That JSON does not match the required schema:\n- " + "\n- ".join(errors)
                 + "\nReturn the corrected JSON object only, with every required field."}]

    # -- Ollama (native structured outputs) ----------------------------------------------

    async def _run_ollama(self, case: GoldenCase, config: RunConfig, repeat: int,
                          repair: tuple[str, list[str]] | None = None) -> TargetOutput:
        from evalgate.llm.ollama_native import achat

        system, user = self._messages(case, config)
        seed = None if config.seed is None else config.seed + repeat
        t0 = time.perf_counter()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}, *self._repair_turns(repair)]
        res = await achat(config.app_model, messages,
                          schema=self.schema(), temperature=config.temperature, seed=seed,
                          max_tokens=config.max_tokens, base_url=config.base_url)
        latency_ms = (time.perf_counter() - t0) * 1000
        stop_reason = "max_tokens" if res.finish == "length" else "end_turn"
        return TargetOutput(
            raw_text=res.text,
            parsed=try_json(_strip_fences(res.text)) if stop_reason == "end_turn" else None,
            latency_ms=round(latency_ms, 1), input_tokens=res.prompt_tokens, output_tokens=res.completion_tokens,
            stop_reason=stop_reason, model=res.model,
        )

    # -- OpenAI-compatible (Ollama, Groq, Gemini, ...) -----------------------------------

    def build_openai_request(self, case: GoldenCase, config: RunConfig, repeat: int = 0,
                             repair: tuple[str, list[str]] | None = None) -> dict[str, Any]:
        from evalgate.llm.providers import json_schema_format, sampling_kwargs

        system, user = self._messages(case, config)
        kw = sampling_kwargs(config)
        if "seed" in kw:
            kw["seed"] = kw["seed"] + repeat  # repeats should sample different decodes when temperature > 0
        return {
            "model": config.app_model,
            "max_tokens": config.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                         *self._repair_turns(repair)],
            "response_format": json_schema_format("code_review", self.schema()),
            **kw,
            **({"extra_body": dict(config.extra_body)} if config.extra_body else {}),
        }

    async def _run_openai_compat(self, case: GoldenCase, config: RunConfig, repeat: int,
                                 repair: tuple[str, list[str]] | None = None) -> TargetOutput:
        from evalgate.llm.providers import openai_async_client

        client = openai_async_client(config)
        req = self.build_openai_request(case, config, repeat, repair)
        t0 = time.perf_counter()
        try:
            resp = await client.chat.completions.create(**req)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ != "BadRequestError":
                raise
            # backend/model without json_schema support: fall back to JSON mode + schema in the prompt
            req["response_format"] = {"type": "json_object"}
            req["messages"][0] = {"role": "system", "content": req["messages"][0]["content"]
                                  + "\n\nRespond with a single JSON object matching this JSON Schema:\n"
                                  + json.dumps(self.schema())}
            resp = await client.chat.completions.create(**req)
        latency_ms = (time.perf_counter() - t0) * 1000
        choice = resp.choices[0]
        text = choice.message.content or ""
        finish = choice.finish_reason
        stop_reason = {"length": "max_tokens", "content_filter": "refusal"}.get(finish or "", "end_turn")
        refusal = getattr(choice.message, "refusal", None)
        if refusal:
            stop_reason = "refusal"
        usage = resp.usage
        return TargetOutput(
            raw_text=text,
            parsed=try_json(_strip_fences(text)) if stop_reason == "end_turn" else None,
            latency_ms=round(latency_ms, 1),
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            stop_reason=stop_reason,
            model=resp.model or config.app_model,
            refusal_category="content_filter" if stop_reason == "refusal" else None,
        )

    # -- Anthropic ------------------------------------------------------------------------

    def build_anthropic_request(self, case: GoldenCase, config: RunConfig) -> dict[str, Any]:
        system, user = self._messages(case, config)
        return {
            "model": config.app_model,
            "max_tokens": config.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": config.effort, "format": {"type": "json_schema", "schema": self.schema()}},
        }

    async def _run_anthropic(self, case: GoldenCase, config: RunConfig) -> TargetOutput:
        from evalgate.llm.client import FALLBACK_BETA, async_client, first_text, refusal_category, usage_dict

        req = self.build_anthropic_request(case, config)
        client = async_client()
        t0 = time.perf_counter()
        if config.fallbacks == "default":
            msg = await client.beta.messages.create(**req, betas=[FALLBACK_BETA], fallbacks="default")
        else:
            msg = await client.messages.create(**req)
        latency_ms = (time.perf_counter() - t0) * 1000
        text = first_text(msg)
        return TargetOutput(
            raw_text=text,
            parsed=try_json(text) if msg.stop_reason not in ("refusal", "max_tokens") else None,
            latency_ms=round(latency_ms, 1),
            stop_reason=msg.stop_reason,
            model=msg.model,
            refusal_category=refusal_category(msg),
            **usage_dict(msg),
        )
