"""Claude as DeepEval's judge model.

DeepEval metrics call `generate(prompt, schema=PydanticModel)` and accept a schema instance
back. We satisfy that with Claude structured outputs (`messages.parse`), so verdicts are
schema-valid by construction instead of regex-scraped JSON.

Notes for current Claude models:
  * no temperature / top_p (400 on current models) -> judge noise is handled statistically
  * thinking is adaptive by default; depth is controlled with output_config.effort
  * a judge refusal raises JudgeRefusal -> the metric is recorded as a judge error (None),
    never as a pass
"""

from __future__ import annotations

import threading
from typing import Any

import anthropic
from deepeval.models import DeepEvalBaseLLM
from pydantic import BaseModel

from evalgate.config import Pricing
from evalgate.llm.client import async_client, first_text, sync_client, usage_dict

JUDGE_MAX_TOKENS = 16000


class JudgeRefusal(RuntimeError):
    pass


class ClaudeJudge(DeepEvalBaseLLM):
    def __init__(self, model: str, *, effort: str = "low", pricing: Pricing | None = None):
        self.model_id = model
        self.effort = effort
        self.pricing = pricing or Pricing({})
        self.cost_usd = 0.0
        self.calls = 0
        self._lock = threading.Lock()
        super().__init__(model)

    # -- DeepEvalBaseLLM interface ---------------------------------------------------------

    def load_model(self) -> Any:
        return sync_client()

    def get_model_name(self) -> str:
        return self.model_id

    def supports_temperature(self) -> bool:
        return False

    def supports_structured_outputs(self) -> bool:
        return True

    def supports_log_probs(self) -> bool:
        return False

    def generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any) -> Any:
        client = sync_client()
        if schema is not None:
            try:
                msg = client.messages.parse(**self._req(prompt), output_format=schema)
                return self._finish_parsed(msg, schema)
            except anthropic.BadRequestError:
                # schema uses a JSON-Schema feature structured outputs rejects: fall back to text JSON
                msg = client.messages.create(**self._req(prompt + _JSON_SUFFIX))
                return self._finish_text_as(msg, schema)
        msg = client.messages.create(**self._req(prompt))
        return self._finish_text(msg)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any) -> Any:
        client = async_client()
        if schema is not None:
            try:
                msg = await client.messages.parse(**self._req(prompt), output_format=schema)
                return self._finish_parsed(msg, schema)
            except anthropic.BadRequestError:
                msg = await client.messages.create(**self._req(prompt + _JSON_SUFFIX))
                return self._finish_text_as(msg, schema)
        msg = await client.messages.create(**self._req(prompt))
        return self._finish_text(msg)

    # -- helpers ---------------------------------------------------------------------------

    def _req(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "max_tokens": JUDGE_MAX_TOKENS,
            "output_config": {"effort": self.effort},
            "messages": [{"role": "user", "content": prompt}],
        }

    def _account(self, msg: Any) -> None:
        u = usage_dict(msg)
        cost = self.pricing.cost(self.model_id, input_tokens=u["input_tokens"], output_tokens=u["output_tokens"],
                                 cache_read=u["cache_read_tokens"], cache_write=u["cache_creation_tokens"])
        with self._lock:
            self.cost_usd += cost
            self.calls += 1
        if msg.stop_reason == "refusal":
            raise JudgeRefusal(f"judge refused ({getattr(getattr(msg, 'stop_details', None), 'category', None)})")
        if msg.stop_reason == "max_tokens":
            raise RuntimeError("judge output truncated (max_tokens)")

    def _finish_parsed(self, msg: Any, schema: type[BaseModel]) -> BaseModel:
        self._account(msg)
        parsed = getattr(msg, "parsed_output", None)
        if parsed is None:
            return schema.model_validate_json(first_text(msg))
        return parsed

    def _finish_text_as(self, msg: Any, schema: type[BaseModel]) -> BaseModel:
        self._account(msg)
        text = first_text(msg).strip()
        start, end = text.find("{"), text.rfind("}")
        return schema.model_validate_json(text[start:end + 1] if start >= 0 else text)

    def _finish_text(self, msg: Any) -> str:
        self._account(msg)
        return first_text(msg)


_JSON_SUFFIX = "\n\nRespond with only the JSON object, no prose and no code fences."
