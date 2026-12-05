"""Ollama's native /api/chat with structured outputs (`format: <JSON schema>`).

Why not the OpenAI-compatible /v1 endpoint? Our live smoke test showed that with
`response_format: json_schema` on /v1, a small model still omitted required fields
(e.g. every finding lacked "title"), i.e. the schema's `required` list was not enforced.
The native `format` parameter constrains decoding to the full schema, so outputs are
schema-valid by construction.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any

import httpx2

DEFAULT_TIMEOUT_S = 900.0


def timeout_s() -> float:
    """Per-call timeout. A CPU-only Ollama can need many minutes for one long prompt: override with OLLAMA_TIMEOUT_S."""
    raw = os.environ.get("OLLAMA_TIMEOUT_S", "")
    try:
        return float(raw) if raw else DEFAULT_TIMEOUT_S
    except ValueError:
        warnings.warn(f"OLLAMA_TIMEOUT_S={raw!r} is not a number of seconds; using {DEFAULT_TIMEOUT_S:.0f}", stacklevel=2)
        return DEFAULT_TIMEOUT_S


def native_root(base_url: str | None = None) -> str:
    url = (base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


@dataclass
class ChatResult:
    text: str
    finish: str          # "stop" | "length" | ...
    prompt_tokens: int
    completion_tokens: int
    model: str


def _payload(model: str, messages: list[dict[str, str]], schema: dict[str, Any] | None,
             temperature: float | None, seed: int | None, max_tokens: int | None) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if temperature is not None:
        options["temperature"] = temperature
    if seed is not None:
        options["seed"] = seed
    if max_tokens:
        options["num_predict"] = max_tokens
    body: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options}
    if schema is not None:
        body["format"] = schema
    return body


def _result(data: dict[str, Any], model: str) -> ChatResult:
    return ChatResult(
        text=(data.get("message") or {}).get("content", ""),
        finish=data.get("done_reason") or "stop",
        prompt_tokens=int(data.get("prompt_eval_count") or 0),
        completion_tokens=int(data.get("eval_count") or 0),
        model=data.get("model") or model,
    )


async def achat(model: str, messages: list[dict[str, str]], *, schema: dict[str, Any] | None = None,
                temperature: float | None = 0.0, seed: int | None = None, max_tokens: int | None = None,
                base_url: str | None = None) -> ChatResult:
    async with httpx2.AsyncClient(timeout=timeout_s()) as client:
        resp = await client.post(f"{native_root(base_url)}/api/chat",
                                 json=_payload(model, messages, schema, temperature, seed, max_tokens))
        resp.raise_for_status()
        return _result(resp.json(), model)


def chat(model: str, messages: list[dict[str, str]], *, schema: dict[str, Any] | None = None,
         temperature: float | None = 0.0, seed: int | None = None, max_tokens: int | None = None,
         base_url: str | None = None) -> ChatResult:
    with httpx2.Client(timeout=timeout_s()) as client:
        resp = client.post(f"{native_root(base_url)}/api/chat",
                           json=_payload(model, messages, schema, temperature, seed, max_tokens))
        resp.raise_for_status()
        return _result(resp.json(), model)
