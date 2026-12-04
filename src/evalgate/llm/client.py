"""Shared Anthropic clients and response helpers."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import anthropic

MAX_RETRIES = 4  # SDK retries 408/409/429/5xx + connection errors with backoff
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@lru_cache(maxsize=1)
def async_client() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(max_retries=MAX_RETRIES)


@lru_cache(maxsize=1)
def sync_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=MAX_RETRIES)


def first_text(message: Any) -> str:
    return next((b.text for b in message.content if getattr(b, "type", None) == "text"), "")


def try_json(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def usage_dict(message: Any) -> dict[str, int]:
    u = message.usage
    return {
        "input_tokens": u.input_tokens or 0,
        "output_tokens": u.output_tokens or 0,
        "cache_read_tokens": getattr(u, "cache_read_input_tokens", None) or 0,
        "cache_creation_tokens": getattr(u, "cache_creation_input_tokens", None) or 0,
    }


def refusal_category(message: Any) -> str | None:
    if message.stop_reason != "refusal":
        return None
    details = getattr(message, "stop_details", None)
    return getattr(details, "category", None) or "unspecified"


def schema_for_structured_output(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop annotation keys ($comment, $schema, title) that structured outputs doesn't need."""
    annotations = {"$comment", "$schema", "title"}

    def strip(node: Any) -> Any:
        if isinstance(node, list):
            return [strip(v) for v in node]
        if not isinstance(node, dict):
            return node
        out = {}
        for k, v in node.items():
            if k in annotations:
                continue
            if k in ("properties", "$defs", "definitions", "patternProperties") and isinstance(v, dict):
                # keys here are property/definition NAMES (a property may be called "title"), not keywords
                out[k] = {name: strip(sub) for name, sub in v.items()}
            else:
                out[k] = strip(v)
        return out

    return strip(schema)
