"""Provider registry: one OpenAI-compatible client path for Ollama / Groq / Gemini / any
OpenAI-style server, plus the native Anthropic path (see llm/client.py).

Keys are read from environment variables named in config (`api_key_env`), never stored
in config files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from evalgate.models import ProviderSettings


@dataclass(frozen=True)
class Preset:
    base_url: str
    api_key_env: str | None
    default_concurrency: int


PRESETS: dict[str, Preset] = {
    # Ollama serves an OpenAI-compatible API on /v1. One local GPU -> low concurrency.
    "ollama": Preset(os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"), None, 2),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY", 4),
    "gemini": Preset("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", 4),
    "openai_compat": Preset("http://localhost:8000/v1", "OPENAI_API_KEY", 4),
    "anthropic": Preset("", "ANTHROPIC_API_KEY", 8),
}


class MissingKeyError(RuntimeError):
    pass


def resolve(s: ProviderSettings) -> tuple[str, str]:
    preset = PRESETS[s.provider]
    base_url = s.base_url or preset.base_url
    key_env = s.api_key_env or preset.api_key_env
    if key_env is None:
        return base_url, "ollama"  # Ollama ignores the key but the SDK requires one
    key = os.environ.get(key_env)
    if not key:
        raise MissingKeyError(f"provider {s.provider!r} needs the {key_env} environment variable")
    return base_url, key


def default_concurrency(provider: str) -> int:
    return PRESETS[provider].default_concurrency


@lru_cache(maxsize=8)
def _async(base_url: str, key: str):
    from openai import AsyncOpenAI

    return AsyncOpenAI(base_url=base_url, api_key=key, max_retries=4, timeout=600)


@lru_cache(maxsize=8)
def _sync(base_url: str, key: str):
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key=key, max_retries=4, timeout=600)


def openai_async_client(s: ProviderSettings):
    return _async(*resolve(s))


def openai_sync_client(s: ProviderSettings):
    return _sync(*resolve(s))


def sampling_kwargs(s: ProviderSettings) -> dict:
    """temperature/seed for OpenAI-compatible providers (deterministic decoding where supported)."""
    kw: dict = {}
    if s.temperature is not None:
        kw["temperature"] = s.temperature
    if s.seed is not None and s.provider in ("ollama", "openai_compat"):
        kw["seed"] = s.seed
    return kw


def json_schema_format(name: str, schema: dict) -> dict:
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
