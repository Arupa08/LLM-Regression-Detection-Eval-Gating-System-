"""Target that calls Claude directly with the versioned prompt, mirroring the app's own call.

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
from evalgate.llm.client import (
    FALLBACK_BETA,
    async_client,
    first_text,
    refusal_category,
    schema_for_structured_output,
    try_json,
    usage_dict,
)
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
        .replace("{diff}", case.input.diff if case.input.diff.strip() else "(empty diff)")
    )


class ClaudeDirectTarget:
    name = "claude_direct"

    def __init__(self, prompts_dir: Path | None = None, schema_path: Path | None = None):
        self.prompts_dir = prompts_dir or paths.PROMPTS_DIR
        self.schema_path = schema_path or paths.REVIEW_SCHEMA

    def build_request(self, case: GoldenCase, config: RunConfig) -> dict[str, Any]:
        prompt = _prompt(str(self.prompts_dir), config.prompt_name, config.prompt_version)
        return {
            "model": config.app_model,
            "max_tokens": config.max_tokens,
            "system": prompt.system,
            "messages": [{"role": "user", "content": render_user_message(prompt.user_template, case)}],
            "output_config": {
                "effort": config.effort,
                "format": {"type": "json_schema", "schema": _review_schema(str(self.schema_path))},
            },
        }

    async def run(self, case: GoldenCase, config: RunConfig, repeat: int = 0) -> TargetOutput:
        req = self.build_request(case, config)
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
