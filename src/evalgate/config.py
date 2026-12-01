"""Load YAML configs and resolve the prompt under test."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from evalgate.models import JudgeConfig, RunConfig


def read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@dataclass
class Prompt:
    name: str
    version: str
    system: str
    user_template: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256((self.system + "\x00" + self.user_template).encode()).hexdigest()


def load_prompt(prompts_dir: Path, name: str, version: str | None = None) -> Prompt:
    base = prompts_dir / name
    manifest = read_yaml(base / "manifest.yaml")
    version = version or manifest["active"]
    entry = manifest["versions"][version]
    return Prompt(
        name=name,
        version=version,
        system=(base / entry["system"]).read_text(encoding="utf-8"),
        user_template=(base / entry["user"]).read_text(encoding="utf-8"),
    )


def load_run_config(
    models_yaml: Path,
    prompts_dir: Path,
    *,
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    data = read_yaml(models_yaml)
    data.update({k: v for k, v in (overrides or {}).items() if v is not None})
    prompt_version = data.pop("prompt_version", None)
    cfg = RunConfig(**data)
    if (prompts_dir / cfg.prompt_name / "manifest.yaml").exists():
        p = load_prompt(prompts_dir, cfg.prompt_name, prompt_version)
        cfg.prompt_version, cfg.prompt_sha256 = p.version, p.sha256
    return cfg


def load_judge_config(path: Path, *, enabled: bool | None = None) -> JudgeConfig:
    cfg = JudgeConfig(**read_yaml(path)) if path.exists() else JudgeConfig()
    if enabled is not None:
        cfg.enabled = enabled
    return cfg


class Pricing:
    def __init__(self, table: dict[str, dict[str, float]]):
        self.table = table

    @classmethod
    def load(cls, path: Path) -> "Pricing":
        return cls(read_yaml(path) if path.exists() else {})

    def cost(self, model: str, *, input_tokens: int, output_tokens: int,
             cache_read: int = 0, cache_write: int = 0) -> float:
        p = self.table.get(model)
        if p is None:
            # served model ids can carry suffixes; fall back to longest known prefix
            matches = [k for k in self.table if model.startswith(k)]
            p = self.table[max(matches, key=len)] if matches else None
        if p is None:
            return 0.0
        return (
            input_tokens * p["input"]
            + output_tokens * p["output"]
            + cache_read * p.get("cache_read", p["input"])
            + cache_write * p.get("cache_write", p["input"])
        ) / 1_000_000
