"""Core data models shared by every stage of the pipeline."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- golden set


class ContextFile(BaseModel):
    path: str
    content: str


class CaseInput(BaseModel):
    diff: str
    language: str
    context_files: list[ContextFile] = Field(default_factory=list)
    pr_description: str = ""


class ExpectedFinding(BaseModel):
    id: str
    type: Literal["security", "bug", "performance", "style", "other"]
    severity: Literal["high", "medium", "low", "info"]
    file: str
    line_range: tuple[int, int]
    description: str


class Expected(BaseModel):
    must_find: list[ExpectedFinding] = Field(default_factory=list)
    must_not_flag: list[str] = Field(default_factory=list)
    reference_review: str | None = None
    is_clean: bool = False


class Provenance(BaseModel):
    source: Literal["synthetic", "production", "failure-feedback", "handwritten", "dataset", "mutation"] = "handwritten"
    author: str = ""
    reviewed_by: str = ""
    reference: str = ""   # e.g. upstream commit URL for dataset-derived cases (attribution)
    license: str = ""     # license of the upstream code the case is derived from


class GoldenCase(BaseModel):
    id: str
    version_added: str
    category: str
    tags: list[str] = Field(default_factory=list)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    split: Literal["dev", "holdout"] = "dev"
    input: CaseInput
    expected: Expected
    provenance: Provenance = Field(default_factory=Provenance)


# --------------------------------------------------------------------------- target output


class CaseStatus(str, Enum):
    OK = "OK"
    SCHEMA_FAIL = "SCHEMA_FAIL"
    REFUSED = "REFUSED"
    TRUNCATED = "TRUNCATED"
    ERROR = "ERROR"


class TargetOutput(BaseModel):
    """What a Target returns for one case. `parsed` is None when the output isn't valid JSON."""

    raw_text: str
    parsed: dict[str, Any] | None = None
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    stop_reason: str | None = None
    model: str
    refusal_category: str | None = None
    error: str | None = None
    format_retries: int = 0   # extra calls needed because the first output failed schema validation


# --------------------------------------------------------------------------- run config


Provider = Literal["anthropic", "ollama", "groq", "gemini", "openai_compat"]


class ProviderSettings(BaseModel):
    """Which LLM backend to call. Only the anthropic provider uses `effort`; the
    OpenAI-compatible providers (Ollama, Groq, Gemini, ...) use temperature + seed."""

    provider: Provider = "ollama"
    base_url: str | None = None          # default per provider (Ollama: http://localhost:11434/v1)
    api_key_env: str | None = None       # env var holding the key; never the key itself
    temperature: float | None = 0.0      # ignored for anthropic (current Claude models reject it)
    seed: int | None = 42                # ignored for anthropic
    extra_body: dict[str, Any] = Field(default_factory=dict)  # provider-specific params, e.g. {reasoning_effort: low}


class RunConfig(ProviderSettings):
    """Everything a PR can change about the system under test. Hashed into a fingerprint."""

    target: str
    app_model: str
    effort: str = "medium"
    max_tokens: int = 4096
    fallbacks: Literal["none", "default"] = "none"
    prompt_name: str = "code_review"
    prompt_version: str = ""
    prompt_sha256: str = ""
    target_options: dict[str, Any] = Field(default_factory=dict)

    def fingerprint(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


class JudgeConfig(ProviderSettings):
    enabled: bool = False
    model: str = "qwen2.5:7b"
    judge_version: str = "j1"
    rubric_version: str = ""  # filled from metrics.geval_rubrics.RUBRIC_VERSION at run time
    judge_sample: int | None = None  # judge only a fixed stratified subset of N cases (rate-limited judges)
    effort_simple: str = "low"
    effort_rubric: str = "medium"
    metrics: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- results


class CaseResult(BaseModel):
    case_id: str
    category: str
    tags: list[str]
    split: str
    status: CaseStatus
    metrics: dict[str, float | None] = Field(default_factory=dict)
    reasons: dict[str, str] = Field(default_factory=dict)
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    judge_cost_usd: float = 0.0
    served_model: str = ""
    output_sha256: str = ""
    format_retries: float = 0.0
    repeats: int = 1
    repeat_metrics: list[dict[str, float | None]] = Field(default_factory=list)


class GoldenRef(BaseModel):
    version: str
    sha256: str
    count: int


class RunMeta(BaseModel):
    run_id: str
    created_at: str
    git_sha: str = ""
    branch: str = ""
    golden: GoldenRef
    config: RunConfig
    judge: JudgeConfig
    repeats: int = 1
    sampled: bool = False


class RunResult(BaseModel):
    meta: RunMeta
    per_case: dict[str, CaseResult]
    aggregate: dict[str, Any] = Field(default_factory=dict)
    eval_cost_usd: float = 0.0
    duration_s: float = 0.0
