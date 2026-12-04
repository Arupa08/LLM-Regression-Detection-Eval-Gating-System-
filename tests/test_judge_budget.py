"""Judge budget: verdict cache for unchanged outputs, fail-fast on a daily provider quota."""

import asyncio
from pathlib import Path

import httpx2
import openai
import pytest

from evalgate.config import Pricing
from evalgate.golden.loader import load_golden
from evalgate.llm import openai_judge
from evalgate.models import JudgeConfig, RunConfig
from evalgate.runner import RunOptions, run_eval

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "tests/fixtures/golden/schemas/review_output.schema.json"


def _run(cache_dir, judge_fn, judge, inject=None):
    golden = load_golden(ROOT / "tests" / "fixtures" / "golden")
    cfg = RunConfig(target="stub", app_model="stub-oracle", target_options={"inject": inject or []})
    opts = RunOptions(quiet=True, schema_path=SCHEMA, cache_dir=cache_dir, judge_metric_names=judge.metrics)
    return asyncio.run(run_eval(golden, golden.cases, cfg, judge, Pricing({}), opts, judge_fn=judge_fn))


def test_unchanged_outputs_reuse_judge_verdicts(tmp_path):
    calls = []

    async def judge_fn(case, out):
        calls.append(case.id)
        return {"geval_precision": 0.75}, {"geval_precision": "ok"}, 0.0

    judge = JudgeConfig(enabled=True, provider="groq", model="j", metrics=["geval_precision"])
    first = _run(tmp_path, judge_fn, judge)
    n = len(calls)
    assert n > 0
    second = _run(tmp_path, judge_fn, judge)
    assert len(calls) == n  # nothing re-judged
    assert {k: c.metrics["geval_precision"] for k, c in second.per_case.items()} == \
           {k: c.metrics["geval_precision"] for k, c in first.per_case.items()}
    # a different judge (e.g. a rubric bump) must not reuse old verdicts
    _run(tmp_path, judge_fn, JudgeConfig(enabled=True, provider="groq", model="j2", metrics=["geval_precision"]))
    assert len(calls) == 2 * n


def test_judge_errors_are_not_cached(tmp_path):
    calls = []

    async def flaky(case, out):
        calls.append(case.id)
        return {"geval_precision": None}, {"geval_precision": "JUDGE_ERROR x"}, 0.0

    judge = JudgeConfig(enabled=True, provider="groq", model="j", metrics=["geval_precision"])
    _run(tmp_path, flaky, judge)
    n = len(calls)
    _run(tmp_path, flaky, judge)
    assert len(calls) == 2 * n


def _rate_limit(msg):
    req = httpx2.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return openai.RateLimitError(msg, response=httpx2.Response(429, request=req), body=None)


def test_daily_quota_fails_fast(monkeypatch):
    monkeypatch.setattr(openai_judge, "_exhausted", {})
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    monkeypatch.setattr(openai_judge.asyncio, "sleep", fake_sleep)
    calls = []

    async def create(**_):
        calls.append(1)
        raise _rate_limit("Rate limit reached for model on tokens per day (TPD): Limit 200000. Please try again in 1m10s.")

    with pytest.raises(openai_judge.JudgeQuotaExhausted, match="daily quota"):
        asyncio.run(openai_judge._acall("groq", create))
    assert calls == [1] and sleeps == []  # no minute-long retry loop
    with pytest.raises(openai_judge.JudgeQuotaExhausted):
        asyncio.run(openai_judge._acall("groq", create))
    assert calls == [1]  # later calls don't even hit the API


def test_per_minute_limit_still_waits(monkeypatch):
    monkeypatch.setattr(openai_judge, "_exhausted", {})
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    monkeypatch.setattr(openai_judge.asyncio, "sleep", fake_sleep)
    attempts = []

    async def create(**_):
        attempts.append(1)
        if len(attempts) < 3:
            raise _rate_limit("Rate limit reached on tokens per minute (TPM). Please try again in 2.5s.")
        return "ok"

    assert asyncio.run(openai_judge._acall("groq", create)) == "ok"
    assert sleeps == [3.0, 3.0]
