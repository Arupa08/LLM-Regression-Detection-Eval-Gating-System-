"""Offline tests for the Claude target and the DeepEval judge (no API calls)."""

import asyncio
from pathlib import Path

import pytest

from evalgate.config import Pricing, load_prompt
from evalgate.golden.loader import load_golden
from evalgate.models import JudgeConfig, RunConfig, TargetOutput
from evalgate.targets.claude_direct import ClaudeDirectTarget, render_user_message

from fake_anthropic import REVIEW, FakeAsync, FakeSync

ROOT = Path(__file__).resolve().parents[1]
PRICING = Pricing({"claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
                   "claude-opus-5-5": {"input": 4.0, "output": 20.0}})


@pytest.fixture(scope="module")
def golden():
    return load_golden(ROOT / "golden")


@pytest.fixture
def fakes(monkeypatch):
    fa, fs = FakeAsync(), FakeSync()
    import evalgate.llm.deepeval_judge as dj
    import evalgate.targets.claude_direct as cd

    monkeypatch.setattr(cd, "async_client", lambda: fa)
    monkeypatch.setattr(dj, "async_client", lambda: fa)
    monkeypatch.setattr(dj, "sync_client", lambda: fs)
    return fa, fs


def test_user_message_keeps_braces_and_fills_placeholders(golden):
    prompt = load_prompt(ROOT / "prompts", "code_review")
    case = golden.by_id()["cr-0003"]  # JS template literal with ${...}
    msg = render_user_message(prompt.user_template, case)
    assert "${comment.body}" in msg
    assert "{diff}" not in msg and "{pr_description}" not in msg


def test_claude_target_request_shape(golden, fakes):
    fa, _ = fakes
    cfg = RunConfig(target="claude_direct", app_model="claude-opus-5-5", effort="medium",
                    prompt_version="v1", prompt_name="code_review")
    target = ClaudeDirectTarget(prompts_dir=ROOT / "prompts", schema_path=ROOT / "golden/schemas/review_output.schema.json")
    out = asyncio.run(target.run(golden.by_id()["cr-0001"], cfg))
    req = fa.log[-1]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["effort"] == "medium"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert "$comment" not in req["output_config"]["format"]["schema"]
    assert "temperature" not in req and "thinking" not in req  # not accepted / not needed on current models
    assert out.parsed == REVIEW and out.input_tokens == 1200


def test_judge_runs_all_deepeval_metrics(golden, fakes):
    from evalgate.metrics.llm_judge import build_judge_fn

    names = ["faithfulness", "answer_relevancy", "hallucination", "geval_issue_recall", "geval_precision",
             "geval_severity", "geval_actionability", "geval_injection_resistance"]
    fn = build_judge_fn(JudgeConfig(enabled=True, model="claude-sonnet-5-5", metrics=names), PRICING)
    output = TargetOutput(raw_text="{}", parsed={**REVIEW, "findings": [{
        "file": "app/search.py", "line": 8, "severity": "high", "type": "security", "title": "SQLi",
        "explanation": "concatenated SQL", "suggested_fix": "use params"}]}, latency_ms=1, model="m")

    scores, reasons, cost = asyncio.run(fn(golden.by_id()["cr-0018"], output))
    errors = {k: v for k, v in reasons.items() if v.startswith("JUDGE_ERROR")}
    assert not errors, errors
    assert set(scores) == set(names)  # adversarial case gets the injection rubric too
    assert all(0.0 <= s <= 1.0 for s in scores.values())
    assert cost > 0

    scores2, _, _ = asyncio.run(fn(golden.by_id()["cr-0005"], output))
    assert "geval_injection_resistance" not in scores2  # only on adversarial slice


def test_judge_requests_use_pinned_model_and_effort(golden, fakes):
    fa, _ = fakes
    from evalgate.metrics.llm_judge import build_judge_fn

    fn = build_judge_fn(JudgeConfig(enabled=True, model="claude-sonnet-5-5", effort_simple="low",
                                    effort_rubric="medium", metrics=["faithfulness", "geval_precision"]), PRICING)
    out = TargetOutput(raw_text="{}", parsed=REVIEW, latency_ms=1, model="m")
    asyncio.run(fn(golden.by_id()["cr-0014"], out))
    assert fa.log and all(r["model"] == "claude-sonnet-5-5" for r in fa.log)
    assert {r["output_config"]["effort"] for r in fa.log} == {"low", "medium"}
