"""Offline tests for the LLM target and DeepEval judges, Anthropic and Ollama paths (no network)."""

import asyncio
from pathlib import Path

import pytest

from evalgate.config import Pricing, load_prompt
from evalgate.golden.loader import load_golden
from evalgate.models import JudgeConfig, RunConfig, TargetOutput
from evalgate.targets.llm_direct import LLMDirectTarget, render_user_message

from fake_anthropic import REVIEW, FakeAsync, FakeOpenAIAsync, FakeOpenAISync, FakeSync

ROOT = Path(__file__).resolve().parents[1]
PRICING = Pricing({"claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
                   "claude-opus-5-5": {"input": 4.0, "output": 20.0}})


@pytest.fixture(scope="module")
def golden():
    return load_golden(ROOT / "tests" / "fixtures" / "golden")


@pytest.fixture
def fakes(monkeypatch):
    fa, fs = FakeAsync(), FakeSync()
    import evalgate.llm.client as cl
    import evalgate.llm.deepeval_judge as dj

    monkeypatch.setattr(cl, "async_client", lambda: fa)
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
    cfg = RunConfig(target="llm_direct", provider="anthropic", app_model="claude-opus-5-5", effort="medium",
                    prompt_version="v1", prompt_name="code_review")
    target = LLMDirectTarget(prompts_dir=ROOT / "prompts", schema_path=ROOT / "tests/fixtures/golden/schemas/review_output.schema.json")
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
    fn = build_judge_fn(JudgeConfig(enabled=True, provider="anthropic", model="claude-sonnet-5-5", metrics=names), PRICING)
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

    fn = build_judge_fn(JudgeConfig(enabled=True, provider="anthropic", model="claude-sonnet-5-5", effort_simple="low",
                                    effort_rubric="medium", metrics=["faithfulness", "geval_precision"]), PRICING)
    out = TargetOutput(raw_text="{}", parsed=REVIEW, latency_ms=1, model="m")
    asyncio.run(fn(golden.by_id()["cr-0014"], out))
    assert fa.log and all(r["model"] == "claude-sonnet-5-5" for r in fa.log)
    assert {r["output_config"]["effort"] for r in fa.log} == {"low", "medium"}


# ----------------------------------------------------------------------------- Ollama / OpenAI-compatible


@pytest.fixture
def ofakes(monkeypatch):
    fa, fs = FakeOpenAIAsync(), FakeOpenAISync()
    import evalgate.llm.openai_judge as oj
    import evalgate.llm.providers as pv

    monkeypatch.setattr(pv, "openai_async_client", lambda s: fa)
    monkeypatch.setattr(oj, "openai_async_client", lambda s: fa)
    monkeypatch.setattr(oj, "openai_sync_client", lambda s: fs)
    return fa, fs


@pytest.fixture
def ollama_fake(monkeypatch):
    """Capture calls to Ollama's native /api/chat and answer schema-valid JSON."""
    import json as _json

    from evalgate.llm import ollama_native
    from fake_anthropic import _fill

    calls: list = []

    def respond(model, messages, *, schema=None, **kw):
        calls.append({"model": model, "messages": messages, "schema": schema, **kw})
        if schema is None:
            text = "plain answer"
        elif "findings" in schema.get("properties", {}):
            text = _json.dumps(REVIEW)
        else:
            text = _json.dumps(_fill(schema, schema.get("$defs", {})))
        return ollama_native.ChatResult(text=text, finish="stop", prompt_tokens=900, completion_tokens=200, model=model)

    async def arespond(*a, **kw):
        return respond(*a, **kw)

    monkeypatch.setattr(ollama_native, "achat", arespond)
    monkeypatch.setattr(ollama_native, "chat", respond)
    return calls


def test_ollama_target_uses_native_schema_constrained_decoding(golden, ollama_fake):
    cfg = RunConfig(target="llm_direct", provider="ollama", app_model="qwen2.5-coder:7b",
                    prompt_version="v1", prompt_name="code_review")
    target = LLMDirectTarget(prompts_dir=ROOT / "prompts", schema_path=ROOT / "tests/fixtures/golden/schemas/review_output.schema.json")
    out = asyncio.run(target.run(golden.by_id()["cr-0001"], cfg, repeat=1))
    call = ollama_fake[-1]
    assert call["model"] == "qwen2.5-coder:7b"
    assert call["temperature"] == 0.0 and call["seed"] == 43  # seed offset by repeat
    assert call["schema"]["required"] == ["summary", "verdict", "findings"]  # full schema -> `format`
    assert call["messages"][0]["role"] == "system"
    assert out.parsed == REVIEW and out.output_tokens == 200 and out.stop_reason == "end_turn"


def test_ollama_native_payload_and_url():
    from evalgate.llm.ollama_native import _payload, native_root

    assert native_root("http://localhost:11434/v1") == "http://localhost:11434"
    body = _payload("m", [{"role": "user", "content": "x"}], {"type": "object"}, 0.0, 7, 512)
    assert body["format"] == {"type": "object"} and body["stream"] is False
    assert body["options"] == {"temperature": 0.0, "seed": 7, "num_predict": 512}


def test_ollama_judge_runs_all_metrics(golden, ollama_fake):
    from evalgate.metrics.llm_judge import build_judge_fn

    names = ["faithfulness", "answer_relevancy", "hallucination", "geval_issue_recall", "geval_precision"]
    fn = build_judge_fn(JudgeConfig(enabled=True, provider="ollama", model="llama3.1:8b", metrics=names), PRICING)
    out = TargetOutput(raw_text="{}", parsed=REVIEW, latency_ms=1, model="m")
    scores, reasons, cost = asyncio.run(fn(golden.by_id()["cr-0005"], out))
    assert not {k: v for k, v in reasons.items() if v.startswith("JUDGE_ERROR")}
    assert set(scores) == set(names) and cost == 0.0  # local model: free
    assert all(c["model"] == "llama3.1:8b" for c in ollama_fake)


def test_openai_compat_target_and_judge(golden, ofakes, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    fa, _ = ofakes
    cfg = RunConfig(target="llm_direct", provider="openai_compat", app_model="local-model",
                    prompt_version="v1", prompt_name="code_review")
    target = LLMDirectTarget(prompts_dir=ROOT / "prompts", schema_path=ROOT / "tests/fixtures/golden/schemas/review_output.schema.json")
    out = asyncio.run(target.run(golden.by_id()["cr-0001"], cfg))
    assert fa.log[-1]["response_format"]["type"] == "json_schema"
    assert out.parsed == REVIEW

    from evalgate.metrics.llm_judge import build_judge_fn

    fn = build_judge_fn(JudgeConfig(enabled=True, provider="openai_compat", model="local-judge",
                                    metrics=["faithfulness", "geval_precision"]), PRICING)
    scores, reasons, _ = asyncio.run(fn(golden.by_id()["cr-0005"], out))
    assert not {k: v for k, v in reasons.items() if v.startswith("JUDGE_ERROR")}
    assert set(scores) == {"faithfulness", "geval_precision"}


def test_missing_key_is_a_clear_error(monkeypatch):
    from evalgate.llm.providers import MissingKeyError, resolve
    from evalgate.models import ProviderSettings

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingKeyError, match="GROQ_API_KEY"):
        resolve(ProviderSettings(provider="groq"))
    assert resolve(ProviderSettings(provider="ollama"))[1] == "ollama"  # no key needed locally


def test_schema_failure_triggers_one_repair_retry(golden, monkeypatch):
    import json as _json

    from evalgate.llm import ollama_native

    replies = [
        _json.dumps({"summary": "s", "verdict": "comment",
                     "findings": [{"file": "a.py", "line": 1, "severity": "low", "type": "style", "explanation": "e"}]}),
        _json.dumps(REVIEW),
    ]
    seen = []

    async def achat(model, messages, **kw):
        seen.append(messages)
        return ollama_native.ChatResult(text=replies[len(seen) - 1], finish="stop", prompt_tokens=10,
                                        completion_tokens=5, model=model)

    monkeypatch.setattr(ollama_native, "achat", achat)
    cfg = RunConfig(target="llm_direct", provider="ollama", app_model="m", prompt_version="v1")
    target = LLMDirectTarget(prompts_dir=ROOT / "prompts", schema_path=ROOT / "tests/fixtures/golden/schemas/review_output.schema.json")
    out = asyncio.run(target.run(golden.by_id()["cr-0001"], cfg))
    assert out.parsed == REVIEW and out.format_retries == 1
    assert out.input_tokens == 20 and out.output_tokens == 10  # both calls are billed
    assert "title" in seen[1][-1]["content"]  # the repair turn names the missing field


def test_schema_cleanup_keeps_properties_named_like_keywords():
    """Regression test: stripping the `title` annotation once deleted the `title` PROPERTY,
    so models were never asked for a field validation required (found by the live smoke test)."""
    import json as _json

    from evalgate.llm.client import schema_for_structured_output

    raw = _json.loads((ROOT / "tests/fixtures/golden/schemas/review_output.schema.json").read_text())
    cleaned = schema_for_structured_output({**raw, "title": "Review"})
    item = cleaned["properties"]["findings"]["items"]
    assert set(item["required"]) <= set(item["properties"])  # every required field is defined
    assert "title" in item["properties"] and "title" not in cleaned and "$comment" not in cleaned


def test_rate_limited_judge_waits_and_retries(monkeypatch):
    """A 429 from a hosted judge waits for the server hint instead of failing the metric."""
    import httpx2
    import openai

    import evalgate.llm.openai_judge as oj

    calls, slept = [], []

    async def fake_create(**kw):
        calls.append(kw)
        if len(calls) < 3:
            req = httpx2.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            resp = httpx2.Response(429, request=req, headers={"retry-after": "1.5"})
            raise openai.RateLimitError("Rate limit reached ... Please try again in 1.5s", response=resp, body=None)
        return "ok"

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr(oj.asyncio, "sleep", fake_sleep)
    assert asyncio.run(oj._acall("groq", fake_create, model="m")) == "ok"
    assert len(calls) == 3 and slept == [2.0, 2.0]
