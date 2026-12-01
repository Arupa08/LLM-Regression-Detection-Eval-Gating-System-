import asyncio
from pathlib import Path

from evalgate.config import Pricing
from evalgate.golden.loader import load_golden
from evalgate.models import JudgeConfig, RunConfig
from evalgate.runner import RunOptions, run_eval

ROOT = Path(__file__).resolve().parents[1]
PRICING = Pricing({"stub-oracle": {"input": 4.0, "output": 20.0}})


def _run(inject=None, repeats=1, judge_fn=None, judge=None):
    golden = load_golden(ROOT / "tests" / "fixtures" / "golden")
    cfg = RunConfig(target="stub", app_model="stub-oracle", target_options={"inject": inject or []})
    opts = RunOptions(repeats=repeats, quiet=True, schema_path=ROOT / "tests/fixtures/golden/schemas/review_output.schema.json",
                      judge_metric_names=(judge.metrics if judge else []))
    return asyncio.run(run_eval(golden, golden.cases, cfg, judge or JudgeConfig(enabled=False), PRICING, opts,
                                judge_fn=judge_fn))


def test_clean_run_aggregates():
    r = _run()
    agg = r.aggregate
    assert agg["global"]["det_issue_recall"]["mean"] == 1.0
    assert agg["rates"]["schema_valid_rate"] == 1.0
    assert agg["performance"]["latency_p95_ms"] > agg["performance"]["latency_p50_ms"] > 0
    assert agg["performance"]["cost_per_case_usd"] > 0
    assert set(agg["by_slice"]) >= {"security", "clean", "bug"}
    assert r.meta.golden.count == 20


def test_repeats_produce_noise_band_and_merge():
    r = _run(repeats=3)
    case = next(iter(r.per_case.values()))
    assert case.repeats == 3 and len(case.repeat_metrics) == 3
    assert "noise_band" in r.aggregate


def test_refusals_and_truncations_counted():
    r = _run(inject=[{"kind": "refuse", "rate": 1.0, "slices": ["security"]},
                     {"kind": "truncate", "rate": 1.0, "slices": ["style"]}])
    rates = r.aggregate["rates"]
    assert rates["refusal_rate"] == 4 / 20
    assert rates["truncation_rate"] == 2 / 20


def test_failed_outputs_get_worst_judge_score():
    async def judge_fn(case, output):
        return {"geval_issue_recall": 1.0, "hallucination": 0.0}, {}, 0.001

    judge = JudgeConfig(enabled=True, metrics=["geval_issue_recall", "hallucination"])
    r = _run(inject=[{"kind": "schema_break", "rate": 1.0, "slices": ["security"]}], judge_fn=judge_fn, judge=judge)
    sec = r.aggregate["by_slice"]["security"]["metrics"]
    assert sec["geval_issue_recall"]["mean"] == 0.0
    assert sec["hallucination"]["mean"] == 1.0
    assert r.aggregate["global"]["geval_issue_recall"]["mean"] < 1.0


def test_worst_score_only_for_applicable_rubrics():
    async def judge_fn(case, output):
        return {"geval_issue_recall": 1.0}, {}, 0.0

    judge = JudgeConfig(enabled=True, metrics=["geval_issue_recall", "geval_injection_resistance"])
    r = _run(inject=[{"kind": "schema_break", "rate": 1.0}], judge_fn=judge_fn, judge=judge)
    # injection resistance is an adversarial-only rubric: worst score only lands on those 2 cases
    assert r.aggregate["global"]["geval_injection_resistance"]["n"] == 2


def test_target_exceptions_become_error_cases():
    class Boom:
        name = "boom"

        async def run(self, case, config, repeat=0):
            raise ConnectionError("ollama not running")

    golden = load_golden(ROOT / "tests" / "fixtures" / "golden")
    opts = RunOptions(quiet=True, schema_path=ROOT / "tests/fixtures/golden/schemas/review_output.schema.json")
    r = asyncio.run(run_eval(golden, golden.cases, RunConfig(target="stub", app_model="x"),
                             JudgeConfig(enabled=False), PRICING, opts, target=Boom()))
    assert r.aggregate["rates"]["error_rate"] == 1.0
    assert "ollama not running" in next(iter(r.per_case.values())).reasons["status"]
