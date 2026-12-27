"""Gate logic tests: the gate must PASS on no-change and FAIL on each kind of injected regression."""

import asyncio
from pathlib import Path

import pytest

from evalgate.compare import Status, Verdict, compare
from evalgate.config import Pricing, read_yaml
from evalgate.golden.loader import load_golden
from evalgate.models import JudgeConfig, RunConfig
from evalgate.report.markdown import MARKER, render
from evalgate.runner import RunOptions, run_eval

ROOT = Path(__file__).resolve().parents[1]
POLICY = read_yaml(ROOT / "config" / "thresholds.yaml")
PRICING = Pricing({"stub-oracle": {"input": 4.0, "output": 20.0}})


def run(inject=None, repeats=1, cases=None, judge=None):
    golden = load_golden(ROOT / "tests" / "fixtures" / "golden")
    cfg = RunConfig(target="stub", app_model="stub-oracle", target_options={"inject": inject or []})
    opts = RunOptions(repeats=repeats, quiet=True, schema_path=ROOT / "tests/fixtures/golden/schemas/review_output.schema.json",
                      sampled=cases is not None)
    return asyncio.run(run_eval(golden, cases or golden.cases, cfg, judge or JudgeConfig(enabled=False), PRICING, opts))


@pytest.fixture(scope="module")
def baseline():
    return run(repeats=3)


def statuses(comp, metric, scope="global"):
    return next(m.status for m in comp.metric_checks if m.metric == metric and m.scope == scope)


def test_no_change_passes(baseline):
    comp = compare(baseline, run(), POLICY)
    assert comp.verdict is Verdict.PASS
    assert not comp.flips
    assert comp.exit_code == 0


def test_recall_drop_fails(baseline):
    comp = compare(baseline, run([{"kind": "recall_drop", "rate": 0.5}]), POLICY)
    assert comp.verdict is Verdict.FAIL
    assert statuses(comp, "det_issue_recall") is Status.FAIL
    assert comp.flips


def test_single_security_miss_is_caught(baseline):
    # one missed security finding is not enough for a global FAIL, but security max_drop is 0
    comp = compare(baseline, run([{"kind": "recall_drop", "rate": 1.0, "slices": ["security"]}]), POLICY)
    assert statuses(comp, "det_issue_recall", "security") is Status.FAIL
    assert comp.verdict is Verdict.FAIL


def test_hallucinated_findings_fail_line_refs_and_clean_pass(baseline):
    comp = compare(baseline, run([{"kind": "hallucinate", "rate": 1.0}]), POLICY)
    assert statuses(comp, "det_line_ref_validity") is Status.FAIL
    assert statuses(comp, "det_clean_pass", "clean") is Status.FAIL


def test_schema_break_is_hard_fail(baseline):
    comp = compare(baseline, run([{"kind": "schema_break", "rate": 0.05}]), POLICY)
    hard = {c.name: c.status for c in comp.hard_checks}
    assert hard["schema_valid_rate"] is Status.FAIL
    assert hard["new_schema_failures"] is Status.FAIL
    assert comp.verdict is Verdict.FAIL


def test_cost_rise_fails_unless_overridden(baseline):
    cand = run([{"kind": "verbose", "rate": 1.0, "factor": 3.0}])
    comp = compare(baseline, cand, POLICY)
    perf = {c.name: c.status for c in comp.perf_checks}
    assert perf["cost_per_case_usd"] is Status.FAIL
    assert perf["output_tokens_mean"] is Status.WARN  # configured as warn-only
    comp2 = compare(baseline, cand, POLICY, labels={"eval:skip-cost-gate"})
    assert {c.name: c.status for c in comp2.perf_checks}["cost_per_case_usd"] is Status.OVERRIDDEN
    assert comp2.verdict is not Verdict.FAIL


def test_latency_regression_warns_in_ci_policy(baseline):
    # config/thresholds.yaml: latency is warn-only (shared CI runners are too noisy to block on)
    comp = compare(baseline, run([{"kind": "slow", "rate": 1.0, "factor": 1.5}]), POLICY)
    assert {c.name: c.status for c in comp.perf_checks}["latency_p95_ms"] is Status.WARN
    assert comp.verdict is not Verdict.FAIL


def test_latency_regression_can_block(baseline):
    import copy

    policy = copy.deepcopy(POLICY)
    policy["performance"]["latency_p95_ms"].pop("severity", None)
    comp = compare(baseline, run([{"kind": "slow", "rate": 1.0, "factor": 1.5}]), policy)
    assert {c.name: c.status for c in comp.perf_checks}["latency_p95_ms"] is Status.FAIL


def test_refusals_hard_fail(baseline):
    comp = compare(baseline, run([{"kind": "refuse", "rate": 1.0, "slices": ["adversarial"]}]), POLICY)
    assert {c.name: c.status for c in comp.hard_checks}["refusal_rate"] is Status.FAIL


def test_full_override_label(baseline):
    comp = compare(baseline, run([{"kind": "recall_drop", "rate": 0.5}]), POLICY, labels={"eval:override"})
    assert comp.verdict is Verdict.PASS
    assert any("overridden" in n for n in comp.notes)


def test_golden_change_is_inconclusive(baseline):
    cand = run()
    cand.meta.golden.sha256 = "different"
    comp = compare(baseline, cand, POLICY)
    assert comp.verdict is Verdict.INCONCLUSIVE and comp.exit_code == 2
    assert comp.incompatibilities


def test_judge_change_is_inconclusive():
    b = run(judge=JudgeConfig(enabled=True, judge_version="j1"))
    c = run(judge=JudgeConfig(enabled=True, judge_version="j2"))
    assert compare(b, c, POLICY).verdict is Verdict.INCONCLUSIVE


def test_sampled_candidate_compares_on_overlap(baseline):
    golden = load_golden(ROOT / "tests" / "fixtures" / "golden")
    comp = compare(baseline, run(cases=golden.cases[:8]), POLICY)
    assert comp.n_paired == 8
    assert any("sampled" in n for n in comp.notes)


def test_report_renders(baseline):
    comp = compare(baseline, run([{"kind": "recall_drop", "rate": 0.5}]), POLICY)
    md = render(comp)
    assert md.startswith(MARKER)
    assert "❌ FAIL" in md and "regressed (PASS → FAIL)" in md


def test_policy_noise_band_widens_threshold(baseline):
    noisy = baseline.model_copy(deep=True)
    noisy.aggregate["noise_band"] = {"det_issue_recall": 0.9}
    comp = compare(noisy, run([{"kind": "recall_drop", "rate": 0.3}]), POLICY)
    chk = next(m for m in comp.metric_checks if m.metric == "det_issue_recall" and m.scope == "global")
    assert chk.effective_threshold == pytest.approx(0.9)
    assert chk.status is not Status.FAIL


def test_format_retry_rate_is_gated(baseline):
    cand = run()
    for c in list(cand.per_case.values())[:5]:
        c.format_retries = 1.0
    comp = compare(baseline, cand, POLICY)
    assert {c.name: c.status for c in comp.hard_checks}["format_retry_rate"] is Status.FAIL


def test_policy_floors_from_baseline(tmp_path):
    import shutil

    from evalgate.policy import suggest_floors, write_floors

    b = run(repeats=1)
    b.aggregate["global"]["geval_issue_recall"] = {"mean": 0.62, "n": 20}
    b.aggregate["global"]["hallucination"] = {"mean": 0.8, "n": 20}       # report-only: no floor
    b.aggregate["noise_band"] = {"geval_issue_recall": 0.07}
    s = suggest_floors(b, 0.10)
    assert set(s) == {"geval_issue_recall"}
    assert s["geval_issue_recall"]["floor"] == 0.48  # margin raised to 2 x noise (0.14)

    t = tmp_path / "thresholds.yaml"
    shutil.copy(ROOT / "config" / "thresholds.yaml", t)
    assert write_floors(t, {"geval_issue_recall": 0.48}, "run-x") == ["geval_issue_recall"]
    from evalgate.config import read_yaml

    pol = read_yaml(t)
    assert pol["metrics"]["geval_issue_recall"] == {"direction": "higher", "max_drop": 0.05, "abs_floor": 0.48}
    assert "abs_floor" not in pol["slices"]["security"]["det_issue_recall"]  # slices untouched


def test_report_only_metric_warns_instead_of_failing(baseline):
    # `severity: warn` on a metric rule: the same regression that blocks normally only warns
    import copy

    cand = run([{"kind": "recall_drop", "rate": 0.5}])
    policy = copy.deepcopy(POLICY)
    policy["metrics"]["det_issue_recall"]["severity"] = "warn"
    policy["metrics"]["det_issue_recall"].pop("abs_floor", None)
    comp = compare(baseline, cand, policy)
    chk = next(m for m in comp.metric_checks if m.metric == "det_issue_recall" and m.scope == "global")
    assert chk.status is Status.WARN and "report-only" in chk.note
    assert statuses(comp, "det_issue_recall") is not Status.FAIL


def test_groundedness_is_report_only_in_policy():
    assert POLICY["metrics"]["geval_groundedness"].get("severity") == "warn"
