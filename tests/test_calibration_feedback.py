import json
import shutil
from pathlib import Path

import pytest

from evalgate.calibration import calibrate, cohen_kappa, spearman
from evalgate.feedback.promote import accept, collect_from_run, diff_key, scrub
from evalgate.golden.loader import load_golden
from evalgate.models import CaseResult, CaseStatus, GoldenRef, JudgeConfig, RunConfig, RunMeta, RunResult

ROOT = Path(__file__).resolve().parents[1]


def fake_run(scores: dict[str, float], metric="geval_issue_recall") -> RunResult:
    per_case = {
        cid: CaseResult(case_id=cid, category="bug", tags=[], split="dev", status=CaseStatus.OK,
                        metrics={metric: s}, output_sha256=f"h{cid}")
        for cid, s in scores.items()
    }
    meta = RunMeta(run_id="r1", created_at="now", golden=GoldenRef(version="0.1.0", sha256="x", count=len(scores)),
                   config=RunConfig(target="stub", app_model="m"), judge=JudgeConfig(enabled=True, metrics=[metric]))
    return RunResult(meta=meta, per_case=per_case)


def test_stats_basics():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(1.0)
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)


def test_calibration_agreement_and_threshold_suggestion():
    # judge systematically scores ~0.2 lower than humans: current threshold 0.7 disagrees, ~0.5 agrees
    judge = {f"c{i}": s for i, s in enumerate([0.1, 0.2, 0.3, 0.55, 0.6, 0.65, 0.8, 0.9])}
    human = {f"c{i}": s for i, s in enumerate([0.2, 0.3, 0.4, 0.75, 0.8, 0.85, 1.0, 1.0])}
    run = fake_run(judge)
    labels = [{"case_id": k, "metric": "geval_issue_recall", "output_sha256": f"h{k}", "human_score": v, "rater": "a"}
              for k, v in human.items()]
    labels.append({"case_id": "c0", "metric": "geval_issue_recall", "output_sha256": "stale", "human_score": 1, "rater": "b"})
    rep = calibrate(run, labels, {"geval_issue_recall": 0.7})
    m = rep["metrics"]["geval_issue_recall"]
    assert rep["stale_labels"] == 1
    assert m["spearman"] > 0.95
    assert m["kappa_at_suggested"] >= m["kappa_at_current_threshold"]
    assert m["suggested_threshold"] < 0.7


def test_one_class_labels_report_undefined_kappa_and_use_agreement():
    # every rater label passes; the judge fails one of ten -> kappa would be 0, which is misleading
    judge = {f"c{i}": s for i, s in enumerate([1.0] * 9 + [0.4])}
    human = {f"c{i}": s for i, s in enumerate([1.0] * 9 + [0.75])}
    labels = [{"case_id": k, "metric": "geval_precision", "output_sha256": f"h{k}", "human_score": v, "rater": "a"}
              for k, v in human.items()]
    m = calibrate(fake_run(judge, "geval_precision"), labels, {"geval_precision": 0.5})["metrics"]["geval_precision"]
    assert m["kappa_defined"] is False and m["kappa_at_current_threshold"] is None
    assert m["agreement"] == pytest.approx(0.9)
    assert m["mae"] == pytest.approx(0.035)
    assert m["status"] == "OK"


def test_negative_kappa_is_reported_not_hidden():
    # the judge passes exactly the cases the rater fails: kappa < 0 at every threshold, and must show up
    judge = {f"c{i}": s for i, s in enumerate([0.9, 0.9, 0.1, 0.1])}
    human = {f"c{i}": s for i, s in enumerate([0.0, 0.0, 1.0, 1.0])}
    labels = [{"case_id": k, "metric": "geval_issue_recall", "output_sha256": f"h{k}", "human_score": v, "rater": "a"}
              for k, v in human.items()]
    m = calibrate(fake_run(judge), labels, {"geval_issue_recall": 0.5})["metrics"]["geval_issue_recall"]
    assert m["kappa_at_current_threshold"] == pytest.approx(-1.0)
    assert m["kappa_at_suggested"] is not None
    assert m["status"] == "NEEDS_WORK"


def test_report_lists_judge_errors():
    from evalgate.calibration import render_report

    run = fake_run({"c0": 0.9, "c1": 0.8})
    run.per_case["c1"].metrics["geval_issue_recall"] = None
    run.per_case["c1"].reasons["geval_issue_recall"] = "JUDGE_ERROR JudgeQuotaExhausted: daily tokens"
    run.aggregate = {"rates": {"judge_error_pct": 6.0}}
    labels = [{"case_id": "c0", "metric": "geval_issue_recall", "output_sha256": "hc0", "human_score": 1, "rater": "a"}]
    rep = calibrate(run, labels, {})
    assert rep["unjudged"] == ["c1/geval_issue_recall"]
    md = render_report(rep)
    assert "Judge errors in this run: 6.0%" in md and "`c1/geval_issue_recall`" in md


def test_labelling_page_shows_the_judges_exact_rubric():
    # raters must score against the same steps as the judge, or calibration compares different questions
    import json as _json
    import re

    from evalgate.metrics.geval_rubrics import RUBRIC_VERSION, RUBRICS

    page = (ROOT / "calibration" / "labeler" / "index.html").read_text(encoding="utf-8")
    assert f'const RUBRIC_VERSION = "{RUBRIC_VERSION}";' in page
    keys = re.findall(r"^  (geval_\w+): \[", page, flags=re.M)
    assert sorted(keys) == ["geval_groundedness", "geval_issue_recall", "geval_precision"]
    for key in keys:
        line = next(ln for ln in page.splitlines() if ln.startswith(f"  {key}: ["))
        steps = _json.loads(line[line.index(", [") + 2:].rstrip(",").removesuffix("]") )
        assert steps == list(RUBRICS[key].steps), key
    since = re.search(r"^const SINCE = (\{.*\});$", page, flags=re.M).group(1)
    assert _json.loads(re.sub(r"(\w+):", r'"\1":', since)) == {k: RUBRICS[k].since for k in keys}


def test_labels_from_an_older_rubric_wording_are_stale():
    from evalgate.metrics.geval_rubrics import label_is_current

    # unversioned labels were given under r2: still valid where the rubric text has not changed since
    assert label_is_current("geval_issue_recall", None)
    assert not label_is_current("geval_groundedness", None)
    assert not label_is_current("geval_groundedness", "r2")
    assert label_is_current("geval_groundedness", "r3")
    assert label_is_current("answer_relevancy", None)  # not a rubric metric

    run = fake_run({"c0": 1.0, "c1": 0.0}, metric="geval_groundedness")
    labels = [{"case_id": "c0", "metric": "geval_groundedness", "output_sha256": "hc0", "human_score": 1, "rater": "a"},
              {"case_id": "c1", "metric": "geval_groundedness", "output_sha256": "hc1", "human_score": 0, "rater": "a",
               "rubric_version": "r3"}]
    rep = calibrate(run, labels, {})
    assert rep["stale_labels"] == 1 and rep["metrics"]["geval_groundedness"]["n"] == 1


def test_scrub_secrets_keeps_line_count():
    text = "+key = 'sk_live_ABCDEFGHIJKLMNOP'\n+-----BEGIN RSA PRIVATE KEY-----\n+abc\n+-----END RSA PRIVATE KEY-----\n+x"
    out, hits = scrub(text)
    assert hits == 2 and "ABCDEFGHIJ" not in out and "abc" not in out
    assert out.count("\n") == text.count("\n")


def test_collect_from_run_marks_failures():
    golden = load_golden(ROOT / "tests" / "fixtures" / "golden")
    run = fake_run({"cr-0005": 0.2, "cr-0006": 1.0})
    rows = collect_from_run(run, golden.by_id(), {"geval_issue_recall": 0.7})
    assert [r["source_case"] for r in rows] == ["cr-0005"]
    assert rows[0]["failed_on"] == ["geval_issue_recall"]


def test_accept_appends_dedupes_and_bumps_version(tmp_path):
    gdir = tmp_path / "golden"
    shutil.copytree(ROOT / "tests" / "fixtures" / "golden", gdir)
    base = load_golden(gdir)
    new_case = base.by_id()["cr-0005"].model_dump(mode="json")
    new_case["input"]["diff"] = new_case["input"]["diff"].replace("page_size + 1", "page_size + 2")
    dup_case = base.by_id()["cr-0006"].model_dump(mode="json")
    cand = tmp_path / "c.jsonl"
    cand.write_text("\n".join(json.dumps(r) for r in [
        {"kind": "production", "triaged": True, "case": new_case},
        {"kind": "production", "triaged": True, "case": dup_case},
        {"kind": "production", "triaged": False, "case": new_case},
    ]))
    res = accept(cand, gdir)
    assert res["accepted"] == ["cr-0021"]
    assert res["version"] == "0.2.0"
    assert any("duplicate" in s for s in res["skipped"]) and any("not triaged" in s for s in res["skipped"])
    reloaded = load_golden(gdir)  # manifest hash must verify
    assert len(reloaded.cases) == 21
    assert diff_key(reloaded.by_id()["cr-0021"].input.diff) != diff_key(base.by_id()["cr-0005"].input.diff)
