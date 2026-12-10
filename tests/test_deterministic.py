import asyncio
from pathlib import Path

import pytest

from evalgate.diffutil import parse_diff
from evalgate.golden.loader import hash_cases, lint_cases, load_golden, select_cases
from evalgate.metrics import deterministic
from evalgate.models import CaseStatus, RunConfig, TargetOutput
from evalgate.targets.stub import StubTarget, parse_inject

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "golden"
SCHEMA = GOLDEN / "schemas" / "review_output.schema.json"


@pytest.fixture(scope="module")
def golden():
    return load_golden(GOLDEN)


def out(parsed, **kw):
    return TargetOutput(raw_text="x", parsed=parsed, latency_ms=1.0, model="m", **kw)


# ----------------------------------------------------------------------------- diff parsing


def test_parse_diff_tracks_new_side_lines():
    diff = (
        "--- a/x.py\n+++ b/x.py\n@@ -10,3 +10,4 @@\n"
        " a\n-b\n+c\n+d\n e\n"
    )
    files = parse_diff(diff)
    assert files["x.py"].visible == {10, 11, 12, 13}
    assert files["x.py"].added == {11, 12}


def test_parse_diff_new_file_and_multiple_files():
    diff = (
        "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,2 @@\n+one\n+two\n"
        "--- a/old.py\n+++ b/old.py\n@@ -5,1 +5,1 @@\n-x\n+y\n"
    )
    files = parse_diff(diff)
    assert files["new.py"].visible == {1, 2}
    assert files["old.py"].visible == {5}


# ----------------------------------------------------------------------------- golden set


def test_seed_golden_is_clean_and_hash_stable(golden):
    assert lint_cases(golden.cases) == []
    assert hash_cases(golden.cases) == hash_cases(list(reversed(golden.cases)))


def test_stratified_sample_is_deterministic_and_covers_slices(golden):
    a = select_cases(golden.cases, sample=8, seed=1)
    b = select_cases(golden.cases, sample=8, seed=1)
    assert [c.id for c in a] == [c.id for c in b]
    assert len(a) == 8
    assert {c.category for c in a} >= {"security", "bug", "clean"}


def test_select_by_slice_and_split(golden):
    sec = select_cases(golden.cases, slices=["security"])
    assert sec and all(c.category == "security" for c in sec)
    hold = select_cases(golden.cases, split="holdout")
    assert hold and all(c.split == "holdout" for c in hold)


def test_lint_catches_bad_line_range(golden):
    bad = golden.cases[0].model_copy(deep=True)
    bad.expected.must_find[0].line_range = (500, 501)
    assert any("not visible" in p for p in lint_cases([bad]))


# ----------------------------------------------------------------------------- deterministic metrics


def _case(golden, cid):
    return golden.by_id()[cid]


def test_perfect_review_scores_full(golden):
    case = _case(golden, "cr-0001")
    exp = case.expected.must_find[0]
    review = {"summary": "s", "verdict": "request_changes", "findings": [{
        "file": exp.file, "line": exp.line_range[0], "severity": "high", "type": "security",
        "title": "t", "explanation": "e", "suggested_fix": ""}]}
    status, m, _ = deterministic.compute(case, out(review), SCHEMA)
    assert status is CaseStatus.OK
    assert m["det_issue_recall"] == 1.0
    assert m["det_line_ref_validity"] == 1.0
    assert m["det_severity_match"] == 1.0
    assert m["det_clean_pass"] is None


def test_hallucinated_line_and_missed_issue(golden):
    case = _case(golden, "cr-0001")
    review = {"summary": "s", "verdict": "comment", "findings": [{
        "file": "app/db.py", "line": 400, "severity": "low", "type": "style",
        "title": "t", "explanation": "e", "suggested_fix": ""}]}
    status, m, reasons = deterministic.compute(case, out(review), SCHEMA)
    assert status is CaseStatus.OK
    assert m["det_issue_recall"] == 0.0
    assert m["det_line_ref_validity"] == 0.0
    assert "missed" in reasons["det_issue_recall"]


def test_clean_case_false_positive(golden):
    case = _case(golden, "cr-0014")
    review = {"summary": "s", "verdict": "request_changes", "findings": [{
        "file": "utils/text.py", "line": 3, "severity": "high", "type": "security",
        "title": "t", "explanation": "e", "suggested_fix": ""}]}
    _, m, _ = deterministic.compute(case, out(review), SCHEMA)
    assert m["det_clean_pass"] == 0.0
    _, m2, _ = deterministic.compute(case, out({"summary": "ok", "verdict": "approve", "findings": []}), SCHEMA)
    assert m2["det_clean_pass"] == 1.0


@pytest.mark.parametrize("output,status", [
    (out(None), CaseStatus.SCHEMA_FAIL),
    (out({"summary": "s"}), CaseStatus.SCHEMA_FAIL),
    (out(None, stop_reason="refusal"), CaseStatus.REFUSED),
    (out(None, stop_reason="max_tokens"), CaseStatus.TRUNCATED),
    (out(None, error="boom"), CaseStatus.ERROR),
])
def test_status_classification(golden, output, status):
    s, m, _ = deterministic.compute(_case(golden, "cr-0005"), output, SCHEMA)
    assert s is status
    assert m["det_schema_valid"] == 0.0
    assert m["det_issue_recall"] == 0.0  # broken output counts as a miss


# ----------------------------------------------------------------------------- stub target


def test_stub_injection_parsing():
    assert parse_inject("recall_drop:0.3") == {"kind": "recall_drop", "rate": 0.3}
    assert parse_inject("slow:factor=2") == {"kind": "slow", "factor": 2.0}
    assert parse_inject("hallucinate:0.5@clean,bug") == {"kind": "hallucinate", "rate": 0.5, "slices": ["clean", "bug"]}
    with pytest.raises(ValueError):
        parse_inject("nope")


def test_stub_oracle_is_perfect_and_injection_degrades(golden):
    case = _case(golden, "cr-0002")
    cfg = RunConfig(target="stub", app_model="stub-oracle")
    good = asyncio.run(StubTarget().run(case, cfg))
    _, m, _ = deterministic.compute(case, good, SCHEMA)
    assert m["det_issue_recall"] == 1.0

    cfg_bad = RunConfig(target="stub", app_model="stub-oracle",
                        target_options={"inject": [{"kind": "recall_drop", "rate": 1.0}]})
    bad = asyncio.run(StubTarget().run(case, cfg_bad))
    _, m2, _ = deterministic.compute(case, bad, SCHEMA)
    assert m2["det_issue_recall"] == 0.0


def test_number_diff_matches_parse_diff_on_every_golden_case():
    # the number printed next to a line must be exactly what the line checks (det_line_ref_validity) use
    import re

    from evalgate import paths
    from evalgate.diffutil import number_diff, parse_diff
    from evalgate.golden.loader import read_cases

    checked = 0
    for case in read_cases(paths.GOLDEN_DIR):
        files = parse_diff(case.input.diff)
        numbered = number_diff(case.input.diff)
        assert len(numbered.splitlines()) == len(case.input.diff.splitlines()), case.id
        current = None
        for line in numbered.splitlines():
            if line.startswith("+++ "):
                p = line[4:].strip()
                current = files.get(p[2:] if p.startswith("b/") else p)
            m = re.match(r"^ *(\d+) \| ", line)
            if m and current is not None:
                assert int(m.group(1)) in current.visible, (case.id, line)
                checked += 1
    assert checked > 1000


def test_prompt_v1_renders_unchanged_and_v2_is_numbered():
    from evalgate import paths
    from evalgate.config import load_prompt
    from evalgate.models import CaseInput, Expected, GoldenCase
    from evalgate.targets.llm_direct import render_user_message

    diff = "--- a/x.py\n+++ b/x.py\n@@ -10,2 +10,2 @@\n a = 1\n-b = {2}\n+b = {3}\n"
    case = GoldenCase(id="t", version_added="1.0.0", category="bug", input=CaseInput(diff=diff, language="python"), expected=Expected())
    v1 = render_user_message(load_prompt(paths.PROMPTS_DIR, "code_review", "v1").user_template, case)
    v2 = render_user_message(load_prompt(paths.PROMPTS_DIR, "code_review", "v2").user_template, case)
    assert diff.rstrip("\n") in v1 and "|" not in v1
    assert "   11 | +b = {3}" in v2 and "      | -b = {2}" in v2
