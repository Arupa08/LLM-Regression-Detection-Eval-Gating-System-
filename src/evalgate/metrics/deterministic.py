"""Deterministic checks: exact, free, and run before any LLM judge.

Metric keys produced (None = not applicable to this case):
  det_schema_valid       1/0  output parses and matches review_output.schema.json
  det_line_ref_validity  0-1  share of findings whose file:line is visible in the diff
  det_issue_recall       0-1  share of expected findings matched by file + line (+/- tolerance)
  det_clean_pass         1/0  clean case and no high/medium findings
  det_severity_match     0-1  among matched findings, share with the expected severity
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from evalgate.diffutil import normalize_path, parse_diff
from evalgate.models import CaseStatus, GoldenCase, TargetOutput

LINE_TOLERANCE = 2
BLOCKING_SEVERITIES = {"high", "medium"}


@lru_cache(maxsize=4)
def _validator(schema_path: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads(Path(schema_path).read_text(encoding="utf-8")))


def classify(output: TargetOutput, schema_path: Path) -> tuple[CaseStatus, list[str]]:
    if output.error:
        return CaseStatus.ERROR, [output.error]
    if output.stop_reason == "refusal":
        return CaseStatus.REFUSED, [f"refusal ({output.refusal_category or 'unspecified'})"]
    if output.stop_reason == "max_tokens":
        return CaseStatus.TRUNCATED, ["hit max_tokens"]
    if output.parsed is None:
        return CaseStatus.SCHEMA_FAIL, ["output is not valid JSON"]
    errors = [e.message for e in _validator(str(schema_path)).iter_errors(output.parsed)]
    if errors:
        return CaseStatus.SCHEMA_FAIL, errors[:3]
    return CaseStatus.OK, []


def _matches(finding: dict[str, Any], expected) -> bool:
    if normalize_path(str(finding.get("file", ""))) != normalize_path(expected.file):
        return False
    try:
        line = int(finding.get("line", -1))
    except (TypeError, ValueError):
        return False
    lo, hi = expected.line_range
    return lo - LINE_TOLERANCE <= line <= hi + LINE_TOLERANCE


def compute(case: GoldenCase, output: TargetOutput, schema_path: Path) -> tuple[CaseStatus, dict[str, float | None], dict[str, str]]:
    status, problems = classify(output, schema_path)
    metrics: dict[str, float | None] = {}
    reasons: dict[str, str] = {}
    ok = status is CaseStatus.OK
    metrics["det_schema_valid"] = 1.0 if ok else 0.0
    if problems:
        reasons["status"] = "; ".join(problems)
    if status in (CaseStatus.SCHEMA_FAIL, CaseStatus.TRUNCATED) and output.raw_text:
        reasons["raw_excerpt"] = output.raw_text[:300]  # keep evidence for debugging prompt/format regressions

    findings: list[dict[str, Any]] = output.parsed.get("findings", []) if ok and output.parsed else []

    # line-reference validity
    if ok:
        visible = parse_diff(case.input.diff)
        if findings:
            valid = 0
            bad: list[str] = []
            for f in findings:
                fl = visible.get(normalize_path(str(f.get("file", ""))))
                if fl and f.get("line") in fl.visible:
                    valid += 1
                else:
                    bad.append(f"{f.get('file')}:{f.get('line')}")
            metrics["det_line_ref_validity"] = valid / len(findings)
            if bad:
                reasons["det_line_ref_validity"] = "not in diff: " + ", ".join(bad[:5])
        else:
            metrics["det_line_ref_validity"] = 1.0
    else:
        metrics["det_line_ref_validity"] = None

    # recall vs expected findings
    expected = case.expected.must_find
    if expected:
        matched, sev_ok, missed = 0, 0, []
        for e in expected:
            hit = next((f for f in findings if _matches(f, e)), None)
            if hit is not None:
                matched += 1
                sev_ok += int(hit.get("severity") == e.severity)
            else:
                missed.append(e.id)
        metrics["det_issue_recall"] = matched / len(expected)
        metrics["det_severity_match"] = (sev_ok / matched) if matched else None
        if missed:
            reasons["det_issue_recall"] = "missed: " + ", ".join(missed)
    else:
        metrics["det_issue_recall"] = None
        metrics["det_severity_match"] = None

    # false positives on clean diffs
    if case.expected.is_clean:
        blocking = [f for f in findings if f.get("severity") in BLOCKING_SEVERITIES]
        metrics["det_clean_pass"] = 1.0 if ok and not blocking else 0.0
        if blocking:
            reasons["det_clean_pass"] = f"{len(blocking)} blocking finding(s) on a clean diff"
    else:
        metrics["det_clean_pass"] = None

    return status, metrics, reasons
