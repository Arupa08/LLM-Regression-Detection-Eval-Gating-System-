"""Failure-feedback loop: turn failures into golden-set candidates, then accept labelled ones.

  evalgate feedback collect --run results/run.json        # failing eval cases -> candidates (triage)
  evalgate feedback collect --production prod.jsonl       # thumbs-down reviews -> candidates (need labels)
  # humans fill `expected` and set "triaged": true
  evalgate feedback accept golden/candidates/<file>.jsonl  # scrub, dedupe, assign ids, bump version
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from evalgate.golden.loader import build_manifest, lint_cases, read_cases
from evalgate.models import CaseStatus, GoldenCase, RunResult

SECRET_PATTERNS = [
    (re.compile(r"sk_(?:live|test)_[A-Za-z0-9]{10,}"), "sk_live_REDACTED"),
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"), "sk-ant-REDACTED"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AKIAREDACTEDREDACTED"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "ghp_REDACTED"),
    # keep the same number of lines so expected line numbers stay valid
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"),
     lambda m: "<REDACTED PRIVATE KEY>" + "\n+" * m.group(0).count("\n")),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "user@example.com"),
]


def scrub(text: str) -> tuple[str, int]:
    hits = 0
    for pat, repl in SECRET_PATTERNS:
        text, n = pat.subn(repl, text)
        hits += n
    return text, hits


def diff_key(diff: str) -> str:
    norm = "\n".join(l.rstrip() for l in diff.strip().splitlines() if not l.startswith(("--- ", "+++ ", "@@")))
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def collect_from_run(run: RunResult, golden_by_id: dict[str, GoldenCase], case_pass: dict[str, float],
                     ids: list[str] | None = None) -> list[dict[str, Any]]:
    from evalgate.compare import case_passes

    out = []
    for cid, c in sorted(run.per_case.items()):
        if ids and cid not in ids:
            continue
        ok, failed = case_passes(c, case_pass)
        if ok and not ids:
            continue
        g = golden_by_id.get(cid)
        if g is None:
            continue
        out.append({
            "source_case": cid, "source_run": run.meta.run_id, "kind": "eval-failure",
            "failed_on": failed, "reasons": c.reasons, "status": c.status.value,
            "case": g.model_dump(mode="json"), "triaged": False,
            "triage_hint": "Is the model wrong (keep as regression evidence, maybe add a harder variant) "
                           "or is the golden label wrong (fix the label)?",
        })
    return out


def collect_from_production(rows: list[dict[str, Any]], version: str) -> list[dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        out.append({
            "kind": "production", "triaged": False, "production_review": r.get("review"),
            "feedback": r.get("feedback"), "note": r.get("note", ""),
            "case": {
                "id": f"cand-{i:04d}", "version_added": version, "category": r.get("category", "bug"),
                "tags": r.get("tags", []), "difficulty": "medium", "split": "dev",
                "input": {"diff": r["diff"], "language": r.get("language", "unknown"),
                          "context_files": r.get("context_files", []), "pr_description": r.get("pr_description", "")},
                "expected": {"must_find": [], "must_not_flag": [], "reference_review": None, "is_clean": False},
                "provenance": {"source": "production", "author": "feedback-loop", "reviewed_by": ""},
            },
        })
    return out


def write_candidates(rows: list[dict[str, Any]], out_dir: Path, tag: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{date.today().isoformat()}-{tag}.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def bump_minor(version: str) -> str:
    major, minor, *_ = (version.split(".") + ["0", "0"])[:3]
    return f"{major}.{int(minor) + 1}.0"


def accept(candidates_file: Path, golden_dir: Path, *, keep_secrets: bool = False,
           holdout_every: int = 7) -> dict[str, Any]:
    """Validate triaged candidates and append them to golden/cases/feedback.jsonl."""
    existing = read_cases(golden_dir)
    seen = {diff_key(c.input.diff) for c in existing}
    next_num = max((int(c.id.split("-")[-1]) for c in existing if c.id.split("-")[-1].isdigit()), default=0) + 1
    manifest = json.loads((golden_dir / "manifest.json").read_text())
    new_version = bump_minor(manifest["version"])

    accepted: list[GoldenCase] = []
    skipped: list[str] = []
    redactions = 0
    for line in candidates_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        label = row.get("source_case") or row["case"].get("id")
        if not row.get("triaged"):
            skipped.append(f"{label}: not triaged")
            continue
        if row.get("kind") == "eval-failure" and row.get("decision") != "add-variant":
            skipped.append(f"{label}: eval-failure rows are evidence; set decision=add-variant with a new diff to add one")
            continue
        case = dict(row["case"])
        if not keep_secrets:
            diff, n = scrub(case["input"]["diff"])
            case["input"] = {**case["input"], "diff": diff}
            redactions += n
        key = diff_key(case["input"]["diff"])
        if key in seen:
            skipped.append(f"{label}: duplicate diff")
            continue
        case["id"] = f"cr-{next_num:04d}"
        case["version_added"] = new_version
        if next_num % holdout_every == 0:
            case["split"] = "holdout"
        gc = GoldenCase.model_validate(case)
        problems = lint_cases([gc])
        if problems:
            skipped.append(f"{label}: " + "; ".join(problems))
            continue
        accepted.append(gc)
        seen.add(key)
        next_num += 1

    if accepted:
        target = golden_dir / "cases" / "feedback.jsonl"
        with target.open("a", encoding="utf-8", newline="\n") as fh:
            for c in accepted:
                fh.write(json.dumps(c.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n")
        m = build_manifest(golden_dir, new_version)
        (golden_dir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return {"accepted": [c.id for c in accepted], "skipped": skipped, "redactions": redactions,
            "version": new_version if accepted else manifest["version"]}
