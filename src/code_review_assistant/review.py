"""Split a PR diff per file, review each file with the gated prompt/model, keep valid findings."""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalgate.diffutil import normalize_path, parse_diff
from evalgate.models import CaseInput, Expected, GoldenCase, RunConfig
from evalgate.targets.llm_direct import LLMDirectTarget

LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".go": "go", ".java": "java", ".kt": "kotlin", ".rb": "ruby", ".rs": "rust",
    ".php": "php", ".cs": "csharp", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".swift": "swift", ".scala": "scala", ".sh": "bash", ".sql": "sql",
}
SKIP_PARTS = ("vendor/", "node_modules/", "dist/", "build/", "golden/", "baselines/", "results/", ".github/")
_GIT_HEADER = re.compile(r"^(diff --git |index |new file mode|deleted file mode|old mode|new mode|similarity index|"
                         r"rename from|rename to|Binary files )")


@dataclass
class FileDiff:
    path: str
    language: str
    diff: str            # golden-set style: ---/+++ headers and hunks only
    changed_lines: int


@dataclass
class Finding:
    file: str
    line: int
    severity: str
    type: str
    title: str
    explanation: str
    suggested_fix: str
    inline: bool = True  # False -> the line isn't in the diff, so it goes into the review body

    @property
    def fid(self) -> str:
        key = f"{self.file}:{self.line}:{self.title}"
        return hashlib.sha256(key.encode()).hexdigest()[:10]


@dataclass
class ReviewResult:
    files: list[FileDiff]
    skipped: list[str]
    findings: list[Finding] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    summaries: dict[str, str] = field(default_factory=dict)
    model: str = ""
    prompt: str = ""


def split_diff(diff: str, *, max_lines: int = 400) -> tuple[list[FileDiff], list[str]]:
    """git diff -> one golden-style diff per reviewable code file (+ reasons for skipped files)."""
    chunks: list[list[str]] = []
    for line in diff.splitlines():
        if line.startswith("diff --git ") or not chunks:
            chunks.append([])
        chunks[-1].append(line)
    files, skipped = [], []
    for chunk in chunks:
        if any(l.startswith("Binary files ") for l in chunk):
            skipped.append(f"{_path_of(chunk) or '?'}: binary")
            continue
        body = [l for l in chunk if not _GIT_HEADER.match(l)]
        path = _path_of(chunk)
        if not path or not any(l.startswith("@@") for l in body):
            continue
        if path == "/dev/null":
            continue  # deleted file: nothing on the new side to review
        lang = LANGUAGES.get(Path(path).suffix.lower())
        if lang is None:
            skipped.append(f"{path}: not a code file")
            continue
        if any(seg + "/" in SKIP_PARTS for seg in path.split("/")[:-1]):
            skipped.append(f"{path}: excluded path")
            continue
        changed = sum(1 for l in body if l[:1] in ("+", "-") and not l.startswith(("+++", "---")))
        if changed > max_lines:
            skipped.append(f"{path}: {changed} changed lines (limit {max_lines})")
            continue
        files.append(FileDiff(path=path, language=lang, diff="\n".join(_clean_headers(body, path)) + "\n",
                              changed_lines=changed))
    return files, skipped


def _unquote(p: str) -> str:
    p = p.rstrip("\t").strip()  # git appends a tab to names containing spaces
    if len(p) >= 2 and p[0] == p[-1] == '"':  # git quotes names with special characters, C-style escaped
        try:
            p = p[1:-1].encode("latin-1", "backslashreplace").decode("unicode_escape").encode("latin-1").decode("utf-8")
        except (UnicodeError, ValueError):
            p = p[1:-1]
    return p


def _path_of(chunk: list[str]) -> str | None:
    for l in chunk:
        if l.startswith("@@"):
            break
        if l.startswith("+++ "):
            p = _unquote(l[4:])
            return p if p == "/dev/null" else normalize_path(p)
    m = re.match(r'^diff --git "?a/(.+?)"? "?b/(.+?)"?$', chunk[0]) if chunk else None
    return m.group(2) if m else None


def _clean_headers(body: list[str], path: str) -> list[str]:
    """Rewrite the ---/+++ header pair to plain a/<path> b/<path> so line lookups use the same path."""
    out, in_header = [], True
    for l in body:
        if l.startswith("@@"):
            in_header = False
        elif in_header and l.startswith("--- "):
            l = "--- /dev/null" if _unquote(l[4:]) == "/dev/null" else f"--- a/{path}"
        elif in_header and l.startswith("+++ "):
            l = f"+++ b/{path}"
        out.append(l)
    return out


def as_case(f: FileDiff, pr_description: str) -> GoldenCase:
    return GoldenCase(id=f"pr:{f.path}", version_added="0", category="production",
                      input=CaseInput(diff=f.diff, language=f.language, pr_description=pr_description),
                      expected=Expected())


def findings_from(parsed: dict[str, Any] | None, f: FileDiff) -> list[Finding]:
    if not parsed:
        return []
    visible = parse_diff(f.diff).get(f.path)
    out = []
    for raw in parsed.get("findings", []):
        try:
            fi = Finding(file=f.path, line=int(raw["line"]), severity=raw["severity"], type=raw["type"],
                         title=raw["title"].strip(), explanation=raw["explanation"].strip(),
                         suggested_fix=raw.get("suggested_fix", "").strip())
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        # the model may only point at lines the diff shows (same rule as det_line_ref_validity)
        fi.inline = bool(visible and fi.line in visible.visible)
        out.append(fi)
    return out


async def review(files: list[FileDiff], config: RunConfig, target: LLMDirectTarget, *, pr_description: str = "",
                 concurrency: int = 2, budget_s: float | None = None) -> ReviewResult:
    """Review each file. With budget_s, files still unfinished when it runs out become errors,
    so the review can still be posted before CI kills the job."""
    res = ReviewResult(files=files, skipped=[], model=config.app_model,
                       prompt=f"{config.prompt_name}@{config.prompt_version}")
    sem = asyncio.Semaphore(concurrency)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget_s if budget_s else None

    async def one(f: FileDiff) -> None:
        async with sem:
            left = None if deadline is None else deadline - loop.time()
            if left is not None and left <= 0:
                res.errors.append(f"{f.path}: time budget used up before this file")
                return
            try:
                out = await asyncio.wait_for(target.run(as_case(f, pr_description), config), left)
            except asyncio.TimeoutError:
                res.errors.append(f"{f.path}: time budget ran out while reviewing")
                return
            except Exception as e:  # noqa: BLE001 - one file failing must not drop the whole review
                res.errors.append(f"{f.path}: {type(e).__name__}: {e}"[:300])
                return
        if out.parsed is None:
            res.errors.append(f"{f.path}: no valid review ({out.stop_reason})")
            return
        res.summaries[f.path] = str(out.parsed.get("summary", "")).strip()
        res.findings.extend(findings_from(out.parsed, f))

    await asyncio.gather(*(one(f) for f in files))
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    res.findings.sort(key=lambda x: (order.get(x.severity, 9), x.file, x.line))
    return res
