"""Convert BugsInPy fix patches into golden cases.

BugsInPy (Widyasari et al., ESEC/FSE 2020) collects real bugs from open-source Python
projects, each with the developer's fix patch and a test that proves the fix.

  * REVERSED patch  -> a PR that *introduces* the real bug. The lines it adds are exactly
                       the buggy lines -> precise ground-truth labels. Category "bug".
  * FORWARD patch   -> the developer's verified fix: a correct change. Category "clean".

Only small, single-file, non-test patches are used, and only from permissively licensed
projects (GPL projects are excluded). Every case records the upstream commit URL.

    git clone --depth 1 https://github.com/soarsmu/BugsInPy /tmp/BugsInPy
    python -m scripts.golden_build.bugsinpy /tmp/BugsInPy
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# project -> SPDX license of the upstream code (GPL-licensed ansible is excluded on purpose;
# tqdm is MPL-2.0/MIT dual and excluded to keep the set simply permissive).
LICENSES = {
    "PySnooper": "MIT", "black": "MIT", "cookiecutter": "BSD-3-Clause", "fastapi": "MIT",
    "httpie": "BSD-3-Clause", "keras": "Apache-2.0", "luigi": "Apache-2.0", "matplotlib": "PSF-based (matplotlib license)",
    "pandas": "BSD-3-Clause", "sanic": "MIT", "scrapy": "BSD-3-Clause", "spacy": "MIT", "thefuck": "MIT",
    "tornado": "Apache-2.0", "youtube-dl": "Unlicense",
}

MAX_CHANGED = 12
MAX_HUNKS = 2
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    tail: str
    lines: list[str] = field(default_factory=list)


@dataclass
class FilePatch:
    path: str
    hunks: list[Hunk]


def parse_patch(text: str) -> list[FilePatch]:
    files: list[FilePatch] = []
    cur: FilePatch | None = None
    hunk: Hunk | None = None
    for line in text.splitlines():
        if line.startswith("diff --git"):
            cur, hunk = None, None
            continue
        if line.startswith("+++ "):
            path = line[4:].strip()
            path = path[2:] if path.startswith("b/") else path
            cur = FilePatch(path=path, hunks=[])
            files.append(cur)
            continue
        if line.startswith("--- ") or line.startswith("index ") or cur is None:
            continue
        m = _HUNK.match(line)
        if m:
            hunk = Hunk(int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1), m.group(5))
            cur.hunks.append(hunk)
            continue
        if hunk is not None and line[:1] in (" ", "+", "-", ""):
            hunk.lines.append(line if line else " ")
    return files


def render(fp: FilePatch, *, reverse: bool) -> str:
    out = [f"--- a/{fp.path}", f"+++ b/{fp.path}"]
    for h in fp.hunks:
        if reverse:
            out.append(f"@@ -{h.new_start},{h.new_len} +{h.old_start},{h.old_len} @@{h.tail}")
            flipped = [{"+": "-", "-": "+"}.get(l[:1], " ") + l[1:] for l in h.lines]
            # git prints removals before additions inside each change block
            block: list[str] = []
            for l in flipped + [" <END>"]:
                if l[:1] in "+-":
                    block.append(l)
                    continue
                out.extend([b for b in block if b[:1] == "-"] + [b for b in block if b[:1] == "+"])
                block = []
                if l != " <END>":
                    out.append(l)
        else:
            out.append(f"@@ -{h.old_start},{h.old_len} +{h.new_start},{h.new_len} @@{h.tail}")
            out.extend(h.lines)
    return "\n".join(out) + "\n"


def _is_code(line: str) -> bool:
    s = line[1:].strip()
    return bool(s) and not s.startswith("#")


def eligible(files: list[FilePatch]) -> FilePatch | None:
    if len(files) != 1:
        return None
    fp = files[0]
    if not fp.path.endswith(".py") or "test" in fp.path.lower() or not fp.hunks or len(fp.hunks) > MAX_HUNKS:
        return None
    changed = [l for h in fp.hunks for l in h.lines if l[:1] in "+-"]
    removed = [l for l in changed if l[:1] == "-" and _is_code(l)]
    added = [l for l in changed if l[:1] == "+" and _is_code(l)]
    if not removed or not added or len(changed) > MAX_CHANGED:
        return None  # need buggy lines (removed by the fix) and a visible correction
    return fp


def _new_side_blocks(fp: FilePatch) -> list[tuple[int, int, list[str], list[str]]]:
    """For the REVERSED patch: per hunk, (first, last) new-side line of the added (buggy)
    lines, plus the buggy and correct line texts."""
    blocks = []
    for h in fp.hunks:
        n = h.old_start  # reversed: new side == old side of the fix
        lo = hi = None
        buggy, correct = [], []
        for l in h.lines:
            tag = l[:1]
            if tag == "-":       # removed by the fix -> added (buggy) in the reversed diff
                lo = n if lo is None else lo
                hi = n
                buggy.append(l[1:].strip())
                n += 1
            elif tag == "+":     # added by the fix -> the correct code
                correct.append(l[1:].strip())
            else:
                n += 1
        if lo is not None:
            blocks.append((lo, hi, buggy, correct))
    return blocks


def _clip(xs: list[str], n: int = 2) -> str:
    s = " / ".join(f"`{x[:90]}`" for x in xs[:n] if x)
    return s + (" ..." if len(xs) > n else "")


def build(root: Path, version: str, *, n_bug: int, n_clean: int, per_project_cap: int = 18,
          start_id: int = 1000) -> list[dict]:
    projects = sorted(p for p in LICENSES if (root / "projects" / p).is_dir())
    pool: dict[str, list[tuple[str, FilePatch, str]]] = {}
    for proj in projects:
        info = (root / "projects" / proj / "project.info").read_text(errors="ignore")
        url = re.search(r'github_url="([^"]+)"', info)
        base = url.group(1).rstrip("/") if url else ""
        bugs_dir = root / "projects" / proj / "bugs"
        items = []
        for bug in sorted(bugs_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 0):
            patch = bug / "bug_patch.txt"
            if not patch.exists():
                continue
            fp = eligible(parse_patch(patch.read_text(errors="ignore")))
            if fp is None:
                continue
            fixed = re.search(r'fixed_commit_id="([0-9a-f]+)"', (bug / "bug.info").read_text(errors="ignore"))
            ref = f"{base}/commit/{fixed.group(1)}" if fixed and base else base
            items.append((f"{proj}-{bug.name}", fp, ref))
        pool[proj] = items[:per_project_cap]

    # round-robin across projects so pandas (170 bugs) doesn't dominate
    order: list[tuple[str, str, FilePatch, str]] = []
    i = 0
    while any(len(v) > i for v in pool.values()):
        for proj in projects:
            if len(pool[proj]) > i:
                bid, fp, ref = pool[proj][i]
                order.append((proj, bid, fp, ref))
        i += 1

    cases: list[dict] = []
    next_id = start_id
    for idx, (proj, bid, fp, ref) in enumerate(order[: n_bug + n_clean]):
        is_bug = idx < n_bug
        module = fp.path.rsplit("/", 1)[-1]
        changed = sum(1 for h in fp.hunks for l in h.lines if l[:1] in "+-")
        case = {
            "id": f"cr-{next_id:04d}",
            "version_added": version,
            "category": "bug" if is_bug else "clean",
            "tags": ["python", "bugsinpy", proj.lower(), f"bugsinpy:{bid}"],
            "difficulty": "medium" if changed <= 4 else "hard",
            "split": "holdout" if next_id % 7 == 0 else "dev",
            "input": {
                "diff": render(fp, reverse=is_bug),
                "language": "python",
                "context_files": [],
                "pr_description": f"Update {module} in {proj}",
            },
            "expected": {"must_find": [], "must_not_flag": [], "reference_review": None, "is_clean": not is_bug},
            "provenance": {"source": "dataset", "author": "BugsInPy", "reviewed_by": "",
                           "reference": ref, "license": LICENSES[proj]},
        }
        if is_bug:
            for k, (lo, hi, buggy, correct) in enumerate(_new_side_blocks(fp), 1):
                case["expected"]["must_find"].append({
                    "id": f"f{k}", "type": "bug", "severity": "medium", "file": fp.path, "line_range": [lo, hi],
                    "description": f"Regression from a real {proj} bug ({bid}): {_clip(buggy)} is incorrect; "
                                   f"the upstream fix uses {_clip(correct)}.",
                })
            case["expected"]["reference_review"] = (
                "This change reintroduces a known bug; the removed lines were the correct implementation.")
        else:
            case["expected"]["reference_review"] = (
                f"Upstream bug fix for {bid}, verified by the project's test suite. Approve unless a real problem is shown.")
            case["expected"]["must_not_flag"] = ["claiming the fix itself introduces a bug without evidence"]
        cases.append(case)
        next_id += 1
    return cases
