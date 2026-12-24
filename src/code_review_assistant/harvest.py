"""Feedback loop, production side: 👎-reacted assistant comments -> production rows for triage.

Each row is what `evalgate feedback collect --production` expects. A human then fills the
case's `expected` labels, sets "triaged": true, and `evalgate feedback accept` appends it to
the golden set (scrubbed, deduped, linted, version bumped).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from code_review_assistant import MARKER
from code_review_assistant.github import GitHub
from code_review_assistant.review import LANGUAGES

_TITLE = re.compile(r"\*\*(.+?)\*\*")
_TYPE = re.compile(r"· `\w+` · (\w+)")


# Review-comment ids are unique across GitHub, so match on the id, not the whole URL: a row that
# was rewritten during triage (e.g. several 👎 merged into one case) may cite it in another form.
_COMMENT_ID = re.compile(r"discussion_r(\d+)")


def already_collected(*candidates_dirs: Path) -> set[int]:
    """Ids of the review comments already cited by a candidate row."""
    seen: set[int] = set()
    for f in (f for d in candidates_dirs for f in d.glob("**/*.jsonl")):
        seen.update(int(i) for i in _COMMENT_ID.findall(f.read_text(encoding="utf-8")))
    return seen


def harvest(gh: GitHub, repo: str, *candidates_dirs: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """candidates_dirs: golden/candidates plus candidates still waiting in open triage PRs."""
    comments = [c for c in gh.paginate(f"/repos/{repo}/pulls/comments", sort="created", direction="asc")]
    mine = [c for c in comments if (c.get("body") or "").startswith(MARKER)]
    replies: dict[int, list[str]] = {}
    for c in comments:
        if c.get("in_reply_to_id"):
            replies.setdefault(c["in_reply_to_id"], []).append(f"{(c.get('user') or {}).get('login', 'ghost')}: {(c.get('body') or '').strip()}")
    stats = {"assistant_comments": len(mine),
             "thumbs_up": sum(c.get("reactions", {}).get("+1", 0) > 0 for c in mine),
             "thumbs_down": sum(c.get("reactions", {}).get("-1", 0) > 0 for c in mine)}
    seen = already_collected(*candidates_dirs)
    rows, files_cache, pr_cache = [], {}, {}
    for c in mine:
        if c.get("reactions", {}).get("-1", 0) == 0 or c["id"] in seen:
            continue
        pr = int(c["pull_request_url"].rsplit("/", 1)[-1])
        if pr not in files_cache:
            files_cache[pr] = {f["filename"]: f for f in gh.paginate(f"/repos/{repo}/pulls/{pr}/files")}
            pr_cache[pr] = gh.get(f"/repos/{repo}/pulls/{pr}")
        f = files_cache[pr].get(c["path"])
        if not f or not f.get("patch"):
            continue
        old = "/dev/null" if f["status"] == "added" else f"a/{c['path']}"
        diff = f"--- {old}\n+++ b/{c['path']}\n{f['patch']}\n"
        body = c["body"]
        title = (_TITLE.search(body) or [None, ""])[1]
        ftype = (_TYPE.search(body) or [None, "bug"])[1]
        thread = " | ".join(replies.get(c["id"], []))
        rows.append({
            "diff": diff,
            "language": LANGUAGES.get(Path(c["path"]).suffix.lower(), "unknown"),
            "pr_description": (pr_cache[pr].get("body") or "")[:2000],
            "category": ftype if ftype in ("security", "bug", "performance", "style") else "bug",
            "tags": ["production", f"pr-{pr}"],
            "review": {"file": c["path"], "line": c.get("line") or c.get("original_line"), "comment": body},
            "feedback": "thumbs_down",
            "note": f"👎 on '{title}' at {c['path']}:{c.get('line') or c.get('original_line')} — {c['html_url']}"
                    + (f" — thread: {thread}" if thread else ""),
        })
    return rows, stats
