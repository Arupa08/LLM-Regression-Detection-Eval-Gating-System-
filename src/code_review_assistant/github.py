"""GitHub REST calls: post the review, and read 👍/👎 reactions back for the feedback loop."""

from __future__ import annotations

import os
import re
from typing import Any, Iterator

import httpx2

from code_review_assistant import MARKER
from code_review_assistant.review import Finding, ReviewResult

API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
ICON = {"high": "🔴", "medium": "🟠", "low": "🟡", "info": "🔵"}
FEEDBACK_HINT = "<sub>React 👍 / 👎 — 👎 sends this comment to the eval golden-set triage.</sub>"


class GitHub:
    def __init__(self, token: str | None = None):
        token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if not token:
            raise RuntimeError("set GITHUB_TOKEN")
        self.http = httpx2.Client(base_url=API, timeout=60, headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"})

    def get(self, path: str, **params: Any) -> Any:
        r = self.http.get(path, params=params)
        r.raise_for_status()
        return r.json()

    def paginate(self, path: str, **params: Any) -> Iterator[dict[str, Any]]:
        page = 1
        while True:
            items = self.get(path, per_page=100, page=page, **params)
            yield from items
            if len(items) < 100:
                return
            page += 1

    def post(self, path: str, body: dict[str, Any]) -> Any:
        r = self.http.post(path, json=body)
        r.raise_for_status()
        return r.json()


_MENTION = re.compile(r"@(?=[A-Za-z0-9])")


def safe(text: str) -> str:
    """Model text can't @-mention people or teams (a zero-width space after @ stops the ping)."""
    return _MENTION.sub("@\u200b", text)


def comment_body(f: Finding, res: ReviewResult) -> str:
    fix = f"\n\n**Suggested fix:** {safe(f.suggested_fix)}" if f.suggested_fix else ""
    return (f"{MARKER}id={f.fid} prompt={res.prompt} model={res.model} -->\n"
            f"{ICON.get(f.severity, '')} **{safe(f.title)}** · `{f.severity}` · {f.type}\n\n{safe(f.explanation)}{fix}"
            f"\n\n{FEEDBACK_HINT}")


def review_body(res: ReviewResult) -> str:
    lines = ["### 🤖 Code Review Assistant",
             f"<sub>prompt `{res.prompt}` · model `{res.model}` · gated by `eval-gate` before it reaches this assistant</sub>",
             ""]
    if not res.findings:
        lines.append("No problems found in the reviewed files.")
    else:
        counts = {s: sum(f.severity == s for f in res.findings) for s in ICON}
        lines.append("Findings: " + " · ".join(f"{ICON[s]} {n} {s}" for s, n in counts.items() if n))
    off = [f for f in res.findings if not f.inline]
    if off:
        lines += ["", "<details><summary>Findings on lines outside the diff</summary>", ""]
        lines += [f"- `{f.file}:{f.line}` {ICON.get(f.severity, '')} **{safe(f.title)}**: {safe(f.explanation)}" for f in off]
        lines += ["", "</details>"]
    reviewed = ", ".join(f"`{f.path}`" for f in res.files) or "none"
    lines += ["", f"<sub>Reviewed: {reviewed}</sub>"]
    if res.skipped:
        lines.append(f"<sub>Skipped: {'; '.join(res.skipped[:10])}</sub>")
    if res.errors:
        lines.append(f"<sub>⚠️ Not reviewed: {'; '.join(res.errors[:5])}</sub>")
    return "\n".join(lines)


def post_review(gh: GitHub, repo: str, pr: int, commit_sha: str, res: ReviewResult) -> str:
    comments = [{"path": f.file, "line": f.line, "side": "RIGHT", "body": comment_body(f, res)}
                for f in res.findings if f.inline]
    payload = {"commit_id": commit_sha, "event": "COMMENT", "body": review_body(res), "comments": comments}
    try:
        out = gh.post(f"/repos/{repo}/pulls/{pr}/reviews", payload)
    except httpx2.HTTPStatusError as e:
        if e.response.status_code != 422 or not comments:
            raise
        # a line GitHub won't anchor (e.g. outdated hunk): fall back to listing everything in the body
        for f in res.findings:
            f.inline = False
        out = gh.post(f"/repos/{repo}/pulls/{pr}/reviews",
                      {"commit_id": commit_sha, "event": "COMMENT", "body": review_body(res), "comments": []})
    return out.get("html_url", "")
