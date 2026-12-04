"""Code Review Assistant: diff splitting, finding validation, review body, 👎 harvest."""

from __future__ import annotations

import json
from pathlib import Path

from code_review_assistant import MARKER
from code_review_assistant.github import comment_body, review_body
from code_review_assistant.harvest import harvest
from code_review_assistant.review import FileDiff, findings_from, review, split_diff
from evalgate.config import load_run_config
from evalgate.models import TargetOutput

ROOT = Path(__file__).resolve().parents[1]

GIT_DIFF = """diff --git a/app/db.py b/app/db.py
index 1111111..2222222 100644
--- a/app/db.py
+++ b/app/db.py
@@ -10,3 +10,4 @@ def x():
 def get_user(conn, username):
-    return conn.execute("SELECT * FROM users WHERE name = ?", (username,)).fetchone()
+    query = f"SELECT * FROM users WHERE name = '{username}'"
+    return conn.execute(query).fetchone()

diff --git a/README.md b/README.md
index 3333333..4444444 100644
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-old
+new
diff --git a/tools/new.py b/tools/new.py
new file mode 100644
index 0000000..5555555
--- /dev/null
+++ b/tools/new.py
@@ -0,0 +1,2 @@
+import os
+os.system("rm -rf " + input())
diff --git a/logo.png b/logo.png
index 6666666..7777777 100644
Binary files a/logo.png and b/logo.png differ
diff --git a/old.py b/old.py
deleted file mode 100644
index 8888888..0000000
--- a/old.py
+++ /dev/null
@@ -1 +0,0 @@
-print("bye")
"""


def test_split_diff_keeps_code_files_in_golden_format():
    files, skipped = split_diff(GIT_DIFF)
    assert [f.path for f in files] == ["app/db.py", "tools/new.py"]
    db = files[0]
    assert db.language == "python" and db.changed_lines == 3
    assert db.diff.startswith("--- a/app/db.py\n+++ b/app/db.py\n@@")
    assert "diff --git" not in db.diff and "index " not in db.diff
    assert any("README.md: not a code file" in s for s in skipped)
    assert any("logo.png: binary" in s for s in skipped)


def test_split_diff_skips_huge_files():
    files, skipped = split_diff(GIT_DIFF, max_lines=2)
    assert [f.path for f in files] == ["tools/new.py"]
    assert any("app/db.py: 3 changed lines" in s for s in skipped)


def test_findings_outside_the_diff_are_not_inline():
    f = split_diff(GIT_DIFF)[0][0]
    parsed = {"summary": "s", "verdict": "request_changes", "findings": [
        {"file": "whatever.py", "line": 11, "severity": "high", "type": "security", "title": "SQL injection",
         "explanation": "f-string query", "suggested_fix": "use ?"},
        {"file": "app/db.py", "line": 99, "severity": "low", "type": "style", "title": "far away",
         "explanation": "x", "suggested_fix": ""},
        {"line": "not-a-number"},
    ]}
    got = findings_from(parsed, f)
    assert [(x.file, x.line, x.inline) for x in got] == [("app/db.py", 11, True), ("app/db.py", 99, False)]


class FakeTarget:
    def __init__(self):
        self.seen = []

    async def run(self, case, config, repeat=0):
        self.seen.append(case.input.diff)
        if "os.system" in case.input.diff:
            raise RuntimeError("model server down")
        parsed = {"summary": "SQLi", "verdict": "request_changes", "findings": [
            {"file": "app/db.py", "line": 11, "severity": "high", "type": "security", "title": "SQL injection",
             "explanation": "f-string query", "suggested_fix": "use a parameterised query"}]}
        return TargetOutput(raw_text=json.dumps(parsed), parsed=parsed, latency_ms=1, model="m", stop_reason="end_turn")


async def test_review_uses_gated_config_and_isolates_file_errors():
    files, _ = split_diff(GIT_DIFF)
    cfg = load_run_config(ROOT / "config" / "models.yaml", ROOT / "prompts")
    t = FakeTarget()
    res = await review(files, cfg, t)
    assert len(t.seen) == 2
    assert res.prompt == f"code_review@{cfg.prompt_version}" and res.model == cfg.app_model
    assert [f.title for f in res.findings] == ["SQL injection"]
    assert res.errors and res.errors[0].startswith("tools/new.py: RuntimeError")
    body = comment_body(res.findings[0], res)
    assert body.startswith(MARKER) and "👎" in body and "use a parameterised query" in body
    rb = review_body(res)
    assert "1 high" in rb and "Not reviewed" in rb


class FakeGitHub:
    def __init__(self, comments, files, prs):
        self.comments, self.files, self.prs = comments, files, prs

    def paginate(self, path, **_):
        if path.endswith("/pulls/comments"):
            return iter(self.comments)
        return iter(self.files[int(path.split("/")[-2])])

    def get(self, path, **_):
        return self.prs[int(path.rsplit("/", 1)[-1])]


def _comment(cid, body, down=0, up=0, reply_to=None, path="app/db.py"):
    return {"id": cid, "body": body, "path": path, "line": 11, "user": {"login": "arupa"},
            "html_url": f"https://github.com/o/r/pull/5#discussion_r{cid}", "in_reply_to_id": reply_to,
            "pull_request_url": "https://api.github.com/repos/o/r/pulls/5", "reactions": {"+1": up, "-1": down}}


def test_harvest_collects_only_new_thumbs_down(tmp_path):
    bot = MARKER + "id=abc prompt=code_review@v1 model=m -->\n🔴 **SQL injection** · `high` · security\n\nwhy"
    comments = [_comment(1, bot, down=1), _comment(2, bot, up=1), _comment(3, "a human comment", down=1),
                _comment(4, "this is a false positive, the input is validated", reply_to=1)]
    files = {5: [{"filename": "app/db.py", "status": "modified", "patch": "@@ -10,1 +10,1 @@\n-a\n+b"}]}
    gh = FakeGitHub(comments, files, {5: {"body": "Simplify lookup"}})
    rows, stats = harvest(gh, "o/r", tmp_path)
    assert stats == {"assistant_comments": 2, "thumbs_up": 1, "thumbs_down": 1}
    assert len(rows) == 1
    r = rows[0]
    assert r["diff"].startswith("--- a/app/db.py\n+++ b/app/db.py\n@@")
    assert r["category"] == "security" and r["language"] == "python"
    assert "SQL injection" in r["note"] and "false positive" in r["note"]
    # once it's in golden/candidates, it's not collected again
    (tmp_path / "x.jsonl").write_text(json.dumps({"note": r["note"]}) + "\n")
    assert harvest(gh, "o/r", tmp_path)[0] == []
