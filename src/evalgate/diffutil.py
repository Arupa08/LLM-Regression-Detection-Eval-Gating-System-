"""Minimal unified-diff parser: which new-side lines does a diff show for each file?

Used by the line-reference validity check: a review that points at `db.py:57` when the
diff only shows lines 10-17 of db.py is referencing code it never saw.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass
class FileLines:
    visible: set[int] = field(default_factory=set)  # added + context lines (new-side numbering)
    added: set[int] = field(default_factory=set)


def parse_diff(diff: str) -> dict[str, FileLines]:
    files: dict[str, FileLines] = {}
    current: FileLines | None = None
    new_line = 0
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            if path == "/dev/null":
                current = None
                continue
            current = files.setdefault(path, FileLines())
            continue
        if raw.startswith("--- "):
            continue
        m = _HUNK.match(raw)
        if m:
            new_line = int(m.group(1))
            continue
        if current is None:
            continue
        if raw.startswith("+"):
            current.visible.add(new_line)
            current.added.add(new_line)
            new_line += 1
        elif raw.startswith("-"):
            continue  # removed lines don't exist on the new side
        elif raw.startswith(" ") or raw == "":
            current.visible.add(new_line)
            new_line += 1
        # "\ No newline at end of file" and other markers: ignore
    return files


def normalize_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    for prefix in ("a/", "b/", "./"):
        if path.startswith(prefix):
            path = path[len(prefix):]
    return path
