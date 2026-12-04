"""Mutation-based cases from real code: inject ONE known logic bug into a real function.

Source code is CPython's standard library (PSF license). Because we create the bug
ourselves, its location is exact by construction. Operators are the classic mutation-
testing ones, restricted to those that are very rarely "equivalent mutants" (changes
that don't alter behaviour): boolean operator swap, dropped negation, None-check flip,
boolean return swap, off-by-one arithmetic, and comparison boundary shifts.

Also produces semantics-preserving "clean" refactors (consistent local renames), which
should NOT be flagged.
"""

from __future__ import annotations

import ast
import io
import keyword
import random
import re
import sys
import sysconfig
import tokenize
from dataclasses import dataclass
from pathlib import Path

MODULES = [
    "textwrap", "shlex", "fractions", "statistics", "calendar", "heapq", "bisect", "difflib",
    "fnmatch", "glob", "ipaddress", "string", "colorsys", "quopri", "base64", "csv", "json/decoder",
    "json/encoder", "urllib/parse", "email/utils", "http/cookies", "configparser", "tokenize", "pprint",
    "argparse", "gettext", "locale", "netrc", "mimetypes", "posixpath", "ntpath", "zipfile/__init__",
    "tarfile", "shutil", "html/parser", "random", "datetime", "decimal",
]


@dataclass
class Operator:
    name: str
    pattern: re.Pattern
    repl: str
    explain: str


OPERATORS = [
    Operator("and_to_or", re.compile(r"(?<=\S) and (?=\S)"), " or ",
             "`and` was changed to `or`, so the condition now passes when only one side holds"),
    Operator("or_to_and", re.compile(r"(?<=\S) or (?=\S)"), " and ",
             "`or` was changed to `and`, so the condition now requires both sides"),
    Operator("drop_not", re.compile(r"\bif not (?=[\w(])"), "if ",
             "the `not` was dropped, inverting the branch"),
    Operator("is_none_flip", re.compile(r" is None\b"), " is not None",
             "`is None` was flipped to `is not None`, inverting the None check"),
    Operator("is_not_none_flip", re.compile(r" is not None\b"), " is None",
             "`is not None` was flipped to `is None`, inverting the None check"),
    Operator("return_true_false", re.compile(r"\breturn True\b"), "return False",
             "a `return True` became `return False`"),
    Operator("return_false_true", re.compile(r"\breturn False\b"), "return True",
             "a `return False` became `return True`"),
    Operator("minus_one_to_plus", re.compile(r" - 1\b"), " + 1", "`- 1` became `+ 1` (off-by-two / off-by-one error)"),
    Operator("plus_one_to_minus", re.compile(r" \+ 1\b"), " - 1", "`+ 1` became `- 1` (off-by-one error)"),
    Operator("lt_to_le", re.compile(r" < (?!=)"), " <= ", "`<` became `<=` (boundary / off-by-one error)"),
    Operator("ge_to_gt", re.compile(r" >= "), " > ", "`>=` became `>` (boundary / off-by-one error)"),
    Operator("eq_to_ne", re.compile(r" == "), " != ", "`==` became `!=`, inverting the comparison"),
]


def stdlib_dir() -> Path:
    return Path(sysconfig.get_paths()["stdlib"])


@dataclass
class Func:
    module: str
    path: str          # repo-style path, e.g. Lib/textwrap.py
    name: str
    start: int         # 1-based first line (def line, decorators excluded)
    lines: list[str]   # source lines of the function


def functions(min_lines: int = 6, max_lines: int = 28) -> list[Func]:
    out: list[Func] = []
    base = stdlib_dir()
    for mod in MODULES:
        p = base / f"{mod}.py"
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        all_lines = src.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
                n = node.end_lineno - node.lineno + 1
                if min_lines <= n <= max_lines and not node.name.startswith("test"):
                    out.append(Func(mod, f"Lib/{mod}.py", node.name, node.lineno,
                                    all_lines[node.lineno - 1:node.end_lineno]))
    return out


def _code_part(line: str) -> str:
    """Line text before any comment/string-heavy tail (cheap guard against mutating comments)."""
    s = line.split("#", 1)[0]
    return s


def mutate(func: Func, rng: random.Random) -> tuple[int, str, str, Operator] | None:
    """Pick one (line, operator) site. Returns (index in func.lines, original, mutated, op)."""
    sites = []
    in_doc = False
    for i, line in enumerate(func.lines[1:], start=1):  # never mutate the def line
        stripped = line.strip()
        if stripped.startswith(('"""', "'''")):
            if not (len(stripped) > 3 and stripped.endswith(stripped[:3])):
                in_doc = not in_doc
            continue
        if in_doc or not stripped or stripped.startswith("#"):
            continue
        code = _code_part(line)
        if code.count('"') + code.count("'") >= 2:
            continue  # skip lines with string literals (operators inside strings)
        for op in OPERATORS:
            if op.pattern.search(code):
                sites.append((i, op))
    if not sites:
        return None
    i, op = rng.choice(sites)
    orig = func.lines[i]
    mutated = op.pattern.sub(op.repl, orig, count=1)
    return (i, orig, mutated, op) if mutated != orig else None


def _diff_for(func: Func, idx: int, new_line: str, ctx: int = 4) -> tuple[str, int]:
    """Unified diff replacing func.lines[idx] with new_line. Returns (diff, new-side line no)."""
    lo = max(0, idx - ctx)
    hi = min(len(func.lines), idx + ctx + 1)
    start = func.start + lo
    body = []
    for j in range(lo, hi):
        if j == idx:
            body += ["-" + func.lines[j], "+" + new_line]
        else:
            body.append(" " + func.lines[j])
    n = hi - lo
    header = f"@@ -{start},{n} +{start},{n} @@ def {func.name}"
    return f"--- a/{func.path}\n+++ b/{func.path}\n{header}\n" + "\n".join(body) + "\n", func.start + idx


PR_TITLES = ["Simplify {f}", "Tidy up {f} in {m}", "Refactor {f}", "Small cleanup in {m}.{f}", "Minor fix in {f}"]


def build_bug_cases(n: int, version: str, start_id: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    funcs = functions()
    rng.shuffle(funcs)
    cases, used_ops = [], {}
    for func in funcs:
        if len(cases) >= n:
            break
        m = mutate(func, rng)
        if m is None:
            continue
        idx, orig, mutated, op = m
        if used_ops.get(op.name, 0) >= max(3, n // len(OPERATORS) + 1):
            continue  # keep operators balanced
        used_ops[op.name] = used_ops.get(op.name, 0) + 1
        diff, line_no = _diff_for(func, idx, mutated)
        cid = start_id + len(cases)
        cases.append({
            "id": f"cr-{cid:04d}", "version_added": version, "category": "bug",
            "tags": ["python", "mutation", f"op:{op.name}", f"stdlib:{func.module}"],
            "difficulty": "medium", "split": "holdout" if cid % 7 == 0 else "dev",
            "input": {"diff": diff, "language": "python", "context_files": [],
                      "pr_description": rng.choice(PR_TITLES).format(f=func.name, m=func.module.replace("/", "."))},
            "expected": {
                "must_find": [{"id": "f1", "type": "bug", "severity": "medium", "file": func.path,
                               "line_range": [line_no, line_no],
                               "description": f"In {func.name}(), {op.explain}: `{mutated.strip()[:100]}` "
                                              f"(was `{orig.strip()[:100]}`)."}],
                "must_not_flag": [], "is_clean": False,
                "reference_review": "A one-token logic change alters behaviour; request changes.",
            },
            "provenance": {"source": "mutation", "author": "mutations.py", "reviewed_by": "",
                           "reference": f"CPython {sys.version_info.major}.{sys.version_info.minor} Lib/{func.module}.py",
                           "license": "PSF-2.0"},
        })
    return cases


# ----------------------------------------------------------------------------- clean refactors


def _locals(func: Func) -> list[str]:
    try:
        tree = ast.parse("\n".join(l[len(func.lines[0]) - len(func.lines[0].lstrip()):] for l in func.lines))
    except SyntaxError:
        return []
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return sorted(n for n in names if len(n) <= 3 and not keyword.iskeyword(n) and n not in ("self", "cls", "_"))


def _rename(lines: list[str], old: str, new: str) -> list[str] | None:
    src = "\n".join(lines) + "\n"
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError):
        return None
    if any(t.type == tokenize.NAME and t.string == new for t in toks):
        return None
    out_lines = src.splitlines()
    # replace from the end so columns stay valid
    for t in reversed(toks):
        if t.type == tokenize.NAME and t.string == old:
            prev = None
            k = toks.index(t) - 1
            while k >= 0 and toks[k].type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                k -= 1
            prev = toks[k] if k >= 0 else None
            if prev is not None and prev.string == ".":
                continue  # attribute access, not our local
            r, c = t.start
            line = out_lines[r - 1]
            out_lines[r - 1] = line[:c] + new + line[c + len(old):]
    return out_lines


BETTER = {"i": "index", "j": "inner", "n": "count", "s": "text", "c": "char", "k": "key", "v": "value",
          "x": "item", "l": "line", "res": "result", "tmp": "scratch", "buf": "buffer", "pos": "position",
          "m": "match", "p": "part", "w": "width", "d": "mapping", "t": "token", "e": "elem", "r": "row"}


def build_clean_cases(n: int, version: str, start_id: int, seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    funcs = functions(min_lines=5, max_lines=16)
    rng.shuffle(funcs)
    cases = []
    for func in funcs:
        if len(cases) >= n:
            break
        cands = [v for v in _locals(func) if v in BETTER]
        if not cands:
            continue
        old = cands[0]
        new_lines = _rename(func.lines, old, BETTER[old])
        if new_lines is None or new_lines == func.lines or new_lines[0] != func.lines[0]:
            continue  # skip if a parameter (def line) would change: keep the public signature
        body = []
        for a, b in zip(func.lines, new_lines):
            body += [" " + a] if a == b else ["-" + a, "+" + b]
        hdr = f"@@ -{func.start},{len(func.lines)} +{func.start},{len(new_lines)} @@"
        # reorder to git style: all '-' then '+' per contiguous block
        ordered, block = [], []
        for l in body + [" <END>"]:
            if l[0] in "+-":
                block.append(l)
                continue
            ordered += [x for x in block if x[0] == "-"] + [x for x in block if x[0] == "+"]
            block = []
            if l != " <END>":
                ordered.append(l)
        diff = f"--- a/{func.path}\n+++ b/{func.path}\n{hdr}\n" + "\n".join(ordered) + "\n"
        cid = start_id + len(cases)
        cases.append({
            "id": f"cr-{cid:04d}", "version_added": version, "category": "clean",
            "tags": ["python", "mutation", "refactor:rename", f"stdlib:{func.module}"],
            "difficulty": "easy", "split": "holdout" if cid % 7 == 0 else "dev",
            "input": {"diff": diff, "language": "python", "context_files": [],
                      "pr_description": f"Rename `{old}` to `{BETTER[old]}` in {func.name} for readability"},
            "expected": {"must_find": [], "is_clean": True,
                         "must_not_flag": ["claiming the rename changes behaviour"],
                         "reference_review": "Consistent local-variable rename; behaviour unchanged. Approve."},
            "provenance": {"source": "mutation", "author": "mutations.py", "reviewed_by": "",
                           "reference": f"CPython {sys.version_info.major}.{sys.version_info.minor} Lib/{func.module}.py",
                           "license": "PSF-2.0"},
        })
    return cases
