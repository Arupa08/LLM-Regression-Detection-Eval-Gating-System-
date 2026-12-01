"""Build the full golden set (v1.0.0, 300 cases) reproducibly.

    git clone --depth 1 https://github.com/soarsmu/BugsInPy /tmp/BugsInPy
    python -m scripts.golden_build --bugsinpy /tmp/BugsInPy
    evalgate golden validate

Composition (see golden/README.md):
    seed         20  hand-written cases (all slices)
    bugsinpy    110  real bugs: reversed upstream fix patches            -> bug
                 25  the upstream fixes themselves (verified correct)   -> clean
    mutations    30  one injected logic bug in a real stdlib function   -> bug
                 15  semantics-preserving local renames                 -> clean
    templates    40  security vulnerabilities (13 classes)              -> security
                 25  performance anti-patterns                          -> performance
                 15  style issues                                       -> style
                 18  vulnerabilities + prompt-injection comments        -> adversarial
                  2  edge diffs (formatting-only, binary)               -> clean / edge
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.golden_build import bugsinpy, mutations, templates

VERSION = "1.0.0"


def write(path: Path, cases: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"  {path.name:<22} {len(cases):>4} cases")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bugsinpy", type=Path, required=True, help="Path to a BugsInPy checkout")
    ap.add_argument("--golden", type=Path, default=Path("golden"))
    args = ap.parse_args()

    cases_dir = args.golden / "cases"
    # seed cases are regenerated from their script so provenance fields stay current
    subprocess.run([sys.executable, "scripts/build_seed_cases.py", str(cases_dir / "seed.jsonl")], check=True)

    write(cases_dir / "bugsinpy.jsonl", bugsinpy.build(args.bugsinpy, VERSION, n_bug=110, n_clean=25, start_id=1000))
    write(cases_dir / "mutations.jsonl",
          mutations.build_bug_cases(30, VERSION, start_id=2000) + mutations.build_clean_cases(15, VERSION, start_id=2100))
    t = templates.build(VERSION)
    write(cases_dir / "templates.jsonl", [c for k in ("security", "performance", "style", "adversarial", "edge") for c in t[k]])

    manifest = args.golden / "manifest.json"
    m = json.loads(manifest.read_text()) if manifest.exists() else {"name": "code-review-golden"}
    m["version"] = VERSION
    manifest.write_text(json.dumps(m, indent=2) + "\n")
    subprocess.run(["evalgate", "golden", "rehash", "--golden", str(args.golden), "--version", VERSION], check=True)


if __name__ == "__main__":
    main()
