"""Load, validate, hash and slice the versioned golden set."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from evalgate.diffutil import normalize_path, parse_diff
from evalgate.models import GoldenCase, GoldenRef


class GoldenSetError(Exception):
    pass


@dataclass
class GoldenSet:
    root: Path
    version: str
    cases: list[GoldenCase]

    @property
    def sha256(self) -> str:
        return hash_cases(self.cases)

    def ref(self) -> GoldenRef:
        return GoldenRef(version=self.version, sha256=self.sha256, count=len(self.cases))

    def by_id(self) -> dict[str, GoldenCase]:
        return {c.id: c for c in self.cases}


def hash_cases(cases: list[GoldenCase]) -> str:
    h = hashlib.sha256()
    for case in sorted(cases, key=lambda c: c.id):
        h.update(json.dumps(case.model_dump(mode="json"), sort_keys=True).encode())
        h.update(b"\n")
    return h.hexdigest()


def read_cases(root: Path) -> list[GoldenCase]:
    cases: list[GoldenCase] = []
    shard_dir = root / "cases"
    for shard in sorted(shard_dir.glob("*.jsonl")):
        for lineno, line in enumerate(shard.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                cases.append(GoldenCase.model_validate_json(line))
            except ValidationError as e:
                raise GoldenSetError(f"{shard.name}:{lineno}: {e}") from e
    return cases


def lint_cases(cases: list[GoldenCase]) -> list[str]:
    """Data-quality checks beyond the schema. Returns human-readable problems."""
    problems: list[str] = []
    ids = Counter(c.id for c in cases)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    for c in cases:
        files = parse_diff(c.input.diff)
        if not files and c.category != "edge":
            problems.append(f"{c.id}: diff has no parseable files")
        if c.expected.is_clean and c.expected.must_find:
            problems.append(f"{c.id}: is_clean=true but must_find is not empty")
        if not c.expected.is_clean and not c.expected.must_find and c.category != "edge":
            problems.append(f"{c.id}: not clean but no must_find findings")
        for f in c.expected.must_find:
            fl = files.get(normalize_path(f.file))
            if fl is None:
                problems.append(f"{c.id}/{f.id}: file {f.file} not in diff")
                continue
            lo, hi = f.line_range
            if lo > hi or not any(n in fl.visible for n in range(lo, hi + 1)):
                problems.append(f"{c.id}/{f.id}: line_range {lo}-{hi} not visible in diff")
    return problems


def load_golden(root: Path, *, verify_manifest: bool = True) -> GoldenSet:
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise GoldenSetError(f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = read_cases(root)
    gs = GoldenSet(root=root, version=manifest["version"], cases=cases)
    if verify_manifest:
        if manifest.get("count") != len(cases):
            raise GoldenSetError(
                f"manifest count {manifest.get('count')} != {len(cases)} cases; run `evalgate golden rehash`"
            )
        if manifest.get("sha256") != gs.sha256:
            raise GoldenSetError("manifest sha256 mismatch; run `evalgate golden rehash` after editing cases")
    return gs


def build_manifest(root: Path, version: str | None = None) -> dict:
    manifest_path = root / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    cases = read_cases(root)
    return {
        "name": old.get("name", "code-review-golden"),
        "version": version or old.get("version", "0.1.0"),
        "count": len(cases),
        "sha256": hash_cases(cases),
        "slices": dict(sorted(Counter(c.category for c in cases).items())),
        "splits": dict(sorted(Counter(c.split for c in cases).items())),
    }


def _stable_rank(case_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{case_id}".encode()).hexdigest()


def select_cases(
    cases: list[GoldenCase],
    *,
    sample: int | None = None,
    slices: list[str] | None = None,
    ids: list[str] | None = None,
    split: str | None = None,
    seed: int = 0,
) -> list[GoldenCase]:
    """Filter and (optionally) take a deterministic stratified sample by category."""
    out = cases
    if ids:
        wanted = set(ids)
        out = [c for c in out if c.id in wanted]
    if slices:
        wanted_s = set(slices)
        out = [c for c in out if c.category in wanted_s]
    if split:
        out = [c for c in out if c.split == split]
    if sample is None or sample >= len(out):
        return sorted(out, key=lambda c: c.id)

    groups: dict[str, list[GoldenCase]] = defaultdict(list)
    for c in out:
        groups[c.category].append(c)
    total = len(out)
    picked: list[GoldenCase] = []
    # proportional allocation, at least one per slice, largest remainders fill the rest
    alloc = {k: max(1, math.floor(sample * len(v) / total)) for k, v in groups.items()}
    while sum(alloc.values()) > sample:
        k = max(alloc, key=lambda k: alloc[k])
        alloc[k] -= 1
    remainders = sorted(groups, key=lambda k: -(sample * len(groups[k]) / total - alloc[k]))
    i = 0
    while sum(alloc.values()) < sample:
        k = remainders[i % len(remainders)]
        if alloc[k] < len(groups[k]):
            alloc[k] += 1
        i += 1
    for k, members in groups.items():
        ranked = sorted(members, key=lambda c: _stable_rank(c.id, seed))
        picked.extend(ranked[: alloc[k]])
    return sorted(picked, key=lambda c: c.id)
