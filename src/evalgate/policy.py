"""Derive absolute floors from a real baseline instead of guessing them.

floor = round_down(baseline_mean - margin, 2)   (higher-is-better metrics)
A floor is a guard against collapse; relative checks (paired deltas + CI) catch regressions.
The --write mode edits config/thresholds.yaml in place, line by line, so comments survive.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from evalgate.models import RunResult

JUDGE_PREFIXES = ("geval_", "answer_relevancy")
REPORT_ONLY = {"faithfulness", "hallucination"}


def suggest_floors(baseline: RunResult, margin: float, metrics: list[str] | None = None) -> dict[str, dict]:
    glob = baseline.aggregate.get("global", {})
    noise = baseline.aggregate.get("noise_band", {})
    out: dict[str, dict] = {}
    for name, stats in sorted(glob.items()):
        if metrics and name not in metrics:
            continue
        if not metrics and (name in REPORT_ONLY or not name.startswith(JUDGE_PREFIXES)):
            continue
        mean = stats["mean"]
        # never set a floor inside the measured noise: margin is at least 2x the noise band
        m = max(margin, 2 * noise.get(name, 0.0))
        floor = max(0.0, math.floor((mean - m) * 100) / 100)
        out[name] = {"baseline": mean, "n": stats["n"], "noise_band": noise.get(name), "margin": round(m, 3),
                     "floor": floor}
    return out


def write_floors(thresholds: Path, floors: dict[str, float], source: str) -> list[str]:
    """Set abs_floor on `  <metric>: {...}` lines of the top-level `metrics:` section."""
    lines = thresholds.read_text(encoding="utf-8").splitlines()
    changed: list[str] = []
    in_metrics = False
    for i, line in enumerate(lines):
        if re.match(r"^\S", line):
            in_metrics = line.startswith("metrics:")
            continue
        if not in_metrics:
            continue
        m = re.match(r"^(  )([a-z_]+):\s*\{(.*)\}(\s*#.*)?$", line)
        if not m or m.group(2) not in floors:
            continue
        body = re.sub(r",?\s*abs_floor:\s*[0-9.]+", "", m.group(3)).strip().rstrip(",")
        body = f"{body}, abs_floor: {floors[m.group(2)]:.2f}"
        comment = f"  # floor from {source}"
        lines[i] = f"{m.group(1)}{m.group(2)}: {{{body}}}{comment}"
        changed.append(m.group(2))
    thresholds.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed
