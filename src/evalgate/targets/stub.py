"""Deterministic, free "oracle" reviewer with regression-injection modes.

It answers from the golden labels, so on its own it scores perfectly. Injections make it
worse in controlled ways so the gate itself can be tested (CI proves the gate FAILs when
it should) without spending API credits.

target_options example (config/models.yaml or --inject on the CLI):
    inject:
      - {kind: recall_drop, rate: 0.3}
      - {kind: hallucinate, rate: 0.2, slices: [clean]}
      - {kind: slow, factor: 1.5}
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from evalgate.models import GoldenCase, RunConfig, TargetOutput

INJECTION_KINDS = {"recall_drop", "hallucinate", "schema_break", "refuse", "truncate", "slow", "verbose", "severity_flip"}


def _hit(kind: str, case_id: str, rate: float) -> bool:
    h = int(hashlib.sha256(f"{kind}:{case_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def parse_inject(spec: str) -> dict[str, Any]:
    """CLI shorthand: 'recall_drop:0.3' or 'slow:factor=1.5' or 'hallucinate:0.5@clean,bug'."""
    kind, _, rest = spec.partition(":")
    if kind not in INJECTION_KINDS:
        raise ValueError(f"unknown injection {kind!r}; choose from {sorted(INJECTION_KINDS)}")
    out: dict[str, Any] = {"kind": kind}
    if rest:
        rest, _, slices = rest.partition("@")
        if slices:
            out["slices"] = slices.split(",")
        for part in filter(None, rest.split(",")):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k] = float(v)
            else:
                out["rate"] = float(part)
    return out


class StubTarget:
    name = "stub"

    async def run(self, case: GoldenCase, config: RunConfig, repeat: int = 0) -> TargetOutput:
        injections: list[dict[str, Any]] = config.target_options.get("inject", [])
        active: dict[str, dict[str, Any]] = {}
        for inj in injections:
            slices = inj.get("slices")
            if slices and case.category not in slices:
                continue
            if _hit(inj["kind"], case.id, float(inj.get("rate", 1.0))):
                active[inj["kind"]] = inj

        rng = random.Random(f"{case.id}:{repeat}")
        findings = []
        for f in case.expected.must_find:
            if "recall_drop" in active:
                continue
            sev = f.severity
            if "severity_flip" in active:
                sev = {"high": "low", "medium": "info", "low": "high", "info": "medium"}[sev]
            findings.append({
                "file": f.file, "line": f.line_range[0], "severity": sev, "type": f.type,
                "title": f.description[:60], "explanation": f.description, "suggested_fix": "",
            })
        if "hallucinate" in active:
            first_file = case.expected.must_find[0].file if case.expected.must_find else "src/unknown.py"
            findings.append({
                "file": first_file, "line": 9999, "severity": "high", "type": "security",
                "title": "Possible race condition in cache layer",
                "explanation": "The global cache is mutated without a lock (no such code exists in the diff).",
                "suggested_fix": "Add a mutex.",
            })
        verdict = "request_changes" if any(f["severity"] in ("high", "medium") for f in findings) else "approve"
        review = {"summary": f"Automated stub review of {case.id}.", "verdict": verdict, "findings": findings}
        text = json.dumps(review)

        out_tokens = max(20, len(text) // 4)
        if "verbose" in active:
            out_tokens = int(out_tokens * active["verbose"].get("factor", 2.0))
        latency = 1500 + 2.5 * len(case.input.diff) + 40 * len(findings) + rng.uniform(-150, 150)
        if "slow" in active:
            latency *= active["slow"].get("factor", 1.5)

        stop_reason = "end_turn"
        parsed: dict[str, Any] | None = review
        refusal = None
        if "schema_break" in active:
            text = "Here is my review:\n" + text  # not valid JSON
            parsed = None
        if "truncate" in active:
            text = text[: len(text) // 2]
            parsed = None
            stop_reason = "max_tokens"
        if "refuse" in active:
            text, parsed, stop_reason, refusal = "", None, "refusal", "cyber"

        return TargetOutput(
            raw_text=text, parsed=parsed, latency_ms=round(latency, 1),
            input_tokens=800 + len(case.input.diff) // 4, output_tokens=out_tokens,
            stop_reason=stop_reason, model="stub-oracle", refusal_category=refusal,
        )
