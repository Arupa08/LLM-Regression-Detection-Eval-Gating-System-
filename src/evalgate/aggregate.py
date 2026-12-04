"""Roll per-case results up into global, per-slice, rate and performance statistics."""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np

if TYPE_CHECKING:
    from evalgate.models import CaseResult, RunResult


def _mean(vals: Iterable[float | None]) -> tuple[float | None, int]:
    xs = [v for v in vals if v is not None]
    return (float(statistics.fmean(xs)) if xs else None), len(xs)


def metric_means(cases: list["CaseResult"]) -> dict[str, dict[str, Any]]:
    keys = sorted({k for c in cases for k in c.metrics})
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        m, n = _mean(c.metrics.get(k) for c in cases)
        if n:
            out[k] = {"mean": round(m, 4), "n": n}
    return out


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def aggregate(result: "RunResult") -> dict[str, Any]:
    from evalgate.models import CaseStatus

    cases = list(result.per_case.values())
    n = len(cases) or 1
    by_status = defaultdict(int)
    for c in cases:
        by_status[c.status.value] += 1

    judge_names = result.meta.judge.metrics if result.meta.judge.enabled else []
    ok_cases = [c for c in cases if c.status is CaseStatus.OK]
    judge_missing = sum(1 for c in ok_cases for m in judge_names if m in c.metrics and c.metrics[m] is None)
    judge_expected = sum(1 for c in ok_cases for m in judge_names if m in c.metrics)

    latencies = [c.latency_ms for c in cases if c.status is not CaseStatus.ERROR]
    agg: dict[str, Any] = {
        "global": metric_means(cases),
        "rates": {
            "schema_valid_rate": round(by_status.get("OK", 0) / n, 4),
            "refusal_rate": round(by_status.get("REFUSED", 0) / n, 4),
            "truncation_rate": round(by_status.get("TRUNCATED", 0) / n, 4),
            "error_rate": round(by_status.get("ERROR", 0) / n, 4),
            "scored_pct": round(100 * (n - by_status.get("ERROR", 0)) / n, 2),
            "judge_error_pct": round(100 * judge_missing / judge_expected, 2) if judge_expected else 0.0,
            "format_retry_rate": round(sum(1 for c in cases if c.format_retries > 0) / n, 4),
            "status_counts": dict(by_status),
        },
        "performance": {
            "latency_p50_ms": round(_pct(latencies, 50), 1),
            "latency_p95_ms": round(_pct(latencies, 95), 1),
            "cost_per_case_usd": round(statistics.fmean(c.cost_usd for c in cases), 6) if cases else 0.0,
            "cost_total_usd": round(sum(c.cost_usd for c in cases), 4),
            "output_tokens_mean": round(statistics.fmean(c.output_tokens for c in cases), 1) if cases else 0.0,
            "input_tokens_mean": round(statistics.fmean(c.input_tokens for c in cases), 1) if cases else 0.0,
        },
        "by_slice": {},
    }
    slices: dict[str, list] = defaultdict(list)
    for c in cases:
        slices[c.category].append(c)
    for name, members in sorted(slices.items()):
        agg["by_slice"][name] = {"n": len(members), "metrics": metric_means(members)}

    # Noise band from repeats: spread of the per-repeat global means.
    reps = result.meta.repeats
    if reps > 1:
        noise: dict[str, float] = {}
        for k in agg["global"]:
            rep_means = []
            for r in range(reps):
                m, cnt = _mean(c.repeat_metrics[r].get(k) for c in cases if len(c.repeat_metrics) > r)
                if cnt:
                    rep_means.append(m)
            if len(rep_means) > 1:
                centre = statistics.fmean(rep_means)
                noise[k] = round(max(abs(x - centre) for x in rep_means), 4)
        agg["noise_band"] = noise
    return agg
