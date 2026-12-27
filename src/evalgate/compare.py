"""Paired candidate-vs-baseline comparison and the gate decision.

Decision rules (see config/thresholds.yaml):
  * hard_fail checks           -> FAIL on any violation
  * relative metric checks     -> paired per-case deltas + bootstrap CI
        regression past threshold AND CI excludes 0  -> FAIL
        regression past threshold, CI includes 0     -> WARN  (likely noise)
        improvement past threshold AND CI excludes 0 -> IMPROVED
  * absolute floors/ceilings   -> FAIL on the candidate value alone
  * performance (latency/cost/tokens) -> % change vs baseline
  * per-case flips (PASS -> FAIL) above max_new_failures -> FAIL
  * too many errors / judge errors / incomparable runs -> INCONCLUSIVE
"""

from __future__ import annotations

import math
import statistics
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from evalgate.models import CaseResult, CaseStatus, RunResult


class Status(str, Enum):
    PASS = "PASS"
    IMPROVED = "IMPROVED"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    OVERRIDDEN = "OVERRIDDEN"


class Verdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


# Any difference in these between two runs makes their judge scores incomparable.
JUDGE_IDENTITY_FIELDS = ("provider", "model", "judge_version", "rubric_version", "effort_simple", "effort_rubric",
                         "temperature", "seed", "extra_body", "judge_sample")

EXIT_CODES = {Verdict.PASS: 0, Verdict.WARN: 0, Verdict.FAIL: 1, Verdict.INCONCLUSIVE: 2}


class MetricCheck(BaseModel):
    scope: str
    metric: str
    direction: str
    baseline: float | None
    candidate: float | None
    delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0
    threshold: float | None = None
    effective_threshold: float | None = None
    status: Status
    note: str = ""


class SimpleCheck(BaseModel):
    name: str
    baseline: float | None
    candidate: float | None
    limit: str
    status: Status
    note: str = ""


class Flip(BaseModel):
    case_id: str
    category: str
    failed_on: list[str]
    reason: str = ""


class Comparison(BaseModel):
    verdict: Verdict
    baseline_run: str
    candidate_run: str
    baseline_desc: dict[str, Any]
    candidate_desc: dict[str, Any]
    n_paired: int
    incompatibilities: list[str] = Field(default_factory=list)
    inconclusive_reasons: list[str] = Field(default_factory=list)
    hard_checks: list[SimpleCheck] = Field(default_factory=list)
    metric_checks: list[MetricCheck] = Field(default_factory=list)
    perf_checks: list[SimpleCheck] = Field(default_factory=list)
    flips: list[Flip] = Field(default_factory=list)
    fixed: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    eval_cost_usd: float = 0.0
    duration_s: float = 0.0

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.verdict]


# ----------------------------------------------------------------------------- helpers


def compatibility_problems(baseline: RunResult, candidate: RunResult) -> list[str]:
    problems: list[str] = []
    if baseline.meta.golden.sha256 != candidate.meta.golden.sha256:
        problems.append(
            f"golden set differs (baseline v{baseline.meta.golden.version} {baseline.meta.golden.sha256[:8]} vs "
            f"candidate v{candidate.meta.golden.version} {candidate.meta.golden.sha256[:8]})"
        )
    bj, cj = baseline.meta.judge, candidate.meta.judge
    if bj.enabled and cj.enabled:
        for field in JUDGE_IDENTITY_FIELDS:
            if getattr(bj, field) != getattr(cj, field):
                problems.append(f"judge {field} differs ({getattr(bj, field)} vs {getattr(cj, field)})")
    return problems


def bootstrap_ci(deltas: np.ndarray, resamples: int, confidence: float, seed: int = 0) -> tuple[float, float]:
    if len(deltas) == 0:
        return (0.0, 0.0)
    if np.all(deltas == deltas[0]):
        return (float(deltas[0]), float(deltas[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas), size=(resamples, len(deltas)))
    means = deltas[idx].mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def _mean(xs: list[float]) -> float | None:
    return float(statistics.fmean(xs)) if xs else None


def check_metric(
    scope: str, metric: str, rule: dict[str, Any],
    base_cases: dict[str, CaseResult], cand_cases: dict[str, CaseResult], ids: list[str],
    *, noise: float, g: dict[str, Any],
) -> MetricCheck | None:
    direction = rule.get("direction", "lower" if "max_rise" in rule else "higher")
    pairs = [
        (base_cases[i].metrics.get(metric), cand_cases[i].metrics.get(metric))
        for i in ids
    ]
    paired = [(b, c) for b, c in pairs if b is not None and c is not None]
    cand_vals = [c for _, c in pairs if c is not None]
    base_vals = [b for b, _ in pairs if b is not None]
    if not cand_vals and not base_vals:
        return None
    chk = MetricCheck(scope=scope, metric=metric, direction=direction,
                      baseline=_mean(base_vals), candidate=_mean(cand_vals), n=len(paired), status=Status.PASS)
    statuses: list[Status] = []
    notes: list[str] = []

    threshold = rule.get("max_drop" if direction == "higher" else "max_rise")
    if threshold is not None and paired:
        deltas = np.array([c - b for b, c in paired], dtype=float)
        chk.delta = float(deltas.mean())
        chk.ci_low, chk.ci_high = bootstrap_ci(deltas, g.get("bootstrap_resamples", 10000), g.get("confidence", 0.95))
        eff = max(float(threshold), g.get("noise_band_multiplier", 1.0) * noise)
        chk.threshold, chk.effective_threshold = float(threshold), eff
        sign = 1.0 if direction == "higher" else -1.0  # positive = better
        better = sign * chk.delta
        ci_worse_excludes_zero = (chk.ci_high < 0) if direction == "higher" else (chk.ci_low > 0)
        ci_better_excludes_zero = (chk.ci_low > 0) if direction == "higher" else (chk.ci_high < 0)
        if -better > eff + 1e-12:
            if ci_worse_excludes_zero:
                statuses.append(Status.FAIL)
                notes.append("regression")
            else:
                statuses.append(Status.WARN)
                notes.append("regression within noise (CI includes 0)")
        elif better > eff + 1e-12 and ci_better_excludes_zero:
            statuses.append(Status.IMPROVED)
        elif not cand_vals:
            statuses.append(Status.SKIPPED)
    elif threshold is not None and not paired:
        notes.append("no paired data")

    if chk.candidate is not None:
        floor, ceiling = rule.get("abs_floor"), rule.get("abs_ceiling")
        if floor is not None and chk.candidate < floor - 1e-12:
            statuses.append(Status.FAIL)
            notes.append(f"below floor {floor}")
        if ceiling is not None and chk.candidate > ceiling + 1e-12:
            statuses.append(Status.FAIL)
            notes.append(f"above ceiling {ceiling}")

    # `severity: warn` makes a metric report-only: it can WARN but never block (e.g. a judge metric
    # that failed calibration). Same meaning as for the performance rules.
    if rule.get("severity") == "warn" and Status.FAIL in statuses:
        statuses = [Status.WARN if s is Status.FAIL else s for s in statuses]
        notes.append("report-only (severity: warn)")

    for s in (Status.FAIL, Status.WARN, Status.IMPROVED, Status.SKIPPED):
        if s in statuses:
            chk.status = s
            break
    chk.note = "; ".join(notes)
    return chk


def case_passes(c: CaseResult, rules: dict[str, float]) -> tuple[bool, list[str]]:
    failed: list[str] = []
    if c.status is not CaseStatus.OK:
        failed.append(c.status.value)
    for metric, bound in rules.items():
        v = c.metrics.get(metric)
        if v is None:
            continue
        ok = v <= bound if metric == "hallucination" else v >= bound
        if not ok:
            failed.append(metric)
    return (not failed), failed


def _perf_stats(cases: list[CaseResult]) -> dict[str, float]:
    lat = [c.latency_ms for c in cases if c.status is not CaseStatus.ERROR]
    return {
        "latency_p95_ms": float(np.percentile(lat, 95)) if lat else 0.0,
        "cost_per_case_usd": statistics.fmean(c.cost_usd for c in cases) if cases else 0.0,
        "output_tokens_mean": statistics.fmean(c.output_tokens for c in cases) if cases else 0.0,
    }


def _rates(cases: list[CaseResult]) -> dict[str, float]:
    n = len(cases) or 1
    count = lambda s: sum(c.status is s for c in cases) / n  # noqa: E731
    return {
        "format_retry_rate": sum(1 for c in cases if c.format_retries > 0) / n,
        "schema_valid_rate": count(CaseStatus.OK),
        "refusal_rate": count(CaseStatus.REFUSED),
        "truncation_rate": count(CaseStatus.TRUNCATED),
        "error_rate": count(CaseStatus.ERROR),
    }


def describe(run: RunResult) -> dict[str, Any]:
    c = run.meta.config
    return {
        "run_id": run.meta.run_id, "git_sha": run.meta.git_sha[:7], "branch": run.meta.branch,
        "target": c.target, "model": c.app_model, "effort": c.effort, "prompt": f"{c.prompt_name}@{c.prompt_version}",
        "golden": f"v{run.meta.golden.version}", "judge": (f"{run.meta.judge.model} {run.meta.judge.judge_version}"
                                                          f"{'/' + run.meta.judge.rubric_version if run.meta.judge.rubric_version else ''}"
                                                          if run.meta.judge.enabled else "off"),
        "repeats": run.meta.repeats,
    }


# ----------------------------------------------------------------------------- main entry


def compare(baseline: RunResult, candidate: RunResult, policy: dict[str, Any], labels: set[str] | None = None) -> Comparison:
    labels = labels or set()
    g = policy.get("global", {})
    ids = sorted(set(baseline.per_case) & set(candidate.per_case))
    B, C = baseline.per_case, candidate.per_case
    comp = Comparison(
        verdict=Verdict.PASS, baseline_run=baseline.meta.run_id, candidate_run=candidate.meta.run_id,
        baseline_desc=describe(baseline), candidate_desc=describe(candidate), n_paired=len(ids),
        eval_cost_usd=candidate.eval_cost_usd, duration_s=candidate.duration_s,
    )
    comp.incompatibilities = compatibility_problems(baseline, candidate)
    if comp.incompatibilities:
        comp.verdict = Verdict.INCONCLUSIVE
        comp.inconclusive_reasons.append("baseline is not comparable; run a dual (baseline + candidate) evaluation")
        return comp
    if not ids:
        comp.verdict = Verdict.INCONCLUSIVE
        comp.inconclusive_reasons.append("no overlapping cases between baseline and candidate")
        return comp
    if len(ids) < len(candidate.per_case) or len(ids) < len(baseline.per_case):
        comp.notes.append(f"compared on {len(ids)} overlapping cases")

    cand_list = [C[i] for i in ids]
    base_list = [B[i] for i in ids]

    # --- inconclusive guards
    rates_c, rates_b = _rates(cand_list), _rates(base_list)
    scored_pct = 100 * (1 - rates_c["error_rate"])
    if scored_pct < g.get("min_cases_scored_pct", 97):
        comp.inconclusive_reasons.append(f"only {scored_pct:.1f}% of cases scored (errors)")
    jerr = candidate.aggregate.get("rates", {}).get("judge_error_pct", 0.0)
    if jerr > g.get("max_judge_error_pct", 2):
        first = next((r for c in candidate.per_case.values() for r in c.reasons.values()
                      if isinstance(r, str) and r.startswith("JUDGE_ERROR")), "")
        comp.inconclusive_reasons.append(f"judge error rate {jerr:.1f}%" + (f": {first[12:200]}" if first else ""))

    # --- hard checks
    hf = policy.get("hard_fail", {})
    if "schema_valid_rate" in hf:
        lim = hf["schema_valid_rate"]["min"]
        v = rates_c["schema_valid_rate"]
        comp.hard_checks.append(SimpleCheck(name="schema_valid_rate", baseline=rates_b["schema_valid_rate"], candidate=v,
                                            limit=f">= {lim:.0%}", status=Status.FAIL if v < lim - 1e-12 else Status.PASS))
    if "new_schema_failures" in hf:
        new_fail = [i for i in ids if B[i].status is CaseStatus.OK and C[i].status is CaseStatus.SCHEMA_FAIL]
        lim = hf["new_schema_failures"]["max"]
        comp.hard_checks.append(SimpleCheck(name="new_schema_failures", baseline=0, candidate=len(new_fail), limit=f"<= {lim}",
                                            status=Status.FAIL if len(new_fail) > lim else Status.PASS,
                                            note=", ".join(new_fail[:10])))
    if "truncation_rate" in hf:
        lim = hf["truncation_rate"]["max_increase"]
        inc = rates_c["truncation_rate"] - rates_b["truncation_rate"]
        comp.hard_checks.append(SimpleCheck(name="truncation_rate", baseline=rates_b["truncation_rate"],
                                            candidate=rates_c["truncation_rate"], limit=f"increase <= {lim:.0%}",
                                            status=Status.FAIL if inc > lim + 1e-12 else Status.PASS))
    if "format_retry_rate" in hf:
        lim = hf["format_retry_rate"]["max_increase"]
        inc = rates_c["format_retry_rate"] - rates_b["format_retry_rate"]
        comp.hard_checks.append(SimpleCheck(name="format_retry_rate", baseline=rates_b["format_retry_rate"],
                                            candidate=rates_c["format_retry_rate"], limit=f"increase <= {lim:.0%}",
                                            status=Status.FAIL if inc > lim + 1e-12 else Status.PASS,
                                            note=("outputs that only validated after a repair retry"
                                                  if inc > lim + 1e-12 else "")))
    if "refusal_rate" in hf:
        lim = hf["refusal_rate"]["max"]
        v = rates_c["refusal_rate"]
        comp.hard_checks.append(SimpleCheck(name="refusal_rate", baseline=rates_b["refusal_rate"], candidate=v,
                                            limit=f"<= {lim:.0%}", status=Status.FAIL if v > lim + 1e-12 else Status.PASS))

    # --- metric checks (global then slices)
    noise_band = baseline.aggregate.get("noise_band", {})
    for metric, rule in policy.get("metrics", {}).items():
        chk = check_metric("global", metric, rule, B, C, ids, noise=noise_band.get(metric, 0.0), g=g)
        if chk:
            comp.metric_checks.append(chk)
    for slice_name, rules in policy.get("slices", {}).items():
        sids = [i for i in ids if C[i].category == slice_name]
        if not sids:
            continue
        for metric, rule in rules.items():
            chk = check_metric(slice_name, metric, rule, B, C, sids, noise=0.0, g=g)
            if chk:
                comp.metric_checks.append(chk)

    # --- performance
    pb, pc = _perf_stats(base_list), _perf_stats(cand_list)
    for name, rule in policy.get("performance", {}).items():
        b, c = pb.get(name), pc.get(name)
        if b is None or c is None:
            continue
        change = ((c - b) / b * 100) if b else 0.0
        status = Status.PASS
        notes = []
        if not b and c > 0:
            # A zero baseline (e.g. a model that wasn't priced yet) has no % change to gate on.
            # Say so instead of showing a silent +0.0% next to a cost that went up from nothing.
            status = Status.WARN
            notes.append("baseline is 0 (unpriced?); not comparable, refresh the baseline")
        if "max_rise_pct" in rule and change > rule["max_rise_pct"] + 1e-9:
            status = Status.WARN if rule.get("severity") == "warn" else Status.FAIL
        if "abs_ceiling" in rule and c > rule["abs_ceiling"]:
            status = Status.FAIL
            notes.append(f"above {rule['abs_ceiling']}")
        if status is Status.FAIL and rule.get("override_label") in labels:
            status = Status.OVERRIDDEN
            notes.append(f"overridden by label {rule['override_label']}")
        if change < -(rule.get("max_rise_pct", 0)) and status is Status.PASS:
            status = Status.IMPROVED
        comp.perf_checks.append(SimpleCheck(name=name, baseline=b, candidate=c,
                                            limit=f"<= +{rule.get('max_rise_pct', 0)}%", status=status,
                                            note=f"{change:+.1f}% " + "; ".join(notes)))

    # --- per-case flips
    rules = policy.get("case_pass", {})
    for i in ids:
        b_ok, _ = case_passes(B[i], rules)
        c_ok, failed = case_passes(C[i], rules)
        if b_ok and not c_ok:
            reason = C[i].reasons.get("status") if C[i].status is not CaseStatus.OK else None
            reason = reason or next((C[i].reasons[k] for k in failed if k in C[i].reasons), "")
            comp.flips.append(Flip(case_id=i, category=C[i].category, failed_on=failed, reason=reason[:200]))
        elif not b_ok and c_ok:
            comp.fixed.append(i)
    pc = policy.get("per_case", {})
    max_flips = pc.get("max_new_failures")
    if max_flips is not None and pc.get("max_new_failures_pct") is not None:
        max_flips = max(max_flips, math.ceil(pc["max_new_failures_pct"] / 100 * len(ids)))
    if max_flips is not None:
        comp.hard_checks.append(SimpleCheck(name="new_case_failures", baseline=0, candidate=len(comp.flips),
                                            limit=f"<= {max_flips}",
                                            status=Status.FAIL if len(comp.flips) > max_flips else Status.PASS))

    # --- verdict
    all_statuses = [c.status for c in comp.hard_checks + comp.perf_checks] + [m.status for m in comp.metric_checks]
    if comp.inconclusive_reasons:
        comp.verdict = Verdict.INCONCLUSIVE
    elif Status.FAIL in all_statuses:
        comp.verdict = Verdict.FAIL
    elif Status.WARN in all_statuses:
        comp.verdict = Verdict.WARN
    else:
        comp.verdict = Verdict.PASS

    override = policy.get("overrides", {}).get("full_override_label")
    if override and override in labels and comp.verdict in (Verdict.FAIL, Verdict.INCONCLUSIVE):
        comp.notes.append(f"gate {comp.verdict.value} overridden by label `{override}`")
        comp.verdict = Verdict.PASS
    if candidate.meta.sampled:
        comp.notes.append("candidate is a sampled run; the full gate should run the complete golden set")
    return comp
