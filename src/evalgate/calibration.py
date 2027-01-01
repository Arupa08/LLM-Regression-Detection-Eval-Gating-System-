"""Judge calibration: how well do LLM-judge scores agree with human labels?

Workflow
  1. `evalgate calibrate sheet --run results/run.json --sample 80`  -> calibration/to_label.jsonl
  2. Two humans fill `human_score` (0..1) per (case, metric) using the same rubric
     and save as calibration/human_labels/<rater>.jsonl
  3. `evalgate calibrate report --run results/run.json`  -> agreement report + suggested thresholds

Labels are tied to `output_sha256`, so a label only counts for the exact output it was
given on. Stale labels (the output changed, or the metric's rubric was reworded since the label was
given) are reported, not silently reused.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from evalgate.models import RunResult

KAPPA_OK = 0.6
SPEARMAN_OK = 0.7
AGREEMENT_OK = 0.8   # pass/fail agreement, used when kappa is undefined
MAE_OK = 0.15        # mean |judge - human| on the 0..1 scale, same case
LOWER_IS_BETTER = {"hallucination"}


# ----------------------------------------------------------------------------- stats


def _rank(x: np.ndarray) -> np.ndarray:
    order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ranks for ties
    for v in np.unique(x):
        idx = np.where(x == v)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = _rank(np.asarray(a, float)), _rank(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


# ----------------------------------------------------------------------------- labels


def cached_outputs(run: RunResult, cache_dir: Path) -> dict[str, str]:
    """Repeat-0 review text per case from the runner's output cache (same fingerprint as the run)."""
    d = cache_dir / "outputs" / run.meta.config.fingerprint()
    out: dict[str, str] = {}
    for cid in run.per_case:
        f = d / f"{cid}__r0.json"
        if f.exists():
            out[cid] = json.loads(f.read_text(encoding="utf-8")).get("raw_text", "")
    return out


def load_labels(label_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in sorted(label_dir.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("human_score") is not None:
                    row.setdefault("rater", f.stem)
                    rows.append(row)
    return rows


def make_sheet(run: RunResult, golden_by_id: dict, metrics: list[str], sample: int, seed: int = 0,
               outputs: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Stratified (by category) sample of judged items for humans to label.

    `outputs` maps case id -> the review text that was judged (from the run's output cache);
    raters need it to score the same thing the judge scored.
    """
    from evalgate.metrics.geval_rubrics import RUBRIC_VERSION
    from evalgate.metrics.llm_judge import render_expected, render_input

    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[str]] = defaultdict(list)
    for cid, c in run.per_case.items():
        if any(c.metrics.get(m) is not None for m in metrics):
            by_cat[c.category].append(cid)
    picked: list[str] = []
    per_cat = max(1, sample // max(1, len(by_cat)))
    for cat, ids in sorted(by_cat.items()):
        ids = sorted(ids)
        picked += list(rng.choice(ids, size=min(per_cat, len(ids)), replace=False))
    rows = []
    for cid in sorted(picked)[:sample]:
        c, g = run.per_case[cid], golden_by_id.get(cid)
        for m in metrics:
            if c.metrics.get(m) is None:
                continue
            rows.append({
                "case_id": cid, "metric": m, "output_sha256": c.output_sha256, "rater": "", "human_score": None,
                "rubric_version": RUBRIC_VERSION,
                "input": render_input(g) if g else "", "expected": render_expected(g) if g else "",
                "output": (outputs or {}).get(cid, ""),
                "judge_reason_hidden": True,  # raters label blind to the judge
            })
    return rows


# ----------------------------------------------------------------------------- report


def calibrate(run: RunResult, labels: list[dict[str, Any]], case_pass: dict[str, float]) -> dict[str, Any]:
    from evalgate.metrics.geval_rubrics import label_is_current

    items: dict[tuple[str, str], list[dict]] = defaultdict(list)
    stale = 0
    for row in labels:
        c = run.per_case.get(row["case_id"])
        if c is None:
            continue
        if row.get("output_sha256") and row["output_sha256"] != c.output_sha256:
            stale += 1
            continue
        if not label_is_current(row["metric"], row.get("rubric_version")):
            stale += 1  # scored against an older wording of this metric's rubric
            continue
        items[(row["case_id"], row["metric"])].append(row)

    by_metric: dict[str, list[tuple[float, float, list[float]]]] = defaultdict(list)
    for (cid, metric), rows in items.items():
        judge = run.per_case[cid].metrics.get(metric)
        if judge is None:
            continue
        humans = [float(r["human_score"]) for r in rows]
        by_metric[metric].append((judge, statistics.fmean(humans), humans))

    rates = (run.aggregate or {}).get("rates", {})
    report: dict[str, Any] = {"run_id": run.meta.run_id, "judge": run.meta.judge.model_dump(),
                              "stale_labels": stale, "judge_error_pct": rates.get("judge_error_pct"),
                              "unjudged": _unjudged(run, labels), "metrics": {}}
    for metric, triples in sorted(by_metric.items()):
        judge = [t[0] for t in triples]
        human = [t[1] for t in triples]
        lower = metric in LOWER_IS_BETTER
        human_pass = [(h <= 0.5) if lower else (h >= 0.5) for h in human]
        cur_t = case_pass.get(metric, 0.5)
        judge_pass = [(j <= cur_t) if lower else (j >= cur_t) for j in judge]
        # kappa is uninformative when the raters' labels are all one class (it is 0 whenever the judge
        # disagrees once): report it as undefined and fall back to raw pass/fail agreement.
        one_class = len(set(human_pass)) < 2
        k_cur = None if one_class else cohen_kappa(human_pass, judge_pass)
        agreement = sum(h == j for h, j in zip(human_pass, judge_pass)) / len(human_pass)
        mae = statistics.fmean(abs(j - h) for j, h in zip(judge, human))
        best_t, best_k = cur_t, k_cur  # None when kappa is undefined; a negative kappa is kept and reported
        for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
            jp = [(j <= t) if lower else (j >= t) for j in judge]
            k = None if one_class else cohen_kappa(human_pass, jp)
            if k is not None and (best_k is None or k > best_k + 1e-9):
                best_t, best_k = float(t), k
        multi = [t[2] for t in triples if len(t[2]) >= 2]
        irr = cohen_kappa([h[0] >= 0.5 for h in multi], [h[1] >= 0.5 for h in multi]) if multi else None
        rho = spearman(judge, human)
        if k_cur is not None:
            ok = k_cur >= KAPPA_OK and (rho is None or rho >= SPEARMAN_OK)
        else:  # one-class labels: require high raw agreement and a small score gap instead
            ok = agreement >= AGREEMENT_OK and mae <= MAE_OK and (rho is None or rho >= SPEARMAN_OK)
        report["metrics"][metric] = {
            "n": len(triples), "spearman": rho, "kappa_at_current_threshold": k_cur,
            "current_threshold": cur_t, "suggested_threshold": best_t,
            "kappa_at_suggested": best_k,
            "kappa_defined": not one_class, "agreement": agreement, "mae": mae,
            "inter_rater_kappa": irr, "n_multi_rated": len(multi),
            "mean_judge": statistics.fmean(judge), "mean_human": statistics.fmean(human),
            "status": "OK" if ok else "NEEDS_WORK",
        }
    return report


def _unjudged(run: RunResult, labels: list[dict[str, Any]]) -> list[str]:
    """Items of the calibrated metrics that the judge failed to score in this run (quota, timeouts, ...).

    They never reach the labelling sheet, so they silently shrink n; list them so the report says so.
    """
    metrics = {r["metric"] for r in labels}
    out = []
    for cid, c in sorted(run.per_case.items()):
        for m in sorted(metrics):
            if c.metrics.get(m) is None and "JUDGE_ERROR" in str(c.reasons.get(m, "")):
                out.append(f"{cid}/{m}")
    return out


def render_report(rep: dict[str, Any]) -> str:
    f = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
    j = rep["judge"]
    lines = [
        f"# Judge calibration report ({rep['run_id']})",
        "",
        f"Judge: `{j['model']}` {j['judge_version']}{('/' + j['rubric_version']) if j.get('rubric_version') else ''} · "
        f"acceptance: κ ≥ {KAPPA_OK} and Spearman ρ ≥ {SPEARMAN_OK}; where κ is undefined (the rater's labels are "
        f"all pass or all fail), agreement ≥ {AGREEMENT_OK:.0%}, MAE ≤ {MAE_OK} and ρ ≥ {SPEARMAN_OK} · "
        f"stale labels skipped: {rep['stale_labels']}",
        "",
    ]
    err = rep.get("judge_error_pct")
    if err:
        lines += [f"**Judge errors in this run: {err:.1f}%** of judge calls failed (e.g. quota) and were left unscored; "
                  "those items are excluded, not counted as 0.", ""]
    if rep.get("unjudged"):
        lines += ["Not scored by the judge, so not in the sample: " + ", ".join(f"`{x}`" for x in rep["unjudged"]), ""]
    lines += [
        "| Metric | n | ρ (judge vs rater) | MAE | pass/fail agreement | κ @ current | current thr | suggested thr "
        "| κ @ suggested | inter-rater κ | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m, r in rep["metrics"].items():
        lines.append(
            f"| {m} | {r['n']} | {f(r['spearman'])} | {f(r.get('mae'))} | {r.get('agreement', 0):.0%} "
            f"| {f(r['kappa_at_current_threshold']) if r.get('kappa_defined', True) else 'n/a (one class)'} "
            f"| {r['current_threshold']:.2f} "
            f"| {r['suggested_threshold']:.2f} | {f(r['kappa_at_suggested'])} | {f(r['inter_rater_kappa'])} | {r['status']} |"
        )
    lines += ["", "Change `case_pass` thresholds in config/thresholds.yaml only via a reviewed PR that links this report.",
              "A metric marked NEEDS_WORK should get rubric edits (bump RUBRIC_VERSION) or a different judge effort/model."]
    return "\n".join(lines) + "\n"
