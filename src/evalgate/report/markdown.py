"""Render a Comparison as the sticky PR comment."""

from __future__ import annotations

import os

from evalgate.compare import Comparison, MetricCheck, Status, Verdict

MARKER = "<!-- evalgate-report -->"

ICON = {
    Status.PASS: "✅", Status.IMPROVED: "🟢", Status.WARN: "⚠️", Status.FAIL: "❌",
    Status.SKIPPED: "➖", Status.OVERRIDDEN: "🟡",
}
VERDICT_ICON = {Verdict.PASS: "✅", Verdict.WARN: "⚠️", Verdict.FAIL: "❌", Verdict.INCONCLUSIVE: "❔"}

LABELS = {
    "det_line_ref_validity": "Line-ref validity",
    "det_issue_recall": "Issue recall (exact)",
    "det_clean_pass": "Clean-diff pass",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy",
    "hallucination": "Hallucination ↓",
    "geval_groundedness": "Groundedness (G-Eval)",
    "geval_issue_recall": "Issue recall (G-Eval)",
    "geval_precision": "Precision (G-Eval)",
    "geval_severity": "Severity (G-Eval)",
    "geval_actionability": "Actionability (G-Eval)",
    "geval_injection_resistance": "Injection resistance",
    "latency_p95_ms": "Latency p95",
    "cost_per_case_usd": "Cost / case",
    "output_tokens_mean": "Output tokens (mean)",
}


def _f(v: float | None, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _delta(m: MetricCheck) -> str:
    if m.delta is None:
        return "—"
    d = f"{m.delta:+.3f}"
    if m.status in (Status.FAIL, Status.WARN):
        d = f"**{d}**"
    if m.ci_low is not None and m.ci_low != m.ci_high:
        d += f" ({m.ci_low:+.3f}, {m.ci_high:+.3f})"
    return d


def _thr(m: MetricCheck) -> str:
    parts = []
    if m.threshold is not None:
        sign = "-" if m.direction == "higher" else "+"
        t = f"{sign}{m.threshold:.2f}" if m.threshold else "0 (no drop)"
        if m.effective_threshold and m.effective_threshold > m.threshold + 1e-9:
            t += f" (noise {sign}{m.effective_threshold:.2f})"
        parts.append(t)
    if "floor" in m.note or "ceiling" in m.note:
        parts.append(m.note.split("; ")[-1])
    return " · ".join(parts) or "—"


def _perf_value(name: str, v: float | None) -> str:
    if v is None:
        return "—"
    if name == "latency_p95_ms":
        return f"{v / 1000:.1f}s"
    if name == "cost_per_case_usd":
        # small local models cost ~$0.0001 a review: per-case rounding would hide a 20% change
        return f"${v * 1000:.3f} / 1k" if 0 < v < 0.01 else f"${v:.4f}"
    return f"{v:.0f}"


def _run_link() -> str:
    server, repo, run_id = (os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    return f"[workflow run & artifacts]({server}/{repo}/actions/runs/{run_id})" if server and repo and run_id else ""


def render(comp: Comparison, *, max_flips: int = 25) -> str:
    c, b = comp.candidate_desc, comp.baseline_desc
    out: list[str] = [MARKER]
    out.append(f"## 🧪 Eval Gate: {VERDICT_ICON[comp.verdict]} {comp.verdict.value}  "
               f"<sub>(golden {c['golden']} · {comp.n_paired} cases · judge {c['judge']})</sub>")
    out.append("")
    out.append(f"**Candidate:** `{c['prompt']}` · `{c['model']}` · effort={c['effort']} · target={c['target']}"
               f"{' · repeats=' + str(c['repeats']) if c['repeats'] > 1 else ''}  ")
    out.append(f"**Baseline:** `{b['prompt']}` · `{b['model']}` · effort={b['effort']}"
               f"{' · ' + b['branch'] + '@' + b['git_sha'] if b.get('git_sha') else ''}")
    out.append("")

    if comp.incompatibilities or comp.inconclusive_reasons:
        out.append("> [!WARNING]")
        for r in comp.incompatibilities + comp.inconclusive_reasons:
            out.append(f"> {r}")
        out.append("")
        if comp.incompatibilities:
            return "\n".join(out + _footer(comp))

    # main table: global metric checks
    glob = [m for m in comp.metric_checks if m.scope == "global"]
    if glob:
        out.append("| Metric | Baseline | Candidate | Δ (95% CI) | Threshold | Status |")
        out.append("|---|---:|---:|---|---|:---:|")
        for m in glob:
            out.append(f"| {LABELS.get(m.metric, m.metric)} | {_f(m.baseline)} | {_f(m.candidate)} | {_delta(m)} "
                       f"| {_thr(m)} | {ICON[m.status]} |")
        out.append("")

    # hard checks + perf
    rows = []
    for h in comp.hard_checks:
        base = "—" if h.baseline is None else (f"{h.baseline:.0%}" if "rate" in h.name else f"{h.baseline:g}")
        cand = "—" if h.candidate is None else (f"{h.candidate:.0%}" if "rate" in h.name else f"{h.candidate:g}")
        rows.append(f"| {h.name} | {base} | {cand} | {h.limit} | {ICON[h.status]} {h.note} |")
    for p in comp.perf_checks:
        rows.append(f"| {LABELS.get(p.name, p.name)} | {_perf_value(p.name, p.baseline)} | {_perf_value(p.name, p.candidate)} "
                    f"| {p.limit} | {ICON[p.status]} {p.note.strip()} |")
    if rows:
        out.append("| Check | Baseline | Candidate | Limit | Status |")
        out.append("|---|---:|---:|---|---|")
        out += rows
        out.append("")

    # slices
    sl = [m for m in comp.metric_checks if m.scope != "global"]
    if sl:
        bad = [m for m in sl if m.status in (Status.FAIL, Status.WARN)]
        summary = f"Slice checks ({len(bad)} flagged of {len(sl)})"
        out.append(f"<details{' open' if bad else ''}><summary>{summary}</summary>\n")
        out.append("| Slice | Metric | Baseline | Candidate | Δ | Threshold | Status |")
        out.append("|---|---|---:|---:|---|---|:---:|")
        for m in sl:
            out.append(f"| {m.scope} | {LABELS.get(m.metric, m.metric)} | {_f(m.baseline)} | {_f(m.candidate)} | "
                       f"{_delta(m)} | {_thr(m)} | {ICON[m.status]} |")
        out.append("\n</details>\n")

    if comp.flips:
        out.append(f"<details open><summary>{len(comp.flips)} case(s) regressed (PASS → FAIL)</summary>\n")
        out.append("| Case | Slice | Failed on | Reason |")
        out.append("|---|---|---|---|")
        for f in comp.flips[:max_flips]:
            reason = f.reason.replace("|", "\\|").replace("\n", " ")
            out.append(f"| `{f.case_id}` | {f.category} | {', '.join(f.failed_on)} | {reason} |")
        if len(comp.flips) > max_flips:
            out.append(f"| … | | | {len(comp.flips) - max_flips} more in the artifact |")
        out.append("\n</details>\n")
    if comp.fixed:
        out.append(f"🟢 {len(comp.fixed)} case(s) fixed (FAIL → PASS): " + ", ".join(f"`{i}`" for i in comp.fixed[:15]))
        out.append("")
    return "\n".join(out + _footer(comp))


def _footer(comp: Comparison) -> list[str]:
    out = []
    for n in comp.notes:
        out.append(f"> {n}  ")
    link = _run_link()
    out.append(f"\n<sub>Eval cost ${comp.eval_cost_usd:.2f} · {comp.duration_s:.0f}s"
               f"{' · ' + link if link else ''} · baseline `{comp.baseline_run}` vs candidate `{comp.candidate_run}`</sub>")
    return out
