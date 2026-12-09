"""`evalgate` command-line interface."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer

from evalgate import paths
from evalgate.config import Pricing, load_judge_config, load_run_config
from evalgate.golden.loader import GoldenSetError, build_manifest, lint_cases, load_golden, read_cases, select_cases
from evalgate.compare import JUDGE_IDENTITY_FIELDS
from evalgate.models import RunResult

app = typer.Typer(add_completion=False, no_args_is_help=True, help="LLM regression detection & eval gating.")
golden_app = typer.Typer(no_args_is_help=True, help="Golden-set maintenance.")
calib_app = typer.Typer(no_args_is_help=True, help="Judge calibration against human labels.")
feedback_app = typer.Typer(no_args_is_help=True, help="Failure-feedback loop into the golden set.")
policy_app = typer.Typer(no_args_is_help=True, help="Gate-policy helpers (thresholds from real baselines).")
app.add_typer(golden_app, name="golden")
app.add_typer(calib_app, name="calibrate")
app.add_typer(feedback_app, name="feedback")
app.add_typer(policy_app, name="policy")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _n(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _fail(msg: str, code: int = 2) -> None:
    typer.secho(msg, fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


# ----------------------------------------------------------------------------- run


@app.command()
def run(
    target: Optional[str] = typer.Option(None, help="stub | claude_direct | http (default: config/models.yaml)"),
    model: Optional[str] = typer.Option(None, help="Override app_model"),
    effort: Optional[str] = typer.Option(None, help="Override effort"),
    prompt_version: Optional[str] = typer.Option(None, help="Override prompt version (default: manifest active)"),
    config_dir: Path = typer.Option(paths.CONFIG_DIR, help="Directory with models.yaml, judge.yaml, pricing.yaml"),
    models_config: Optional[Path] = typer.Option(None, help="System-under-test config (default: <config-dir>/models.yaml)"),
    prompts_dir: Path = typer.Option(paths.PROMPTS_DIR),
    golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden"),
    sample: Optional[int] = typer.Option(None, help="Deterministic stratified sample size"),
    slice_: list[str] = typer.Option([], "--slice", help="Only these categories (repeatable)"),
    ids: list[str] = typer.Option([], "--id", help="Only these case ids (repeatable)"),
    split: Optional[str] = typer.Option(None, help="dev | holdout"),
    repeats: int = typer.Option(1, min=1, max=10),
    concurrency: Optional[int] = typer.Option(None, min=1, max=64, help="Default depends on provider (ollama: 2)"),
    provider: Optional[str] = typer.Option(None, help="Override app provider: ollama | groq | gemini | anthropic | openai_compat"),
    judge: Optional[bool] = typer.Option(None, "--judge/--no-judge", help="Override judge.enabled"),
    judge_provider: Optional[str] = typer.Option(None, help="Override judge provider"),
    judge_model: Optional[str] = typer.Option(None, help="Override judge model"),
    judge_config: Optional[Path] = typer.Option(None, help="Judge config (default: <config-dir>/judge.yaml)"),
    judge_sample: Optional[int] = typer.Option(None, help="Judge only a fixed stratified subset of N cases"),
    judge_reasoning: Optional[str] = typer.Option(None, help="reasoning_effort for judges that support it (e.g. gpt-oss: low)"),
    judge_metric: list[str] = typer.Option([], help="Only these judge metrics (repeatable); default: judge.yaml list"),
    max_error_rate: float = typer.Option(0.03, help="Exit 2 if more than this share of cases errored (e.g. no API key / server down)"),
    inject: list[str] = typer.Option([], help="Stub regression injection, e.g. recall_drop:0.3 (repeatable)"),
    out: Path = typer.Option(paths.RESULTS_DIR / "run.json", help="Where to write results JSON"),
    cache: bool = typer.Option(True, "--cache/--no-cache", help="Reuse cached target outputs for identical config"),
    quiet: bool = typer.Option(False),
) -> None:
    """Run the golden set through the target and score it."""
    from evalgate.runner import RunOptions, run_eval
    from evalgate.targets.stub import parse_inject

    try:
        golden = load_golden(golden_dir)
    except GoldenSetError as e:
        _fail(f"golden set invalid: {e}")
    overrides = {"target": target, "app_model": model, "effort": effort, "prompt_version": prompt_version,
                 "provider": provider}
    cfg = load_run_config(models_config or config_dir / "models.yaml", prompts_dir, overrides=overrides)
    if inject:
        if cfg.target != "stub":
            _fail("--inject only works with --target stub")
        cfg.target_options = {**cfg.target_options, "inject": [parse_inject(s) for s in inject]}
    if cfg.target == "stub":
        cfg.app_model = "stub-oracle"
    judge_cfg = load_judge_config(judge_config or config_dir / "judge.yaml", enabled=judge)
    if judge_provider:
        judge_cfg.provider = judge_provider
    if judge_model:
        judge_cfg.model = judge_model
    if judge_sample:
        judge_cfg.judge_sample = judge_sample
    if judge_reasoning:
        judge_cfg.extra_body = {**judge_cfg.extra_body, "reasoning_effort": judge_reasoning}
    if judge_metric:
        judge_cfg.metrics = list(judge_metric)
    pricing = Pricing.load(config_dir / "pricing.yaml")

    cases = select_cases(golden.cases, sample=sample, slices=slice_ or None, ids=ids or None, split=split)
    if not cases:
        _fail("no cases selected")

    judge_fn = None
    if judge_cfg.enabled:
        from evalgate.metrics.llm_judge import build_judge_fn

        from evalgate.metrics.geval_rubrics import RUBRIC_VERSION

        judge_cfg.rubric_version = RUBRIC_VERSION
        judge_fn = build_judge_fn(judge_cfg, pricing)

    from evalgate.llm.providers import default_concurrency

    conc = concurrency or (8 if cfg.target == "stub" else default_concurrency(cfg.provider))
    opts = RunOptions(
        repeats=repeats, concurrency=conc,
        judge_concurrency=concurrency or default_concurrency(judge_cfg.provider),
        cache_dir=paths.CACHE_DIR if cache else None,
        schema_path=golden_dir / "schemas" / "review_output.schema.json",
        git_sha=os.environ.get("GITHUB_SHA") or _git("rev-parse", "HEAD"),
        branch=os.environ.get("GITHUB_HEAD_REF") or _git("rev-parse", "--abbrev-ref", "HEAD"),
        sampled=len(cases) < len(golden.cases), quiet=quiet,
        judge_metric_names=judge_cfg.metrics,
    )
    result = asyncio.run(run_eval(golden, cases, cfg, judge_cfg, pricing, opts, judge_fn=judge_fn))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    g = result.aggregate["global"]
    r = result.aggregate["rates"]
    typer.echo(f"run {result.meta.run_id}: {len(cases)} cases x {repeats} repeat(s) in {result.duration_s}s")
    typer.echo(f"  target={cfg.target} provider={cfg.provider} model={cfg.app_model} prompt={cfg.prompt_version} judge={'on' if judge_cfg.enabled else 'off'}")
    typer.echo(f"  schema_valid={r['schema_valid_rate']:.0%} refusals={r['refusal_rate']:.0%} truncations={r['truncation_rate']:.0%}")
    for k, v in g.items():
        typer.echo(f"  {k:<28} {v['mean']:.3f}  (n={v['n']})")
    typer.echo(f"  eval cost ${result.eval_cost_usd:.4f} -> {out}")
    err = r["error_rate"]
    if err > max_error_rate:
        first = next((c.reasons.get("status", "") for c in result.per_case.values() if c.status.value == "ERROR"), "")
        typer.secho(f"RUN FAILED: {err:.0%} of cases errored (limit {max_error_rate:.0%}). First error: {first}",
                    fg=typer.colors.RED, err=True)
        if cfg.provider == "ollama" and "Connection" in first:
            typer.secho(f"hint: is Ollama running? Start it with `ollama serve` and `ollama pull {cfg.app_model}`",
                        err=True)
        raise typer.Exit(2)


# ----------------------------------------------------------------------------- golden


@golden_app.command("validate")
def golden_validate(golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden")) -> None:
    """Schema + data-quality lint + manifest hash check."""
    try:
        cases = read_cases(golden_dir)
    except GoldenSetError as e:
        _fail(str(e))
    problems = lint_cases(cases)
    try:
        load_golden(golden_dir)
    except GoldenSetError as e:
        problems.append(str(e))
    if problems:
        for p in problems:
            typer.secho(f"  - {p}", fg=typer.colors.RED, err=True)
        _fail(f"{len(problems)} problem(s)", 1)
    m = build_manifest(golden_dir)
    typer.echo(f"golden v{m['version']}: {m['count']} cases OK  slices={m['slices']} splits={m['splits']}")


@golden_app.command("rehash")
def golden_rehash(
    golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden"),
    version: Optional[str] = typer.Option(None, help="Set a new SemVer version"),
) -> None:
    """Recompute manifest.json after editing cases (run `validate` first)."""
    problems = lint_cases(read_cases(golden_dir))
    if problems:
        for p in problems:
            typer.secho(f"  - {p}", fg=typer.colors.RED, err=True)
        _fail("fix lint problems before rehashing", 1)
    m = build_manifest(golden_dir, version)
    (golden_dir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"manifest updated: v{m['version']} {m['count']} cases sha256={m['sha256'][:12]}")


@golden_app.command("schema")
def golden_schema(golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden")) -> None:
    """Regenerate golden/schemas/case.schema.json from the pydantic model."""
    from evalgate.models import GoldenCase

    path = golden_dir / "schemas" / "case.schema.json"
    path.write_text(json.dumps(GoldenCase.model_json_schema(), indent=2) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


# ----------------------------------------------------------------------------- compare / gate


@app.command()
def compare(
    baseline: Path = typer.Option(paths.BASELINES_DIR / "main.json", help="Baseline results JSON"),
    candidate: Path = typer.Option(paths.RESULTS_DIR / "run.json", help="Candidate results JSON"),
    policy: Path = typer.Option(paths.CONFIG_DIR / "thresholds.yaml", help="Gating policy"),
    labels: str = typer.Option("", help="Comma-separated PR labels (e.g. eval:skip-cost-gate)"),
    out: Path = typer.Option(paths.RESULTS_DIR / "compare.json"),
    report: Path = typer.Option(paths.RESULTS_DIR / "report.md", help="Markdown PR comment output"),
) -> None:
    """Compare candidate vs baseline, write compare.json + report.md, exit 0 pass / 1 fail / 2 inconclusive."""
    from evalgate.compare import compare as do_compare
    from evalgate.config import read_yaml
    from evalgate.report.markdown import render

    comp = do_compare(_load_run(baseline), _load_run(candidate), read_yaml(policy),
                      {l.strip() for l in labels.split(",") if l.strip()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(comp.model_dump_json(indent=2), encoding="utf-8")
    md = render(comp)
    report.write_text(md, encoding="utf-8")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(md + "\n")
    color = {0: typer.colors.GREEN, 1: typer.colors.RED, 2: typer.colors.YELLOW}[comp.exit_code]
    typer.secho(f"verdict: {comp.verdict.value}  ({len(comp.flips)} flips, report -> {report})", fg=color)
    for m in comp.metric_checks:
        if m.status.value in ("FAIL", "WARN"):
            typer.echo(f"  {m.status.value:<5} {m.scope}/{m.metric}: {_n(m.baseline)} -> {_n(m.candidate)} {m.note}")
    for c in comp.hard_checks + comp.perf_checks:
        if c.status.value in ("FAIL", "WARN"):
            typer.echo(f"  {c.status.value:<5} {c.name}: {c.baseline} -> {c.candidate} ({c.limit}) {c.note}")
    for r in comp.incompatibilities + comp.inconclusive_reasons:
        typer.echo(f"  INCONCLUSIVE: {r}")
    raise typer.Exit(comp.exit_code)


@app.command("check-baseline")
def check_baseline(
    baseline: Path = typer.Option(paths.BASELINES_DIR / "main.json"),
    golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden"),
    config_dir: Path = typer.Option(paths.CONFIG_DIR),
    judge: Optional[bool] = typer.Option(None, "--judge/--no-judge"),
    judge_config: Optional[Path] = typer.Option(None),
    judge_provider: Optional[str] = typer.Option(None),
    judge_model: Optional[str] = typer.Option(None),
    judge_sample: Optional[int] = typer.Option(None),
    judge_reasoning: Optional[str] = typer.Option(None),
) -> None:
    """Exit 0 if the baseline is comparable with the current golden set + judge, 3 if a dual run is needed."""
    if not baseline.exists():
        typer.echo(f"no baseline at {baseline}: dual run needed")
        raise typer.Exit(3)
    base = _load_run(baseline)
    golden = load_golden(golden_dir)
    problems = []
    if base.meta.golden.sha256 != golden.sha256:
        problems.append(f"golden changed: baseline v{base.meta.golden.version} vs current v{golden.version}")
    jc = load_judge_config(judge_config or config_dir / "judge.yaml", enabled=judge)
    jc.provider = judge_provider or jc.provider
    jc.model = judge_model or jc.model
    jc.judge_sample = judge_sample or jc.judge_sample
    if judge_reasoning:
        jc.extra_body = {**jc.extra_body, "reasoning_effort": judge_reasoning}
    if jc.enabled:
        from evalgate.metrics.geval_rubrics import RUBRIC_VERSION

        jc.rubric_version = RUBRIC_VERSION
        bj = base.meta.judge
        if not bj.enabled:
            problems.append("baseline has no judge scores")
        else:
            for f in JUDGE_IDENTITY_FIELDS:
                if getattr(bj, f) != getattr(jc, f):
                    problems.append(f"judge {f}: {getattr(bj, f)} -> {getattr(jc, f)}")
    if problems:
        for p in problems:
            typer.echo(f"  - {p}")
        typer.echo("dual run needed")
        raise typer.Exit(3)
    typer.echo(f"baseline {base.meta.run_id} is comparable")


@app.command("promote-baseline")
def promote_baseline(
    run_file: Path = typer.Argument(..., help="A full (non-sampled) run to become the new baseline"),
    baseline: Path = typer.Option(paths.BASELINES_DIR / "main.json"),
    history: bool = typer.Option(True, help="Also snapshot to baselines/history/<sha>.json"),
    allow_sampled: bool = typer.Option(False, help="Allow a sampled run (CI profiles that always use the same sample)"),
    force: bool = typer.Option(False, help="Promote even if some cases errored"),
) -> None:
    """Install a run as the main-branch baseline."""
    run_ = _load_run(run_file)
    if run_.meta.sampled and not allow_sampled:
        _fail("refusing to promote a sampled run to baseline (use --allow-sampled for a fixed CI sample)")
    errors = run_.aggregate.get("rates", {}).get("error_rate", 0.0)
    if errors > 0 and not force:
        _fail(f"refusing to promote a run where {errors:.0%} of cases errored (use --force to override)")
    baseline.parent.mkdir(parents=True, exist_ok=True)
    text = run_.model_dump_json(indent=1)
    baseline.write_text(text, encoding="utf-8")
    if history:
        h = baseline.parent / "history" / f"{run_.meta.git_sha[:12] or run_.meta.run_id}.json"
        h.parent.mkdir(parents=True, exist_ok=True)
        h.write_text(text, encoding="utf-8")
    typer.echo(f"baseline <- {run_.meta.run_id} ({len(run_.per_case)} cases)")


# ----------------------------------------------------------------------------- calibration


@calib_app.command("sheet")
def calibrate_sheet(
    run_file: Path = typer.Option(paths.RESULTS_DIR / "run.json", "--run"),
    golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden"),
    sample: int = typer.Option(80, help="Cases to sample (stratified by category)"),
    metric: list[str] = typer.Option([], help="Metrics to label (default: all judge metrics in the run)"),
    out: Path = typer.Option(Path("calibration") / "to_label.jsonl"),
    cache_dir: Path = typer.Option(paths.CACHE_DIR, help="Output cache of the run (for the reviewed text)"),
) -> None:
    """Export a blind labelling sheet for human raters."""
    from evalgate.calibration import cached_outputs, make_sheet

    run_ = _load_run(run_file)
    metrics = metric or run_.meta.judge.metrics
    outputs = cached_outputs(run_, cache_dir)
    if not outputs:
        typer.secho(f"warning: no cached outputs under {cache_dir}; raters won't see the reviews", err=True)
    rows = make_sheet(run_, load_golden(golden_dir).by_id(), metrics, sample, outputs=outputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    typer.echo(f"wrote {len(rows)} items to label -> {out}  (fill human_score 0..1 and rater, save under calibration/human_labels/)")


@calib_app.command("report")
def calibrate_report(
    run_file: Path = typer.Option(paths.RESULTS_DIR / "run.json", "--run"),
    labels: Path = typer.Option(Path("calibration") / "human_labels"),
    policy: Path = typer.Option(paths.CONFIG_DIR / "thresholds.yaml"),
    out_dir: Path = typer.Option(Path("calibration") / "reports"),
) -> None:
    """Judge-vs-human agreement (Spearman, Cohen's kappa) and suggested thresholds."""
    from evalgate.calibration import calibrate, load_labels, render_report
    from evalgate.config import read_yaml

    run_ = _load_run(run_file)
    rows = load_labels(labels)
    if not rows:
        _fail(f"no labelled rows in {labels}")
    rep = calibrate(run_, rows, read_yaml(policy).get("case_pass", {}))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = run_.meta.run_id
    (out_dir / f"{stem}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = render_report(rep)
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
    typer.echo(md)


# ----------------------------------------------------------------------------- feedback loop


@feedback_app.command("collect")
def feedback_collect(
    run_file: Optional[Path] = typer.Option(None, "--run", help="Collect failing cases from an eval run"),
    production: Optional[Path] = typer.Option(None, help="JSONL of production reviews with negative feedback"),
    case: list[str] = typer.Option([], "--case", help="Specific case ids (with --run)"),
    golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden"),
    policy: Path = typer.Option(paths.CONFIG_DIR / "thresholds.yaml"),
) -> None:
    """Write golden-set candidates to golden/candidates/ for human triage."""
    from evalgate.config import read_yaml
    from evalgate.feedback.promote import collect_from_production, collect_from_run, write_candidates

    golden = load_golden(golden_dir)
    if run_file:
        rows = collect_from_run(_load_run(run_file), golden.by_id(), read_yaml(policy).get("case_pass", {}), case or None)
        tag = "eval-failures"
    elif production:
        prod = [json.loads(l) for l in production.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = collect_from_production(prod, golden.version)
        tag = "production"
    else:
        _fail("pass --run or --production")
    if not rows:
        typer.echo("nothing to collect")
        return
    path = write_candidates(rows, golden_dir / "candidates", tag)
    typer.echo(f"{len(rows)} candidate(s) -> {path}")


@feedback_app.command("accept")
def feedback_accept(
    candidates: Path = typer.Argument(..., help="Triaged candidates JSONL"),
    golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden"),
    keep_secrets: bool = typer.Option(False, help="Skip secret/PII scrubbing (only for synthetic test secrets)"),
) -> None:
    """Scrub, dedupe, lint and append triaged candidates; bumps the golden minor version."""
    from evalgate.feedback.promote import accept

    res = accept(candidates, golden_dir, keep_secrets=keep_secrets)
    typer.echo(f"accepted {len(res['accepted'])}: {', '.join(res['accepted']) or '-'}  (golden v{res['version']}, "
               f"{res['redactions']} redaction(s))")
    for s_ in res["skipped"]:
        typer.echo(f"  skipped {s_}")


# ----------------------------------------------------------------------------- policy


@policy_app.command("floors")
def policy_floors(
    baseline: Path = typer.Option(Path("baselines") / "gpu-full.json", help="A full, judged baseline run"),
    margin: float = typer.Option(0.10, help="Floor = baseline mean - max(margin, 2 x noise band)"),
    metric: list[str] = typer.Option([], help="Restrict to these metrics (default: judge metrics, not report-only)"),
    policy: Path = typer.Option(paths.CONFIG_DIR / "thresholds.yaml"),
    write: bool = typer.Option(False, help="Write the floors into thresholds.yaml (otherwise just print)"),
) -> None:
    """Suggest (or write) absolute floors for judge metrics from a real baseline."""
    from evalgate.policy import suggest_floors, write_floors

    run_ = _load_run(baseline)
    if run_.meta.sampled:
        typer.secho("warning: baseline is a sampled run; floors from a full run are more reliable", err=True)
    if not run_.meta.judge.enabled:
        _fail("baseline has no judge scores; run it with the judge enabled")
    sugg = suggest_floors(run_, margin, metric or None)
    if not sugg:
        _fail("no judge metrics found in the baseline")
    for name, v in sugg.items():
        typer.echo(f"  {name:<28} baseline {v['baseline']:.3f} (n={v['n']}, noise {v['noise_band']}) "
                   f"- margin {v['margin']:.2f} -> floor {v['floor']:.2f}")
    if write:
        changed = write_floors(policy, {k: v["floor"] for k, v in sugg.items()}, run_.meta.run_id)
        typer.echo(f"wrote floors for {len(changed)} metric(s) into {policy}: {', '.join(changed)}")


def _load_run(path: Path) -> RunResult:
    if not path.exists():
        _fail(f"no such results file: {path}")
    return RunResult.model_validate_json(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(app())
