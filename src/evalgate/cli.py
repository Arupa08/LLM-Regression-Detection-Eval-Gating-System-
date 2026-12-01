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
from evalgate.models import RunResult

app = typer.Typer(add_completion=False, no_args_is_help=True, help="LLM regression detection & eval gating.")
golden_app = typer.Typer(no_args_is_help=True, help="Golden-set maintenance.")
app.add_typer(golden_app, name="golden")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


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
    prompts_dir: Path = typer.Option(paths.PROMPTS_DIR),
    golden_dir: Path = typer.Option(paths.GOLDEN_DIR, "--golden"),
    sample: Optional[int] = typer.Option(None, help="Deterministic stratified sample size"),
    slice_: list[str] = typer.Option([], "--slice", help="Only these categories (repeatable)"),
    ids: list[str] = typer.Option([], "--id", help="Only these case ids (repeatable)"),
    split: Optional[str] = typer.Option(None, help="dev | holdout"),
    repeats: int = typer.Option(1, min=1, max=10),
    concurrency: int = typer.Option(8, min=1, max=64),
    judge: Optional[bool] = typer.Option(None, "--judge/--no-judge", help="Override judge.enabled"),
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
    overrides = {"target": target, "app_model": model, "effort": effort, "prompt_version": prompt_version}
    cfg = load_run_config(config_dir / "models.yaml", prompts_dir, overrides=overrides)
    if inject:
        if cfg.target != "stub":
            _fail("--inject only works with --target stub")
        cfg.target_options = {**cfg.target_options, "inject": [parse_inject(s) for s in inject]}
    if cfg.target == "stub":
        cfg.app_model = "stub-oracle"
    judge_cfg = load_judge_config(config_dir / "judge.yaml", enabled=judge)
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

    opts = RunOptions(
        repeats=repeats, concurrency=concurrency,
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
    typer.echo(f"  target={cfg.target} model={cfg.app_model} prompt={cfg.prompt_version} judge={'on' if judge_cfg.enabled else 'off'}")
    typer.echo(f"  schema_valid={r['schema_valid_rate']:.0%} refusals={r['refusal_rate']:.0%} truncations={r['truncation_rate']:.0%}")
    for k, v in g.items():
        typer.echo(f"  {k:<28} {v['mean']:.3f}  (n={v['n']})")
    typer.echo(f"  eval cost ${result.eval_cost_usd:.4f} -> {out}")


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


def _load_run(path: Path) -> RunResult:
    if not path.exists():
        _fail(f"no such results file: {path}")
    return RunResult.model_validate_json(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(app())
