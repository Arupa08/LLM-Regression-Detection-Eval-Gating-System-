"""`cra` command line: review a PR diff, harvest 👎 feedback."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import typer

from evalgate.config import load_run_config
from evalgate.llm.providers import default_concurrency
from evalgate.targets.llm_direct import LLMDirectTarget

app = typer.Typer(add_completion=False, help="Code Review Assistant (prompt + model gated by evalgate)")


@app.command("review")
def review_cmd(
    diff: Path = typer.Option(..., help="Unified diff of the PR (git diff base...head)"),
    models: Path = typer.Option(Path("config/models.yaml"), help="Model config (use the default branch's copy)"),
    prompts: Path = typer.Option(Path("prompts"), help="Prompt directory (use the default branch's copy)"),
    schema: Path = typer.Option(Path("golden/schemas/review_output.schema.json")),
    pr_description: str = typer.Option("", help="PR title + body"),
    max_files: int = typer.Option(8, help="Review at most this many files (largest diffs are skipped first)"),
    max_lines: int = typer.Option(400, help="Skip files with more changed lines than this"),
    out: Path = typer.Option(Path("results/assistant/review.json")),
    repo: Optional[str] = typer.Option(None, help="owner/name: post the review to this repo"),
    pr: Optional[int] = typer.Option(None, help="PR number to post to"),
    commit: Optional[str] = typer.Option(None, help="Head commit SHA the review is anchored to"),
    concurrency: Optional[int] = typer.Option(None, help="Parallel model calls (default: 1 for ollama, else provider default)"),
    time_budget: Optional[float] = typer.Option(None, help="Minutes for all model calls; unfinished files are reported, "
                                                           "and the review is still posted"),
) -> None:
    """Review a diff with the gated prompt/model; with --repo/--pr/--commit, post it as a PR review."""
    from code_review_assistant.review import review, split_diff

    files, skipped = split_diff(diff.read_text(encoding="utf-8", errors="replace"), max_lines=max_lines)
    if len(files) > max_files:
        files.sort(key=lambda f: f.changed_lines)
        skipped += [f"{f.path}: over the {max_files}-file limit" for f in files[max_files:]]
        files = files[:max_files]
    config = load_run_config(models, prompts)
    target = LLMDirectTarget(prompts_dir=prompts, schema_path=schema)
    res = asyncio.run(review(files, config, target, pr_description=pr_description,
                             concurrency=concurrency or (1 if config.provider == "ollama" else default_concurrency(config.provider)),
                             budget_s=time_budget * 60 if time_budget else None))
    res.skipped = skipped
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(res), indent=1, default=str), encoding="utf-8")
    typer.echo(f"reviewed {len(files)} file(s) with {res.prompt} on {res.model}: {len(res.findings)} finding(s), "
               f"{len(res.errors)} error(s) -> {out}")
    if repo and pr and commit:
        from code_review_assistant.github import GitHub, post_review

        if not files:
            typer.echo("nothing reviewable in this PR; not posting")
            return
        typer.echo(f"posted: {post_review(GitHub(), repo, pr, commit, res)}")


@app.command("harvest")
def harvest_cmd(
    repo: str = typer.Option(..., help="owner/name"),
    out: Path = typer.Option(Path("results/assistant/production_feedback.jsonl")),
    candidates_dir: list[Path] = typer.Option([Path("golden/candidates")],
                                              help="Skip comments already collected here (repeatable)"),
) -> None:
    """Collect 👎-reacted assistant comments as production rows (feed to `evalgate feedback collect`)."""
    from code_review_assistant.github import GitHub
    from code_review_assistant.harvest import harvest

    rows, stats = harvest(GitHub(), repo, *candidates_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    n = stats["assistant_comments"]
    rated = stats["thumbs_up"] + stats["thumbs_down"]
    helpful = f"{stats['thumbs_up'] / rated:.0%}" if rated else "n/a"
    typer.echo(f"assistant comments: {n} · rated: {rated} · 👍 {stats['thumbs_up']} · 👎 {stats['thumbs_down']} "
               f"· helpful rate: {helpful}")
    typer.echo(f"new 👎 rows: {len(rows)} -> {out}")


if __name__ == "__main__":
    app()
