"""Run the golden set through a Target, score it, and produce a RunResult."""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from evalgate.aggregate import aggregate
from evalgate.config import Pricing
from evalgate.golden.loader import GoldenSet
from evalgate.metrics import deterministic
from evalgate.models import (
    CaseResult,
    CaseStatus,
    GoldenCase,
    JudgeConfig,
    RunConfig,
    RunMeta,
    RunResult,
    TargetOutput,
)
from evalgate.targets.base import Target, get_target

# judge_fn(case, output) -> (metrics, reasons, judge_cost_usd)
JudgeFn = Callable[[GoldenCase, TargetOutput], Awaitable[tuple[dict[str, float | None], dict[str, str], float]]]

LOWER_IS_BETTER = {"hallucination"}


@dataclass
class RunOptions:
    repeats: int = 1
    concurrency: int = 8
    judge_concurrency: int | None = None
    cache_dir: Path | None = None
    schema_path: Path = Path("golden/schemas/review_output.schema.json")
    git_sha: str = ""
    branch: str = ""
    sampled: bool = False
    quiet: bool = False
    judge_metric_names: list[str] = field(default_factory=list)


class JudgeCache:
    """Judge verdicts keyed by (judge identity, case, exact output text).

    The judge is the rate-limited, paid part of a run. A PR that doesn't change a case's
    output (same prompt/model, deterministic decoding) reuses the verdict instead of
    re-asking the judge. Verdicts with judge errors are never cached.
    """

    def __init__(self, root: Path | None, judge: JudgeConfig):
        from importlib.metadata import version

        from evalgate.metrics.geval_rubrics import RUBRICS

        identity = {
            "judge": judge.model_dump(mode="json"),
            # rubric wording and deepeval's own prompt templates change verdicts even when
            # nobody bumps rubric_version, so they are part of the key
            "rubrics": {k: [r.name, list(r.steps), [str(x) for x in r.params], list(r.only_categories)]
                        for k, r in sorted(RUBRICS.items())},
            "deepeval": version("deepeval"),
        }
        fp = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        self.dir = root / "judge" / fp if root else None
        self.hits = 0

    def _path(self, case: GoldenCase, out: TargetOutput) -> Path:
        assert self.dir is not None
        # the case content (diff + expected labels) is in the key: relabelling a case invalidates its verdicts
        key = json.dumps(case.model_dump(mode="json"), sort_keys=True) + "\x00" + out.raw_text
        return self.dir / f"{case.id}__{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"

    def get(self, case: GoldenCase, out: TargetOutput):
        if self.dir is None:
            return None
        p = self._path(case, out)
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        self.hits += 1
        return d["scores"], d["reasons"], 0.0

    def put(self, case: GoldenCase, out: TargetOutput, scores: dict, reasons: dict) -> None:
        if self.dir is None or any(v is None for v in scores.values()):
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path(case, out).write_text(json.dumps({"scores": scores, "reasons": reasons}), encoding="utf-8")


class OutputCache:
    def __init__(self, root: Path | None, fingerprint: str):
        self.dir = root / "outputs" / fingerprint if root else None

    def _path(self, case_id: str, repeat: int) -> Path:
        assert self.dir is not None
        return self.dir / f"{case_id}__r{repeat}.json"

    def get(self, case_id: str, repeat: int) -> TargetOutput | None:
        if self.dir is None:
            return None
        p = self._path(case_id, repeat)
        return TargetOutput.model_validate_json(p.read_text()) if p.exists() else None

    def put(self, case_id: str, repeat: int, out: TargetOutput) -> None:
        if self.dir is None or out.error:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path(case_id, repeat).write_text(out.model_dump_json())


def _judge_metric_applies(name: str, category: str) -> bool:
    from evalgate.metrics.geval_rubrics import RUBRICS, applies

    return applies(name, category) if name in RUBRICS else True


def _worst(metric: str) -> float:
    return 1.0 if metric in LOWER_IS_BETTER else 0.0


def _merge_repeats(case: GoldenCase, reps: list[CaseResult]) -> CaseResult:
    if len(reps) == 1:
        r = reps[0]
        r.repeat_metrics = [dict(r.metrics)]
        return r
    keys = sorted({k for r in reps for k in r.metrics})
    merged: dict[str, float | None] = {}
    for k in keys:
        vals = [r.metrics.get(k) for r in reps if r.metrics.get(k) is not None]
        merged[k] = statistics.median(vals) if vals else None
    ok = sum(r.status is CaseStatus.OK for r in reps)
    if ok * 2 >= len(reps):
        status = CaseStatus.OK
    else:
        status = Counter(r.status for r in reps if r.status is not CaseStatus.OK).most_common(1)[0][0]
    first = reps[0]
    return CaseResult(
        case_id=case.id, category=case.category, tags=case.tags, split=case.split, status=status,
        metrics=merged, reasons=first.reasons,
        latency_ms=statistics.median(r.latency_ms for r in reps),
        input_tokens=round(statistics.mean(r.input_tokens for r in reps)),
        output_tokens=round(statistics.mean(r.output_tokens for r in reps)),
        cost_usd=statistics.mean(r.cost_usd for r in reps),
        judge_cost_usd=sum(r.judge_cost_usd for r in reps),
        served_model=first.served_model, output_sha256=first.output_sha256,
        format_retries=statistics.mean(r.format_retries for r in reps),
        repeats=len(reps), repeat_metrics=[dict(r.metrics) for r in reps],
    )


async def run_eval(
    golden: GoldenSet,
    cases: list[GoldenCase],
    config: RunConfig,
    judge: JudgeConfig,
    pricing: Pricing,
    opts: RunOptions,
    *,
    target: Target | None = None,
    judge_fn: JudgeFn | None = None,
) -> RunResult:
    target = target or get_target(config)
    fingerprint = config.fingerprint()
    cache = OutputCache(opts.cache_dir, fingerprint)
    jcache = JudgeCache(opts.cache_dir, judge)
    started = time.monotonic()
    total = len(cases) * opts.repeats
    progress = {"n": 0}

    def tick(label: str, case_id: str, rep: int, note: str) -> None:
        progress["n"] += 1
        if not opts.quiet:
            print(f"\r[{label} {progress['n']}/{total}] {case_id} r{rep} {note:<12}", end="", file=sys.stderr, flush=True)

    # Pass 1: run the system under test for every case (cached by config fingerprint).
    # Doing all app calls before any judge calls keeps one model loaded at a time, which
    # matters on a single local GPU (Ollama would otherwise swap app/judge models per case).
    app_sem = asyncio.Semaphore(opts.concurrency)

    async def get_output(case: GoldenCase, rep: int) -> TargetOutput:
        async with app_sem:
            out = cache.get(case.id, rep)
            if out is None:
                try:
                    out = await target.run(case, config, rep)
                except Exception as e:  # noqa: BLE001 - any target failure is a scored outcome
                    out = TargetOutput(raw_text="", latency_ms=0.0, model=config.app_model,
                                       error=f"{type(e).__name__}: {e}"[:500])
                cache.put(case.id, rep, out)
            tick("app", case.id, rep, "error" if out.error else "ok")
            return out

    pairs = [(c, r) for c in cases for r in range(opts.repeats)]
    outputs = await asyncio.gather(*(get_output(c, r) for c, r in pairs))

    # Pass 2: deterministic checks + LLM judge (optionally on a fixed stratified subset, so a
    # rate-limited judge scores the SAME cases in the baseline and in every PR run).
    judged_ids: set[str] | None = None
    if judge.enabled and judge.judge_sample:
        from evalgate.golden.loader import select_cases

        judged_ids = {c.id for c in select_cases(cases, sample=judge.judge_sample, seed=1)}
    progress["n"] = 0
    judge_sem = asyncio.Semaphore(opts.judge_concurrency or opts.concurrency)

    async def score(case: GoldenCase, rep: int, out: TargetOutput) -> CaseResult:
        async with judge_sem:
            status, metrics, reasons = deterministic.compute(case, out, opts.schema_path)
            judge_cost = 0.0
            if judge.enabled and judge_fn is not None and (judged_ids is None or case.id in judged_ids):
                if status is CaseStatus.OK:
                    hit = jcache.get(case, out)
                    if hit is None:
                        jm, jr, judge_cost = await judge_fn(case, out)
                        jcache.put(case, out, jm, jr)
                    else:
                        jm, jr, judge_cost = hit
                    metrics.update(jm)
                    reasons.update(jr)
                else:
                    # A broken output gets the worst judge score so failures can't hide in averages.
                    for name in opts.judge_metric_names:
                        if _judge_metric_applies(name, case.category):
                            metrics[name] = _worst(name)
            cost = pricing.cost(out.model, input_tokens=out.input_tokens, output_tokens=out.output_tokens,
                                cache_read=out.cache_read_tokens, cache_write=out.cache_creation_tokens)
            tick("score", case.id, rep, status.value)
            return CaseResult(
                case_id=case.id, category=case.category, tags=case.tags, split=case.split,
                status=status, metrics=metrics, reasons=reasons, latency_ms=out.latency_ms,
                input_tokens=out.input_tokens, output_tokens=out.output_tokens, cost_usd=cost,
                judge_cost_usd=judge_cost, served_model=out.model, format_retries=out.format_retries,
                output_sha256=hashlib.sha256(out.raw_text.encode()).hexdigest()[:16],
            )

    flat = await asyncio.gather(*(score(c, r, o) for (c, r), o in zip(pairs, outputs)))
    if not opts.quiet:
        print(file=sys.stderr)
    if jcache.hits:
        print(f"judge cache: reused {jcache.hits} verdict(s) for unchanged outputs", file=sys.stderr)

    per_case: dict[str, CaseResult] = {}
    for i, case in enumerate(cases):
        reps = list(flat[i * opts.repeats:(i + 1) * opts.repeats])
        per_case[case.id] = _merge_repeats(case, reps)

    now = datetime.now(timezone.utc)
    meta = RunMeta(
        run_id=f"{now.strftime('%Y-%m-%dT%H-%M-%SZ')}_{opts.git_sha[:7] or fingerprint[:7]}",
        created_at=now.isoformat(), git_sha=opts.git_sha, branch=opts.branch,
        golden=golden.ref(), config=config, judge=judge, repeats=opts.repeats, sampled=opts.sampled,
    )
    result = RunResult(meta=meta, per_case=per_case, duration_s=round(time.monotonic() - started, 2))
    result.aggregate = aggregate(result)
    result.eval_cost_usd = round(sum(c.cost_usd * c.repeats + c.judge_cost_usd for c in per_case.values()), 4)
    return result
