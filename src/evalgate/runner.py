"""Run the golden set through a Target, score it, and produce a RunResult."""

from __future__ import annotations

import asyncio
import hashlib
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
    cache_dir: Path | None = None
    schema_path: Path = Path("golden/schemas/review_output.schema.json")
    git_sha: str = ""
    branch: str = ""
    sampled: bool = False
    quiet: bool = False
    judge_metric_names: list[str] = field(default_factory=list)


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
    sem = asyncio.Semaphore(opts.concurrency)
    started = time.monotonic()
    done = 0
    total = len(cases) * opts.repeats

    async def one(case: GoldenCase, rep: int) -> CaseResult:
        nonlocal done
        async with sem:
            out = cache.get(case.id, rep)
            if out is None:
                try:
                    out = await target.run(case, config, rep)
                except Exception as e:  # noqa: BLE001 - any target failure is a scored outcome
                    out = TargetOutput(raw_text="", latency_ms=0.0, model=config.app_model,
                                       error=f"{type(e).__name__}: {e}")
                cache.put(case.id, rep, out)
            status, metrics, reasons = deterministic.compute(case, out, opts.schema_path)
            judge_cost = 0.0
            if judge.enabled and judge_fn is not None:
                if status is CaseStatus.OK:
                    jm, jr, judge_cost = await judge_fn(case, out)
                    metrics.update(jm)
                    reasons.update(jr)
                else:
                    # A broken output gets the worst judge score so failures can't hide in averages.
                    for name in opts.judge_metric_names:
                        metrics[name] = _worst(name)
            cost = pricing.cost(out.model, input_tokens=out.input_tokens, output_tokens=out.output_tokens,
                                cache_read=out.cache_read_tokens, cache_write=out.cache_creation_tokens)
            done += 1
            if not opts.quiet:
                print(f"\r[{done}/{total}] {case.id} r{rep} {status.value:<12}", end="", file=sys.stderr, flush=True)
            return CaseResult(
                case_id=case.id, category=case.category, tags=case.tags, split=case.split,
                status=status, metrics=metrics, reasons=reasons, latency_ms=out.latency_ms,
                input_tokens=out.input_tokens, output_tokens=out.output_tokens, cost_usd=cost,
                judge_cost_usd=judge_cost, served_model=out.model,
                output_sha256=hashlib.sha256(out.raw_text.encode()).hexdigest()[:16],
            )

    tasks = [one(c, r) for c in cases for r in range(opts.repeats)]
    flat = await asyncio.gather(*tasks)
    if not opts.quiet:
        print(file=sys.stderr)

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
