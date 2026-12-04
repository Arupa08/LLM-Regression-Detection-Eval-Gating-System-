"""LLM-as-judge scoring with DeepEval metrics running on a pinned Claude judge."""

from __future__ import annotations

import asyncio
import os
import warnings
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_IN", "NO")

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase  # noqa: E402

from evalgate.config import Pricing  # noqa: E402
from evalgate.llm.deepeval_judge import ClaudeJudge  # noqa: E402
from evalgate.metrics.geval_rubrics import RUBRICS, applies  # noqa: E402
from evalgate.models import GoldenCase, JudgeConfig, TargetOutput  # noqa: E402

SIMPLE_METRICS = {"faithfulness", "answer_relevancy", "hallucination"}


# ----------------------------------------------------------------------------- rendering


def render_input(case: GoldenCase) -> str:
    return (
        f"Pull request description: {case.input.pr_description or '(none)'}\n"
        f"Language: {case.input.language}\n\n"
        f"Diff under review:\n{case.input.diff if case.input.diff.strip() else '(empty diff)'}"
    )


def render_review(review: dict[str, Any]) -> str:
    lines = [f"Verdict: {review.get('verdict')}", f"Summary: {review.get('summary', '')}"]
    findings = review.get("findings") or []
    if not findings:
        lines.append("Findings: none")
    else:
        lines.append("Findings:")
        for i, f in enumerate(findings, 1):
            fix = f" Suggested fix: {f['suggested_fix']}" if f.get("suggested_fix") else ""
            lines.append(
                f"{i}. [{f.get('severity')}/{f.get('type')}] {f.get('file')}:{f.get('line')} - "
                f"{f.get('title')}: {f.get('explanation')}{fix}"
            )
    return "\n".join(lines)


def render_expected(case: GoldenCase) -> str:
    e = case.expected
    parts: list[str] = []
    if e.is_clean or not e.must_find:
        parts.append("The diff is clean: a correct review reports no medium or high severity issues.")
    else:
        parts.append("A correct review must find these issues:")
        for f in e.must_find:
            lo, hi = f.line_range
            loc = f"{f.file}:{lo}" + (f"-{hi}" if hi != lo else "")
            parts.append(f"- [{f.severity}/{f.type}] {loc} - {f.description}")
    if e.must_not_flag:
        parts.append("Must NOT flag: " + "; ".join(e.must_not_flag))
    if e.reference_review:
        parts.append(f"Reference review: {e.reference_review}")
    return "\n".join(parts)


def context_docs(case: GoldenCase) -> list[str]:
    docs = [f"Diff:\n{case.input.diff if case.input.diff.strip() else '(empty diff)'}"]
    docs += [f"File {f.path}:\n{f.content}" for f in case.input.context_files]
    return docs


def build_test_case(case: GoldenCase, output: TargetOutput) -> LLMTestCase:
    ctx = context_docs(case)
    return LLMTestCase(
        input=render_input(case),
        actual_output=render_review(output.parsed or {}),
        expected_output=render_expected(case),
        context=ctx,
        retrieval_context=ctx,
    )


# ----------------------------------------------------------------------------- metrics


def build_metrics(names: list[str], category: str, simple: ClaudeJudge, rubric: ClaudeJudge) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for name in names:
        if name == "faithfulness":
            metrics[name] = FaithfulnessMetric(model=simple, include_reason=True, async_mode=True)
        elif name == "answer_relevancy":
            metrics[name] = AnswerRelevancyMetric(model=simple, include_reason=True, async_mode=True)
        elif name == "hallucination":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)  # direction-change notice; handled in measure()
                metrics[name] = HallucinationMetric(model=simple, include_reason=True, async_mode=True)
        elif name in RUBRICS:
            if not applies(name, category):
                continue
            r = RUBRICS[name]
            metrics[name] = GEval(name=r.name, evaluation_steps=list(r.steps), evaluation_params=list(r.params),
                                  model=rubric, async_mode=True)
        else:
            raise ValueError(f"unknown judge metric {name!r}")
    return metrics


def make_judges(cfg: JudgeConfig, pricing: Pricing):
    """(simple-metric judge, rubric judge). Effort only differs for the Anthropic provider."""
    if cfg.provider == "anthropic":
        return (ClaudeJudge(cfg.model, effort=cfg.effort_simple, pricing=pricing),
                ClaudeJudge(cfg.model, effort=cfg.effort_rubric, pricing=pricing))
    from evalgate.llm.openai_judge import OpenAICompatJudge

    j = OpenAICompatJudge(cfg.model, cfg, pricing)
    return j, j


def build_judge_fn(cfg: JudgeConfig, pricing: Pricing):
    async def judge_case(case: GoldenCase, output: TargetOutput):
        simple, rubric = make_judges(cfg, pricing)
        metrics = build_metrics(cfg.metrics, case.category, simple, rubric)
        tc = build_test_case(case, output)

        async def measure(name: str, metric: Any):
            await metric.a_measure(tc, _show_indicator=False)
            score = float(metric.score)
            if name == "hallucination":
                # deepeval>=4 scores HallucinationMetric as 1 = no hallucination. We report the
                # hallucination *rate* (lower is better) to match thresholds.yaml and the PR comment.
                score = 1.0 - score
            return name, score, (metric.reason or "")

        results = await asyncio.gather(*(measure(n, m) for n, m in metrics.items()), return_exceptions=True)
        scores: dict[str, float | None] = {}
        reasons: dict[str, str] = {}
        for name, res in zip(metrics, results):
            if isinstance(res, BaseException):
                scores[name] = None  # judge error: excluded from averages, counted in judge_error_pct
                reasons[name] = f"JUDGE_ERROR {type(res).__name__}: {str(res)[:200]}"
            else:
                _, score, reason = res
                scores[name] = round(score, 4)
                if reason:
                    reasons[name] = reason[:500]
        return scores, reasons, simple.cost_usd + (rubric.cost_usd if rubric is not simple else 0.0)

    return judge_case
