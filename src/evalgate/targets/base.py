"""Target = the system under test. Anything that turns a GoldenCase into a review."""

from __future__ import annotations

from typing import Protocol

from evalgate.models import GoldenCase, RunConfig, TargetOutput


class Target(Protocol):
    name: str

    async def run(self, case: GoldenCase, config: RunConfig, repeat: int = 0) -> TargetOutput: ...


def get_target(config: RunConfig) -> Target:
    if config.target == "stub":
        from evalgate.targets.stub import StubTarget

        return StubTarget()
    if config.target in ("llm_direct", "claude_direct"):  # claude_direct kept as an alias
        from evalgate.targets.llm_direct import LLMDirectTarget

        return LLMDirectTarget()
    if config.target == "http":
        from evalgate.targets.http import HttpTarget

        return HttpTarget()
    raise ValueError(f"unknown target {config.target!r} (expected stub | llm_direct | http)")
