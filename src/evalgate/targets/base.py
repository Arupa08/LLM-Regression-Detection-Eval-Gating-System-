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
    if config.target == "claude_direct":
        from evalgate.targets.claude_direct import ClaudeDirectTarget

        return ClaudeDirectTarget()
    if config.target == "http":
        from evalgate.targets.http import HttpTarget

        return HttpTarget()
    raise ValueError(f"unknown target {config.target!r} (expected stub | claude_direct | http)")
