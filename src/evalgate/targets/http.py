"""Target that calls a deployed Code Review Assistant over HTTP (Phase B integration).

Contract — POST {url} with JSON:
    {"case_id", "diff", "language", "pr_description", "context_files": [{"path","content"}]}
Response JSON:
    {"review": {...review_output.schema.json...},
     "model": "claude-opus-5-5",                       # optional, served model
     "usage": {"input_tokens": 0, "output_tokens": 0},  # optional
     "stop_reason": "end_turn"}                         # optional
Configure in config/models.yaml:
    target: http
    target_options: {url: "https://preview.example.com/review", timeout_s: 120}
The optional bearer token is read from env EVALGATE_TARGET_TOKEN (never from config).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.request

from evalgate.models import GoldenCase, RunConfig, TargetOutput


class HttpTarget:
    name = "http"

    async def run(self, case: GoldenCase, config: RunConfig, repeat: int = 0) -> TargetOutput:
        url = config.target_options.get("url")
        if not url:
            raise ValueError("http target needs target_options.url")
        timeout = float(config.target_options.get("timeout_s", 120))
        body = json.dumps({
            "case_id": case.id,
            "diff": case.input.diff,
            "language": case.input.language,
            "pr_description": case.input.pr_description,
            "context_files": [f.model_dump() for f in case.input.context_files],
        }).encode()
        headers = {"Content-Type": "application/json"}
        if token := os.environ.get("EVALGATE_TARGET_TOKEN"):
            headers["Authorization"] = f"Bearer {token}"

        def call() -> tuple[dict, float]:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL comes from repo config
                data = json.loads(resp.read())
            return data, (time.perf_counter() - t0) * 1000

        data, latency = await asyncio.to_thread(call)
        review = data.get("review")
        usage = data.get("usage") or {}
        return TargetOutput(
            raw_text=json.dumps(review) if review is not None else "",
            parsed=review if isinstance(review, dict) else None,
            latency_ms=round(latency, 1),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            stop_reason=data.get("stop_reason", "end_turn"),
            model=data.get("model", config.app_model),
            refusal_category=data.get("refusal_category"),
        )
