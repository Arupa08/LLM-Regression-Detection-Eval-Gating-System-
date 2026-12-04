"""Offline stand-in for the Anthropic client, so the judge/target wiring is testable for free.

`messages.parse(output_format=Model)` returns an instance of Model filled with plausible
values derived from its JSON schema; `messages.create` returns text (or JSON when the
request asks for a json_schema format).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any


def _fill(schema: dict, defs: dict) -> Any:
    if "$ref" in schema:
        return _fill(defs[schema["$ref"].split("/")[-1]], defs)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"] or schema[key]
            return _fill(options[0], defs)
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    t = schema.get("type")
    if t == "object":
        return {k: _fill(v, defs) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return [_fill(schema.get("items", {"type": "string"}), defs)]
    if t == "string":
        return "yes"
    if t == "integer":
        return 8
    if t == "number":
        return 0.8
    if t == "boolean":
        return True
    return None


def _usage(inp=1200, out=300):
    return SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=0, cache_creation_input_tokens=0)


def _message(text: str, model: str, stop_reason: str = "end_turn", parsed=None):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], usage=_usage(), stop_reason=stop_reason,
        model=model, stop_details=None, parsed_output=parsed,
    )


REVIEW = {"summary": "Found an issue.", "verdict": "request_changes", "findings": []}


class _Messages:
    def __init__(self, log: list):
        self.log = log

    def _create(self, **kw):
        self.log.append(kw)
        fmt = (kw.get("output_config") or {}).get("format")
        if fmt and fmt.get("type") == "json_schema":
            return _message(json.dumps(REVIEW), kw["model"])
        return _message("A plain-text judge answer.", kw["model"])

    def _parse(self, **kw):
        self.log.append(kw)
        model_cls = kw.pop("output_format")
        schema = model_cls.model_json_schema()
        data = _fill(schema, schema.get("$defs", {}))
        inst = model_cls.model_validate(data)
        return _message(inst.model_dump_json(), kw["model"], parsed=inst)


class FakeSync:
    def __init__(self):
        self.log: list = []
        m = _Messages(self.log)
        self.messages = SimpleNamespace(create=m._create, parse=m._parse)


class FakeAsync:
    def __init__(self):
        self.log: list = []
        m = _Messages(self.log)

        async def create(**kw):
            return m._create(**kw)

        async def parse(**kw):
            return m._parse(**kw)

        self.messages = SimpleNamespace(create=create, parse=parse)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


# ----------------------------------------------------------------------------- OpenAI-compatible (Ollama)


class _Completions:
    def __init__(self, log: list):
        self.log = log

    def _create(self, **kw):
        self.log.append(kw)
        rf = kw.get("response_format") or {}
        if rf.get("type") == "json_schema":
            js = rf["json_schema"]
            content = json.dumps(REVIEW) if js["name"] == "code_review" else json.dumps(
                _fill(js["schema"], js["schema"].get("$defs", {})))
        else:
            content = "A plain-text judge answer."
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, refusal=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=900, completion_tokens=200), model=kw["model"],
        )


class FakeOpenAISync:
    def __init__(self):
        self.log: list = []
        c = _Completions(self.log)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=c._create))


class FakeOpenAIAsync:
    def __init__(self):
        self.log: list = []
        c = _Completions(self.log)

        async def create(**kw):
            return c._create(**kw)

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
