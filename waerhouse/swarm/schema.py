"""Per-task JSON schemas and a tiny validator (no jsonschema dependency).

Supports: type (object, array, string, number, integer, boolean), properties, required, items, enum, maxLength,
maxItems, additionalProperties False. Enough for the worker results and the orchestrator's plan / review.
"""

from __future__ import annotations

import json
import re

MAX_TEXT = 20000
MAX_FILE = 60000

_FILE = {
    "type": "object",
    "properties": {"path": {"type": "string", "maxLength": 300}, "content": {"type": "string", "maxLength": MAX_FILE}},
    "required": ["path", "content"],
}

TASK_KINDS = ("summarize", "classify", "extract", "rewrite", "write_file", "write_test", "code")

SCHEMAS = {
    "summarize": {"type": "object", "properties": {"summary": {"type": "string", "maxLength": MAX_TEXT}},
                  "required": ["summary"]},
    "classify": {"type": "object", "properties": {"label": {"type": "string", "maxLength": 200},
                                                  "confidence": {"type": "number"}},
                 "required": ["label", "confidence"]},
    "extract": {"type": "object", "properties": {"items": {"type": "array", "maxItems": 500,
                                                           "items": {"type": "string", "maxLength": 2000}}},
                "required": ["items"]},
    "rewrite": {"type": "object", "properties": {"text": {"type": "string", "maxLength": MAX_TEXT}},
                "required": ["text"]},
    "write_file": {"type": "object", "properties": {"path": {"type": "string", "maxLength": 300},
                                                    "content": {"type": "string", "maxLength": MAX_FILE},
                                                    "summary": {"type": "string", "maxLength": 2000}},
                   "required": ["path", "content", "summary"]},
    "code": {"type": "object", "properties": {"files": {"type": "array", "maxItems": 4, "items": _FILE},
                                              "summary": {"type": "string", "maxLength": 2000}},
             "required": ["files", "summary"]},
}
SCHEMAS["write_test"] = SCHEMAS["write_file"]

TASK = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "maxLength": 60},
        "kind": {"type": "string", "enum": list(TASK_KINDS)},
        "instructions": {"type": "string", "maxLength": 4000},
        "inputs": {"type": "string", "maxLength": MAX_FILE},
        "files": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 300}},
        "tools": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 20}},
        "check": {"type": "string", "maxLength": 300},
        "network": {"type": "boolean"},
    },
    "required": ["id", "kind", "instructions"],
}
PLAN = {"type": "object", "properties": {"tasks": {"type": "array", "maxItems": 64, "items": TASK}},
        "required": ["tasks"]}
REVIEW = {
    "type": "object",
    "properties": {
        "accept": {"type": "array", "items": {"type": "string"}},
        "redo": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "instructions": {"type": "string", "maxLength": 4000}}, "required": ["id"]}},
        "done": {"type": "boolean"},
        "next_tasks": {"type": "array", "maxItems": 32, "items": TASK},
    },
    "required": ["accept", "done"],
}

_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool,
}


def validate(value, schema: dict, path: str = "$") -> list[str]:
    """A list of plain problems ('' list = valid)."""
    errors: list[str] = []
    kind = schema.get("type")
    if kind == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif kind == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind in _TYPES:
        ok = isinstance(value, _TYPES[kind])
    else:
        ok = True
    if not ok:
        return [f"{path} should be {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} should be one of {', '.join(map(str, schema['enum']))}")
    if kind == "string" and schema.get("maxLength") is not None and len(value) > int(schema["maxLength"]):
        errors.append(f"{path} is longer than {schema['maxLength']} characters")
    if kind == "array":
        if schema.get("maxItems") is not None and len(value) > int(schema["maxItems"]):
            errors.append(f"{path} has more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    if kind == "object":
        for key in schema.get("required") or []:
            if key not in value:
                errors.append(f"{path}.{key} is missing")
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                errors.extend(validate(value[key], sub, f"{path}.{key}"))
    return errors


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json(text: str):
    """The JSON object in a model reply (a ```json fence is allowed). Raises ValueError."""
    raw = _FENCE.sub("", str(text or "").strip())
    try:
        return json.loads(raw)
    except ValueError:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start:end + 1])
        raise


def parse_valid(text: str, schema: dict):
    """(value, errors). errors is non-empty when the reply is not JSON or does not match the schema."""
    try:
        value = parse_json(text)
    except ValueError:
        return None, ["the reply was not valid JSON"]
    problems = validate(value, schema)
    return (value if not problems else None), problems
