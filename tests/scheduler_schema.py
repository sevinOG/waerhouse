"""Minimal JSON Schema checker for docs/scheduler_protocol_v1.json.

Uses a fixture copy of the published schema so this PR can target main
before the contract branch lands. Supports the draft 2020-12 subset the
scheduler schema actually uses.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA_PATH = Path(__file__).parent / "fixtures" / "scheduler" / "scheduler_protocol_v1.json"


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _resolve(schema: dict, node: dict) -> dict:
    ref = node.get("$ref")
    if not ref:
        return node
    if not ref.startswith("#/$defs/"):
        raise AssertionError(f"unsupported $ref {ref}")
    name = ref.split("/")[-1]
    return schema["$defs"][name]


def validate(instance, node: dict, schema: dict | None = None, path: str = "$") -> None:
    schema = schema or load_schema()
    node = _resolve(schema, node)
    if "oneOf" in node:
        errors = []
        for option in node["oneOf"]:
            try:
                validate(instance, option, schema, path)
                return
            except AssertionError as exc:
                errors.append(str(exc))
        raise AssertionError(f"{path}: matched none of oneOf ({'; '.join(errors)})")
    if "const" in node and instance != node["const"]:
        raise AssertionError(f"{path}: expected const {node['const']!r}, got {instance!r}")
    if "enum" in node and instance not in node["enum"]:
        raise AssertionError(f"{path}: {instance!r} not in enum")
    expected = node.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not _type_ok(instance, types):
            raise AssertionError(f"{path}: expected type {expected}, got {type(instance).__name__}")
    if instance is None:
        return
    if isinstance(instance, dict):
        for key in node.get("required") or []:
            if key not in instance:
                raise AssertionError(f"{path}: missing required {key}")
        props = node.get("properties") or {}
        additional = node.get("additionalProperties", True)
        for key, value in instance.items():
            if key in props:
                validate(value, props[key], schema, f"{path}.{key}")
            elif additional is False:
                raise AssertionError(f"{path}: unexpected property {key}")
            elif isinstance(additional, dict):
                validate(value, additional, schema, f"{path}.{key}")
    if isinstance(instance, list) and "items" in node:
        for index, item in enumerate(instance):
            validate(item, node["items"], schema, f"{path}[{index}]")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in node and instance < node["minimum"]:
            raise AssertionError(f"{path}: {instance} < minimum {node['minimum']}")
        if "maximum" in node and instance > node["maximum"]:
            raise AssertionError(f"{path}: {instance} > maximum {node['maximum']}")
        if "exclusiveMinimum" in node and instance <= node["exclusiveMinimum"]:
            raise AssertionError(f"{path}: {instance} <= exclusiveMinimum {node['exclusiveMinimum']}")
    if isinstance(instance, str):
        if "maxLength" in node and len(instance) > node["maxLength"]:
            raise AssertionError(f"{path}: longer than maxLength {node['maxLength']}")
        if "pattern" in node:
            import re

            if re.search(node["pattern"], instance) is None:
                raise AssertionError(f"{path}: {instance!r} does not match {node['pattern']}")


def _type_ok(instance, types: list) -> bool:
    for kind in types:
        if kind == "null" and instance is None:
            return True
        if kind == "object" and isinstance(instance, dict):
            return True
        if kind == "array" and isinstance(instance, list):
            return True
        if kind == "string" and isinstance(instance, str):
            return True
        if kind == "boolean" and isinstance(instance, bool):
            return True
        if kind == "integer" and isinstance(instance, int) and not isinstance(instance, bool):
            return True
        if kind == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool):
            return True
    return False


def validate_def(name: str, instance) -> None:
    schema = load_schema()
    validate(instance, {"$ref": f"#/$defs/{name}"}, schema)
