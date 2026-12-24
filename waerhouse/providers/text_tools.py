"""Tool calls a model wrote as plain text.

Some Ollama models (Qwen3.x uncensored builds) answer with
  <tool_call><function=make_media><parameter=prompt>...</parameter></function></tool_call>
or  <tool_call>{"name": "make_media", "arguments": {...}}</tool_call>
and Ollama does not turn that into `tool_calls`. This reads both forms, keeps only tools the
agent actually has, and removes every trace of the markup from the visible reply.

Gemma 4 writes its own form when llama.cpp does not parse it into `tool_calls` (a request without tools, a reply the
server's parser let through as text):
  <|tool_call>call:files_read{path:<|"|>a/b.py<|"|>,limit:50}<tool_call|>
Those are read here too, with its thought channel (`<|channel>thought ... <channel|>`) and any tool response it made
up (`<|tool_response>...<tool_response|>`) removed. Nothing here runs a call: the caller gets ToolCall objects and
sends them through the same gates as a structured call. A call that does not parse cleanly, or names a tool the agent
was not given, is dropped (fail closed) and never shown.
"""

from __future__ import annotations

import json
import re

from waerhouse.providers.base import ToolCall

_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.S | re.I)
_OPEN_TAIL = re.compile(r"<tool_call>.*\Z", re.S | re.I)
_BARE_FUNCTION = re.compile(r"<function=[^>]*>.*?</function>", re.S | re.I)
_BARE_TAIL = re.compile(r"<function=[^>]*>.*\Z", re.S | re.I)
_STRAY = re.compile(r"</?tool_call>|</?function(?:=[^>]*)?>|</?parameter(?:=[^>]*)?>", re.I)
_FUNCTION = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.S | re.I)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.S | re.I)


# --- Gemma 4 native syntax ---------------------------------------------------------------------------------------

_G4_Q = '<|"|>'
_G4_CALL = re.compile(r"<\|tool_call>(.*?)(?:<tool_call\|>|(?=<\|tool_call>)|\Z)", re.S)
_G4_RESPONSE = re.compile(r"<\|tool_response>.*?(?:<tool_response\|>|\Z)", re.S)
_G4_THOUGHT = re.compile(r"<\|channel>.*?(?:<channel\|>|(?=<\|tool_call>)|\Z)", re.S)
_G4_STRAY = re.compile(r"<\|tool_call>|<tool_call\|>|<\|tool_response>|<tool_response\|>|<\|channel>|<channel\|>"
                       r"|<\|turn>(?:model|user)?|<turn\|>|<\|\"\|>")
_G4_NAME = re.compile(r"\s*call:\s*([A-Za-z_][\w.\-]*)\s*(?=\{)")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


class _Bad(ValueError):
    """The Gemma 4 argument text is not a complete, well-formed value."""


def _g4_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _g4_string(text: str, i: int) -> tuple[str, int]:
    """A string at i: <|"|>...<|"|> (what Gemma writes), or a plain "..." / '...' (what it sometimes writes)."""
    if text.startswith(_G4_Q, i):
        end = text.find(_G4_Q, i + len(_G4_Q))
        if end < 0:
            raise _Bad("unterminated string")
        return text[i + len(_G4_Q):end], end + len(_G4_Q)
    quote = text[i]
    out = []
    j = i + 1
    while j < len(text):
        ch = text[j]
        if ch == "\\" and j + 1 < len(text):
            nxt = text[j + 1]
            out.append({"n": "\n", "t": "\t", "r": "\r"}.get(nxt, nxt))
            j += 2
            continue
        if ch == quote:
            return "".join(out), j + 1
        out.append(ch)
        j += 1
    raise _Bad("unterminated string")


def _g4_key(text: str, i: int) -> tuple[str, int]:
    if text.startswith(_G4_Q, i) or (i < len(text) and text[i] in "\"'"):
        key, i = _g4_string(text, i)
    else:
        j = i
        while j < len(text) and text[j] not in ":}{[],\n":
            j += 1
        key = text[i:j].strip()
        i = j
    i = _g4_ws(text, i)
    if not key or i >= len(text) or text[i] != ":":
        raise _Bad("bad key")
    return key, i + 1


def _g4_value(text: str, i: int, depth: int = 0):
    if depth > 8:
        raise _Bad("too deep")
    i = _g4_ws(text, i)
    if i >= len(text):
        raise _Bad("missing value")
    ch = text[i]
    if text.startswith(_G4_Q, i) or ch in "\"'":
        return _g4_string(text, i)
    if ch == "{":
        return _g4_dict(text, i, depth + 1)
    if ch == "[":
        items = []
        i = _g4_ws(text, i + 1)
        if i < len(text) and text[i] == "]":
            return items, i + 1
        while True:
            value, i = _g4_value(text, i, depth + 1)
            items.append(value)
            i = _g4_ws(text, i)
            if i >= len(text):
                raise _Bad("unterminated array")
            if text[i] == ",":
                i += 1
                continue
            if text[i] == "]":
                return items, i + 1
            raise _Bad("bad array")
    for word, value in (("true", True), ("false", False), ("null", None)):
        if text.startswith(word, i):
            return value, i + len(word)
    match = _NUMBER.match(text, i)
    if match:
        raw = match.group(0)
        return (float(raw) if any(c in raw for c in ".eE") else int(raw)), match.end()
    raise _Bad("bad value")


def _g4_dict(text: str, i: int, depth: int = 0) -> tuple[dict, int]:
    if i >= len(text) or text[i] != "{":
        raise _Bad("no dict")
    out: dict = {}
    i = _g4_ws(text, i + 1)
    if i < len(text) and text[i] == "}":
        return out, i + 1
    while True:
        i = _g4_ws(text, i)
        key, i = _g4_key(text, i)
        value, i = _g4_value(text, i, depth)
        out[key] = value
        i = _g4_ws(text, i)
        if i >= len(text):
            raise _Bad("unterminated dict")
        if text[i] == ",":
            i += 1
            continue
        if text[i] == "}":
            return out, i + 1
        raise _Bad("bad dict")


def _g4_fit(args: dict, props: dict) -> dict:
    """A value of the wrong JSON type for its schema is turned into the declared one (a path written as 12)."""
    out = {}
    for key, value in args.items():
        kind = str((props.get(key) or {}).get("type") or "") if isinstance(props.get(key), dict) else ""
        if kind == "string" and not isinstance(value, str):
            value = json.dumps(value) if isinstance(value, (dict, list)) else ("true" if value is True else
                   "false" if value is False else "" if value is None else str(value))
        elif kind == "integer" and isinstance(value, float) and value == int(value):
            value = int(value)
        elif kind in {"integer", "number"} and isinstance(value, str):
            try:
                value = json.loads(value.strip())
            except ValueError:
                pass
        out[key] = value
    return out


def _gemma_calls(text: str, tools, allowed: set[str]) -> list[tuple[str, dict]]:
    found: list[tuple[str, dict]] = []
    for match in _G4_CALL.finditer(text):
        body = match.group(1)
        head = _G4_NAME.match(body)
        if head is None:
            continue
        name = head.group(1)
        if name not in allowed:
            continue
        try:
            args, end = _g4_dict(body, head.end())
        except _Bad:
            continue  # cut off or malformed: dropped, never run
        if body[end:].strip():
            continue  # something after the arguments that is not part of a call
        found.append((name, _g4_fit(args, _schema(tools, name))))
    return found


def strip_gemma(text: str) -> str:
    """The text without Gemma 4 tool-call, tool-response and thought-channel markup."""
    text = _G4_THOUGHT.sub("", text)
    text = _G4_CALL.sub("", text)
    text = _G4_RESPONSE.sub("", text)
    return _G4_STRAY.sub("", text)


def has_gemma_markup(text: str) -> bool:
    return any(tag in text for tag in ("<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>",
                                       "<|channel>", "<channel|>"))


def tool_names(tools) -> set[str]:
    names = set()
    for spec in tools or []:
        if not isinstance(spec, dict):
            continue
        fn = spec.get("function") if isinstance(spec.get("function"), dict) else spec
        name = str(fn.get("name") or "").strip()
        if name:
            names.add(name)
    return names


def _schema(tools, name: str) -> dict:
    for spec in tools or []:
        fn = spec.get("function") if isinstance(spec, dict) and isinstance(spec.get("function"), dict) else spec
        if isinstance(fn, dict) and fn.get("name") == name:
            params = fn.get("parameters")
            props = params.get("properties") if isinstance(params, dict) else None
            return props if isinstance(props, dict) else {}
    return {}


def _coerce(value: str, spec: dict):
    kind = str(spec.get("type") or "") if isinstance(spec, dict) else ""
    text = value.strip("\r\n")
    if kind in {"integer", "number", "boolean", "object", "array"}:
        try:
            return json.loads(text.strip())
        except ValueError:
            if kind == "boolean":
                return text.strip().lower() in {"true", "yes", "1"}
    return text.strip()


def _xml_calls(body: str, tools, allowed: set[str]) -> list[tuple[str, dict]]:
    out = []
    for match in _FUNCTION.finditer(body):
        name = match.group(1).strip()
        if name not in allowed:
            continue
        props = _schema(tools, name)
        args = {key.strip(): _coerce(val, props.get(key.strip(), {})) for key, val in _PARAMETER.findall(match.group(2))}
        out.append((name, args))
    return out


def _json_calls(body: str, allowed: set[str]) -> list[tuple[str, dict]]:
    try:
        data = json.loads(body.strip())
    except ValueError:
        return []
    items = data if isinstance(data, list) else [data]
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = str(fn.get("name") or "").strip()
        args = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                args = {}
        if name in allowed and isinstance(args, dict):
            out.append((name, args))
    return out


def extract(text: str, tools) -> tuple[str, list[ToolCall]]:
    """(reply without any tool markup, calls the agent is allowed to make)."""
    text = "" if text is None else str(text)
    allowed = tool_names(tools)
    g4_found: list[tuple[str, dict]] = []
    if has_gemma_markup(text):
        g4_found = _gemma_calls(text, tools, allowed)
        text = strip_gemma(text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
    low = text.lower()
    if "<tool_call>" not in low and "<function=" not in low:
        return text, [ToolCall(id=f"call_text_{i}", name=name, arguments=args)
                      for i, (name, args) in enumerate(g4_found)]
    found: list[tuple[str, dict]] = list(g4_found)
    for match in _BLOCK.finditer(text):
        body = match.group(1)
        found.extend(_xml_calls(body, tools, allowed) or _json_calls(body, allowed))
    if not found:
        # a bare <function=...> block with no wrapper
        for match in _BARE_FUNCTION.finditer(text):
            found.extend(_xml_calls(match.group(0), tools, allowed))
    clean = _BLOCK.sub("", text)
    clean = _OPEN_TAIL.sub("", clean)  # a call cut off mid-way is dropped, never shown
    clean = _BARE_FUNCTION.sub("", clean)
    clean = _BARE_TAIL.sub("", clean)
    clean = _STRAY.sub("", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    calls = [ToolCall(id=f"call_text_{i}", name=name, arguments=args) for i, (name, args) in enumerate(found)]
    return clean, calls
