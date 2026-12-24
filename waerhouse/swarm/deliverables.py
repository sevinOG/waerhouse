"""Completion checks for worker deliverables, before anything is written or accepted.

A file a small model wrote can be cut off (token limit), wrapped in a markdown fence, or broken by JSON escaping (a
"\\n" inside a Python string becomes a real line break). Each check returns plain problems; '' list = the file looks
complete. No code is run here: Python is parsed (ast), JSON is loaded, nothing is imported or executed."""

from __future__ import annotations

import ast
import json
import re
from pathlib import PurePosixPath

_FENCE = re.compile(r"^\s*```", re.MULTILINE)
_TOML_LIKE = {".toml", ".cfg", ".ini"}


def files_of(kind: str, value: dict | None) -> list[dict]:
    """The files a code-kind result carries ([] for text kinds)."""
    if not isinstance(value, dict):
        return []
    if kind == "code":
        return [f for f in value.get("files") or [] if isinstance(f, dict)]
    if kind in {"write_file", "write_test"}:
        return [value]
    return []


def check_file(path: str, content: str) -> list[str]:
    name = str(path or "").replace("\\", "/")
    text = "" if content is None else str(content)
    suffix = PurePosixPath(name).suffix.lower()
    problems: list[str] = []
    if not name.strip():
        problems.append("the file has no path")
    if not text.strip():
        problems.append(f"{name or 'the file'} is empty")
        return problems
    if suffix != ".md" and len(_FENCE.findall(text)) > 0:
        problems.append(f"{name} contains a markdown code fence (```); write only the file's own content")
    elif suffix == ".md" and len(_FENCE.findall(text)) % 2:
        problems.append(f"{name} has an unclosed code fence (```): it looks cut off")
    if suffix in {".py", ".pyw"}:
        try:
            ast.parse(text, filename=name)
        except SyntaxError as exc:
            line = f"line {exc.lineno}: " if exc.lineno else ""
            hint = ""
            msg = str(exc.msg or "syntax error")
            if "unterminated string" in msg or "EOL while scanning" in msg:
                hint = (" (a string literal is broken across lines: inside the JSON reply write a Python \\n as "
                        "\\\\n so it stays an escape in the file)")
            elif "was never closed" in msg or "unexpected EOF" in msg or "expected an indented block" in msg:
                hint = " (the file looks cut off before its end)"
            problems.append(f"{name} is not valid Python ({line}{msg}){hint}")
        except (ValueError, RecursionError) as exc:
            problems.append(f"{name} is not valid Python ({type(exc).__name__})")
    elif suffix == ".json":
        try:
            json.loads(text)
        except ValueError as exc:
            problems.append(f"{name} is not valid JSON ({exc})")
    elif suffix in _TOML_LIKE and suffix == ".toml":
        try:
            import tomllib

            tomllib.loads(text)
        except Exception as exc:
            problems.append(f"{name} is not valid TOML ({type(exc).__name__})")
    return problems


def check_result(kind: str, value: dict | None) -> list[str]:
    problems: list[str] = []
    for item in files_of(kind, value):
        problems.extend(check_file(str(item.get("path") or ""), item.get("content")))
    return problems


def describe(path: str, content: str, problems: list[str] | None = None) -> str:
    """One line about a file for summaries: lines, size, and whether it passed its check."""
    text = "" if content is None else str(content)
    lines = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
    suffix = PurePosixPath(str(path)).suffix.lower()
    kind = {".py": "Python syntax", ".pyw": "Python syntax", ".json": "JSON", ".toml": "TOML"}.get(suffix, "")
    state = ("; ".join(problems) if problems else (f"{kind} OK" if kind else "not empty"))
    return f"{path}: {lines} lines, {len(text)} chars, {state}"


def excerpt(content: str, head: int = 60, tail: int = 25) -> str:
    """The start and end of a file for a review, marked as an excerpt so a reader never takes it for a cut file."""
    lines = ("" if content is None else str(content)).splitlines()
    if len(lines) <= head + tail + 5:
        return "\n".join(lines)
    gap = len(lines) - head - tail
    return "\n".join(lines[:head] + [f"[... {gap} lines omitted from this excerpt by the swarm (not from the file); "
                                     "the file's last lines follow ...]"] + lines[-tail:])


# --- file replies as raw text (no JSON escaping) -------------------------------------------------------------------

FILE_KINDS = {"write_file", "write_test", "code"}
FILE_FORMAT = (
    "Reply with each file as raw text between marker lines, exactly like this (no JSON, no escaping, no ``` fence "
    "around the file):\n"
    "=== FILE: path/of/the/file ===\n"
    "...the whole file, exactly as it should be saved...\n"
    "=== END FILE ===\n"
    "SUMMARY: one sentence about what you wrote"
)
_BLOCK = re.compile(r"^[ \t]*=== ?FILE:[ \t]*(?P<path>[^\n=]+?)[ \t]*===[ \t]*\n(?P<body>.*?)^[ \t]*=== ?END FILE ?===[ \t]*$",
                    re.MULTILINE | re.DOTALL)
_SUMMARY = re.compile(r"^[ \t]*SUMMARY:[ \t]*(?P<text>.+)$", re.MULTILINE)
_WRAP = re.compile(r"\A\s*```[\w+.-]*[ \t]*\n(?P<body>.*?)\n[ \t]*```\s*\Z", re.DOTALL)


def _unwrap(path: str, body: str) -> str:
    """A non-markdown file a model wrapped in a ``` fence anyway: the fence is not part of the file."""
    if PurePosixPath(str(path)).suffix.lower() != ".md":
        match = _WRAP.match(body)
        if match:
            return match.group("body") + "\n"
    return body


def parse_file_reply(kind: str, text: str, files: list[str] | None = None) -> tuple[dict | None, list[str]]:
    """(value, problems) for a file task answered as raw text blocks. The value has the same shape as the JSON
    schema's (write_file: path/content/summary; code: files/summary), so everything after this is unchanged.
    A reply that is JSON after all is read as JSON (and a JSON-escaping slip is repaired when that is certain)."""
    raw = str(text or "")
    blocks = [(m.group("path").strip(), _unwrap(m.group("path"), m.group("body"))) for m in _BLOCK.finditer(raw)]
    summary_match = _SUMMARY.search(raw)
    summary = summary_match.group("text").strip()[:2000] if summary_match else ""
    if not blocks:
        from waerhouse.swarm.schema import SCHEMAS, parse_valid

        value, problems = parse_valid(raw, SCHEMAS[kind])
        if value is not None:
            for item in files_of(kind, value):
                item["content"] = repair_escaping(str(item.get("path") or ""), str(item.get("content") or ""))
            return value, []
        single = _WRAP.match(raw.strip() + "\n") if files and len(files) == 1 else None
        if single:  # one file asked for, one fenced block given: that block is the file
            blocks = [(files[0], single.group("body") + "\n")]
        else:
            return None, ["no file block found: put each file between '=== FILE: path ===' and '=== END FILE ===' "
                          "lines"]
    if kind == "code":
        return {"files": [{"path": p, "content": c} for p, c in blocks[:4]], "summary": summary or "written"}, []
    path, content = blocks[0]
    return {"path": path, "content": content, "summary": summary or "written"}, []


def repair_escaping(path: str, content: str) -> str:
    """Python a model double-escaped inside a JSON string (`\\"`, `\\n` written out literally where a quote or a line
    break was meant) fails with 'unexpected character after line continuation character'. Unescape once, and keep the
    result only when the original does not parse and the unescaped text does; otherwise the content is unchanged."""
    if PurePosixPath(str(path)).suffix.lower() not in {".py", ".pyw"} or "\\" not in (content or ""):
        return content
    try:
        ast.parse(content)
        return content
    except (SyntaxError, ValueError):
        pass
    fixed = re.sub(r"\\([\"'nt\\])", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), content)
    try:
        ast.parse(fixed)
    except (SyntaxError, ValueError):
        return content
    return fixed
