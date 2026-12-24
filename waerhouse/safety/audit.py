"""JSONL audit log. Safety rows raise when the write fails.

Never store API keys, blocked prompt text, or image bytes. Ids, categories,
and sha256 prefixes only.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_SECRET_KEYS = {
    "key",
    "api_key",
    "apikey",
    "token",
    "access_token",
    "secret",
    "password",
    "authorization",
    "prompt",
    "user_prompt",
    "sent_prompt",
    "text",
    "content",
    "image",
    "image_bytes",
    "bytes",
    "b64",
    "code",
    "dob",
    "date_of_birth",
    "birthdate",
    "birth_date",
    "birthday",
}
_live_secrets: set[str] = set()
_home: Path | None = None


class AuditError(OSError):
    """A safety audit row could not be written. The action must be refused."""


def register_secret(value: str) -> None:
    if value:
        _live_secrets.add(str(value))


def forget_secret(value: str) -> None:
    _live_secrets.discard(str(value))


def set_home(path: str | Path) -> None:
    global _home
    _home = Path(path)


def current_home() -> Path | None:
    """The folder the audit log is pointed at, or None when it follows the default data folder."""
    return _home


def audit_path() -> Path:
    if _home is None:
        from waerhouse.paths import data_dir

        root = data_dir()
    else:
        root = _home
    return Path(root) / "logs" / "audit.jsonl"


_BEARER = None
_HEX64 = None


def redact(text: str) -> str:
    """Known live secrets, Bearer / bridge-key values, and any run of 64 hex characters become [redacted]."""
    global _BEARER, _HEX64
    out = str(text)
    for secret in list(_live_secrets):
        if secret and secret in out:
            out = out.replace(secret, "[redacted]")
    if _BEARER is None:
        import re

        _BEARER = re.compile(r"(?i)(bearer\s+|x-waerhouse-bridge-key['\"]?\s*[:=]\s*['\"]?)(?!\[redacted\])[^\s'\",}]+")
        _HEX64 = re.compile(r"[0-9a-fA-F]{64}")
    out = _BEARER.sub(lambda m: m.group(1) + "[redacted]", out)
    return _HEX64.sub("[redacted]", out)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def record(event: str, *, safety: bool = False, required: bool = False, **fields) -> dict:
    rec: dict[str, Any] = {"ts": _now(), "event": str(event)}
    for key, value in fields.items():
        low = str(key).lower()
        if low in _SECRET_KEYS or "token" in low or "secret" in low or "password" in low:
            continue
        if value is None or value == "":
            continue
        if isinstance(value, (int, float, bool)):
            rec[key] = value
        elif low == "footer_hash":
            # A safety-footer digest, not a secret. Keep a short prefix so a 64-hex mask does not eat it.
            rec[key] = str(value)[:16]
        elif isinstance(value, str):
            rec[key] = redact(value)[:300]
        else:
            rec[key] = redact(str(value))[:300]
    is_safety = bool(safety or event == "block" or str(rec.get("outcome") or "").lower() == "refusal")
    if is_safety:
        rec["safety"] = True
    line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
    path = audit_path()
    try:
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
    except Exception as exc:
        if is_safety or required:
            raise AuditError("audit log could not be written") from exc
        return rec
    return rec


def iter_records(path: Path | None = None):
    target = path or audit_path()
    if not target.is_file():
        return
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        yield json.loads(line)


def args_sha(arguments) -> str:
    """A short sha256 prefix of tool arguments. Never the arguments themselves."""
    import hashlib

    try:
        raw = json.dumps(arguments or {}, sort_keys=True, default=str)
    except TypeError:
        raw = str(arguments)
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def record_tool_call(
    *,
    agent_id: str = "",
    agent_name: str = "",
    room_id: str = "",
    run_id: str = "",
    tool: str = "",
    status: str = "",
    declined: bool = False,
    auto_approved: bool = False,
    duration_ms: int | float = 0,
    collaborative: bool = False,
    arguments=None,
    **extra,
) -> dict:
    """Append-only tool log row. No prompt text, file contents, keys, or image bytes."""
    fields = {
        "agent_id": agent_id,
        "agent_name": agent_name,
        "room_id": room_id,
        "run_id": run_id,
        "tool": tool,
        "status": status,
        "declined": bool(declined),
        "auto_approved": bool(auto_approved),
        "duration_ms": int(duration_ms or 0),
        "collaborative": bool(collaborative),
        "args_sha": args_sha(arguments),
    }
    fields.update(extra)
    return record("tool_call", **fields)


def list_tool_calls(agent_id: str, limit: int = 50, path: Path | None = None) -> list[dict]:
    """Newest-first tool_call rows for one agent, from the tail of the log (the last ~4 MB), so a long-lived log
    stays cheap to read. A damaged line is skipped."""
    wanted = str(agent_id or "")
    try:
        cap = max(0, int(limit or 50))
    except (TypeError, ValueError):
        cap = 50
    target = Path(path) if path is not None else audit_path()
    try:
        with open(target, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            start = max(0, size - 4 * 1024 * 1024)
            handle.seek(start)
            data = handle.read()
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if start > 0 and lines:
        lines = lines[1:]  # a partial first line
    rows = []
    for line in reversed(lines):
        if len(rows) >= cap:
            break
        line = line.strip()
        if not line or '"tool_call"' not in line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("event") == "tool_call" and str(rec.get("agent_id") or "") == wanted:
            rows.append(rec)
    return rows
