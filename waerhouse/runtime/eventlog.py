"""Fail-closed JSONL log for runtime actions (copy, verify, repoint, rm, start).

Never stores secrets. A required row that cannot be written refuses the action.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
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
    "text",
    "content",
}


class LogError(OSError):
    """A required runtime log row could not be written. The action must be refused."""


def log_path():
    from waerhouse.paths import data_dir

    return data_dir() / "logs" / "runtime.log"


def record(event: str, *, required: bool = True, **fields) -> dict:
    """Append one timestamped row. Raises LogError when required and the write fails."""
    from waerhouse.safety.audit import redact

    rec: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event": str(event),
    }
    for key, value in fields.items():
        low = str(key).lower()
        if low in _SECRET_KEYS or "token" in low or "secret" in low or "password" in low:
            continue
        if value is None or value == "":
            continue
        if isinstance(value, (int, float, bool)):
            rec[key] = value
        elif isinstance(value, str):
            rec[key] = redact(value)[:300]
        else:
            rec[key] = redact(str(value))[:300]
    line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
    path = log_path()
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
        if required:
            raise LogError("the runtime log could not be written") from exc
        return rec
    return rec
