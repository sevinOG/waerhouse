"""Fail-closed log for one Lab job. Not runtime.log, and not worker_log.

A job starts only after this file can be created and a line has been fsynced.
The lines are argv, exit codes, parsed loss, and short stderr tails.
No prompts, no dataset text, no keys.
"""

from __future__ import annotations

import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

_LOCK = threading.Lock()
_ID = re.compile(r"[0-9a-fA-F]{6,32}")
_DROP_LINE = re.compile(r"(?i)(\"messages\"|\"prompt\"|\"content\"|api[_-]?key|bearer\s+\S|password|secret)")


class LogError(OSError):
    """The job log could not be written. The job must not start."""


def log_path(job_id: str) -> Path:
    from waerhouse.paths import data_dir

    return data_dir() / "logs" / "lab" / f"{_job_id(job_id)}.log"


def _job_id(job_id: str) -> str:
    text = str(job_id or "").strip()
    if not _ID.fullmatch(text):
        raise LogError("bad job id")
    return text


def _redact(text: str) -> str:
    from waerhouse.safety.audit import redact

    return redact(str(text or "")).replace("\r", " ").replace("\n", " ")


def _keep(text: str) -> str:
    clean = _redact(text)[:400]
    if _DROP_LINE.search(clean):
        return ""
    return clean


def _write(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def open_log(job_id: str, kind: str) -> Path:
    """Create the log and fsync a header. Raises LogError when that fails."""
    path = log_path(job_id)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    kind_text = _keep(kind) or "job"
    line = f"{stamp} lab job {path.name[:-4]} kind {kind_text}\n"
    try:
        with _LOCK:
            _write(path, line)
    except LogError:
        raise
    except Exception as exc:
        raise LogError("the job log could not be written") from exc
    return path


def append(job_id: str, message: str) -> None:
    """Append one redacted line. A failed write raises LogError."""
    text = _keep(message)
    if not text:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {text}\n"
    path = log_path(job_id)
    try:
        with _LOCK:
            _write(path, line)
    except Exception as exc:
        raise LogError("the job log could not be written") from exc


def tail(job_id: str, limit: int = 40) -> str:
    """The last lines, redacted again. Empty when the log is missing."""
    path = log_path(job_id)
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = []
    for line in raw.splitlines():
        kept = _keep(line)
        if kept:
            lines.append(kept)
    count = max(1, int(limit or 40))
    return "\n".join(lines[-count:])
