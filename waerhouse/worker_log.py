"""logs/worker.log: why a generation worker failed (error type, message, traceback tail, stderr tail).

Rotating, secrets redacted, never raises. The prompt is not logged: callers pass errors and
tracebacks only (tracebacks hold code lines, not request text).
"""

from __future__ import annotations

import logging

_LOG = logging.getLogger("waerhouse.worker")
_READY = False
MAX_CHARS = 4000


def _setup() -> None:
    global _READY
    if _READY:
        return
    _READY = True
    try:
        from logging.handlers import RotatingFileHandler

        from waerhouse.paths import data_dir

        folder = data_dir() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(folder / "worker.log", maxBytes=512_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        _LOG.addHandler(handler)
        _LOG.setLevel(logging.INFO)
        _LOG.propagate = False
    except Exception:
        pass


def log(event: str, text: str = "", **fields) -> None:
    try:
        _setup()
        from waerhouse.safety.audit import redact

        bits = redact(" ".join(f"{k}={v}" for k, v in fields.items() if v not in ("", None)))
        body = redact(str(text or ""))[-MAX_CHARS:]
        _LOG.info("%s %s%s", event, bits, ("\n" + body) if body.strip() else "")
    except Exception:
        pass
