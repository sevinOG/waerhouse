"""Agent state icons. Elapsed time uses this clock so tests can replace it. No extra timer."""

from __future__ import annotations

import time

TIPS = {
    "thinking": "Thinking",
    "gpu_wait": "Waiting for GPU",
    "gpu_running": "Generating on GPU",
    "bridge_wait": "Waiting on a reply",
    "setup": "Setting up the brief",
    "working": "Working",
}


def now() -> float:
    return time.monotonic()


def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def tip(state: str, since: float, *, clock=None, extra: str = "") -> str:
    label = TIPS.get(str(state or ""), "")
    if not label:
        return ""
    current = now() if clock is None else clock()
    elapsed = format_elapsed(current - float(since or current))
    text = f"{label} · {elapsed}"
    note = str(extra or "").strip()
    if note:
        text = f"{text}, {note}"
    return text
