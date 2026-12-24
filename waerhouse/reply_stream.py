"""Token deltas from the same provider call the desktop already makes.

RoomEngine arms a tap for one agent turn. Streaming providers push each text
chunk into that tap. With no tap, every call is a no-op, so a phone that is
not connected does not change a reply.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable


_tap: contextvars.ContextVar["ReplyTap | None"] = contextvars.ContextVar("waerhouse_reply_tap", default=None)


@dataclass
class ReplyTap:
    """One visible agent reply. `push` is safe to call from the GPU worker thread."""

    message_id: str
    room_id: str
    agent_id: str
    run_id: str
    listener: Callable[[dict], None] | None = None
    agent_name: str = ""
    parts: list[str] = field(default_factory=list)
    saw: bool = False
    used: bool = False

    def push(self, text: str) -> None:
        if not text:
            return
        self.saw = True
        self.parts.append(text)
        if self.listener is None:
            return
        try:
            self.listener({
                "type": "reply_delta",
                "room_id": self.room_id,
                "agent_id": self.agent_id,
                "agent_name": self.agent_name,
                "run_id": self.run_id,
                "message_id": self.message_id,
                "delta": text,
            })
        except Exception:
            return


def current_tap() -> ReplyTap | None:
    return _tap.get()


def arm(tap: ReplyTap):
    """Return the token `reset_tap` needs. Call this on the thread that runs the turn."""
    return _tap.set(tap)


def reset_tap(token) -> None:
    if token is None:
        return
    try:
        _tap.reset(token)
    except Exception:
        return


@contextmanager
def pause_tap():
    """Hide the live reply while a side call runs.

    A summary must not stream into the bubble the user is waiting on.
    """
    token = _tap.set(None)
    try:
        yield
    finally:
        try:
            _tap.reset(token)
        except Exception:
            pass


def note_delta(text: str, tap: ReplyTap | None = None) -> None:
    """Record one streamed piece. `tap` is required when this runs on another thread."""
    if not text:
        return
    target = tap if tap is not None else _tap.get()
    if target is None:
        return
    target.push(text)
