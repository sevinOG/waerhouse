"""HMAC-SHA256 helpers for the optional signed-file transport.

Matches the freshness and replay rules in ``waerhouse.bridge.posts``:
a message may be up to 120 s old and 30 s in the future; a repeated id or
nonce is a replay. The key is never written to a file or a log.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid

FRESH_PAST_S = 120.0
FRESH_FUTURE_S = 30.0


def canonical_bytes(message: dict) -> bytes:
    body = {k: v for k, v in (message or {}).items() if k != "sig"}
    return json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sign(message: dict, key: str) -> str:
    return hmac.new(str(key).encode("utf-8"), canonical_bytes(message), hashlib.sha256).hexdigest()


def sig_ok(got, expected) -> bool:
    left = str(got or "")
    right = str(expected or "")
    if not left or len(left) != len(right):
        return False
    try:
        return hmac.compare_digest(left, right)
    except Exception:
        return False


def freshness(created, now: float | None = None) -> tuple[bool, str]:
    now = time.time() if now is None else now
    try:
        stamp = float(created)
    except (TypeError, ValueError):
        return False, "stale"
    if stamp < now - FRESH_PAST_S:
        return False, "stale"
    if stamp > now + FRESH_FUTURE_S:
        return False, "future"
    return True, ""


def stamp(message: dict, key: str, *, now: float | None = None) -> dict:
    """Return a copy with id, created, nonce, and sig. Never includes the key."""
    out = dict(message or {})
    out.setdefault("id", uuid.uuid4().hex)
    out.setdefault("created", time.time() if now is None else float(now))
    out.setdefault("nonce", uuid.uuid4().hex)
    out["sig"] = sign(out, key)
    return out


class ReplayGuard:
    def __init__(self):
        self._ids: set[str] = set()
        self._nonces: set[str] = set()

    def check(self, message: dict) -> str:
        mid = str((message or {}).get("id") or "")
        nonce = str((message or {}).get("nonce") or "")
        if mid and mid in self._ids:
            return "replay"
        if nonce and nonce in self._nonces:
            return "replay"
        return ""

    def note(self, message: dict) -> None:
        mid = str((message or {}).get("id") or "")
        nonce = str((message or {}).get("nonce") or "")
        if mid:
            self._ids.add(mid)
        if nonce:
            self._nonces.add(nonce)


def verify(message: dict, key: str, guard: ReplayGuard | None = None, now: float | None = None) -> str:
    """Empty string if the message is accepted, otherwise a reason."""
    if not isinstance(message, dict):
        return "not a message"
    if not key:
        return "no key"
    if not sig_ok(message.get("sig"), sign(message, key)):
        return "bad signature"
    fresh, why = freshness(message.get("created"), now=now)
    if not fresh:
        return why
    if guard is not None:
        replay = guard.check(message)
        if replay:
            return replay
        guard.note(message)
    return ""
