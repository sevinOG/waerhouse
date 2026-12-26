"""Reconnect delay. Matches the phone stream: 500 ms base, cap 20 s, jitter."""

from __future__ import annotations

import random


def reconnect_delay_s(attempt: int, *, jitter: bool = True, rng: random.Random | None = None) -> float:
    """``attempt`` is 1 on the first retry, matching ``mobile_web/js/stream.js``."""
    n = max(1, int(attempt))
    delay = min(20.0, 0.5 * (2 ** min(n, 5)))
    if jitter:
        pick = rng.random if rng is not None else random.random
        delay += pick() * 0.3
    return delay
