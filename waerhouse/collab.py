"""Loop protection for Collaboration response mode. Pure and unit-testable."""

from __future__ import annotations

import difflib
import json
import time

DEFAULTS = {
    "collab_max_tools_per_agent": 8,
    "collab_max_cloud_usd": 0.50,
    "collab_no_progress_turns": 3,
    "collab_repeat_threshold": 0.9,
}


def _num(value, fallback, *, integer=False, lo=None):
    try:
        n = int(value) if integer else float(value)
    except (TypeError, ValueError):
        n = fallback
    if lo is not None and n < lo:
        n = fallback
    return n


def _norm_args(arguments) -> str:
    try:
        return json.dumps(arguments or {}, sort_keys=True, default=str)
    except TypeError:
        return str(arguments)


def _ratio(left: str, right: str) -> float:
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0
    return difflib.SequenceMatcher(None, left, right).ratio()


class CollabGuard:
    """Caps and repeat detection for one Collaboration run (no turn, depth, no-progress, time or GPU-time cap).

    Hitting any cap sets `hit` to a short reason (e.g. 'tools-per-agent cap (8) reached').
    The engine posts that as a chat line; it must never fail silently.
    """

    def __init__(self, settings: dict | None = None, *, clock=None):
        # Old saved `collab_max_minutes` / `collab_max_gpu_minutes` values are ignored: the time caps were removed.
        s = dict(DEFAULTS)
        s.update({k: v for k, v in (settings or {}).items() if k in DEFAULTS})
        self.max_tools = _num(s.get("collab_max_tools_per_agent"), 8, integer=True, lo=1)
        self.max_cloud_usd = _num(s.get("collab_max_cloud_usd"), 0.50, lo=0)
        self.repeat_threshold = min(1.0, max(0.0, _num(s.get("collab_repeat_threshold"), 0.9)))
        self.clock = clock or time.monotonic
        self.t0 = self.clock()
        self.turns = 0
        self.tools_by_agent: dict[str, int] = {}
        self.cloud_usd = None  # None: cost is not measurable this run; the cap is skipped
        self._tool_sigs: list[str] = []
        self._messages: list[str] = []
        self.hit = ""

    def _pause(self, why: str) -> str:
        if not self.hit:
            self.hit = why
        return self.hit

    def check(self, *, hop: int = 0) -> str:
        """Return a pause reason if a cap is already hit, else ''. No wall-clock or GPU-time cap."""
        if self.hit:
            return self.hit
        if self.cloud_usd is not None and self.cloud_usd >= self.max_cloud_usd:
            return self._pause(f"cost cap (${self.max_cloud_usd:.2f}) reached")
        return ""

    def can_turn(self, agent_id: str = "", *, hop: int = 0) -> str:
        return self.check(hop=hop)

    def note_cost(self, usd) -> str:
        """Only enforced when a provider actually reports a number. None/missing is skipped."""
        if usd is None:
            return self.hit
        try:
            value = float(usd)
        except (TypeError, ValueError):
            return self.hit
        self.cloud_usd = (0.0 if self.cloud_usd is None else self.cloud_usd) + value
        return self.check()

    def note_turn(self, agent_id: str, *, text: str = "", media: bool = False, tool_ok: bool = False) -> str:
        # No cap on turns, reply depth, turns without a tool call or media, wall-clock or GPU time: a Collaboration run
        # goes on until nobody replies, the tools-per-agent or cost cap, a repeated message or tool call, or Stop.
        # (`collab_no_progress_turns` is the swarm's; the old turn, depth, minutes and GPU-minutes settings are no
        # longer read.)
        del media, tool_ok
        self.turns += 1
        if text:
            self.note_message(agent_id, text)
        return self.hit

    def note_message(self, agent_id: str, text: str) -> str:
        raw = " ".join(str(text or "").split())
        if not raw:
            return self.hit
        for prev in self._messages:
            if _ratio(raw, prev) >= self.repeat_threshold:
                return self._pause("repeated message")
        self._messages.append(raw)
        return self.hit

    def note_tool(self, agent_id: str, name: str, arguments: dict | None = None) -> tuple[bool, str]:
        """Record a tool call. Returns (is_repeat, pause_reason).

        A repeat is skipped by the engine (the model is told it is a repeat) and the run pauses.
        """
        count = self.tools_by_agent.get(agent_id, 0)
        if count >= self.max_tools:
            return False, self._pause(f"tools-per-agent cap ({self.max_tools}) reached")
        sig = f"{name}\0{_norm_args(arguments)}"
        for prev in self._tool_sigs:
            if _ratio(sig, prev) >= self.repeat_threshold:
                self._pause("repeated tool call")
                return True, self.hit
        self._tool_sigs.append(sig)
        self.tools_by_agent[agent_id] = count + 1
        return False, self.hit


def pause_line(reason: str) -> str:
    why = (reason or "a cap").strip() or "a cap"
    return f"Collaboration run paused: {why}. Reply to continue or press Stop."
