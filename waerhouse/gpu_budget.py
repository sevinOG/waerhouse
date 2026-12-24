"""VRAM budget for the 24 GB card: which local chat models may sit on it together.

Pure arithmetic, no I/O. The scheduler feeds it sizes (what /api/ps reported for a loaded model, what
/api/tags says a model weighs on disk, or a guess from the name) and asks two questions: does this model fit next to
what is loaded, and if not, which loaded models go (least recently used first). A model whose size is unknown is
treated as not fitting, so the answer is always "swap", never "hope".

Image and video models are never co-resident with a chat model: the scheduler unloads every chat model first.
"""

from __future__ import annotations

import re

GB = 1 << 30
DEFAULT_TOTAL_GB = 24.0
DEFAULT_RESERVE_GB = 4.0  # the desktop, the stream, and the driver
KV_OVERHEAD = 1.12  # a loaded model takes its weights plus a context cache: ~12% more than the file


def guess_bytes(name: str) -> int | None:
    """A rough Q4 size from a name like 'name:27b' (None when no size is in the name)."""
    text = str(name or "").lower()
    hit = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*b(?![a-z])", text)
    if not hit:
        return None
    params = float(hit.group(1))
    if params <= 0 or params > 400:
        return None
    return int(params * 0.62 * GB)  # ~Q4_K_M bytes per parameter


def footprint(weights_bytes: int | None) -> int | None:
    """What a loaded model costs on the card: its weights plus the context cache."""
    if not weights_bytes or weights_bytes <= 0:
        return None
    return int(weights_bytes * KV_OVERHEAD)


class VramBudget:
    def __init__(self, total_gb: float = DEFAULT_TOTAL_GB, reserve_gb: float = DEFAULT_RESERVE_GB):
        self.set(total_gb, reserve_gb)

    def set(self, total_gb: float | None = None, reserve_gb: float | None = None) -> None:
        total = float(total_gb if total_gb else DEFAULT_TOTAL_GB)
        reserve = float(DEFAULT_RESERVE_GB if reserve_gb is None else reserve_gb)
        self.total = int(max(1.0, total) * GB)
        self.reserve = int(max(0.0, min(reserve, total - 1.0)) * GB)

    @property
    def usable(self) -> int:
        return max(0, self.total - self.reserve)

    def fits(self, loaded_bytes: list[int | None], new_bytes: int | None) -> bool:
        """True when the loaded models and the new one all fit in the usable part of the card."""
        if new_bytes is None or any(item is None for item in loaded_bytes):
            return False
        return sum(int(item) for item in loaded_bytes) + int(new_bytes) <= self.usable

    def plan(self, loaded: list[tuple[str, int | None]], new_bytes: int | None) -> list[str] | None:
        """The keys to unload so the new model fits, least recently used first. `loaded` is ordered most recent first.
        [] when it already fits; None when it cannot fit even alone (the caller then unloads everything)."""
        if new_bytes is None or new_bytes > self.usable:
            return None
        keep: list[tuple[str, int]] = []
        used = int(new_bytes)
        drop: list[str] = []
        for key, size in loaded:
            if size is not None and used + int(size) <= self.usable:
                keep.append((key, int(size)))
                used += int(size)
            else:
                drop.append(key)
        return drop

    def describe(self) -> dict:
        return {"total_gb": round(self.total / GB, 1), "reserve_gb": round(self.reserve / GB, 1),
                "usable_gb": round(self.usable / GB, 1)}
