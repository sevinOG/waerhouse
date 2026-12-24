"""How many workers fit right now: measured, not guessed.

Workers that share one model keep it loaded and run as parallel requests (llama-server's --parallel), so the weights
count once and every parallel request adds its own KV cache. N = floor((free VRAM - margin - weights not yet loaded) /
KV per request), bounded by free RAM (minus its margin), the max-workers setting and the ready tasks.

KV estimate (documented, conservative): about 32 KB per context token for every GB of Q4 weights. A 3B Q4 (~2 GB)
at num_ctx 4096 -> ~256 MB per request; an 8B Q4 (~5 GB) -> ~640 MB. Real models are usually below this.
Note: llama-server also caps parallel slots (--parallel); extra requests wait on that server.
"""

from __future__ import annotations

import math

GB = 1024 ** 3
KV_BYTES_PER_TOKEN_PER_GB = 32 * 1024


def kv_bytes_per_request(model_bytes: int, num_ctx: int) -> int:
    weights_gb = max(0.25, float(model_bytes or 0) / GB)
    return int(max(256, int(num_ctx or 0)) * KV_BYTES_PER_TOKEN_PER_GB * weights_gb)


def worker_slots(*, free_vram: int | None, free_ram: int | None, model_bytes: int, num_ctx: int,
                 vram_margin_gb: float, ram_margin_gb: float, max_workers: int, ready: int,
                 model_loaded: bool = False) -> int:
    """Parallel workers for one round (0: the worker model does not fit at all)."""
    if ready <= 0 or max_workers <= 0:
        return 0
    if not model_bytes or model_bytes <= 0:
        return 0
    kv = kv_bytes_per_request(model_bytes, num_ctx)
    weights = 0 if model_loaded else int(model_bytes)
    if free_vram is None:
        n_vram = 1  # cannot measure: one worker at a time, never a guess upward
    else:
        room = int(free_vram) - int(vram_margin_gb * GB) - weights
        n_vram = math.floor(room / kv) if room > 0 else 0
    n = n_vram
    if free_ram is not None:
        ram_room = int(free_ram) - int(ram_margin_gb * GB)
        n = min(n, math.floor(ram_room / kv) if ram_room > 0 else 0)
    return max(0, min(n, int(max_workers), int(ready)))


def free_ram_bytes() -> int | None:
    """Available system RAM, or None when it cannot be read."""
    try:
        import sys

        if sys.platform.startswith("win"):
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            mem = _Mem()
            mem.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                return int(mem.ullAvailPhys)
            return None
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None
