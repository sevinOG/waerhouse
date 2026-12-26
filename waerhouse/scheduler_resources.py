"""System resource telemetry probe for GET /api/v1/resources (and /v1/resources).

Returns the exact UI-compatible payload:
  {
    "gpu": {"util_pct": float|None, "vram_used_bytes": int|None, "vram_total_bytes": int|None, "name": str},
    "cpu": {"util_pct": float|None},
    "ram": {"used_bytes": int|None, "total_bytes": int|None},
    "ts": float
  }

Never raises, never imports torch, and stays cheap enough to poll every 1-2 s.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from pathlib import Path
from typing import Callable

GIB = 1024 ** 3

_HW_LOCK = threading.Lock()
_HW_CACHE: dict | None = None
_CPU_PREV: tuple[int, int] | None = None


def _detect_gpu_static() -> tuple[str, int | None]:
    global _HW_CACHE
    with _HW_LOCK:
        if _HW_CACHE is None:
            try:
                from waerhouse.localgen.hardware import detect_gpu

                _HW_CACHE = dict(detect_gpu() or {})
            except Exception:
                _HW_CACHE = {}
        info = _HW_CACHE
    name = str(info.get("name") or "")
    vram_gb = float(info.get("vram_gb") or 0.0)
    total_bytes = int(round(vram_gb * GIB)) if vram_gb > 0 else None
    return name, total_bytes


def _probe_cpu_ram() -> tuple[float | None, int | None, int | None]:
    try:
        import psutil  # type: ignore

        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
        vm = psutil.virtual_memory()
        return cpu_pct, int(vm.used), int(vm.total)
    except Exception:
        pass

    cpu_pct: float | None = None
    ram_used: int | None = None
    ram_total: int | None = None

    if os.name == "nt":
        try:
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMSTAT()
            stat.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_total = int(stat.ullTotalPhys)
                ram_used = max(0, int(stat.ullTotalPhys - stat.ullAvailPhys))
        except Exception:
            pass
    else:
        # Linux /proc fallback
        try:
            meminfo: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    meminfo[parts[0].rstrip(":")] = int(parts[1]) * 1024
            if "MemTotal" in meminfo:
                ram_total = meminfo["MemTotal"]
                avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
                ram_used = max(0, ram_total - avail)
        except Exception:
            pass

        try:
            global _CPU_PREV
            first = Path("/proc/stat").read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            nums = [int(x) for x in first.split()[1:]]
            idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
            total = sum(nums)
            if _CPU_PREV is not None:
                dt = total - _CPU_PREV[0]
                di = idle - _CPU_PREV[1]
                if dt > 0:
                    cpu_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - di / dt))), 1)
            _CPU_PREV = (total, idle)
        except Exception:
            pass

    return cpu_pct, ram_used, ram_total


def _probe_gpu_dynamic(tracked_vram_bytes: int | None = None) -> dict:
    name, total_bytes = _detect_gpu_static()
    used_bytes: int | None = None
    util_pct: float | None = gpu_util_pct()  # Windows PDH GPU Engine counters; None elsewhere or until sampled

    # 1. Windows: the system-wide "GPU Adapter Memory Dedicated Usage" counter. torch's
    #    mem_get_info() only sees allocations made through torch, so it misses llama.cpp's
    #    Vulkan memory (it read ~149 MB while llama-server held 14.6 GB). The counter is read
    #    from localgen.vram's long-lived typeperf sampler, so polling stays cheap.
    if os.name == "nt":
        try:
            from waerhouse.localgen.vram import windows_dedicated_gb

            gb = windows_dedicated_gb()
            if gb is not None:
                used_bytes = max(0, int(round(float(gb) * GIB)))
        except Exception:
            pass

    # 2. If torch is already imported, vram_info() gives exact free/total without importing torch.
    #    On Windows it is only a fallback for used VRAM (when the counter has no sample yet).
    try:
        from waerhouse.localgen.vram import vram_info

        info = vram_info()
        if info is not None:
            free_gb, tot_gb = info
            total_bytes = int(round(tot_gb * GIB))
            if used_bytes is None:
                used_bytes = max(0, int(round((tot_gb - free_gb) * GIB)))
    except Exception:
        pass

    # 3. Fallback to resident/tracked VRAM estimate when direct GPU telemetry isn't available.
    if used_bytes is None and tracked_vram_bytes is not None:
        used_bytes = max(0, int(tracked_vram_bytes))

    if used_bytes is None:
        try:
            from waerhouse import gpu_resident

            rows = gpu_resident.collect()
            if rows:
                used_bytes = sum(int(r.get("bytes") or 0) for r in rows)
        except Exception:
            pass

    return {
        "util_pct": util_pct,
        "vram_used_bytes": used_bytes,
        "vram_total_bytes": total_bytes,
        "name": name,
    }


# ---------------------------------------------------------------- GPU utilization (Windows PDH)

_ENGINE_COUNTER = r"\GPU Engine(*)\Utilization Percentage"
_PDH_FMT_DOUBLE = 0x00000200
_PDH_MORE_DATA = 0x800007D2
_PDH_CSTATUS_OK = (0x00000000, 0x00000001)  # valid data / new data
_UTIL_INTERVAL_S = 1.0
_UTIL_STALE_S = 10.0
_INSTANCE_RE = None


def parse_engine_instance(name: str) -> tuple[str, str] | None:
    """'pid_1234_luid_0x00000000_0x0000C7A1_phys_0_eng_0_engtype_3D' -> (luid, '3d')."""
    global _INSTANCE_RE
    import re

    if _INSTANCE_RE is None:
        _INSTANCE_RE = re.compile(r"luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+).*?engtype_(.*)$")
    m = _INSTANCE_RE.search(str(name or ""))
    if not m:
        return None
    return m.group(1).lower(), m.group(2).strip().lower()


def gpu_util_from_engines(samples: list[tuple[str, float]]) -> float | None:
    """Adapter utilization from (instance name, percent) pairs of GPU Engine counters.

    Per adapter (LUID), sum the instances of each 3D or compute engine type, then take that
    adapter's busiest engine type (like Task Manager, so parallel engines don't add past the
    real load). The busiest adapter wins. Falls back to all engine types when an adapter has no
    3D/compute instances. Returns None when nothing could be read.
    """
    per_adapter: dict[str, dict[str, float]] = {}
    for name, value in samples or []:
        parsed = parse_engine_instance(name)
        if parsed is None:
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if v != v or v < 0:
            continue
        luid, engtype = parsed
        bucket = per_adapter.setdefault(luid, {})
        bucket[engtype] = bucket.get(engtype, 0.0) + v
    best: float | None = None
    for bucket in per_adapter.values():
        wanted = {k: v for k, v in bucket.items() if k.startswith("3d") or k.startswith("compute")}
        use = wanted or bucket
        if not use:
            continue
        top = max(use.values())
        best = top if best is None else max(best, top)
    if best is None:
        return None
    return round(max(0.0, min(100.0, best)), 1)


class _PdhGpuEngine:
    r"""Long-lived PDH query on \GPU Engine(*)\Utilization Percentage, sampled by a daemon thread.

    'Utilization Percentage' is a rate counter, so it needs two collections; the thread keeps one
    every second and stores the latest result. Readers only look at the cached value.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._started = False
        self._failed = False
        self._value: float | None = None
        self._at = 0.0

    def _open(self):
        import ctypes
        from ctypes import wintypes

        pdh = ctypes.WinDLL("pdh.dll")
        query = wintypes.HANDLE()
        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
            return None
        counter = wintypes.HANDLE()
        add = getattr(pdh, "PdhAddEnglishCounterW", None) or pdh.PdhAddCounterW
        if add(query, _ENGINE_COUNTER, 0, ctypes.byref(counter)) != 0:
            pdh.PdhCloseQuery(query)
            return None
        pdh.PdhCollectQueryData(query)  # first collection: baseline for the rate counter
        return pdh, query, counter

    def _read(self, pdh, counter) -> list[tuple[str, float]]:
        import ctypes
        from ctypes import wintypes

        class _VALUE(ctypes.Union):
            _fields_ = [("longValue", wintypes.LONG), ("doubleValue", ctypes.c_double),
                        ("largeValue", ctypes.c_longlong), ("AnsiStringValue", ctypes.c_char_p),
                        ("WideStringValue", wintypes.LPWSTR)]

        class _FMT(ctypes.Structure):
            _fields_ = [("CStatus", wintypes.DWORD), ("value", _VALUE)]

        class _ITEM(ctypes.Structure):
            _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _FMT)]

        size = wintypes.DWORD(0)
        count = wintypes.DWORD(0)
        status = pdh.PdhGetFormattedCounterArrayW(counter, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                                  ctypes.byref(count), None)
        if (status & 0xFFFFFFFF) != _PDH_MORE_DATA or size.value == 0:
            return []
        buf = ctypes.create_string_buffer(size.value)
        status = pdh.PdhGetFormattedCounterArrayW(counter, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                                  ctypes.byref(count), buf)
        if status != 0:
            return []
        items = ctypes.cast(buf, ctypes.POINTER(_ITEM))
        out = []
        for i in range(count.value):
            item = items[i]
            if item.FmtValue.CStatus in _PDH_CSTATUS_OK and item.szName:
                out.append((str(item.szName), float(item.FmtValue.value.doubleValue)))
        return out

    def _loop(self) -> None:
        try:
            opened = self._open()
        except Exception:
            opened = None
        if not opened:
            with self._lock:
                self._failed = True
            return
        pdh, query, counter = opened
        while True:
            time.sleep(_UTIL_INTERVAL_S)
            try:
                if pdh.PdhCollectQueryData(query) != 0:
                    continue
                value = gpu_util_from_engines(self._read(pdh, counter))
            except Exception:
                value = None
            with self._lock:
                self._value, self._at = value, time.monotonic()

    def read(self) -> float | None:
        if os.name != "nt" or os.environ.get("WAERHOUSE_NO_GPU_UTIL_PROBE"):
            return None
        with self._lock:
            if not self._started:
                self._started = True
                threading.Thread(target=self._loop, daemon=True, name="gpu-util-pdh").start()
            if self._failed or self._value is None or time.monotonic() - self._at > _UTIL_STALE_S:
                return None
            return self._value


_GPU_UTIL = _PdhGpuEngine()


def gpu_util_pct() -> float | None:
    """Latest GPU utilization percent on Windows, or None (not Windows, not sampled yet, or failed)."""
    try:
        return _GPU_UTIL.read()
    except Exception:
        return None


def probe_resources(
    *,
    clock: Callable[[], float] = time.time,
    tracked_vram_bytes: int | None = None,
    gpu_override: Callable[[], dict] | None = None,
    cpu_ram_override: Callable[[], tuple[float | None, int | None, int | None]] | None = None,
) -> dict:
    gpu = gpu_override() if gpu_override is not None else _probe_gpu_dynamic(tracked_vram_bytes)
    cpu_pct, ram_used, ram_total = (
        cpu_ram_override() if cpu_ram_override is not None else _probe_cpu_ram()
    )
    return {
        "gpu": {
            "util_pct": gpu.get("util_pct"),
            "vram_used_bytes": gpu.get("vram_used_bytes"),
            "vram_total_bytes": gpu.get("vram_total_bytes"),
            "name": str(gpu.get("name") or ""),
        },
        "cpu": {
            "util_pct": cpu_pct,
        },
        "ram": {
            "used_bytes": ram_used,
            "total_bytes": ram_total,
        },
        "ts": float(clock()),
    }
