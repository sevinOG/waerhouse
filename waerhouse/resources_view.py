"""Resources tab data: GPU/VRAM, CPU/RAM and the job queue, in the draft scheduler shapes.

Draft shapes (until docs/SCHEDULER_PROTOCOL.md on wh-sched-contract lands):
  GET /v1/resources -> {gpu:{util_pct, vram_used_bytes, vram_total_bytes, name}, cpu:{util_pct},
                       ram:{used_bytes, total_bytes}, ts}
  GET /v1/queue     -> {entries:[{job_id, client_id, model, resource:"gpu"|"cpu",
                       state:"queued"|"running"|"granted", position, wait_s, eta_s, enqueued_at}], ts}

Everything the UI needs comes through `read_all(source)`, which returns (ResourceSnapshot, [QueueEntry]).
Wiring the tab to the real endpoint later is a one-file change: pass an `EndpointSource` (or any object
with `resources()` and `queue()` returning those dicts) instead of `LocalSource`.

Local sampling is cheap and never blocks the UI thread (the page calls it from a worker thread):
  * VRAM used: the Windows GPU Adapter Memory counter the status bar already read (localgen.vram).
  * VRAM total / GPU name: localgen.hardware.detect_gpu (cached; it shells out once).
  * GPU util: a long-lived `typeperf "\\GPU Engine(*)\\Utilization Percentage"` reader, summed per
    engine type, the busiest engine type wins (same approach as Task Manager).
  * CPU / RAM: psutil if installed, else Windows ctypes (GetSystemTimes / GlobalMemoryStatusEx),
    else Linux /proc.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field

GB = float(1024 ** 3)


def _num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN -> None


def _int(value):
    out = _num(value)
    return None if out is None else int(out)


@dataclass
class GpuInfo:
    util_pct: float | None = None
    vram_used_bytes: int | None = None
    vram_total_bytes: int | None = None
    name: str = ""


@dataclass
class CpuInfo:
    util_pct: float | None = None


@dataclass
class RamInfo:
    used_bytes: int | None = None
    total_bytes: int | None = None


@dataclass
class ResourceSnapshot:
    gpu: GpuInfo = field(default_factory=GpuInfo)
    cpu: CpuInfo = field(default_factory=CpuInfo)
    ram: RamInfo = field(default_factory=RamInfo)
    ts: float | None = None

    @classmethod
    def from_dict(cls, data: dict | None) -> "ResourceSnapshot":
        data = data if isinstance(data, dict) else {}
        gpu = data.get("gpu") if isinstance(data.get("gpu"), dict) else {}
        cpu = data.get("cpu") if isinstance(data.get("cpu"), dict) else {}
        ram = data.get("ram") if isinstance(data.get("ram"), dict) else {}
        return cls(
            gpu=GpuInfo(_num(gpu.get("util_pct")), _int(gpu.get("vram_used_bytes")),
                        _int(gpu.get("vram_total_bytes")), str(gpu.get("name") or "")),
            cpu=CpuInfo(_num(cpu.get("util_pct"))),
            ram=RamInfo(_int(ram.get("used_bytes")), _int(ram.get("total_bytes"))),
            ts=_num(data.get("ts")),
        )


STATES = ("running", "granted", "queued")


@dataclass
class QueueEntry:
    job_id: str = ""
    client_id: str = ""
    model: str = ""
    resource: str = "gpu"
    state: str = "queued"
    position: int | None = None
    wait_s: float | None = None
    eta_s: float | None = None
    enqueued_at: float | None = None

    @classmethod
    def from_dict(cls, row: dict | None) -> "QueueEntry":
        row = row if isinstance(row, dict) else {}
        state = str(row.get("state") or "queued").lower()
        return cls(
            job_id=str(row.get("job_id") or ""),
            client_id=str(row.get("client_id") or ""),
            model=str(row.get("model") or ""),
            resource=str(row.get("resource") or "gpu").lower(),
            state=state if state in STATES else "queued",
            position=_int(row.get("position")),
            wait_s=_num(row.get("wait_s")),
            eta_s=_num(row.get("eta_s")),
            enqueued_at=_num(row.get("enqueued_at")),
        )


def queue_from_dict(data: dict | None) -> list[QueueEntry]:
    data = data if isinstance(data, dict) else {}
    rows = data.get("entries") if isinstance(data.get("entries"), list) else []
    out = [QueueEntry.from_dict(r) for r in rows if isinstance(r, dict)]
    order = {s: i for i, s in enumerate(STATES)}
    # Positions count within each resource class, so group by resource inside a state.
    return sorted(out, key=lambda e: (order.get(e.state, 9), e.resource != "gpu",
                                      e.position if e.position is not None else 1 << 30))


def read_all(source) -> tuple[ResourceSnapshot, list[QueueEntry]]:
    """One refresh. A failing half degrades to empty values instead of raising into the UI."""
    try:
        snap = ResourceSnapshot.from_dict(source.resources())
    except Exception:
        snap = ResourceSnapshot()
    try:
        entries = queue_from_dict(source.queue())
    except Exception:
        entries = []
    return snap, entries


# ---------------------------------------------------------------- formatting

def fmt_pct(value: float | None) -> str:
    return "--" if value is None else f"{max(0.0, min(100.0, float(value))):.0f}%"


def fmt_bytes(value: int | float | None) -> str:
    if value is None:
        return "--"
    gb = float(value) / GB
    if gb >= 10:
        return f"{gb:.1f} GB"
    if gb >= 1:
        return f"{gb:.2f} GB"
    return f"{float(value) / (1024 ** 2):.0f} MB"


def fmt_used_total(used, total) -> str:
    if used is None and total is None:
        return "--"
    return f"{fmt_bytes(used)} / {fmt_bytes(total)}"


def ratio_pct(used, total) -> float | None:
    if used is None or not total:
        return None
    return max(0.0, min(100.0, 100.0 * float(used) / float(total)))


def fmt_secs(value: float | None) -> str:
    if value is None:
        return "--"
    total = max(0, int(round(float(value))))
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def row_cells(entry: QueueEntry) -> list[str]:
    """Queue pane columns: #, Client, Model, Resource, State, Wait, ETA."""
    if entry.state == "running":
        pos = "▶"
    elif entry.state == "granted" and not entry.position:
        pos = "--"
    elif entry.position is None:
        pos = "--"
    else:
        pos = str(entry.position)
    return [
        pos,
        entry.client_id or "--",
        entry.model or "--",
        (entry.resource or "--").upper(),
        entry.state.capitalize(),
        fmt_secs(entry.wait_s),
        fmt_secs(entry.eta_s) if entry.state != "running" else "--",
    ]


QUEUE_COLUMNS = ["#", "Client", "Model", "Resource", "State", "Wait", "ETA"]


# ---------------------------------------------------------------- sources

class EndpointSource:
    """Reads the contract endpoints. `fetch(path)` returns parsed JSON (e.g. the app's HTTP client)."""

    def __init__(self, fetch, resources_path: str = "/v1/resources", queue_path: str = "/v1/queue"):
        self._fetch = fetch
        self.resources_path = resources_path
        self.queue_path = queue_path

    def resources(self) -> dict:
        return self._fetch(self.resources_path) or {}

    def queue(self) -> dict:
        return self._fetch(self.queue_path) or {}


class MockSource:
    """Fixed data for screenshots and tests."""

    def __init__(self, resources: dict | None = None, queue: dict | None = None):
        self._r = resources if resources is not None else MOCK_RESOURCES
        self._q = queue if queue is not None else MOCK_QUEUE

    def resources(self) -> dict:
        return dict(self._r)

    def queue(self) -> dict:
        return dict(self._q)


MOCK_RESOURCES = {
    "gpu": {"util_pct": 87, "vram_used_bytes": int(19.6 * GB), "vram_total_bytes": int(24 * GB),
            "name": "AMD Radeon RX 7900 XTX"},
    "cpu": {"util_pct": 23},
    "ram": {"used_bytes": int(21.4 * GB), "total_bytes": int(64 * GB)},
    "ts": 0,
}
MOCK_QUEUE = {
    "entries": [
        {"job_id": "j-101", "client_id": "Waerhouse · Ada", "model": "atomic-qwen4-35b", "resource": "gpu",
         "state": "running", "position": 0, "wait_s": 0, "eta_s": None, "enqueued_at": 0},
        {"job_id": "j-102", "client_id": "Eche", "model": "Inkling-2-Mini", "resource": "gpu",
         "state": "queued", "position": 1, "wait_s": 14, "eta_s": 25, "enqueued_at": 0},
        {"job_id": "j-103", "client_id": "Waerhouse · Bram", "model": "qwen-image", "resource": "gpu",
         "state": "queued", "position": 2, "wait_s": 9, "eta_s": 70, "enqueued_at": 0},
        {"job_id": "j-104", "client_id": "Trade", "model": "granite-4-small", "resource": "cpu",
         "state": "granted", "position": 0, "wait_s": 3, "eta_s": None, "enqueued_at": 0},
        {"job_id": "j-105", "client_id": "Waerhouse · Cora", "model": "whisper-large-v3", "resource": "cpu",
         "state": "queued", "position": 1, "wait_s": 125, "eta_s": 180, "enqueued_at": 0},
    ],
    "ts": 0,
}


# ---------------------------------------------------------------- local telemetry

class _CpuMeter:
    """CPU % between calls. First call primes and returns None."""

    def __init__(self):
        self._prev = None

    def read(self) -> float | None:
        try:
            import psutil  # optional

            if self._prev is None:
                psutil.cpu_percent(None)
                self._prev = True
                return None
            return float(psutil.cpu_percent(None))
        except ImportError:
            pass
        times = _cpu_times()
        if times is None:
            return None
        idle, total = times
        prev = self._prev
        self._prev = (idle, total)
        if not isinstance(prev, tuple):
            return None
        d_total = total - prev[1]
        d_idle = idle - prev[0]
        if d_total <= 0:
            return None
        return max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total)))


def _cpu_times():
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                return None

            def val(ft):
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

            return float(val(idle)), float(val(kernel) + val(user))  # kernel includes idle
        except Exception:
            return None
    try:
        with open("/proc/stat", encoding="ascii") as fh:
            parts = fh.readline().split()[1:]
        nums = [float(p) for p in parts]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0.0)
        return idle, sum(nums)
    except Exception:
        return None


def read_ram() -> tuple[int | None, int | None]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total - vm.available), int(vm.total)
    except ImportError:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None, None
            return int(st.ullTotalPhys - st.ullAvailPhys), int(st.ullTotalPhys)
        except Exception:
            return None, None
    try:
        info = {}
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                info[key] = float(rest.split()[0]) * 1024
        total = info.get("MemTotal")
        avail = info.get("MemAvailable")
        if total is None or avail is None:
            return None, None
        return int(total - avail), int(total)
    except Exception:
        return None, None


def parse_gpu_engine_util(text: str) -> float | None:
    """typeperf CSV of \\GPU Engine(*)\\Utilization Percentage -> busiest engine type's summed %."""
    import re

    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    header = None
    values = None
    for ln in lines:
        cells = [c.strip().strip('"') for c in ln.split('","')]
        if cells and cells[0].startswith('"'):
            cells[0] = cells[0][1:]
        if any("GPU Engine" in c for c in cells):
            header = cells
            values = None
            continue
        if header is not None and "PDH" not in ln:
            values = cells
    if not header or not values:
        return None
    by_type: dict[str, float] = {}
    for name, cell in zip(header[1:], values[1:]):
        try:
            v = float(cell)
        except ValueError:
            continue
        m = re.search(r"engtype_([A-Za-z0-9_ ]+)", name)
        key = m.group(1).strip() if m else name
        by_type[key] = by_type.get(key, 0.0) + v
    if not by_type:
        return None
    return max(0.0, min(100.0, max(by_type.values())))


class _GpuUtilSampler:
    """One long-lived typeperf for GPU engine utilization (Windows). Reading the last value is free."""

    def __init__(self):
        self._proc = None
        self._lock = threading.Lock()
        self._header = ""
        self._last = ""
        self._at = 0.0

    def _start(self) -> None:
        import atexit
        import subprocess

        if self._proc is not None or os.name != "nt" or os.environ.get("WAERHOUSE_NO_GPU_SAMPLER"):
            return
        try:
            from waerhouse.winproc import hidden_kwargs

            proc = subprocess.Popen(
                ["typeperf", r"\GPU Engine(*)\Utilization Percentage", "-si", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True,
                **hidden_kwargs(),
            )
        except Exception:
            self._proc = False
            return
        self._proc = proc

        def read():
            try:
                for line in proc.stdout:
                    with self._lock:
                        if "GPU Engine" in line:
                            self._header = line
                        elif self._header:
                            self._last, self._at = line, time.monotonic()
            except Exception:
                pass

        threading.Thread(target=read, daemon=True, name="resources-gpu-util").start()
        atexit.register(lambda: proc.poll() is None and proc.terminate())

    def read(self) -> float | None:
        self._start()
        with self._lock:
            if not self._last or time.monotonic() - self._at > 10.0:
                return None
            return parse_gpu_engine_util(self._header + chr(10) + self._last)


_GPU_TOTAL: dict = {"value": None, "name": "", "tried": False}


def _gpu_total() -> tuple[int | None, str]:
    if not _GPU_TOTAL["tried"]:
        _GPU_TOTAL["tried"] = True
        try:
            from waerhouse.localgen.hardware import detect_gpu

            info = detect_gpu() or {}
            gb = _num(info.get("vram_gb"))
            _GPU_TOTAL["value"] = int(gb * GB) if gb else None
            _GPU_TOTAL["name"] = str(info.get("name") or "")
        except Exception:
            pass
    return _GPU_TOTAL["value"], _GPU_TOTAL["name"]


def _vram_used() -> int | None:
    try:
        from waerhouse.localgen import vram

        gb = vram.windows_dedicated_gb()
        if gb is not None:
            return int(float(gb) * GB)
        info = vram.vram_info()
        total = _gpu_total()[0]
        if info and total:
            return int(max(0.0, total - float(info[0]) * GB))
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            import glob

            for path in glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"):
                with open(path, encoding="ascii") as fh:
                    return int(fh.read().strip())
        except Exception:
            pass
    return None


def _broker_probe() -> dict | None:
    """The broker's resources payload when waerhouse.scheduler_resources is present (after the broker merges)."""
    try:
        from waerhouse import scheduler_broker  # type: ignore

        return dict(scheduler_broker.get_broker().resources_snapshot() or {})
    except Exception:
        pass
    try:
        from waerhouse import scheduler_resources  # type: ignore

        return dict(scheduler_resources.probe_resources() or {})
    except Exception:
        return None


def _broker_queue() -> list[dict]:
    """Broker queue entries (GET /v1/queue shape) when the broker module is present."""
    try:
        from waerhouse import scheduler_broker  # type: ignore

        rows = (scheduler_broker.get_broker().queue_snapshot() or {}).get("entries") or []
        return [dict(r) for r in rows if isinstance(r, dict)]
    except Exception:
        return []


class LocalSource:
    """In-process source: the desktop app reads its own machine and GPU scheduler."""

    def __init__(self):
        self._cpu = _CpuMeter()
        self._gpu = _GpuUtilSampler()

    def prime(self) -> None:
        self._cpu.read()
        self._gpu.read()

    def resources(self) -> dict:
        """Prefer the broker's probe (waerhouse.scheduler_resources.probe_resources, wh-sched-broker) when
        that module exists; fill any field it leaves null from the desktop's own telemetry (the Windows
        GPU memory counter the status bar used, the GPU Engine utilization sampler, CPU/RAM fallbacks)."""
        base = _broker_probe()
        gpu = dict(base.get("gpu") or {}) if base else {}
        cpu = dict(base.get("cpu") or {}) if base else {}
        ram = dict(base.get("ram") or {}) if base else {}
        if gpu.get("vram_total_bytes") is None or not gpu.get("name"):
            total, name = _gpu_total()
            if gpu.get("vram_total_bytes") is None:
                gpu["vram_total_bytes"] = total
            if not gpu.get("name"):
                gpu["name"] = name
        if gpu.get("vram_used_bytes") is None:
            gpu["vram_used_bytes"] = _vram_used()
        if gpu.get("util_pct") is None:
            gpu["util_pct"] = self._gpu.read()
        if cpu.get("util_pct") is None:
            cpu["util_pct"] = self._cpu.read()
        else:
            self._cpu.read()
        if ram.get("used_bytes") is None or ram.get("total_bytes") is None:
            ram["used_bytes"], ram["total_bytes"] = read_ram()
        return {
            "gpu": {"util_pct": gpu.get("util_pct"), "vram_used_bytes": gpu.get("vram_used_bytes"),
                    "vram_total_bytes": gpu.get("vram_total_bytes"), "name": str(gpu.get("name") or "")},
            "cpu": {"util_pct": cpu.get("util_pct")},
            "ram": {"used_bytes": ram.get("used_bytes"), "total_bytes": ram.get("total_bytes")},
            "ts": _num(base.get("ts")) if base and base.get("ts") is not None else time.time(),
        }

    def queue(self) -> dict:
        entries: list[dict] = []
        broker_rows = _broker_queue()
        if broker_rows:
            entries.extend(broker_rows)
        seen = {str(e.get("job_id") or "") for e in entries}
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            snap = get_scheduler().snapshot() or {}
        except Exception:
            snap = {}
        now_wall = time.time()
        now_mono = time.monotonic()
        run = snap.get("running")
        if isinstance(run, dict) and str(run.get("id") or "") not in seen:
            started = _num(run.get("started"))
            entries.append({
                "job_id": str(run.get("id") or ""), "client_id": str(run.get("agent") or "Waerhouse"),
                "model": str(run.get("model") or run.get("label") or ""), "resource": "gpu", "state": "running",
                "position": 0, "wait_s": (now_wall - started) if started else None, "eta_s": None,
                "enqueued_at": None,
            })
        for i, job in enumerate(snap.get("waiting") or [], start=1):
            if not isinstance(job, dict) or str(job.get("id") or "") in seen:
                continue
            entries.append({
                "job_id": str(job.get("id") or ""), "client_id": str(job.get("agent") or "Waerhouse"),
                "model": str(job.get("model") or job.get("label") or ""), "resource": "gpu", "state": "queued",
                "position": i, "wait_s": _num(job.get("waited_s")), "eta_s": None, "enqueued_at": None,
            })
        return {"entries": entries, "ts": now_wall, "_mono": now_mono}
