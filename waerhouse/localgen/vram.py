"""VRAM free/total, logged before and after each GPU phase (logs/gpu.log)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys

_LOG = logging.getLogger("waerhouse.gpu")
_READY = False


def vram_info() -> tuple[float, float] | None:
    """(free_gb, total_gb) from torch when it is already loaded. Never imports torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gb = float(1024 ** 3)
            return float(free) / gb, float(total) / gb
    except Exception:
        return None
    return None


_OLLAMA: dict = {"session": None, "base": ""}


def set_ollama(session, base: str) -> None:
    """The scheduler tells us where Ollama is, so /api/ps can be part of every reading."""
    if session is not None:
        _OLLAMA["session"] = session
    if base:
        _OLLAMA["base"] = str(base).rstrip("/")


def torch_reserved_gb() -> float | None:
    """VRAM held by this process's torch allocator (after empty_cache this should be ~0)."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            return float(torch.cuda.memory_reserved()) / float(1024 ** 3)
    except Exception:
        return None
    return None


def ollama_vram() -> tuple[float, list[str]] | None:
    """(sum of size_vram in GB, ["model=GB", ...]) from Ollama /api/ps, or None when unreachable."""
    session, base = _OLLAMA["session"], _OLLAMA["base"]
    if session is None or not hasattr(session, "get"):
        return None
    try:
        data = session.get((base or "http://localhost:11434") + "/api/ps", timeout=2).json()
        rows = data.get("models") or []
        total, parts = 0.0, []
        for row in rows:
            gb = float(row.get("size_vram") or 0) / float(1024 ** 3)
            total += gb
            size = float(row.get("size") or 0) / float(1024 ** 3)
            label = f"{row.get('name') or row.get('model')}={gb:.1f}"
            if size > 0:
                label += f"/{size:.1f}"
                if gb < size * 0.98:
                    label += " PARTLY-ON-CPU"  # size_vram below size: layers were placed on the CPU
            parts.append(label)
        return total, parts
    except Exception:
        return None


_SAMPLER: dict = {"proc": None, "value": None, "at": 0.0, "lock": None}


def _start_sampler() -> None:
    """One long-lived `typeperf` streams the Windows GPU memory counter; reading the latest value
    costs nothing (a one-shot typeperf takes over a second, too slow for every log line)."""
    import atexit
    import threading
    import time

    from waerhouse.winproc import hidden_kwargs

    if _SAMPLER["proc"] is not None or os.environ.get("WAERHOUSE_NO_GPU_SAMPLER"):
        return
    try:
        proc = subprocess.Popen(
            ["typeperf", "\\GPU Adapter Memory(*)\\Dedicated Usage", "-si", "2"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True,
            **hidden_kwargs(),
        )
    except Exception:
        _SAMPLER["proc"] = False
        return
    _SAMPLER["proc"] = proc

    def read():
        try:
            for line in proc.stdout:
                value = parse_typeperf(line)
                if value is not None:
                    _SAMPLER["value"], _SAMPLER["at"] = value, time.monotonic()
        except Exception:
            pass

    threading.Thread(target=read, daemon=True).start()
    atexit.register(lambda: proc.poll() is None and proc.terminate())


def windows_dedicated_gb() -> float | None:
    """Dedicated GPU memory in use, system-wide (Ollama, torch, the desktop, the stream encoder),
    from the Windows GPU Adapter Memory counter. The newest sample (at most ~10 s old). Best effort."""
    import time

    if os.name != "nt":
        return None
    _start_sampler()
    value, at = _SAMPLER["value"], _SAMPLER["at"]
    if value is None or time.monotonic() - at > 10.0:
        return None
    return value


def parse_typeperf(text: str) -> float | None:
    values = []
    for line in (text or "").splitlines():
        cells = [c.strip().strip('"') for c in line.split('","')]
        if len(cells) < 2 or "PDH" in cells[0] or "\\" in line.split(",")[1]:
            continue
        for cell in cells[1:]:
            try:
                values.append(float(cell.strip('"')))
            except ValueError:
                continue
        if values:
            break
    if not values:
        return None
    return max(values) / float(1024 ** 3)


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
        handler = RotatingFileHandler(folder / "gpu.log", maxBytes=512_000, backupCount=2, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        _LOG.addHandler(handler)
        _LOG.setLevel(logging.INFO)
    except Exception:
        pass


def log_vram(label: str, **extra) -> tuple[float, float] | None:
    """One line: `<label> vram free=X GB total=Y GB`. Best effort, never raises."""
    try:
        _setup()
        info = vram_info()
        bits = " ".join(f"{k}={v}" for k, v in extra.items() if v not in ("", None))
        parts = []
        if info is None:
            parts.append("torch=not-loaded")
        else:
            parts.append(f"torch_free={info[0]:.1f}GB torch_total={info[1]:.1f}GB")
            reserved = torch_reserved_gb()
            if reserved is not None:
                parts.append(f"torch_reserved={reserved:.2f}GB")
        ps = ollama_vram()
        if ps is not None:
            parts.append(f"ollama_size_vram={ps[0]:.1f}GB [{' '.join(ps[1])}]")
        used = windows_dedicated_gb()
        if used is not None:
            parts.append(f"gpu_dedicated_used={used:.1f}GB")
        _LOG.info("%s vram %s %s", label, " ".join(parts), bits)
        return info
    except Exception:
        return None
