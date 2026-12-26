"""gpu.resident.waerhouse.json: what this process holds on the GPU, for Eche to read.

Eche (sevinOG/eche, the llama.cpp series) shares the card through a file lock, ``gpu.lock``, and one advisory file per
app beside it: ``gpu.resident.<app>.json``. Eche unions every such file. A missing file contributes nothing, a corrupt
or unreadable one makes the whole view unknown (Eche then fails closed), and an entry whose pid is dead is ignored.
This module writes and clears Waerhouse's own file. It never reads or touches another app's file or the lock itself.

The format is Eche's ``write_resident_file`` exactly::

    {"app": "waerhouse", "pid": <this process>, "updated": <unix time>,
     "models": [{"alias": "...", "bytes": <int >= 0>, "since": <unix time>}]}

written as ``json.dumps(..., sort_keys=True)`` through a unique ``*.tmp`` in the same folder and ``os.replace``.

What is listed (only what this process actually holds):
  * each llama-server this app started and that is still running (loading counts), sized from its GGUF, mmproj, the
    KV cache for its ``-c``/``-ctk`` and a compute allowance;
  * the diffusers pipeline the in-process media engine keeps loaded;
  * a media job running on the GPU queue that the engine pipeline does not already cover (a worker subprocess), sized
    as the whole usable card, since Waerhouse never shares the card with a media job.
Ollama models are not listed: they live in the Ollama process and Eche already counts them through ``/api/ps``.
A size that cannot be worked out is written as the whole card, never as 0: an unknown size must not look free.

The lock path follows Eche's ``core.gpu_lock.lock_file_path``: ``ECHE_GPU_LOCK`` when absolute, otherwise
``%LOCALAPPDATA%\\EcheGpu\\gpu.lock`` on Windows and ``~/.local/share/eche-gpu/gpu.lock`` elsewhere. Eche refuses a lock
under a Waerhouse home, so this module writes nothing in that case. Writing never raises into the caller and the
scheduler's behaviour does not depend on it. Logs hold the app, pid, aliases and sizes only, never a key.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

APP = "waerhouse"
FILE_NAME = f"gpu.resident.{APP}.json"
GIB = 1024 ** 3
COMPUTE_ALLOWANCE = GIB // 2  # Eche's residency.COMPUTE_ALLOWANCE
FALLBACK_CARD_BYTES = 24 * GIB
# llama.cpp KV bytes per element, as Eche's residency._KV_BYTES.
_KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}

_LOCK = threading.RLock()
_last: list | None = None  # the models last written, to skip identical rewrites
_last_path: Path | None = None
_last_busy = None
_warned: set[str] = set()
_atexit = False
_exiting = False  # set at interpreter exit: later syncs (servers stopping) must not put the file back


def default_lock_path() -> Path:
    if os.name == "nt":
        base = (os.environ.get("LOCALAPPDATA") or "").strip()
        if not base:
            base = str(Path.home() / "AppData" / "Local")
        return Path(base) / "EcheGpu" / "gpu.lock"
    return Path.home() / ".local" / "share" / "eche-gpu" / "gpu.lock"


def _under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except (OSError, ValueError):
        return False
    return True


def _forbidden(path: Path) -> bool:
    homes = []
    try:
        from waerhouse.paths import data_dir

        homes.append(Path(data_dir()))
    except Exception:
        pass
    home = Path.home()
    homes += [home / "Waerhouse", home / ".waerhouse", home / "AppData" / "Local" / "Waerhouse"]
    return any(_under(path, item) for item in homes)


def lock_file_path() -> Path | None:
    """Eche's lock file, or None when Eche itself would refuse that location (then nothing is written)."""
    override = (os.environ.get("ECHE_GPU_LOCK") or "").strip()
    path = None
    if override:
        candidate = Path(override)
        if candidate.is_absolute():
            path = candidate
        else:
            _warn_once("relative", "ECHE_GPU_LOCK is not absolute; using the default path")
    if path is None:
        path = default_lock_path()
    if _forbidden(path):
        _warn_once("forbidden", "the GPU lock path is under a Waerhouse home; not writing the resident file")
        return None
    return path


def resident_path() -> Path | None:
    lock = lock_file_path()
    return None if lock is None else lock.parent / FILE_NAME


def _warn_once(key: str, text: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    _log("gpu-resident-skip", text)


def _log(event: str, text: str = "", **fields) -> None:
    try:
        from waerhouse.worker_log import log

        log(event, text, **fields)
    except Exception:
        pass


# ---- sizes ---------------------------------------------------------------------------------------------------------

def _card_bytes() -> int:
    """The whole usable card: what an unknown size is counted as."""
    try:
        from waerhouse import gpu_scheduler

        sched = gpu_scheduler._SINGLETON
        if sched is not None:
            return int(sched.budget.total)
    except Exception:
        pass
    return FALLBACK_CARD_BYTES


def _arg(body: list, *names: str) -> str:
    for index, item in enumerate(body or []):
        if item in names and index + 1 < len(body):
            return str(body[index + 1])
    return ""


_SHARD = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def _shards(gguf: str) -> list[str]:
    """A split GGUF (name-00001-of-00003.gguf) loads every part: size them all. A missing part raises OSError."""
    path = Path(gguf)
    hit = _SHARD.match(path.name)
    if not hit:
        return [str(path)]
    count = int(hit.group("count"))
    if count < 1 or count > 999:
        return [str(path)]
    stem = hit.group("stem")
    return [str(path.with_name(f"{stem}-{index:05d}-of-{count:05d}.gguf")) for index in range(1, count + 1)]


def llama_bytes(gguf: str, mmproj: str, body: list) -> int:
    """VRAM a llama-server takes: weights + mmproj + KV cache (from -c and -ctk) + a compute allowance.

    An unreadable GGUF is the whole card. A header without layer/head counts keeps at least weights x 1.12 (the
    scheduler's own KV overhead) so a parse miss never looks smaller than the file."""
    try:
        weights = sum(os.path.getsize(part) for part in _shards(gguf))
    except (OSError, TypeError, ValueError):
        return _card_bytes()
    extra = 0
    if mmproj:
        try:
            extra = os.path.getsize(mmproj)
        except (OSError, TypeError, ValueError):
            return _card_bytes()
    try:
        ctx = int(_arg(body, "-c", "--ctx-size") or 0)
    except ValueError:
        ctx = 0
    kv_type = (_arg(body, "-ctk", "--cache-type-k") or "f16").strip().lower()
    kv = 0
    try:
        from waerhouse.runtime.gguf import _header_num, read_header

        header = read_header(gguf) or {}
        arch = str(header.get("general.architecture") or "")
        blocks = _header_num(header, arch, "block_count")
        n_kv = _header_num(header, arch, "attention.head_count_kv")
        n_embd = _header_num(header, arch, "embedding_length")
        n_head = _header_num(header, arch, "attention.head_count")
        head_dim = (n_embd / n_head) if n_head else 0.0
        if blocks and n_kv and head_dim and ctx > 0:
            kv = int(2.0 * blocks * n_kv * head_dim * ctx * _KV_BYTES.get(kv_type, 2.0))
    except Exception:
        kv = 0
    from waerhouse.gpu_budget import KV_OVERHEAD

    total = max(weights + kv, int(weights * KV_OVERHEAD)) + extra + COMPUTE_ALLOWANCE
    offloaded = _moe_offloaded_bytes(header if 'header' in locals() else {}, weights, body)
    if offloaded > 0:
        total = max(extra + COMPUTE_ALLOWANCE, total - offloaded)
    return int(total)


def _moe_offloaded_bytes(header: dict, weights: int, body: list) -> int:
    """Bytes of MoE expert weights kept on CPU by --cpu-moe, --n-cpu-moe, or -ot ...ffn_.*_exps=CPU."""
    if not body or weights <= 0:
        return 0
    try:
        from waerhouse.runtime.gguf import moe_info

        info = moe_info(header)
        if info is None:
            return 0
        expert_total = int(weights * info.expert_share)
        if expert_total <= 0:
            return 0
        if "--cpu-moe" in body or "-cmoe" in body:
            return expert_total
        ncpu_raw = _arg(body, "--n-cpu-moe", "-ncmoe")
        if ncpu_raw:
            n_cpu = max(0, int(ncpu_raw))
            if n_cpu <= 0:
                return 0
            if info.moe_layers <= 0 or n_cpu >= info.moe_layers:
                return expert_total
            return int(round(expert_total * (n_cpu / float(info.moe_layers))))
        ot_raw = _arg(body, "-ot", "--override-tensor")
        if ot_raw and "exps=cpu" in ot_raw.lower():
            hit = re.search(r"blk\\\.\(([^)]+)\)", ot_raw)
            if not hit:
                return expert_total
            count = len([part for part in hit.group(1).split("|") if part.strip()])
            if info.moe_layers <= 0 or count >= info.moe_layers:
                return expert_total
            return int(round(expert_total * (count / float(info.moe_layers))))
    except Exception:
        return 0
    return 0


def _torch_reserved() -> int:
    torch = sys.modules.get("torch")
    if torch is None:
        return 0
    try:
        if torch.cuda.is_available():
            return int(torch.cuda.memory_reserved())
    except Exception:
        return 0
    return 0


# ---- what this process holds ---------------------------------------------------------------------------------------

def collect() -> list[dict]:
    """Rows of {alias, bytes, since} for what this process holds on the GPU right now. Never raises."""
    rows: list[dict] = []
    try:
        from waerhouse.providers import llamacpp_server

        manager = llamacpp_server._MANAGER
        servers = manager.running() if manager is not None else []
    except Exception:
        servers = []
    for srv in servers:
        try:
            alias = "llamacpp:" + (str(srv.model or "").strip() or "default")
            nbytes = int(getattr(srv, "vram_bytes", 0) or 0) or _card_bytes()
            rows.append({"alias": alias, "bytes": nbytes, "since": float(getattr(srv, "started_wall", 0.0) or 0.0)})
        except Exception:
            rows.append({"alias": "llamacpp:unknown", "bytes": _card_bytes(), "since": 0.0})
    pipe_key = ""
    try:
        from waerhouse.localgen.engine import LocalMediaEngine

        eng = LocalMediaEngine._instance
        if eng is not None and eng._pipe is not None:
            pipe_key = str(eng._pipe_key or "diffusers:pipeline")
        if pipe_key and getattr(eng, "_pipe_mode", "") != "cpu":  # a CPU pipeline holds no VRAM
            nbytes = max(_torch_reserved(), int(getattr(eng, "_pipe_bytes", 0) or 0))
            rows.append({"alias": pipe_key, "bytes": nbytes or _card_bytes(),
                         "since": float(getattr(eng, "_pipe_since", 0.0) or 0.0)})
    except Exception:
        pass
    try:
        from waerhouse import gpu_scheduler

        sched = gpu_scheduler._SINGLETON
        if sched is not None:
            # No sched._cv here: the queue calls sync() from its publisher, and taking its lock under _LOCK could
            # deadlock. One attribute read is atomic.
            job = sched._current
            key = str(job.model_key) if job is not None and not job.idle else ""
            started = float(job.started or 0.0) if job is not None else 0.0
            if key.startswith("diffusers:") and not pipe_key:
                rows.append({"alias": key, "bytes": _card_bytes(), "since": started})
    except Exception:
        pass
    return rows


# ---- the file ------------------------------------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    """Eche's residency._atomic_write_text: a unique temp beside the file, fsync, os.replace with retries."""
    dest = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(dest)
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(
        parent, f"{os.path.basename(dest)}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        last: Exception | None = None
        for attempt in range(5):
            try:
                os.replace(tmp, dest)
                return
            except OSError as exc:
                last = exc
                if attempt < 4:
                    time.sleep(0.02)
        if last is not None:
            raise last
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def payload(models: list[dict], *, pid: int | None = None, updated: float | None = None,
            extra: dict | None = None) -> dict:
    body = {
        "app": APP,
        "pid": int(os.getpid() if pid is None else pid),
        "models": [
            {"alias": str(row["alias"]), "bytes": max(0, int(row["bytes"])), "since": float(row.get("since") or 0.0)}
            for row in models
        ],
        "updated": float(time.time() if updated is None else updated),
    }
    for key, value in dict(extra or {}).items():
        # Advisory status for the other app (waerhouse.gpu_share): busy / last_active. Never overrides the claim.
        if key not in body and isinstance(value, (int, float)) and not isinstance(value, bool):
            body[str(key)] = value
    return body


def busy_count() -> int:
    """Requests running on our llama-servers, plus 1 while the GPU queue runs a job. Never raises."""
    busy = 0
    try:
        from waerhouse.providers import llamacpp_server

        manager = llamacpp_server._MANAGER
        for srv in (manager.running() if manager is not None else []):
            busy += max(0, int(getattr(srv, "inflight", 0) or 0))
    except Exception:
        pass
    try:
        from waerhouse import gpu_scheduler

        sched = gpu_scheduler._SINGLETON
        job = sched._current if sched is not None else None
        if job is not None and not job.idle:
            busy += 1
    except Exception:
        pass
    return busy


def _share_fields() -> dict | None:
    try:
        from waerhouse import gpu_share

        if not gpu_share.enabled():
            return None
        return gpu_share.state_fields(busy_count())
    except Exception:
        return None


def disabled() -> bool:
    return bool((os.environ.get("WAERHOUSE_NO_GPU_RESIDENT") or "").strip())


def sync(*, force: bool = False) -> bool:
    """Rewrite this process's resident file from what it holds now (an empty list when nothing). True when written."""
    global _last, _last_path, _last_busy, _atexit
    if disabled() or _exiting:
        return False
    with _LOCK:
        try:
            path = resident_path()
            if path is None:
                return False
            models = collect()
            extra = _share_fields()
            busy = (extra or {}).get("busy")
            same = (not force and _last == models and _last_busy == busy and _last_path == path and path.is_file())
            if same:
                return False
            body = payload(models, extra=extra)
            _atomic_write_text(path, json.dumps(body, sort_keys=True))
            changed = _last is None or [r["alias"] for r in _last] != [r["alias"] for r in models]
            _last, _last_path, _last_busy = models, path, busy
            if not _atexit:
                _atexit = True
                atexit.register(_at_exit)
            if changed:
                _log("gpu-resident", app=APP, pid=body["pid"],
                     models=",".join(f"{r['alias']}={r['bytes'] // (1 << 20)}MiB" for r in body["models"]) or "none")
            return True
        except Exception as exc:
            _warn_once("write:" + type(exc).__name__, f"could not write the resident file ({type(exc).__name__})")
            return False


def clear() -> bool:
    """Remove this process's file when it still names this pid (app exit). True when removed."""
    global _last, _last_path
    with _LOCK:
        try:
            path = resident_path()
        except Exception:
            path = None
        if path is None:
            return False
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if int(data.get("pid")) != os.getpid():
                return False
            os.remove(path)
        except (OSError, ValueError, TypeError, AttributeError):
            return False
        _last, _last_path = None, None
        _log("gpu-resident-clear", app=APP, pid=os.getpid())
        return True


def _at_exit() -> None:
    global _exiting
    _exiting = True
    clear()


def reset_for_tests() -> None:
    global _last, _last_path, _exiting
    with _LOCK:
        _last, _last_path, _exiting = None, None, False
        _warned.clear()
