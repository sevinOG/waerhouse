"""Take turns on one GPU with Eche: ask it to unload its idle model, and unload ours when it asks.

Waerhouse and Eche each start their own llama-server. On the 24 GB card Eche's chat model (Inkling-2-Mini, ~19.6 GB)
and Waerhouse's Qwen 27B do not fit together, so one side unloads before the other loads. Eche carries the same
protocol in ``core/gpu_share.py``; the two copies share only these files, never imports.

The files sit beside Eche's ``gpu.lock`` (``gpu_resident.lock_file_path().parent``, ``%LOCALAPPDATA%\\EcheGpu`` on
Windows; Eche refuses a lock under a Waerhouse home, so the folder is not under ``%LOCALAPPDATA%\\Waerhouse``):

* ``gpu.resident.<app>[-<pid>].json``: what each process holds (``gpu_resident`` writes ours). Both apps now add
  ``busy`` (calls in flight) and ``last_active``; those only feed status text.
* ``gpu.yield.<target>.<from>-<pid>.json``: "please unload your idle models", one per asking process. The asker
  refreshes ``expires`` while it waits and deletes the file when it has room, gives up, or exits. A dead pid or a
  passed ``expires`` makes the request void (it is removed).

The rules both sides follow:

* A server is never stopped mid-request or mid-stream, and each side stops only servers it started.
* A request is honoured when nothing is in flight here, the model has been loaded for ``min_residency_s`` (no
  ping-pong), and this side has been idle for ``grace_s`` or the request has waited ``fair_wait_s`` (a steady trickle
  of work here cannot starve the other app).
* After yielding, this side does not load again while the asker's request is open (the hand-off, at most
  ``handoff_s``), then loads on demand and asks in turn.
* The asker waits at most ``wait_s`` and then fails clearly. No lock folder, an unreadable file, or nothing held by
  the other app means "no information": the old behaviour (just load).

Logs hold apps, pids, aliases and sizes. Never a key.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

APP = "waerhouse"
PROTOCOL = 1
_YIELD_RE = re.compile(r"^gpu\.yield\.([a-z0-9_-]{1,32})\.([a-z0-9_-]{1,32})-([0-9]{1,10})\.json$")
_RESIDENT_RE = re.compile(r"^gpu\.resident\.([a-z0-9_-]{1,32})\.json$")
REQUEST_TTL_S = 20.0
POLL_S = 1.0
GIB = 1024 ** 3
DEFAULT_RESERVE_GB = 1.5  # Eche's llama.cpp reserve (ECHE_LLAMA_RESERVE_GB)
_NAMES = {"eche": "Eche", "waerhouse": "Waerhouse"}


def _log(event: str, text: str = "", **fields) -> None:
    try:
        from waerhouse.worker_log import log

        log(event, text, **fields)
    except Exception:
        pass


def _env_float(key: str, default: float, low: float = 0.0, high: float = 3600.0) -> float:
    raw = os.environ.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def enabled() -> bool:
    """``WAERHOUSE_GPU_SHARE=off`` (0/false/no) turns the handshake off: the old behaviour."""
    return (os.environ.get("WAERHOUSE_GPU_SHARE") or "").strip().lower() not in ("0", "off", "false", "no")


def wait_s() -> float:
    return _env_float("WAERHOUSE_GPU_SHARE_WAIT_S", 180.0, 0.0, 1800.0)


def min_residency_s() -> float:
    return _env_float("WAERHOUSE_GPU_SHARE_MIN_RESIDENCY_S", 45.0)


def grace_s() -> float:
    return _env_float("WAERHOUSE_GPU_SHARE_GRACE_S", 5.0, 0.0, 600.0)


def fair_wait_s() -> float:
    return _env_float("WAERHOUSE_GPU_SHARE_FAIR_WAIT_S", 30.0)


def handoff_s() -> float:
    return _env_float("WAERHOUSE_GPU_SHARE_HANDOFF_S", 120.0)


def reserve_bytes() -> int:
    return int(_env_float("WAERHOUSE_GPU_SHARE_RESERVE_GB", DEFAULT_RESERVE_GB, 0.0, 64.0) * GIB)


def app_name(app: str) -> str:
    return _NAMES.get(str(app or ""), str(app or "another app"))


# ---- hooks and process state ---------------------------------------------------------------------------------------


def _pid_alive_default(pid: int) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel.GetExitCodeProcess.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.get_last_error() == 5  # access denied: it exists
            try:
                code = wintypes.DWORD(0)
                if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return True
                return code.value == 259  # STILL_ACTIVE
            finally:
                kernel.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def process_started(pid: int) -> float | None:
    """Unix start time of ``pid``, or None when it cannot be told. Lets a reader spot a reused pid."""
    try:
        import psutil  # optional

        return float(psutil.Process(int(pid)).create_time())
    except Exception:
        pass
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel.GetProcessTimes.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
                return None
            ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            return ticks / 1e7 - 11644473600.0
        finally:
            kernel.CloseHandle(handle)
    except Exception:
        return None


def _same_process_default(pid: int, started) -> bool:
    """False only when the live ``pid`` provably started after the file's writer did (the pid was reused)."""
    if started is None:
        return True
    try:
        started = float(started)
    except (TypeError, ValueError):
        return True
    now = process_started(pid)
    if now is None:
        return True
    return abs(now - started) <= 2.0


class _Hooks:
    def __init__(self):
        self.clock = time.time
        self.pid_alive = _pid_alive_default
        self.same_process = _same_process_default
        self.sleep = time.sleep


_hooks = _Hooks()


def _now() -> float:
    return float(_hooks.clock())


def _alive(pid: int) -> bool:
    try:
        return bool(_hooks.pid_alive(int(pid)))
    except Exception:
        return True


class _State:
    def __init__(self):
        self.mu = threading.Lock()
        self.loaded_at = 0.0
        self.last_active = 0.0
        self.handoff_to: dict = {}
        self.watcher: threading.Thread | None = None
        self.stop = threading.Event()
        self.waiting_text = ""


_state = _State()


def install_test_hooks(*, clock=None, pid_alive=None, sleep=None, same_process=None) -> None:
    if same_process is not None:
        _hooks.same_process = same_process
    if clock is not None:
        _hooks.clock = clock
    if pid_alive is not None:
        _hooks.pid_alive = pid_alive
    if sleep is not None:
        _hooks.sleep = sleep


def reset_for_tests() -> None:
    _state.stop.set()
    thread = _state.watcher
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=2)
    with _state.mu:
        _state.loaded_at = 0.0
        _state.last_active = 0.0
        _state.handoff_to.clear()
        _state.watcher = None
        _state.waiting_text = ""
    _state.stop = threading.Event()
    _hooks.clock = time.time
    _hooks.pid_alive = _pid_alive_default
    _hooks.same_process = _same_process_default
    _hooks.sleep = time.sleep


def note_loaded() -> None:
    with _state.mu:
        _state.loaded_at = _now()
        _state.last_active = _state.loaded_at


def note_activity() -> None:
    with _state.mu:
        _state.last_active = _now()


_OWN_START: list = []


def state_fields(busy: int) -> dict:
    with _state.mu:
        last = float(_state.last_active or 0.0)
    out = {"busy": max(0, int(busy or 0)), "last_active": last, "share": PROTOCOL}
    if not _OWN_START:
        _OWN_START.append(process_started(os.getpid()))
    if _OWN_START[0] is not None:
        out["started"] = float(_OWN_START[0])  # Eche's reader uses it to spot a reused pid after a crash
    return out


def waiting_text() -> str:
    """What this process is waiting on right now ('' when nothing), for the status bar."""
    with _state.mu:
        return _state.waiting_text


def _set_waiting(text: str) -> None:
    with _state.mu:
        _state.waiting_text = str(text or "")


# ---- files ---------------------------------------------------------------------------------------------------------


def share_dir() -> Path | None:
    try:
        from waerhouse.gpu_resident import lock_file_path

        lock = lock_file_path()
    except Exception:
        return None
    return None if lock is None else lock.parent


def _read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, payload: dict) -> None:
    from waerhouse.gpu_resident import _atomic_write_text

    _atomic_write_text(path, json.dumps(payload, sort_keys=True))


def _remove(path: Path) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


@dataclass
class Holder:
    app: str
    pid: int
    nbytes: int
    models: tuple = ()
    busy: int = 0
    last_active: float = 0.0


@dataclass
class Holders:
    """Other apps' claims. ``unknown``: a file could not be read (no information)."""

    unknown: bool
    rows: list = field(default_factory=list)

    def by_app(self) -> dict:
        out: dict = {}
        for row in self.rows:
            out.setdefault(row.app, []).append(row)
        return out

    def total(self) -> int:
        return sum(int(row.nbytes) for row in self.rows)


def read_holders(*, me: str = APP, own_pid: int | None = None) -> Holders:
    """Every other process's resident file. Dead pids and this process are skipped. Never raises."""
    own_pid = int(os.getpid() if own_pid is None else own_pid)
    folder = share_dir()
    if folder is None:
        return Holders(True, [])
    try:
        if not folder.is_dir():
            return Holders(False, [])
        names = os.listdir(folder)
    except OSError:
        return Holders(True, [])
    rows: list = []
    unknown = False
    for name in sorted(names):
        if name.endswith(".tmp"):
            continue
        hit = _RESIDENT_RE.fullmatch(name)
        if not hit:
            continue
        data = _read_json(folder / name)
        if data is None:
            unknown = True
            continue
        try:
            pid = int(data.get("pid"))
        except (TypeError, ValueError):
            unknown = True
            continue
        if pid == own_pid or not _alive(pid):
            continue
        try:
            if not _hooks.same_process(pid, data.get("started")):
                continue  # a crashed writer's pid now belongs to another process: no claim
        except Exception:
            pass
        app = str(data.get("app") or "") or hit.group(1).split("-", 1)[0]
        if app == me:
            continue
        models = data.get("models") or []
        if not isinstance(models, list):
            unknown = True
            continue
        total, aliases, bad = 0, [], False
        for row in models:
            try:
                total += max(0, int(row["bytes"]))
                aliases.append(str(row.get("alias") or "?"))
            except (KeyError, TypeError, ValueError, AttributeError):
                bad = True
                break
        if bad:
            unknown = True
            continue
        if total <= 0:
            continue
        try:
            busy = int(data.get("busy") or 0)
        except (TypeError, ValueError):
            busy = 0
        try:
            last = float(data.get("last_active") or 0.0)
        except (TypeError, ValueError):
            last = 0.0
        rows.append(Holder(app, pid, total, tuple(aliases), busy, last))
    return Holders(unknown, rows)


def _request_name(target: str, me: str, pid: int) -> str:
    return f"gpu.yield.{target}.{me}-{int(pid)}.json"


def post_request(target: str, *, need_bytes: int, model: str, me: str = APP) -> Path | None:
    folder = share_dir()
    if folder is None:
        return None
    try:
        path = folder / _request_name(target, me, os.getpid())
        old = _read_json(path) or {}
        payload = {
            "v": PROTOCOL, "target": str(target), "from": str(me), "pid": int(os.getpid()),
            "model": str(model or "")[:120], "need_bytes": max(0, int(need_bytes or 0)),
            "requested": float(old.get("requested") or _now()), "expires": _now() + REQUEST_TTL_S,
            "id": uuid.uuid4().hex[:12],
        }
        _write_json(path, payload)
        return path
    except (OSError, ValueError, TypeError):
        _log("gpu-share", f"could not write a request to {target}")
        return None


def withdraw(target: str, *, me: str = APP) -> None:
    folder = share_dir()
    if folder is not None:
        _remove(folder / _request_name(target, me, os.getpid()))


@dataclass
class Request:
    name: str
    sender: str
    pid: int
    model: str
    need_bytes: int
    requested: float


def pending_requests(me: str = APP) -> list:
    """Valid requests addressed to ``me``, oldest first. Void ones are removed."""
    folder = share_dir()
    if folder is None:
        return []
    try:
        if not folder.is_dir():
            return []
        names = os.listdir(folder)
    except OSError:
        return []
    out, now = [], _now()
    for name in names:
        hit = _YIELD_RE.fullmatch(name)
        if not hit or hit.group(1) != me:
            continue
        path = folder / name
        data = _read_json(path)
        if data is None:
            continue
        try:
            pid = int(data.get("pid"))
            expires = float(data.get("expires"))
            requested = float(data.get("requested"))
        except (TypeError, ValueError):
            continue
        if pid != int(hit.group(3)) or str(data.get("target") or "") != me:
            continue
        if expires < now or not _alive(pid):
            _remove(path)
            continue
        try:
            need = int(data.get("need_bytes") or 0)
        except (TypeError, ValueError):
            need = 0
        out.append(Request(name, str(data.get("from") or hit.group(2)), pid, str(data.get("model") or ""),
                           need, requested))
    out.sort(key=lambda item: (item.requested, item.name))
    return out


# ---- the yielding side ---------------------------------------------------------------------------------------------


def should_yield(*, inflight: int, resident: bool, me: str = APP, requests=None) -> Request | None:
    if not enabled() or not resident or int(inflight or 0) > 0:
        return None
    pending = pending_requests(me) if requests is None else list(requests)
    if not pending:
        return None
    now = _now()
    with _state.mu:
        loaded_at = float(_state.loaded_at or 0.0)
        last = float(_state.last_active or 0.0)
    if loaded_at and now - loaded_at < min_residency_s():
        return None
    oldest = pending[0]
    idle_for = now - last if last else float("inf")
    if idle_for >= grace_s() or now - oldest.requested >= fair_wait_s():
        return oldest
    return None


def mark_handoff(request: Request) -> None:
    with _state.mu:
        _state.handoff_to[request.name] = _now()
    _log("gpu-share-yield", to=request.sender, pid=request.pid, model=request.model)


def handoff_pending(me: str = APP) -> str:
    with _state.mu:
        items = dict(_state.handoff_to)
    if not items:
        return ""
    open_names = {item.name: item.sender for item in pending_requests(me)}
    now, waiting = _now(), ""
    for name, since in items.items():
        if name in open_names and now - since < handoff_s():
            waiting = waiting or open_names[name]
            continue
        with _state.mu:
            _state.handoff_to.pop(name, None)
    return waiting


def ensure_watcher(*, release, inflight, resident, publish=None, me: str = APP) -> bool:
    """Start the one daemon thread that honours requests. ``release(reason) -> bool`` stops our idle servers and
    re-checks that nothing is in flight; ``inflight() -> int``; ``resident() -> bool``; ``publish()`` rewrites our
    resident file so the asker can show "busy"."""
    if not enabled():
        return False
    with _state.mu:
        if _state.watcher is not None and _state.watcher.is_alive():
            return True
        thread = threading.Thread(target=_watch, args=(_state.stop, release, inflight, resident, publish, me),
                                  name="waerhouse-gpu-share", daemon=True)
        _state.watcher = thread
    thread.start()
    return True


def watch_once(*, release, inflight, resident, publish=None, me: str = APP, last_busy=None):
    """One watcher pass (the thread loops this). Returns the busy count it published, for the next pass."""
    if not resident():
        return last_busy
    busy = int(inflight() or 0)
    pending = pending_requests(me)
    if pending and publish is not None and last_busy != busy:
        try:
            publish()
            last_busy = busy
        except Exception:
            pass
    chosen = should_yield(inflight=busy, resident=True, me=me, requests=pending)
    if chosen is not None and release(f"yield to {chosen.sender}"):
        mark_handoff(chosen)
        last_busy = None
    return last_busy


def _watch(stop, release, inflight, resident, publish, me) -> None:
    last_busy = None
    while not stop.is_set():
        try:
            last_busy = watch_once(release=release, inflight=inflight, resident=resident, publish=publish, me=me,
                                   last_busy=last_busy)
        except Exception as exc:
            _log("gpu-share", f"watcher error {type(exc).__name__}")
        stop.wait(POLL_S)


# ---- the asking side -----------------------------------------------------------------------------------------------


def wait_text(app: str, holders: Holders | None = None) -> str:
    name = app_name(app)
    rows = [row for row in (holders.rows if holders is not None else []) if row.app == app]
    model = ""
    for row in rows:
        if row.models:
            model = str(row.models[0]).split(":", 1)[-1]
            break
    what = f" ({model})" if model else ""
    if any(row.busy > 0 for row in rows):
        return f"Waiting for {name} to finish{what} so it can free the GPU…"
    return f"Asking {name} to unload its model{what} to free the GPU…"


def make_room(*, need_bytes: int, model: str, own_bytes: int = 0, total_bytes: int, on_wait=None,
              timeout_s: float | None = None, me: str = APP) -> str:
    """Before loading ``model`` (``need_bytes``): make sure the other app's idle model is gone.

    Returns ``fit`` (room now; any request we posted stays open until ``withdraw_all``), ``no-info`` (no lock folder, an unreadable file, nothing held elsewhere, or it would
    not fit even with the other app gone: load as before), or ``timeout`` (the other app stayed busy). Blocks the
    calling thread, polling every second; ``on_wait(text)`` is called on every poll."""
    if not enabled():
        return "no-info"
    reserve = reserve_bytes()

    def fits(holders: Holders) -> bool:
        return int(need_bytes) + int(own_bytes) + holders.total() + reserve <= int(total_bytes)

    # Let an app we just yielded to load first.
    start = _now()
    while True:
        other = handoff_pending(me)
        if not other or _now() - start >= handoff_s():
            break
        text = f"Letting {app_name(other)} load its model first…"
        _set_waiting(text)
        if on_wait is not None:
            on_wait(text)
        _hooks.sleep(POLL_S)
    holders = read_holders(me=me)
    if holders.unknown or not holders.rows:
        _set_waiting("")
        return "no-info"
    if fits(holders):
        _set_waiting("")
        return "fit"
    if int(need_bytes) + int(own_bytes) + reserve > int(total_bytes):
        _set_waiting("")
        return "no-info"
    limit = wait_s() if timeout_s is None else float(timeout_s)
    deadline = _now() + max(0.0, limit)
    asked: set = set()
    keep = False
    try:
        while True:
            for app in sorted(holders.by_app()):
                if app != me and post_request(app, need_bytes=need_bytes, model=model, me=me) is not None:
                    if app not in asked:
                        _log("gpu-share-ask", to=app, model=model, need_mib=int(need_bytes) // (1 << 20))
                    asked.add(app)
            if not asked:
                return "no-info"
            text = wait_text(sorted(asked)[0], holders)
            _set_waiting(text)
            if on_wait is not None:
                on_wait(text)
            if _now() >= deadline:
                _log("gpu-share-timeout", model=model, waited_s=round(limit, 1))
                return "timeout"
            _hooks.sleep(min(POLL_S, max(0.0, deadline - _now())))
            holders = read_holders(me=me)
            if holders.unknown:
                return "no-info"
            if not holders.rows or fits(holders):
                keep = True
                return "fit"
    finally:
        if not keep:
            for app in asked:
                withdraw(app, me=me)
        _set_waiting("")


def withdraw_all(*, me: str = APP) -> None:
    """Remove every request this process posted. Call after a load that ``make_room`` cleared, once the new server
    is in our resident file: until then the open request keeps the other app in its hand-off, so it cannot load into
    the room we are about to take."""
    folder = share_dir()
    if folder is None:
        return
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        hit = _YIELD_RE.fullmatch(name)
        if hit and hit.group(2) == me and int(hit.group(3)) == os.getpid():
            _remove(folder / name)


def holder_line(*, me: str = APP, own_rows=None) -> str:
    """'GPU: Eche · Inkling-2-Mini 19.6 GB (busy)' / 'GPU: Waerhouse · …' / 'GPU: free' / '' when unknown."""
    holders = read_holders(me=me)
    parts = []
    for row in own_rows or []:
        try:
            alias = str(row.get("alias") or "").split(":", 1)[-1]
            parts.append(f"Waerhouse · {alias} {int(row.get('bytes') or 0) / GIB:.1f} GB")
        except Exception:
            continue
    for app, rows in sorted(holders.by_app().items()):
        size = sum(r.nbytes for r in rows) / GIB
        names = ", ".join(str(m).split(":", 1)[-1] for r in rows for m in r.models) or "?"
        busy = " (busy)" if any(r.busy > 0 for r in rows) else ""
        parts.append(f"{app_name(app)} · {names} {size:.1f} GB{busy}")
    if not parts:
        return "" if holders.unknown else "GPU: free"
    return "GPU: " + " | ".join(parts) + (" (some info unreadable)" if holders.unknown else "")


def others_line(*, me: str = APP) -> str:
    """'Eche · Inkling-2-Mini 19.6 GB (busy)' for what other apps hold on the GPU; '' when nothing or unknown."""
    holders = read_holders(me=me)
    parts = []
    for app, rows in sorted(holders.by_app().items()):
        size = sum(r.nbytes for r in rows) / GIB
        names = ", ".join(str(m).split(":", 1)[-1] for r in rows for m in r.models) or "?"
        busy = " (busy)" if any(r.busy > 0 for r in rows) else ""
        parts.append(f"{app_name(app)} · {names} {size:.1f} GB{busy}")
    return " | ".join(parts)
