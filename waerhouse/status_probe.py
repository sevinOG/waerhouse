"""What is running right now, for the always-visible status bar: Waerhouse's own llama-server, the model Ollama has
loaded (/api/ps), GPU queue jobs, bridge requests waiting, and outside processes that use the GPU or this app's data
(another llama-server, a debug script such as wh_*.py or `python -m waerhouse...` started from a terminal).

Cheap by design: one process snapshot (Toolhelp on Windows, /proc elsewhere), a command line read only for python and
llama-server processes, one /api/ps call with a short timeout, and the GPU memory counter's last sample. The result is
cached for a couple of seconds; the window asks from a background thread, so nothing here can block the UI."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

CACHE_S = 2.0
_CACHE: dict = {"at": 0.0, "value": None}
_LOCK = threading.Lock()
_DEBUG_RE = re.compile(r"(waerhouse|\bwh_[\w-]+\.py)", re.IGNORECASE)
_PY_NAMES = {"python.exe", "pythonw.exe", "python", "python3", "pythonw"}
_LLAMA_NAMES = {"llama-server.exe", "llama-server"}


# --- processes ---------------------------------------------------------------------------------------------------

def list_processes() -> list[dict]:
    """[{pid, ppid, name, cmdline}] with cmdline only for python and llama-server processes. Best effort: []."""
    try:
        return _windows_processes() if os.name == "nt" else _proc_processes()
    except Exception:
        return []


def _proc_processes() -> list[dict]:
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            name = stat[stat.index("(") + 1:stat.rindex(")")]
            ppid = int(stat[stat.rindex(")") + 2:].split()[1])
            cmd = ""
            if name.lower() in _PY_NAMES or name.lower().startswith("python") or "llama-server" in name:
                cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            out.append({"pid": int(entry.name), "ppid": ppid, "name": name, "cmdline": cmd})
        except Exception:
            continue
    return out


def _windows_processes() -> list[dict]:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260)]

    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return []
    out = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            name = entry.szExeFile
            row = {"pid": int(entry.th32ProcessID), "ppid": int(entry.th32ParentProcessID), "name": name,
                   "cmdline": ""}
            if name.lower() in _PY_NAMES or name.lower() in _LLAMA_NAMES:
                row["cmdline"] = _windows_cmdline(row["pid"])
            out.append(row)
            ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snap)
    return out


def _windows_cmdline(pid: int) -> str:
    """The process's command line via NtQueryInformationProcess(ProcessCommandLineInformation), '' when denied."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        size = wintypes.ULONG(0)
        buf = ctypes.create_string_buffer(8192)
        status = ntdll.NtQueryInformationProcess(handle, 60, buf, ctypes.sizeof(buf), ctypes.byref(size))
        if status != 0:
            return ""

        class UNICODE_STRING(ctypes.Structure):
            _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                        ("Buffer", ctypes.c_void_p)]

        us = UNICODE_STRING.from_buffer(buf)
        if not us.Buffer or not us.Length:
            return ""
        return ctypes.wstring_at(us.Buffer, us.Length // 2)
    except Exception:
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _arg(cmd: str, *flags: str) -> str:
    parts = _split(cmd)
    for i, part in enumerate(parts):
        for flag in flags:
            if part == flag and i + 1 < len(parts):
                return parts[i + 1]
            if part.startswith(flag + "="):
                return part.split("=", 1)[1]
    return ""


def _split(cmd: str) -> list[str]:
    return [a.strip('"') for a in re.findall(r'"[^"]*"|\S+', cmd or "")]


def _family(rows: list[dict], pid: int) -> set[int]:
    """This process, its ancestors and its descendants (the venv launcher, generation workers, our llama-server)."""
    by_pid = {r["pid"]: r for r in rows}
    fam = {pid}
    cur = by_pid.get(pid)
    for _ in range(4):
        if cur is None or not cur.get("ppid") or cur["ppid"] in fam:
            break
        fam.add(cur["ppid"])
        cur = by_pid.get(cur["ppid"])
    children: dict[int, list[int]] = {}
    for r in rows:
        children.setdefault(r.get("ppid") or 0, []).append(r["pid"])
    stack = [pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in fam:
                fam.add(child)
                stack.append(child)
    return fam


def classify(rows: list[dict], *, own_pid: int, managed_pids: set[int]) -> list[dict]:
    """Outside processes worth showing: llama-servers this app did not start, and python processes running
    Waerhouse code or a wh_*.py debug script that are not this app (or its launcher/children)."""
    family = _family(rows, own_pid)
    out = []
    for r in rows:
        name = str(r.get("name") or "").lower()
        pid = int(r.get("pid") or 0)
        cmd = str(r.get("cmdline") or "")
        if name in _LLAMA_NAMES:
            if pid in managed_pids:
                continue
            model = Path(_arg(cmd, "-m", "--model").replace("\\", "/")).name
            port = _arg(cmd, "--port")
            owner = "Ollama" if "ollama" in cmd.lower() else ("Waerhouse" if pid in family else "outside")
            label = "llama-server" + (f" {model}" if model and owner != "Ollama" else "") + (f" :{port}" if port else "")
            out.append({"kind": "llama-server", "pid": pid, "owner": owner, "model": model, "port": port,
                        "label": f"{label} ({owner})"})
        elif name in _PY_NAMES or name.startswith("python"):
            if pid in family or not _DEBUG_RE.search(cmd):
                continue
            parts = _split(cmd)
            what = ""
            if "-m" in parts and parts.index("-m") + 1 < len(parts):
                what = "-m " + parts[parts.index("-m") + 1]
            else:
                what = next((Path(p.replace("\\", "/")).name for p in parts[1:] if p.endswith(".py")), "python")
            if what == "-m waerhouse.bridge":
                continue  # a bridge CLI call: over in a second
            out.append({"kind": "python", "pid": pid, "label": f"{what} (pid {pid})"})
    return out


# --- the snapshot ------------------------------------------------------------------------------------------------

def _managed() -> list[dict]:
    try:
        from waerhouse.providers.llamacpp_server import get_manager

        rows = []
        for row in get_manager().status():
            rows.append({"model": row.get("model") or "", "port": row.get("port") or "", "pid": row.get("pid") or 0,
                         "inflight": int(row.get("inflight") or 0), "keep_alive_s": row.get("keep_alive_s"),
                         "unloads_in_s": row.get("unloads_in_s")})
        return rows
    except Exception:
        return []


def _ollama(session, base: str) -> list[dict]:
    if session is None:
        return []
    try:
        data = session.get(base.rstrip("/") + "/api/ps", timeout=0.6).json()
    except Exception:
        return []
    out = []
    for row in (data or {}).get("models") or []:
        out.append({"name": str(row.get("name") or row.get("model") or ""),
                    "vram_gb": round(float(row.get("size_vram") or 0) / float(1024 ** 3), 1)})
    return out


def _queue() -> dict:
    try:
        from waerhouse.gpu_scheduler import get_scheduler

        snap = get_scheduler().snapshot()
        running = snap.get("running") or None
        waiting = list(snap.get("waiting") or [])
        running_row = None
        if running:
            running_row = {"label": running.get("label") or "", "agent": running.get("agent") or "",
                           "phase": running.get("phase") or "", "started": running.get("started"),
                           "swap": bool(running.get("swap")), "wait_text": running.get("wait_text") or ""}
        return {"running": running_row, "waiting": len(waiting), "waiting_jobs": waiting}
    except Exception:
        return {"running": None, "waiting": 0}


def _bridge_waiting(home) -> int:
    try:
        from waerhouse import bridge

        root = bridge.bridge_dir(home)
        return sum(1 for p in (root / "inbox").glob("*.json") if not (root / "outbox" / p.name).exists())
    except Exception:
        return 0


def _gpu_used() -> float | None:
    try:
        from waerhouse.localgen.vram import windows_dedicated_gb

        value = windows_dedicated_gb()
        return round(value, 1) if value is not None else None
    except Exception:
        return None


def snapshot(*, home=None, session=None, ollama_base: str = "http://127.0.0.1:11434", processes=None,
             own_pid: int | None = None, use_cache: bool = True) -> dict:
    now = time.monotonic()
    with _LOCK:
        if use_cache and _CACHE["value"] is not None and now - _CACHE["at"] < CACHE_S:
            return _CACHE["value"]
    managed = _managed()
    rows = list_processes() if processes is None else processes
    external = classify(rows, own_pid=os.getpid() if own_pid is None else own_pid,
                        managed_pids={m["pid"] for m in managed if m.get("pid")})
    value = {"llama": managed, "ollama": _ollama(session, ollama_base), "queue": _queue(),
             "bridge_waiting": _bridge_waiting(home), "gpu_used_gb": _gpu_used(), "external": external,
             "runtime": _runtime(managed), "gpu_share": _gpu_share()}
    with _LOCK:
        _CACHE.update(at=time.monotonic(), value=value)
    return value


def _gpu_share() -> dict:
    """Who else holds the GPU (Eche's model) and what we are waiting on, from the files beside Eche's gpu.lock."""
    try:
        from waerhouse import gpu_share

        if not gpu_share.enabled():
            return {}
        return {"others": gpu_share.others_line(), "waiting": gpu_share.waiting_text()}
    except Exception:
        return {}


def _runtime(managed: list | None = None) -> dict:
    """The stable loopback: `runtime :<port>` plus the alias llama-server has loaded."""
    port = 8090
    error = ""
    try:
        from waerhouse.runtime.config import RuntimeConfig
        from waerhouse.runtime.gateway import gateway_state
        from waerhouse.store import Store

        port = RuntimeConfig.from_settings(Store().settings()).port
        error = str(gateway_state().get("line") or "")
    except Exception:
        pass
    model = ""
    for row in managed or []:
        if row.get("model"):
            model = str(row.get("model") or "")
            break
    return {"port": port, "model": model, "error": error}


def _unload_text(row: dict) -> str:
    """'unloads in 4m', 'busy', 'kept loaded' for a loaded llama-server row; '' when unknown."""
    if int(row.get("inflight") or 0) > 0:
        return "busy"
    keep = row.get("keep_alive_s")
    if keep is None:
        return ""
    try:
        keep = int(keep)
    except (TypeError, ValueError):
        return ""
    if keep < 0:
        return "kept loaded"
    left = row.get("unloads_in_s")
    if left is None:
        return ""
    left = max(0, int(round(float(left))))
    if left >= 60:
        return f"unloads in {(left + 59) // 60}m"
    return f"unloads in {left}s"


def summary(snap: dict) -> tuple[str, str]:
    """(one short line for the status bar, a longer tooltip)."""
    snap = snap or {}
    bits, tip = [], []
    runtime = snap.get("runtime") or {}
    if runtime.get("port"):
        text = f"runtime :{runtime['port']}"
        if runtime.get("model"):
            text += " " + str(runtime["model"])
        else:
            text += " (no model loaded)"  # like Ollama: a model loads on the first request
        bits.append(text)
        tip.append(text)
    if runtime.get("error"):
        bits.append(str(runtime["error"]))
    for row in snap.get("llama") or []:
        when = _unload_text(row)
        bits.append(f"llama-server {row.get('model') or '?'}" + (f" :{row['port']}" if row.get("port") else "")
                    + (f" ({when})" if when else ""))
        tip.append(f"Waerhouse llama-server: {row.get('model')} loaded on port {row.get('port')} (pid {row.get('pid')})"
                   + (f", {when}" if when else ""))
    share = snap.get("gpu_share") or {}
    if share.get("others"):
        bits.append("GPU also: " + str(share["others"]))
        tip.append("Another app holds GPU memory: " + str(share["others"]))
    if share.get("waiting"):
        bits.append(str(share["waiting"]))
        tip.append(str(share["waiting"]))
    loaded = snap.get("ollama") or []
    if loaded:
        bits.append("Ollama " + ", ".join(f"{m['name']} {m['vram_gb']:g} GB" for m in loaded))
        tip.extend(f"Ollama loaded: {m['name']} ({m['vram_gb']:g} GB VRAM)" for m in loaded)
    queue = snap.get("queue") or {}
    if queue.get("running") or queue.get("waiting"):
        run = queue.get("running")
        bits.append("GPU " + (f"{run.get('label') or 'job'}" if run else "queue") +
                    (f" +{queue['waiting']} waiting" if queue.get("waiting") else ""))
        if run:
            tip.append(f"GPU job: {run.get('label')} for {run.get('agent') or '?'} {run.get('phase') or ''}".strip())
        if queue.get("waiting"):
            tip.append(f"GPU queue: {queue['waiting']} waiting")
    if snap.get("bridge_waiting"):
        n = int(snap["bridge_waiting"])
        bits.append(f"bridge {n} waiting")
        tip.append(f"Grok Bot bridge: {n} request{'s' if n != 1 else ''} waiting for a reply")
    ext = snap.get("external") or []
    shown = [e for e in ext if e.get("owner") != "Ollama"]
    if shown:
        bits.append("outside: " + ", ".join(e["label"] for e in shown[:3]) + (" …" if len(shown) > 3 else ""))
    tip.extend(f"Outside process: {e['label']} pid {e['pid']}" for e in ext)
    if not bits:
        bits.append("Idle: no model loaded, nothing queued")
    if snap.get("gpu_used_gb") is not None:
        bits.append(f"VRAM {snap['gpu_used_gb']:g} GB used")
        tip.append(f"GPU memory in use (whole system): {snap['gpu_used_gb']:g} GB")
    line = " · ".join(bits)
    return line, "\n".join(tip) or line
