"""Pids of processes this app started, so Quit and Restart can kill the tree.

The file is ``<data>/run/children.json``. Each row is a pid and a kind
(``llama-server``, ``eche``, ``worker``). Command lines are never stored: a llama-server
command line contains ``--api-key``.
"""

from __future__ import annotations

import json
import os
import re
import threading

from waerhouse.paths import data_dir
from waerhouse.winproc import hidden_kwargs

_LOCK = threading.Lock()
_KIND = re.compile(r"[a-z0-9-]{1,32}")
_FILE = "children.json"


def _path():
    folder = data_dir() / "run"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / _FILE


def _read() -> list[dict]:
    try:
        raw = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = raw.get("children") if isinstance(raw, dict) else None
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        try:
            pid = int(row.get("pid") or 0)
        except (TypeError, ValueError):
            continue
        kind = str(row.get("kind") or "")
        if pid > 0 and _KIND.fullmatch(kind):
            out.append({"pid": pid, "kind": kind})
    return out


def _write(rows: list[dict]) -> None:
    path = _path()
    payload = json.dumps({"children": rows}, indent=2)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def note_child(pid, kind: str, *, force: bool = False) -> None:
    """Remember a child. No-op under pytest unless ``force`` (unit tests). Never raises."""
    if not force and os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return
    if pid <= 0 or not _KIND.fullmatch(str(kind or "")):
        return
    try:
        with _LOCK:
            rows = [row for row in _read() if row["pid"] != pid]
            rows.append({"pid": pid, "kind": str(kind)})
            _write(rows)
    except OSError:
        pass


def forget_child(pid, *, force: bool = False) -> None:
    if not force and os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return
    try:
        with _LOCK:
            rows = [row for row in _read() if row["pid"] != pid]
            _write(rows)
    except OSError:
        pass


def recorded(*, force: bool = False) -> list[dict]:
    if not force and os.environ.get("PYTEST_CURRENT_TEST"):
        return []
    try:
        with _LOCK:
            return _read()
    except OSError:
        return []


def kill_tree(pid, *, nt: bool | None = None) -> bool:
    """``taskkill /F /T`` on Windows. Never kills this process. Never logs a command line.

    Off Windows this does nothing: tests run there, and a signal to an arbitrary pid is not
    a process tree. Returns True when a kill was requested.
    """
    import subprocess

    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0 or pid == os.getpid():
        return False
    windows = os.name == "nt" if nt is None else nt
    if not windows:
        return False
    _log(f"taskkill pid={pid}")
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
            timeout=20,
            **hidden_kwargs(True if windows else False),
        )
    except Exception:
        return False
    return True


def _image_matches(pid: int, kind: str, *, nt: bool) -> bool:
    """True when the live process still looks like the kind we recorded.

    A pid can be reused after the child exits. Quit must not kill whatever has that pid now.
    When the name cannot be read, the recorded pid is still killed: the alternative is an
    orphaned llama-server, which is the failure this list exists to prevent.
    """
    if not nt:
        return True
    import subprocess

    try:
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            stdin=subprocess.DEVNULL,
            **hidden_kwargs(True),
        )
    except Exception:
        return True
    text = (proc.stdout or "").lower()
    if "no tasks" in text or not text.strip():
        return False
    if kind == "llama-server":
        return "llama-server" in text
    if kind in {"eche", "worker"}:
        return "python" in text
    return False


def kill_recorded(*, nt: bool | None = None, force: bool = False) -> list[int]:
    """Kill every remembered child that is still the program we started, then forget it."""
    windows = os.name == "nt" if nt is None else bool(nt)
    killed = []
    for row in recorded(force=force):
        if _image_matches(row["pid"], row["kind"], nt=windows):
            if kill_tree(row["pid"], nt=nt):
                killed.append(row["pid"])
        forget_child(row["pid"], force=force)
    return killed


def _log(message: str) -> None:
    """One plain line in logs/desktop.log. ``message`` is a fixed phrase plus a pid."""
    try:
        folder = data_dir() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "desktop.log", "a", encoding="utf-8") as handle:
            handle.write(message.strip() + "\n")
    except OSError:
        pass
