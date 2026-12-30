"""Eche's own window (gui/) from the managed Eche install.

Waerhouse's managed Eche install used to leave out Eche's ``gui`` folder. The installer now
also unpacks ``gui/`` from the same verified commit archive, after the pinned backend files
have been checked, into ``backend-<sha>/gui``. Installs made before this change get ``gui/``
added the first time the window is opened (same commit, same archive check).

The window is started with the managed venv's pythonw and ``eche_app.py`` (which opens the
GUI unless ``--bot`` is given), with ECHE_USER_ROOT / ECHE_POINTER_FILE pointing at the
managed data folder, never at %LOCALAPPDATA%\\Eche.

One bot at a time: while the window is open it holds Eche's data-folder lock
(``.waerhouse.lock``), the same lock the Waerhouse-hosted Eche takes when it starts. The
hosted Eche therefore cannot start while the window is open, from the desktop, the phone,
or autostart. If the hosted Eche is running when the window is opened, Waerhouse stops it
first and starts it again after the window closes (only if it was running before).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from waerhouse.eche import install as installer
from waerhouse.eche.lock import DataLock
from waerhouse.eche.paths import (
    active_backend,
    child_may_not_touch,
    current_file,
    pointer_file,
    user_data_root,
    venv_dir,
)
from waerhouse.winproc import hidden_kwargs

GUI_ENTRY = "gui/main.py"
STATE_FILE = "gui_window.json"
_PLAIN = "Eche's window could not be prepared. Details in logs."


class GuiError(RuntimeError):
    pass


def gui_present(backend: Path | None) -> bool:
    return backend is not None and (Path(backend) / GUI_ENTRY).is_file()


def _current_short(home: Path) -> str:
    pointer = current_file(home)
    return pointer.read_text(encoding="utf-8").strip().lower() if pointer.is_file() else ""


def _extract_gui(archive: zipfile.ZipFile, target_backend: Path) -> int:
    prefix = None
    for info in archive.infolist():
        parts = info.filename.replace("\\", "/").split("/")
        if installer.SUBDIR in parts:
            prefix = "/".join(parts[: parts.index(installer.SUBDIR) + 1]) + "/"
            break
    if not prefix:
        raise GuiError(_PLAIN)
    gui_prefix = prefix + "gui/"
    staging = target_backend / "gui.new"
    shutil.rmtree(staging, ignore_errors=True)
    count = 0
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if not name.startswith(gui_prefix) or name.endswith("/"):
            continue
        rel = name[len(gui_prefix):]
        if not rel or installer._slip(rel) or rel.endswith((".bat", ".cmd")):
            continue
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read(info))
        count += 1
    if not (staging / "main.py").is_file():
        shutil.rmtree(staging, ignore_errors=True)
        raise GuiError(_PLAIN)
    final = target_backend / "gui"
    if final.exists():
        shutil.rmtree(final, ignore_errors=True)
    os.replace(staging, final)
    return count


def add_gui_from_archive(backend: Path, blob: bytes, commit: str) -> int:
    """Unpack gui/ from an archive already checked against ``commit``."""
    archive = zipfile.ZipFile(io.BytesIO(blob))
    if installer.is_commit_sha(commit) and not installer.archive_matches_commit(archive, commit):
        raise GuiError(_PLAIN)
    return _extract_gui(archive, Path(backend))


def ensure_gui(home: Path, *, download: Callable[[str], bytes] | None = None) -> Path:
    """Make sure the active managed backend has gui/. Downloads the same commit if missing."""
    home = Path(home)
    backend = active_backend(home)
    if backend is None:
        raise GuiError("Eche is not installed.")
    child_may_not_touch(backend)
    if gui_present(backend):
        return backend / "gui"
    short = _current_short(home)
    if not short:
        raise GuiError(_PLAIN)
    fetch = download or installer._default_download
    blob = fetch(installer.archive_url({"repo": installer.REPO, "commit": short}))
    archive = zipfile.ZipFile(io.BytesIO(blob))
    roots = {info.filename.replace("\\", "/").split("/")[0].lower() for info in archive.infolist()}
    if not any(root.endswith(short) for root in roots):
        raise GuiError(_PLAIN)
    _extract_gui(archive, backend)
    return backend / "gui"


def gui_python(home: Path) -> Path | None:
    """pythonw from the managed venv on Windows (never python.exe); python elsewhere."""
    short = _current_short(Path(home))
    if not short:
        return None
    folder = venv_dir(Path(home), short) / ("Scripts" if os.name == "nt" else "bin")
    if os.name == "nt":
        candidate = folder / "pythonw.exe"
        return candidate if candidate.is_file() else None
    candidate = folder / "python"
    return candidate if candidate.is_file() else None


def gui_env(home: Path) -> dict[str, str]:
    """Environment for Eche's window: managed data folder, GUI mode, no inherited Eche/secret vars."""
    home = Path(home)
    data = user_data_root(home)
    pointer = pointer_file(home)
    child_may_not_touch(data)
    child_may_not_touch(pointer)
    # Eche only honours ECHE_USER_ROOT when the folder exists; otherwise it falls back to the
    # pointer, and then to its own program folder. Make sure the managed data folder exists.
    data.mkdir(parents=True, exist_ok=True)
    if not pointer.is_file():
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(str(data), encoding="utf-8")
    env: dict[str, str] = {}
    for name, value in os.environ.items():
        upper = name.upper()
        if upper.startswith("ECHE"):
            continue
        if any(word in upper for word in ("TOKEN", "KEY", "SECRET", "PASSWORD")):
            continue
        env[name] = value
    env["ECHE_USER_ROOT"] = str(data)
    env["ECHE_POINTER_FILE"] = str(pointer)
    env["ECHE_RUNNING"] = "GUI"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def launch_gui(home: Path, *, popen: Callable[..., Any] | None = None) -> Any:
    """Open Eche's window from the managed install, without a console."""
    home = Path(home)
    backend = active_backend(home)
    python = gui_python(home)
    if backend is None or python is None:
        raise GuiError("Eche is not installed.")
    if not gui_present(backend):
        raise GuiError("Eche's window files are missing.")
    child_may_not_touch(backend)
    runner = popen or subprocess.Popen
    proc = runner(
        [str(python), str(backend / "eche_app.py")],
        cwd=str(backend),
        env=gui_env(home),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        **hidden_kwargs(),  # CREATE_NO_WINDOW on Windows; the Qt window itself still shows
    )
    try:
        from waerhouse.proc_children import note_child

        note_child(getattr(proc, "pid", 0), "eche-gui")
    except Exception:
        pass
    return proc


# --- one bot at a time -------------------------------------------------------------------

def state_path(home: Path) -> Path:
    from waerhouse.eche.paths import eche_root

    return eche_root(Path(home)) / STATE_FILE


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        from waerhouse.gpu_share import _pid_alive_default

        return bool(_pid_alive_default(pid))
    except Exception:
        return False


def window_open(home: Path) -> bool:
    """True while an Eche window opened by Waerhouse is still running (survives a Waerhouse restart)."""
    try:
        state = json.loads(state_path(home).read_text(encoding="utf-8"))
    except Exception:
        return False
    return _pid_alive(int(state.get("pid") or 0))


def write_state(home: Path, *, pid: int, resume_hosted: bool) -> None:
    path = state_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": int(pid), "resume_hosted": bool(resume_hosted), "at": time.time()}),
                    encoding="utf-8")


def read_state(home: Path) -> dict[str, Any]:
    try:
        data = json.loads(state_path(home).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def clear_state(home: Path) -> None:
    try:
        state_path(home).unlink()
    except OSError:
        pass


class WindowLock:
    """Holds Eche's data-folder lock while the window is open."""

    def __init__(self, home: Path, lock_factory: Callable[[Path], Any] | None = None):
        self.home = Path(home)
        self._factory = lock_factory or DataLock
        self._lock = None

    def acquire(self) -> bool:
        lock = self._factory(user_data_root(self.home))
        if not lock.acquire():
            return False
        self._lock = lock
        return True

    def release(self) -> None:
        lock, self._lock = self._lock, None
        if lock is not None:
            try:
                lock.release()
            except Exception:
                pass
