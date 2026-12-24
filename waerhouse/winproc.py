"""Child processes without a console window.

Waerhouse runs under pythonw.exe, which has no console, so every console program it starts
(typeperf, nvidia-smi, ffmpeg, wevtutil, the generation worker) would open its own visible
terminal window. `hidden_kwargs()` is passed to subprocess calls to prevent that.
"""

from __future__ import annotations

import os
import subprocess


def hidden_kwargs(nt: bool | None = None) -> dict:
    """creationflags + a SW_HIDE startupinfo on Windows; nothing elsewhere."""
    if not (os.name == "nt" if nt is None else nt):
        return {}
    kwargs: dict = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    try:
        info = subprocess.STARTUPINFO()
        info.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 1)
        info.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = info
    except Exception:
        pass
    return kwargs


CREATE_NEW_CONSOLE = 0x00000010
DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000
_INSTALLED = {"done": False}


def install_hidden_defaults(popen_cls=None, nt: bool | None = None) -> bool:
    """Make every subprocess this process starts hidden by default (Windows).

    pythonw.exe has no console, so a console program started by any library (imageio's ffmpeg,
    a torch/ROCm helper, `os.system`) would open its own visible window and stay open. This wraps
    `subprocess.Popen` (and `os.system`/`os.popen`, which go through cmd.exe) so such children get
    CREATE_NO_WINDOW and a hidden STARTUPINFO, unless the caller asked for its own console.
    """
    if not (os.name == "nt" if nt is None else nt):
        return False
    cls = popen_cls or subprocess.Popen
    if getattr(cls, "_waerhouse_hidden", False):
        return True
    orig = cls.__init__

    def init(self, *args, **kwargs):
        flags = int(kwargs.get("creationflags", 0) or 0)
        if len(args) <= 13 and not flags & (CREATE_NEW_CONSOLE | DETACHED_PROCESS):
            kwargs["creationflags"] = flags | CREATE_NO_WINDOW
            if len(args) <= 12 and kwargs.get("startupinfo") is None:
                kwargs.update({k: v for k, v in hidden_kwargs(True).items() if k == "startupinfo"})
        orig(self, *args, **kwargs)

    cls.__init__ = init
    cls._waerhouse_hidden = True
    if popen_cls is None:
        _INSTALLED["done"] = True
        os.system = lambda command: subprocess.call(command, shell=True)  # noqa: E731
        os.popen = _popen_text
    return True


def _popen_text(command, mode="r", buffering=-1):
    import io

    proc = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE if "r" in mode else None,
        stdin=subprocess.PIPE if "w" in mode else None, text=True,
        **hidden_kwargs(),
    )
    return io.TextIOWrapper(proc.stdout) if "r" in mode else proc.stdin


class KillOnCloseJob:
    """A Windows job object: closing it kills the worker AND everything the worker started,
    including grandchildren that taskkill /T cannot find once their parent is gone."""

    def __init__(self, nt: bool | None = None, api=None):
        self.handle = None
        self._api = api
        if not (os.name == "nt" if nt is None else nt):
            return
        try:
            api = api or _kernel32()
            self._api = api
            handle = api.create_job()
            if handle and api.set_kill_on_close(handle):
                self.handle = handle
        except Exception:
            self.handle = None

    def assign(self, proc) -> bool:
        if self.handle is None:
            return False
        try:
            return bool(self._api.assign(self.handle, proc))
        except Exception:
            return False

    def close(self) -> None:
        handle, self.handle = self.handle, None
        if handle is None:
            return
        try:
            self._api.close(handle)  # KILL_ON_JOB_CLOSE: every process still in the job dies now
        except Exception:
            pass


def _kernel32():
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic), ("IoInfo", IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.CloseHandle.argtypes = [wintypes.HANDLE]

    class Api:
        @staticmethod
        def create_job():
            return k.CreateJobObjectW(None, None)

        @staticmethod
        def set_kill_on_close(handle):
            info = Extended()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            return k.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info))

        @staticmethod
        def assign(handle, proc):
            return k.AssignProcessToJobObject(handle, int(proc._handle))

        @staticmethod
        def close(handle):
            return k.CloseHandle(handle)

    return Api


# Copied into the venv's site-packages so pip, pytest, and other Pythons started from this
# install hide their own children too. The source is noconsole_hook.py (standard library only).
_VENV_HOOK_MODULE = "waerhouse_noconsole.py"
_VENV_HOOK_PTH = "waerhouse_noconsole.pth"


def venv_hook_source() -> str:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noconsole_hook.py")
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def install_venv_site_hook(folders=None, *, nt: bool | None = None) -> list:
    """Write the no-console hook into this interpreter's site-packages. No-op under pytest.

    Returns the paths written. The hook is idempotent: a matching file is left as it is.
    """
    windows = os.name == "nt" if nt is None else nt
    if not windows:
        return []
    if folders is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return []
    if folders is None:
        try:
            import site

            folders = list(site.getsitepackages())
        except Exception:
            return []
    written = []
    line = "import waerhouse_noconsole\n"
    for folder in folders:
        try:
            root = os.fspath(folder)
            os.makedirs(root, exist_ok=True)
            module = os.path.join(root, _VENV_HOOK_MODULE)
            pth = os.path.join(root, _VENV_HOOK_PTH)
            _write_if_changed(module, venv_hook_source())
            _write_if_changed(pth, line)
            written.append(module)
        except OSError:
            continue
    return written


def _write_if_changed(path: str, text: str) -> None:
    try:
        with open(path, encoding="utf-8") as handle:
            current = handle.read()
    except OSError:
        current = None
    if current == text:
        return
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
