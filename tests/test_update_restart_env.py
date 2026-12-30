"""Update restart must not hand the old bootloader's PyInstaller variables to the new Waerhouse.exe.

Regression: after pressing Update, Windows showed "Failed to load Python DLL
'...\\Temp\\_MEI000080e82\\python312.dll'. LoadLibrary: The specified module could not be found."
The running app (pythonw started by the onefile Waerhouse.exe) still had
_PYI_APPLICATION_HOME_DIR pointing at that deleted folder, and restart_app passed it on.
"""

from __future__ import annotations

import os
import subprocess

from waerhouse.update import apply

STALE = {
    "_PYI_APPLICATION_HOME_DIR": r"C:\Users\ananb\AppData\Local\Temp\_MEI000080e82",
    "_PYI_ARCHIVE_FILE": r"C:\Users\ananb\Waerhouse\Waerhouse.exe",
    "_PYI_PARENT_PROCESS_LEVEL": "1",
    "_MEIPASS2": r"C:\Users\ananb\AppData\Local\Temp\_MEI000080e82",
}


def test_env_for_frozen_launch_drops_pyinstaller_variables():
    base = {"PATH": "x", "WAERHOUSE_HOME": "y", **STALE}
    env = apply.env_for_frozen_launch(base)
    for key in STALE:
        assert key not in env
    assert env["PATH"] == "x"
    assert env["WAERHOUSE_HOME"] == "y"
    assert env["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert base["_PYI_PARENT_PROCESS_LEVEL"] == "1"  # the caller's mapping is not changed


def test_restart_app_starts_exe_with_clean_environment(tmp_path, monkeypatch):
    (tmp_path / "Waerhouse.exe").write_bytes(b"MZ")
    for key, value in STALE.items():
        monkeypatch.setenv(key, value)

    class _NtOs:  # pretend to be Windows without breaking pathlib, which reads os.name itself
        name = "nt"

        def __getattr__(self, item):
            return getattr(os, item)

    monkeypatch.setattr(apply, "os", _NtOs())
    calls = []

    def fake_popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return None

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    apply.restart_app(tmp_path)
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv[0].endswith("Waerhouse.exe") and argv[1] == "--restart"
    env = kwargs.get("env")
    assert env is not None, "restart_app must pass a scrubbed environment"
    for key in STALE:
        assert key not in env
    assert env["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert "PATH" in env or "Path" in env
    assert os.environ["_PYI_PARENT_PROCESS_LEVEL"] == "1"
