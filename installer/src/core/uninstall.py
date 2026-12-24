"""Remove an installed Waerhouse. User data (%LOCALAPPDATA%\\Waerhouse) is kept unless asked."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

from . import registry
from .install import _inside
from .layout import MANIFEST_NAME, shortcut_paths, start_menu_dir, user_data_dir
from .python_env import hidden_kwargs
from .shortcuts import remove_shortcut

Log = Callable[[str], None]
Progress = Callable[[int, str], None]


def read_manifest(install_dir: Path) -> dict:
    try:
        data = json.loads((Path(install_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def detect_install_dir(explicit: str | None = None) -> Path | None:
    if explicit:
        return Path(explicit)
    if getattr(sys, "frozen", False):
        here = Path(sys.executable).resolve().parent
        if (here / MANIFEST_NAME).is_file():
            return here
    loc = registry.installed_location()
    if loc and (loc / MANIFEST_NAME).is_file():
        return loc
    return None


def waerhouse_running(install_dir: Path) -> list[int]:
    """Best effort: pids of python processes started from this install folder (Windows)."""
    if os.name != "nt":
        return []
    # Never count the uninstaller itself. A one-file PyInstaller exe runs as two processes
    # (bootloader parent and the app child), and both live in the install folder.
    mine = {os.getpid(), os.getppid()}
    try:
        me = os.path.normcase(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else ""
    except Exception:
        me = ""
    prefix = str(Path(install_dir).resolve()).replace("'", "''")
    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
        f"$_.ExecutablePath.StartsWith('{prefix}', [System.StringComparison]::OrdinalIgnoreCase) "
        "} | ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.ExecutablePath }"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=60, **hidden_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    pids: list[int] = []
    for line in res.stdout.splitlines():
        pid_text, _, exe = line.strip().partition("|")
        if not pid_text.isdigit():
            continue
        pid = int(pid_text)
        if pid in mine:
            continue
        if me and os.path.normcase(os.path.abspath(exe.strip())) == me:
            continue
        pids.append(pid)
    return pids


def stop_waerhouse(install_dir: Path, log: Log) -> None:
    for pid in waerhouse_running(install_dir):
        log(f"Stopping Waerhouse process {pid}")
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=30, **hidden_kwargs()
            )
        except (OSError, subprocess.SubprocessError):
            pass


class Uninstaller:
    def __init__(self, log: Log | None = None, progress: Progress | None = None):
        self.log = log or (lambda m: None)
        self.progress = progress or (lambda p, m: None)

    def uninstall(self, install_dir: Path, remove_user_data: bool = False) -> bool:
        install_dir = Path(install_dir)
        try:
            manifest = read_manifest(install_dir)
            if install_dir.exists() and not manifest:
                self.log(f"{install_dir} is not a Waerhouse install made by this installer. Nothing removed.")
                return False

            self.progress(10, "Closing Waerhouse...")
            stop_waerhouse(install_dir, self.log)

            self.progress(30, "Removing shortcuts...")
            links = shortcut_paths()
            recorded = [Path(p) for p in manifest.get("shortcuts", []) if isinstance(p, str)]
            for sc in list(links.values()) + recorded:
                if remove_shortcut(sc):
                    self.log(f"Removed shortcut {sc}")
            try:
                folder = start_menu_dir()
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
            except OSError:
                pass

            self.progress(45, "Removing the Apps & features entry...")
            registry.unregister_uninstall()

            data = user_data_dir()
            self.progress(60, "Removing program files...")
            if install_dir.exists():
                if remove_user_data:
                    self._remove_tree(install_dir)
                else:
                    self._remove_program_files(install_dir, data)

            if remove_user_data and data.exists() and not _inside(data, install_dir):
                self.progress(85, "Removing Waerhouse data...")
                self.log(f"Removing user data {data}")
                shutil.rmtree(data, ignore_errors=True)
            elif not remove_user_data:
                self.log(f"Kept your Waerhouse data in {data}")

            self.progress(100, "Waerhouse is uninstalled")
            self.log("[SUCCESS] Waerhouse uninstalled")
            return True
        except Exception as exc:
            self.log(f"[ERROR] {exc}")
            return False

    def _remove_program_files(self, install_dir: Path, data: Path) -> None:
        """Delete the install folder, but never a data folder that sits inside it."""
        if _inside(data, install_dir) and data.exists():
            self.log(f"Data folder {data} is inside {install_dir}; keeping it.")
            for child in install_dir.iterdir():
                if _inside(data, child):
                    continue
                self._delete(child)
            return
        self._remove_tree(install_dir)

    def _delete(self, path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                path.unlink()
            except OSError:
                pass

    def _remove_tree(self, install_dir: Path) -> None:
        me = Path(sys.executable).resolve() if getattr(sys, "frozen", False) else None
        if me is not None and os.name == "nt" and _inside(me, install_dir):
            # The running uninstaller exe locks itself. Delete the folder after it exits.
            self._schedule_self_delete(install_dir)
            self.log("Scheduled removal of the install folder after the uninstaller closes")
            return
        shutil.rmtree(install_dir, ignore_errors=True)
        if install_dir.exists():
            self.log(f"Some files in {install_dir} could not be removed. Close Waerhouse and delete the folder.")

    def _schedule_self_delete(self, install_dir: Path) -> None:
        bat = Path(tempfile.gettempdir()) / f"waerhouse_uninstall_{int(time.time())}.cmd"
        target = str(install_dir)
        bat.write_text(
            "@echo off\r\n"
            "ping -n 3 127.0.0.1 >nul\r\n"
            "set /a tries=0\r\n"
            ":loop\r\n"
            f'rmdir /s /q "{target}" 2>nul\r\n'
            f'if exist "{target}" (\r\n'
            "  set /a tries+=1\r\n"
            "  if %tries% geq 30 goto done\r\n"
            "  ping -n 2 127.0.0.1 >nul\r\n"
            "  goto loop\r\n"
            ")\r\n"
            ":done\r\n"
            'del "%~f0"\r\n',
            encoding="utf-8",
        )
        if os.name != "nt":
            return
        flags = 0x08000000 | 0x00000008  # CREATE_NO_WINDOW | DETACHED_PROCESS
        subprocess.Popen(["cmd", "/c", str(bat)], creationflags=flags, close_fds=True)
