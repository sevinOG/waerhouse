"""Add/Remove Programs entry under HKEY_CURRENT_USER (per-user, no admin rights)."""

from __future__ import annotations

import os
from pathlib import Path

from .layout import APP_NAME, APP_PUBLISHER, UNINSTALL_KEY


def register_uninstall(install_dir: Path, uninstaller: Path, version: str, icon: Path | None = None) -> bool:
    if os.name != "nt":
        return False
    try:
        import winreg

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, version)
            winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, APP_PUBLISHER)
            winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
            winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, f'"{uninstaller}" --uninstall')
            winreg.SetValueEx(
                key, "QuietUninstallString", 0, winreg.REG_SZ, f'"{uninstaller}" --uninstall --silent'
            )
            winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, str(icon or uninstaller))
            winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(key, "EstimatedSize", 0, winreg.REG_DWORD, _size_kb(install_dir))
        return True
    except Exception:
        return False


def unregister_uninstall() -> bool:
    if os.name != "nt":
        return False
    try:
        import winreg

        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
        except FileNotFoundError:
            pass
        return True
    except Exception:
        return False


def installed_location() -> Path | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            loc, _ = winreg.QueryValueEx(key, "InstallLocation")
        return Path(loc) if loc else None
    except Exception:
        return None


def _size_kb(path: Path) -> int:
    total = 0
    try:
        for p in Path(path).rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except OSError:
        pass
    return min(total // 1024, 0x7FFFFFFF)
