"""Names, defaults and locations shared by the installer, the launcher and the uninstaller.

Nothing here hard-codes a user name or a machine path. Every location comes from the
environment (%LOCALAPPDATA%, %APPDATA%) or from the install folder itself.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Waerhouse"
APP_PUBLISHER = "Waerhouse"
INSTALLER_VERSION = "1.0.0"

# Stream B (release-trim) adds the public-build switch under this name. The installed
# launcher sets it for the app process. Coordinate by name only.
PUBLIC_BUILD_ENV = "WAERHOUSE_PUBLIC_BUILD"
PUBLIC_BUILD_FILE = "waerhouse_public.json"

MANIFEST_NAME = ".waerhouse_install_manifest.json"
LAUNCHER_NAME = "launch_waerhouse.pyw"
UNINSTALLER_NAME = "Uninstall Waerhouse.exe"
RUNTIME_REQUIREMENTS = "requirements-runtime.txt"
ICON_NAME = "waerhouse.ico"
INSTALL_LOG = "install.log"

UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Waerhouse"

MIN_PYTHON = (3, 11)
# Used only when the PC has no Python 3.11 or newer. Official embeddable package.
EMBED_PYTHON_VERSION = "3.12.10"
EMBED_PYTHON_URL = "https://www.python.org/ftp/python/{v}/python-{v}-embed-amd64.zip".format(
    v=EMBED_PYTHON_VERSION
)
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

PAYLOAD_NAME = "waerhouse_payload.zip"


def is_windows() -> bool:
    return os.name == "nt" or sys.platform.startswith("win")


def local_appdata() -> Path:
    base = os.environ.get("LOCALAPPDATA", "").strip()
    if base:
        return Path(base)
    return Path.home() / "AppData" / "Local"


def roaming_appdata() -> Path:
    base = os.environ.get("APPDATA", "").strip()
    if base:
        return Path(base)
    return Path.home() / "AppData" / "Roaming"


def default_install_dir() -> Path:
    """Per-user program folder: %LOCALAPPDATA%\\Programs\\Waerhouse. No admin rights needed."""
    return local_appdata() / "Programs" / APP_NAME


def user_data_dir() -> Path:
    """Where Waerhouse keeps chats, settings and keys (%LOCALAPPDATA%\\Waerhouse). Kept on uninstall by default."""
    override = os.environ.get("WAERHOUSE_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return local_appdata() / APP_NAME


def desktop_dir() -> Path:
    override = os.environ.get("WAERHOUSE_INSTALLER_DESKTOP", "").strip()
    if override:
        return Path(override)
    if is_windows():
        found = _shell_folder("Desktop")
        if found:
            return found
    return Path.home() / "Desktop"


def start_menu_programs_dir() -> Path:
    override = os.environ.get("WAERHOUSE_INSTALLER_STARTMENU", "").strip()
    if override:
        return Path(override)
    if is_windows():
        found = _shell_folder("Programs")
        if found:
            return found
    return roaming_appdata() / "Microsoft" / "Windows" / "Start Menu" / "Programs"


def start_menu_dir() -> Path:
    return start_menu_programs_dir() / APP_NAME


def _shell_folder(name: str) -> Path | None:
    """Resolve redirected folders (for example a Desktop moved into OneDrive)."""
    try:
        import ctypes
        from ctypes import wintypes

        ids = {"Desktop": 0x0010, "Programs": 0x0002}
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        if ctypes.windll.shell32.SHGetFolderPathW(None, ids[name], None, 0, buf) == 0 and buf.value:
            return Path(buf.value)
    except Exception:
        pass
    return None


def shortcut_paths() -> dict[str, Path]:
    return {
        "desktop": desktop_dir() / f"{APP_NAME}.lnk",
        "start_menu": start_menu_dir() / f"{APP_NAME}.lnk",
        "uninstall": start_menu_dir() / f"Uninstall {APP_NAME}.lnk",
    }


def bundle_dir() -> Path:
    """Folder that holds bundled data: the PyInstaller temp dir when frozen, else installer/."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]
