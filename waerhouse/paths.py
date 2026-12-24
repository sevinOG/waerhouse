"""Data directory. Override with WAERHOUSE_HOME in tests."""

from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    override = os.environ.get("WAERHOUSE_HOME", "").strip()
    if override:
        path = Path(override).expanduser()
    elif os.name == "nt":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        if not base:
            base = str(Path.home() / "AppData" / "Local")
        path = Path(base) / "Waerhouse"
    else:
        path = Path.home() / ".local" / "share" / "waerhouse"
    path.mkdir(parents=True, exist_ok=True)
    return path


def package_dir() -> Path:
    return Path(__file__).resolve().parent
