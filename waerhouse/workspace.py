"""Per-room workspace folders and the rules for picking one."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def default_room_workspace(home: Path, room_id: str) -> Path:
    return Path(home) / "workspaces" / "rooms" / str(room_id)


def room_workspace(home: Path, room: dict, *, create: bool = True) -> Path:
    """The folder this room's file tools use. An empty workspace is the per-room default."""
    raw = str((room or {}).get("workspace") or "").strip()
    path = Path(raw) if raw else default_room_workspace(home, str((room or {}).get("id") or ""))
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def is_default_workspace(home: Path, room: dict) -> bool:
    raw = str((room or {}).get("workspace") or "").strip()
    if not raw:
        return True
    try:
        return Path(raw).resolve() == default_room_workspace(home, str(room.get("id") or "")).resolve()
    except OSError:
        return False


def legacy_eche_root() -> Path | None:
    base = os.environ.get("LOCALAPPDATA", "").strip()
    if not base:
        base = str(Path.home() / "AppData" / "Local")
    return Path(base)


def is_legacy_eche_path(path: Path) -> bool:
    """True when `path` is inside %LOCALAPPDATA%\\eche or %LOCALAPPDATA%\\Eche."""
    try:
        resolved = Path(path).resolve()
    except OSError:
        resolved = Path(path)
    base = legacy_eche_root()
    if base is None:
        return False
    for name in ("eche", "Eche"):
        legacy = (base / name).resolve()
        if resolved == legacy or legacy in resolved.parents:
            return True
    return False


def assert_not_legacy_eche(path: Path) -> None:
    if is_legacy_eche_path(Path(path)):
        raise RuntimeError("That folder is the old Eche data folder.")


def workspace_refusal(path: str, home: Path, rooms: list | None = None, *, room_id: str = "") -> str:
    """'' when the folder may be a room workspace, else a short reason."""
    raw = str(path or "").strip()
    if not raw:
        return ""
    if raw.startswith("\\\\") or raw.startswith("//"):
        return "unc"
    expanded = os.path.expandvars(raw)
    candidate = Path(expanded)
    if is_legacy_eche_path(candidate):
        return "legacy"
    try:
        if candidate.anchor and candidate.resolve() == Path(candidate.anchor).resolve():
            return "root"
    except OSError:
        return "root"
    # A drive root is `C:\` (the path equals its anchor).
    try:
        resolved = candidate.resolve()
    except OSError:
        resolved = candidate
    anchor = resolved.anchor
    if anchor and str(resolved).rstrip("\\/") == anchor.rstrip("\\/"):
        return "root"
    try:
        home_real = Path(home).resolve()
        data_real = resolved
    except OSError:
        return "unreadable"
    if data_real == home_real:
        return "data"
    if home_real in data_real.parents:
        work = home_real / "workspaces"
        if data_real != work and work not in data_real.parents:
            return "data"
    for room in rooms or []:
        other = str((room or {}).get("id") or "")
        if not other or other == str(room_id or ""):
            continue
        default = default_room_workspace(home, other)
        try:
            if resolved == default.resolve():
                return "room"
        except OSError:
            if resolved == default:
                return "room"
    return ""


def mask_path(path: str) -> str:
    """Folder name plus a short hash. The full path never goes into the audit log."""
    text = str(path or "")
    name = Path(text).name or "(default)"
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{name}#{digest}"
