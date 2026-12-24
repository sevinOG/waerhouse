"""Where the managed Eche backend and its data live. Never the old %LOCALAPPDATA%\\eche folder."""

from __future__ import annotations

import os
from pathlib import Path

from waerhouse.workspace import assert_not_legacy_eche, is_legacy_eche_path


def eche_root(home: Path) -> Path:
    root = Path(home) / "eche"
    assert_not_legacy_eche(root)
    return root


def user_data_root(home: Path) -> Path:
    path = eche_root(home) / "data"
    assert_not_legacy_eche(path)
    return path


def pointer_file(home: Path) -> Path:
    path = eche_root(home) / "data_root.txt"
    assert_not_legacy_eche(path)
    return path


def current_file(home: Path) -> Path:
    return eche_root(home) / "current.txt"


def previous_file(home: Path) -> Path:
    return eche_root(home) / "previous.txt"


def backend_dir(home: Path, sha: str) -> Path:
    return eche_root(home) / f"backend-{sha}"


def venv_dir(home: Path, sha: str) -> Path:
    return eche_root(home) / f"venv-{sha}"


def staging_dir(home: Path, sha: str) -> Path:
    return eche_root(home) / f"staging-{sha}"


def active_backend(home: Path) -> Path | None:
    pointer = current_file(home)
    if not pointer.is_file():
        return None
    sha = pointer.read_text(encoding="utf-8").strip()
    path = backend_dir(home, sha)
    return path if path.is_dir() else None


def active_python(home: Path) -> Path | None:
    pointer = current_file(home)
    if not pointer.is_file():
        return None
    sha = pointer.read_text(encoding="utf-8").strip()
    name = "python.exe" if os.name == "nt" else "python"
    path = venv_dir(home, sha) / ("Scripts" if os.name == "nt" else "bin") / name
    return path if path.is_file() else None


def child_may_not_touch(path: Path) -> None:
    """The child env and every path Waerhouse hands it must stay out of the old Eche folder."""
    if is_legacy_eche_path(Path(path)):
        raise RuntimeError("Refusing a path inside the old Eche folder.")
