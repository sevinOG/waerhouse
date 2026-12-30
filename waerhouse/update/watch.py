"""Stdlib health watcher copied next to the update state before a swap.

The running app starts this as a child, then restarts. If the new tree never
writes health.json, this restores the previous snapshot. It does not import
the app package, so a broken new version can still be rolled back.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

APP_TOP = (
    "waerhouse", "mobile_web", "docs", "scripts", "tools", "installer", "android",
    "tests", "requirements.txt", "pyproject.toml", "README.md", "LICENSE",
    "THIRD_PARTY_NOTICES.md", "MEDIA_BUTTONS.md", "RELEASE_NOTES_DRAFT.md",
    "progress.md", "INSTALL_LOCAL_MEDIA.bat", "RUN.bat", "RUN_HIDDEN.vbs",
    "UPDATE.bat", "COMMIT",
)


def _restore(snapshot: Path, live: Path) -> None:
    for name in APP_TOP:
        src = snapshot / name
        dest = live / name
        if not src.exists():
            continue
        if src.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
        elif src.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)


def watch(home: Path, live: Path, timeout: float = 45.0) -> int:
    home = Path(home)
    live = Path(live)
    root = home / "app_update"
    pending = root / "pending.json"
    health = root / "health.json"
    deadline = time.time() + float(timeout)
    while time.time() < deadline:
        if health.is_file():
            try:
                data = json.loads(health.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            if data.get("ok"):
                try:
                    pending.unlink()
                except OSError:
                    pass
                return 0
        if not pending.is_file():
            return 0
        time.sleep(0.4)
    prev = ""
    try:
        prev = (root / "previous.txt").read_text(encoding="utf-8").strip()
    except OSError:
        prev = ""
    snap = root / "versions" / prev
    if prev and snap.is_dir():
        _restore(snap, live)
        try:
            (root / "current.txt").write_text(prev + "\n", encoding="utf-8")
            pending.unlink()
        except OSError:
            pass
        return 2
    return 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        return 1
    timeout = float(args[2]) if len(args) > 2 else 45.0
    return watch(Path(args[0]), Path(args[1]), timeout)


if __name__ == "__main__":
    raise SystemExit(main())
