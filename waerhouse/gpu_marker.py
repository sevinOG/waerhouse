"""A marker file that exists while a local generation runs.

If Waerhouse is killed by a driver reset (or anything else) mid-generation, the marker
is still there at the next start and the chat says so, instead of a generic timeout.
A clean exit removes it.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

NAME = "gpu-active.json"


def _path(home) -> Path:
    if home is None:
        from waerhouse.paths import data_dir

        home = data_dir()
    return Path(home) / NAME


def begin(home, *, room_id: str = "", agent: str = "", kind: str = "") -> None:
    try:
        _path(home).write_text(json.dumps({
            "pid": os.getpid(), "since": time.time(), "room_id": room_id, "agent": agent, "kind": kind,
        }), encoding="utf-8")
    except OSError:
        pass


def end(home) -> None:
    try:
        path = _path(home)
        if path.is_file():
            try:
                owner = int(json.loads(path.read_text(encoding="utf-8")).get("pid") or 0)
            except Exception:
                owner = 0
            if owner in (0, os.getpid()):
                path.unlink()
    except OSError:
        pass


def take_stale(home) -> dict:
    """The marker a previous run left behind (and remove it), or {}."""
    path = _path(home)
    try:
        if not path.is_file():
            return {}
        info = json.loads(path.read_text(encoding="utf-8"))
        path.unlink()
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        return {}
    if not isinstance(info, dict) or int(info.get("pid") or 0) == os.getpid():
        return {}
    return info


@contextmanager
def active(home, **info):
    begin(home, **info)
    try:
        yield
    finally:
        end(home)
