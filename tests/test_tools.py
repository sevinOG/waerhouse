"""Workspace confinement, and shell off unless the user confirms."""

from __future__ import annotations

import subprocess

import pytest

from waerhouse.tools.builtin import PathRejected, resolve_inside, tool_files_read, tool_shell


def test_path_escapes_are_rejected(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("hidden-secret")
    with pytest.raises(PathRejected):
        resolve_inside(root, "../secret.txt")
    with pytest.raises(PathRejected):
        resolve_inside(root, secret.as_posix())
    with pytest.raises(PathRejected):
        resolve_inside(root, "C:/Windows/notepad.exe")
    link = root / "out"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
        can_link = True
    except OSError:  # Windows without Developer Mode cannot create symlinks
        can_link = False
    if can_link:
        with pytest.raises(PathRejected) as caught:
            resolve_inside(root, "out/secret.txt")
        assert caught.value.reason == "symlink"
    inside = root / "note.txt"
    inside.write_text("ok")
    assert resolve_inside(root, "note.txt") == inside.resolve()
    read = tool_files_read({"allow_files": True, "workspace": str(root)}, {"path": "../secret.txt"})
    assert read.declined
    assert "hidden-secret" not in read.text
    absolute = tool_files_read({"allow_files": True, "workspace": str(root)}, {"path": secret.as_posix()})
    assert absolute.declined
    assert "hidden-secret" not in absolute.text


def test_shell_is_off_and_confirm_denied(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("shell ran")

    monkeypatch.setattr(subprocess, "run", boom)
    off = tool_shell(
        {"allow_shell": False, "sandbox_locked": False, "workspace": str(tmp_path)},
        {"command": "echo hi"},
    )
    assert off.declined
    assert off.status == "not_allowed"
    denied = tool_shell(
        {"allow_shell": True, "sandbox_locked": False, "confirm": lambda _command: False, "workspace": str(tmp_path)},
        {"command": "echo hi"},
    )
    assert denied.declined
    assert denied.status == "denied"
    missing = tool_shell(
        {"allow_shell": True, "sandbox_locked": False, "workspace": str(tmp_path)},
        {"command": "echo hi"},
    )
    assert missing.declined
    assert missing.status == "denied"
    locked = tool_shell(
        {"allow_shell": True, "confirm": lambda _command: True, "workspace": str(tmp_path)},
        {"command": "echo hi"},
    )
    assert locked.declined and locked.status == "not_allowed"
    assert locked.text == "Shell is off while this room's workspace is locked."
