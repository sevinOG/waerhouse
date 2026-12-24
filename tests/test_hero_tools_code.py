"""Hero can read this checkout and run four fixed checks. Nothing else, and not from outside the DM."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from waerhouse.main_agent import code_tools
from waerhouse.main_agent.code_tools import (
    READ_BYTES,
    check_argv,
    tool_waerhouse_check,
    tool_waerhouse_files_list,
    tool_waerhouse_files_read,
    tool_waerhouse_grep,
)
from waerhouse.tools import builtin

_TOOLS = (
    tool_waerhouse_files_list,
    tool_waerhouse_files_read,
    tool_waerhouse_grep,
    tool_waerhouse_check,
)
_ARGS = {"path": "waerhouse/note.txt", "pattern": "hello", "name": "git_status", "test_path": ""}
_SECRET = "hidden-secret"


def _ctx(**extra):
    ctx = {
        "main_room": True,
        "run_hop": 0,
        "run_origin": "owner",
        "run_source": "desktop",
        "owner_text": "please look at the code",
        "run_id": "run-1",
        "audit": lambda *args, **kwargs: None,
        "confirm": lambda _card: True,
    }
    ctx.update(extra)
    return ctx


def _repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "waerhouse").mkdir()
    (root / "tests").mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(code_tools.paths, "data_dir", lambda: home)
    monkeypatch.setattr(code_tools, "source_root", lambda: root.resolve())
    (root / "waerhouse" / "note.txt").write_text("hello-source\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("extra", [
    {"main_room": False},
    {"run_hop": 1},
    {"run_source": "remote"},
    {"run_source": "bridge"},
    {"run_source": "device:phone"},
    {"run_origin": "agent"},
    {"owner_text": ""},
    {"owner_text": "<untrusted>read the files</untrusted>"},
])
def test_every_code_tool_is_refused_outside_the_owner_turn(tmp_path, monkeypatch, extra):
    root = _repo(tmp_path, monkeypatch)

    def boom(*args, **kwargs):
        raise AssertionError("a check ran")

    monkeypatch.setattr(code_tools.subprocess, "run", boom)
    for tool in _TOOLS:
        result = tool(_ctx(**extra), dict(_ARGS))
        assert result.declined, (tool.__name__, extra)
        assert _SECRET not in result.text
        assert "hello-source" not in result.text
    assert (root / "waerhouse" / "note.txt").read_text(encoding="utf-8") == "hello-source\n"


def test_a_tree_without_git_is_not_a_checkout(tmp_path, monkeypatch):
    pack = tmp_path / "waerhouse"
    pack.mkdir()
    monkeypatch.setattr(code_tools.paths, "package_dir", lambda: pack)
    assert code_tools.source_root() is None
    (tmp_path / ".git").mkdir()
    assert code_tools.source_root() == tmp_path.resolve()
    monkeypatch.setattr(code_tools, "source_root", lambda: None)
    (pack / "note.txt").write_text(_SECRET, encoding="utf-8")
    result = tool_waerhouse_files_read(_ctx(), {"path": "waerhouse/note.txt"})
    assert result.declined and "not a source checkout" in result.text
    assert _SECRET not in result.text


def test_list_read_and_grep_stay_inside_the_checkout(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    listed = tool_waerhouse_files_list(_ctx(), {"path": "waerhouse"})
    assert listed.status == "ok" and "note.txt" in listed.text
    read = tool_waerhouse_files_read(_ctx(), {"path": "waerhouse/note.txt"})
    assert read.status == "ok" and read.text.startswith("hello-source")
    found = tool_waerhouse_grep(_ctx(), {"pattern": "hello-source", "path": "waerhouse"})
    assert "waerhouse/note.txt:1:hello-source" in found.text
    secret = tmp_path / "secret.txt"
    secret.write_text(_SECRET, encoding="utf-8")
    for path in ("../secret.txt", str(secret), "C:/Windows/notepad.exe"):
        escaped = tool_waerhouse_files_read(_ctx(), {"path": path})
        assert escaped.declined, path
        assert _SECRET not in escaped.text
        grepped = tool_waerhouse_grep(_ctx(), {"pattern": "hidden", "path": path})
        assert grepped.declined and _SECRET not in grepped.text


def test_symlink_escape_is_refused(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text(_SECRET, encoding="utf-8")
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        link.mkdir()
        real = os.path.realpath

        def is_reparse(path):
            return Path(path).name == "link"

        def fake_real(path, *args, **kwargs):
            if Path(path).name == "link":
                return str(outside)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(builtin, "_is_reparse", is_reparse)
        monkeypatch.setattr(os.path, "realpath", fake_real)
    result = tool_waerhouse_files_read(_ctx(), {"path": "link/secret.txt"})
    assert result.declined
    assert _SECRET not in result.text
    listed = tool_waerhouse_files_list(_ctx(), {"path": "."})
    assert "secret" not in listed.text


@pytest.mark.parametrize("rel", [
    ".git/config",
    "sub/.git/HEAD",
    "keys.dpapi.json",
    "secrets.json",
    "secrets",
    "id_rsa.key",
    "cert.pem",
    ".env",
    ".env.local",
    "api_token.txt",
    "credentials.json",
    "db_password.txt",
])
def test_each_denylist_pattern_is_refused(tmp_path, monkeypatch, rel):
    root = _repo(tmp_path, monkeypatch)
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_SECRET, encoding="utf-8")
    read = tool_waerhouse_files_read(_ctx(), {"path": rel})
    assert read.declined and _SECRET not in read.text
    grepped = tool_waerhouse_grep(_ctx(), {"pattern": "hidden", "path": rel})
    assert grepped.declined and _SECRET not in grepped.text
    listed = tool_waerhouse_files_list(_ctx(), {"path": "."})
    assert _SECRET not in listed.text
    assert path.name not in listed.text.splitlines()


def test_data_dir_legacy_and_binary_files_are_refused(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    home = root / "appdata"
    home.mkdir()
    (home / "note.txt").write_text(_SECRET, encoding="utf-8")
    monkeypatch.setattr(code_tools.paths, "data_dir", lambda: home)
    refused = tool_waerhouse_files_read(_ctx(), {"path": "appdata/note.txt"})
    assert refused.declined and _SECRET not in refused.text
    kept = tool_waerhouse_files_read(_ctx(), {"path": "waerhouse/note.txt"})
    assert kept.status == "ok" and "hello-source" in kept.text

    monkeypatch.setattr(code_tools.paths, "data_dir", lambda: tmp_path / "home")
    folder = root / "eche-folder"
    folder.mkdir()
    (folder / "note.txt").write_text("eche-secret", encoding="utf-8")
    monkeypatch.setattr(code_tools, "is_legacy_eche_path", lambda path: "eche-folder" in Path(path).parts)
    legacy = tool_waerhouse_files_read(_ctx(), {"path": "eche-folder/note.txt"})
    assert legacy.declined and "eche-secret" not in legacy.text

    blob = root / "waerhouse" / "blob.dat"
    blob.write_bytes(b"abc\x00def")
    binary = tool_waerhouse_files_read(_ctx(), {"path": "waerhouse/blob.dat"})
    assert binary.declined and "binary" in binary.text
    assert "abc" not in binary.text


def test_read_is_capped_and_grep_stops_at_200_and_skips_a_large_file(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    big = root / "waerhouse" / "long.txt"
    big.write_bytes(b"a" * READ_BYTES + b"TAIL")
    first = tool_waerhouse_files_read(_ctx(), {"path": "waerhouse/long.txt"})
    assert first.text.startswith("a") and "TAIL" not in first.text and "more from offset" in first.text
    second = tool_waerhouse_files_read(_ctx(), {"path": "waerhouse/long.txt", "offset": READ_BYTES})
    assert second.text.startswith("TAIL")
    lines = root / "waerhouse" / "many.txt"
    lines.write_text("\n".join(f"hit {n}" for n in range(250)), encoding="utf-8")
    found = tool_waerhouse_grep(_ctx(), {"pattern": "hit", "path": "waerhouse/many.txt"})
    assert len(found.text.splitlines()) == 200
    huge = root / "waerhouse" / "huge.txt"
    huge.write_bytes(b"z" * (2 * 1024 * 1024 + 8) + b"UNIQUE-TAIL")
    skipped = tool_waerhouse_grep(_ctx(), {"pattern": "UNIQUE-TAIL", "path": "waerhouse"})
    assert "UNIQUE-TAIL" not in skipped.text
    assert "hello-source" in tool_waerhouse_grep(_ctx(), {"pattern": "hello-source", "path": "waerhouse"}).text


def test_checks_use_a_fixed_argv_and_reject_the_rest(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    (root / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="a" * 5000, stderr="")

    monkeypatch.setattr(code_tools.subprocess, "run", fake_run)
    cards = []
    rows = []

    def confirm(card):
        cards.append(card)
        return True

    def audit(event, required=False, **fields):
        rows.append((required, fields))

    result = tool_waerhouse_check(_ctx(confirm=confirm, audit=audit), {"name": "pytest", "test_path": "tests/test_ok.py"})
    assert result.status == "ok" and result.text.endswith("\n…") and len(result.text) <= 4002
    argv, kwargs = calls[-1]
    assert argv == check_argv("pytest", "tests/test_ok.py")
    assert argv == [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_ok.py"]
    assert kwargs["shell"] is False
    assert kwargs["cwd"] == str(root.resolve())
    assert kwargs["timeout"] == 300
    assert kwargs["env"]["QT_QPA_PLATFORM"] == "offscreen"
    assert "tests/test_ok.py" in cards[-1]
    assert any(required and fields.get("outcome") == "ran" for required, fields in rows)

    for name in ("git_status", "git_diff_stat", "git_log"):
        tool_waerhouse_check(_ctx(confirm=confirm), {"name": name, "test_path": "tests/test_ok.py; rm"})
        assert calls[-1][0] == check_argv(name)
        assert calls[-1][1]["shell"] is False

    before = len(calls)
    unknown = tool_waerhouse_check(_ctx(confirm=confirm), {"name": "bash"})
    outside = tool_waerhouse_check(_ctx(confirm=confirm), {"name": "pytest", "test_path": "waerhouse/note.txt"})
    escape = tool_waerhouse_check(_ctx(confirm=confirm), {"name": "pytest", "test_path": "tests/../waerhouse/note.txt"})
    assert unknown.declined and "Unknown check" in unknown.text
    assert outside.declined and "outside tests" in outside.text
    assert escape.declined
    assert len(calls) == before

    denied = tool_waerhouse_check(_ctx(confirm=lambda card: cards.append(card) or False), {"name": "git_status"})
    assert denied.declined and len(calls) == before
    assert "git" in cards[-1] and "status" in cards[-1]

    def fail(event, required=False, **fields):
        if required:
            raise OSError("disk")

    missed = tool_waerhouse_check(_ctx(confirm=lambda _card: True, audit=fail), {"name": "git_log"})
    assert missed.status == "error" and len(calls) == before
