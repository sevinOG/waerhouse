"""Surgical file edits: exact replace, and the file stays put when an edit cannot be applied."""

from __future__ import annotations

import os
import stat

from waerhouse.tools.builtin import tool_files_edit


def _ctx(root):
    return {"allow_files": True, "workspace": str(root), "sandbox_locked": True}


def _edit(root, **arguments):
    return tool_files_edit(_ctx(root), arguments)


def test_success_replaces_once_and_reports_the_diff(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    root.mkdir()
    note = root / "note.txt"
    note.write_bytes(b"alpha\nbeta\ngamma\n")
    note.chmod(0o640)
    seen = {}
    real = os.replace

    def grab(src, dst):
        seen["src"] = os.path.realpath(src)
        seen["dst"] = os.path.realpath(dst)
        return real(src, dst)

    monkeypatch.setattr(os, "replace", grab)
    result = _edit(root, path="note.txt", search_string="beta", replacement_string="BETA")
    assert result.ran and result.status == "ok"
    assert "Edited note.txt: 1 replacement." in result.text
    assert "--- note.txt" in result.text and "-beta" in result.text and "+BETA" in result.text
    assert note.read_bytes() == b"alpha\nBETA\ngamma\n"
    assert os.path.dirname(seen["src"]) == os.path.dirname(seen["dst"]) == os.path.realpath(root)
    assert os.path.basename(seen["src"]).startswith(".wh-edit-")
    if os.name != "nt":  # Windows has no POSIX permission bits (st_mode is always 0o666)
        assert stat.S_IMODE(note.stat().st_mode) == 0o640
    assert list(root.glob(".wh-edit-*")) == []


def test_search_not_found_leaves_the_file(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    note = root / "note.txt"
    note.write_bytes(b"alpha\nbeta\n")
    before = note.read_bytes()
    result = _edit(root, path="note.txt", search_string="gamma", replacement_string="GAMMA")
    assert not result.ran and result.status == "error"
    assert "not found" in result.text
    assert note.read_bytes() == before


def test_multiple_matches_ask_for_context_and_leave_the_file(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    note = root / "note.txt"
    note.write_text("one\ntwo\none\n", encoding="utf-8")
    before = note.read_bytes()
    result = _edit(root, path="note.txt", search_string="one", replacement_string="ONE")
    assert not result.ran and result.status == "error"
    assert "matched 2 times" in result.text
    assert "more context" in result.text and "replace_all" in result.text
    assert note.read_bytes() == before
    flagged = _edit(root, path="note.txt", search_string="one", replacement_string="ONE", replace_all="false")
    assert not flagged.ran
    assert note.read_bytes() == before


def test_replace_all_replaces_every_match(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    note = root / "note.txt"
    note.write_text("one\ntwo\none\n", encoding="utf-8")
    result = _edit(root, path="note.txt", search_string="one", replacement_string="ONE", replace_all=True)
    assert result.ran and result.status == "ok"
    assert "Edited note.txt: 2 replacements." in result.text
    assert note.read_text(encoding="utf-8") == "ONE\ntwo\nONE\n"
    again = root / "via-flag.txt"
    again.write_text("aa\n", encoding="utf-8")
    flagged = _edit(root, path="via-flag.txt", search_string="a", replacement_string="b", replace_all="true")
    assert flagged.ran
    assert "2 replacements" in flagged.text
    assert again.read_text(encoding="utf-8") == "bb\n"


def test_crlf_search_with_newlines_round_trips_the_original_endings(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    note = root / "note.txt"
    note.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    result = _edit(root, path="note.txt", search_string="beta\n", replacement_string="BETA\n")
    assert result.ran
    assert note.read_bytes() == b"alpha\r\nBETA\r\ngamma\r\n"
    inserted = root / "insert.txt"
    inserted.write_bytes(b"alpha\r\nbeta\r\n")
    grew = _edit(root, path="insert.txt", search_string="beta", replacement_string="BETA\nNEXT")
    assert grew.ran
    assert inserted.read_bytes() == b"alpha\r\nBETA\r\nNEXT\r\n"
    mixed = root / "mixed.txt"
    mixed.write_bytes(b"alpha\r\nbeta\ngamma\r\n")
    kept = _edit(root, path="mixed.txt", search_string="beta", replacement_string="BETA")
    assert kept.ran
    assert mixed.read_bytes() == b"alpha\r\nBETA\ngamma\r\n"


def test_a_path_outside_the_allowed_roots_is_rejected(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("hidden-secret", encoding="utf-8")
    inside = root / "note.txt"
    inside.write_text("keep\n", encoding="utf-8")
    secret_before = secret.read_bytes()
    inside_before = inside.read_bytes()
    for path in ("../secret.txt", secret.as_posix(), "C:/Windows/notepad.exe"):
        result = _edit(
            root, path=path, search_string="hidden-secret", replacement_string="nope",
        )
        assert result.declined and result.status == "not_allowed"
        assert "hidden-secret" not in result.text
        assert secret.read_bytes() == secret_before
        assert inside.read_bytes() == inside_before


def test_every_failure_leaves_the_file_untouched(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    root.mkdir()
    note = root / "note.txt"
    original = b"alpha\nbeta\nalpha\n"
    note.write_bytes(original)

    def unchanged(result):
        assert not result.ran
        assert note.read_bytes() == original

    unchanged(_edit(root, path="note.txt", search_string="", replacement_string="x"))
    unchanged(_edit(root, path="note.txt", search_string="missing", replacement_string="x"))
    unchanged(_edit(root, path="note.txt", search_string="alpha", replacement_string="ALPHA"))
    off = tool_files_edit(
        {"allow_files": False, "workspace": str(root), "sandbox_locked": True},
        {"path": "note.txt", "search_string": "alpha", "replacement_string": "ALPHA", "replace_all": True},
    )
    unchanged(off)
    assert off.declined and off.status == "not_allowed"
    missing = _edit(root, path="missing.txt", search_string="a", replacement_string="b")
    assert not missing.ran and missing.status == "error"
    assert not (root / "missing.txt").exists()
    assert note.read_bytes() == original

    binary = root / "bin.dat"
    blob = b"a\x00b\n"
    binary.write_bytes(blob)
    refused = _edit(root, path="bin.dat", search_string="a", replacement_string="c")
    assert not refused.ran and "Not a text file" in refused.text
    assert binary.read_bytes() == blob

    latin = root / "latin.txt"
    raw = bytes([0x63, 0x61, 0x66, 0xE9, 0x0A, 0x6C, 0x69, 0x6E, 0x65, 0x0A])  # café\nline\n
    latin.write_bytes(raw)
    kept = _edit(root, path="latin.txt", search_string="line", replacement_string="LINE")
    assert kept.ran
    assert latin.read_bytes() == bytes([0x63, 0x61, 0x66, 0xE9, 0x0A, 0x4C, 0x49, 0x4E, 0x45, 0x0A])
    blocked = _edit(root, path="latin.txt", search_string="LINE", replacement_string="🌈")
    assert not blocked.ran and "encoding" in blocked.text
    assert latin.read_bytes() == bytes([0x63, 0x61, 0x66, 0xE9, 0x0A, 0x4C, 0x49, 0x4E, 0x45, 0x0A])

    bom = root / "bom.txt"
    bom.write_bytes("café\r\nline\r\n".encode("utf-8-sig"))
    edited = _edit(root, path="bom.txt", search_string="line", replacement_string="LINE")
    assert edited.ran
    data = bom.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert data.decode("utf-8-sig") == "café\r\nLINE\r\n"

    def boom(src, dst):
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    failed = _edit(root, path="note.txt", search_string="beta", replacement_string="BETA")
    assert not failed.ran and failed.status == "error"
    assert note.read_bytes() == original
    assert list(root.glob(".wh-edit-*")) == []


def test_the_model_is_told_to_prefer_files_edit_for_small_changes(tmp_path):
    from waerhouse.agents import agent_from_dict
    from waerhouse.capabilities import FILES_TEXT, section
    from waerhouse.rooms import allowed_tool_names
    from waerhouse.tools.builtin import install
    from waerhouse.tools.registry import get
    from tests.test_rooms import _agent, _engine

    text = section(files=True)
    assert text == FILES_TEXT
    assert "files_edit" in text and "files_write" in text
    assert "small change" in text and "whole file" in text
    assert section(files=True, tools=False) == ""
    assert "files_edit" not in section()

    install()
    edit = get("files_edit")
    write = get("files_write")
    assert edit is not None and edit.handler is tool_files_edit
    assert edit.parameters["required"] == ["path", "search_string", "replacement_string"]
    assert "replace_all" in edit.parameters["properties"]
    assert "replace_all" not in edit.parameters["required"]
    assert "files_edit" in write.description
    assert "small change" in edit.description and "files_write" in edit.description

    agent = agent_from_dict(_agent("a", "Ada", tool_files=True, toolsets_v=1))
    assert allowed_tool_names(agent) == ["files_read", "files_edit", "files_write", "files_list"]
    off = agent_from_dict(_agent("b", "Bea", toolsets_v=1))
    assert "files_edit" not in allowed_tool_names(off)

    _store, engine, _log = _engine(tmp_path, [])
    system = engine._model_messages(agent, [], {"id": "lab", "member_ids": ["a"]})[0]["content"]
    assert FILES_TEXT in system
    plain = engine._model_messages(off, [], {"id": "lab", "member_ids": ["b"]})[0]["content"]
    assert "files_edit" not in plain
