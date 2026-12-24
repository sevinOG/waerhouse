"""Store round-trip and atomic writes."""

from __future__ import annotations

import json
import os

import pytest

from waerhouse.store import Store


def test_round_trip_and_paging(tmp_path):
    store = Store(tmp_path)
    store.upsert_agent({"id": "ada", "name": "Ada", "kind": "chat"})
    store.upsert_room({"id": "lab", "name": "Lab", "member_ids": ["ada"], "adult": False})
    for index in range(5):
        store.append_message({
            "id": f"m{index}",
            "room_id": "lab",
            "role": "user",
            "text": f"line {index}",
            "speaker_name": "You",
        })
    again = Store(tmp_path)
    assert again.get_agent("ada")["name"] == "Ada"
    assert again.get_room("lab")["member_ids"] == ["ada"]
    page = again.list_messages("lab", limit=2)
    assert [row["id"] for row in page] == ["m3", "m4"]
    before = again.list_messages("lab", limit=10, before="m3")
    assert [row["id"] for row in before] == ["m0", "m1", "m2"]
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_keeps_the_previous_file(tmp_path):
    store = Store(tmp_path)
    store.upsert_agent({"id": "ada", "name": "Ada"})
    path = tmp_path / "agents.json"
    original = path.read_text(encoding="utf-8")
    real_write = os.write

    def boom(fd, data):
        raise OSError("disk full")

    os.write = boom
    try:
        with pytest.raises(OSError):
            store.upsert_agent({"id": "bram", "name": "Bram"})
    finally:
        os.write = real_write
    assert path.read_text(encoding="utf-8") == original
    assert json.loads(original)["agents"][0]["id"] == "ada"
    assert not list(tmp_path.glob("*.tmp"))


def test_old_room_adult_field_is_ignored_and_dropped_on_save(tmp_path):
    (tmp_path / "rooms.json").write_text(
        json.dumps({"rooms": [{"id": "lab", "name": "Lab", "member_ids": ["ada"], "adult": True}]}),
        encoding="utf-8",
    )
    store = Store(tmp_path)
    room = store.get_room("lab")
    assert room["name"] == "Lab"
    assert "adult" not in room
    store.upsert_room(room)
    text = (tmp_path / "rooms.json").read_text(encoding="utf-8")
    assert "adult" not in text
    assert json.loads(text)["rooms"][0]["name"] == "Lab"


def test_settings_defaults(tmp_path):
    store = Store(tmp_path)
    settings = store.settings()
    assert settings["allow_remote"] is False
    assert settings["max_hops"] == 2
    assert settings["checker_model"] == "grok-4.20-0309-non-reasoning"
    assert settings["xai_check_model"] == "grok-4.20-0309-non-reasoning"
    assert settings["local_check_model"] == "qwen3-vl:4b-instruct"
    assert settings["vision_helper_model"] == "qwen3-vl:4b-instruct"
    assert settings["close_to_tray"] is False
    saved = store.save_settings({"max_hops": 3, "allow_remote": True, "xai_check_model": "grok-4.20-0309-non-reasoning"})
    assert saved["max_hops"] == 3
    assert saved["allow_remote"] is True
    assert saved["close_to_tray"] is False


def test_old_close_to_tray_default_is_migrated_off_and_opt_in_survives(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"max_hops": 2, "close_to_tray": True}), encoding="utf-8")
    store = Store(tmp_path)
    settings = store.settings()
    assert settings["close_to_tray"] is False
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["close_to_tray"] is False and raw["window_close_v2"] is True
    saved = store.save_settings({"close_to_tray": True})
    assert saved["close_to_tray"] is True
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["close_to_tray"] is True and raw["window_close_v2"] is True
    assert "window_close_v2" not in saved
    again = Store(tmp_path).settings()
    assert again["close_to_tray"] is True
