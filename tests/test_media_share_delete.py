"""Share (Save a copy, Copy image: local only) and Delete (confirm, burn, 'Media deleted') for chat media. Mock only."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton

from tests.test_burn_and_media_browser import _png, _two_rooms
from tests.test_video_embed import MP4_HEAD, _real_mp4
from waerhouse.safety import burn
from waerhouse.safety.audit import iter_records
from waerhouse.ui import media_actions as actions
from waerhouse.ui import video_embed
from waerhouse.ui.main_window import Bubble, MainWindow

pytest_plugins = ["tests.test_worker_lifecycle"]


# --- Share: Save a copy / Copy image ----------------------------------------------------------------------


def test_save_a_copy_writes_the_playable_file_where_the_user_chooses(tmp_path):
    png, mp4 = _png("red"), _real_mp4(tmp_path)
    got = []

    def chooser(parent, suggested):
        got.append(suggested)
        return str(tmp_path / "out" / "mine") if False else str(tmp_path / "mine")  # no extension typed

    path = actions.save_copy(None, "4c8f9d460e6a", png, "image/png", chooser=chooser)
    assert got == ["waerhouse-4c8f9d460e6a.png"] and path.endswith("mine.png")
    assert Path(path).read_bytes() == png  # a normal PNG any app opens
    path = actions.save_copy(None, "ea2f7733cae0", mp4, "video/mp4", chooser=lambda p, s: str(tmp_path / "clip.mp4"))
    assert Path(path).read_bytes() == mp4 and mp4[4:8] == b"ftyp"
    assert actions.save_copy(None, "x", png, "image/png", chooser=lambda p, s: "") == ""  # cancelled
    assert actions.save_copy(None, "x", b"", "image/png", chooser=lambda p, s: str(tmp_path / "z.png")) == ""
    assert not (tmp_path / "z.png").exists()
    assert actions.media_extension(MP4_HEAD, "application/octet-stream") == ".mp4"  # extension-less storage


def test_copy_image_puts_the_image_on_the_clipboard_and_refuses_video(qtbot, tmp_path):
    QApplication.clipboard().clear()
    assert actions.copy_image(_png("blue"), "image/png") is True
    image = QApplication.clipboard().image()
    assert not image.isNull() and image.width() == 64
    assert actions.copy_image(_real_mp4(tmp_path), "video/mp4") is False


def test_sharing_makes_no_network_calls(monkeypatch, tmp_path):
    import socket

    def no_network(*a, **k):
        raise AssertionError("share must stay on this computer")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    actions.save_copy(None, "x", _png("red"), "image/png", chooser=lambda p, s: str(tmp_path / "a.png"))
    actions.copy_image(_png("red"), "image/png")


# --- Delete on the host --------------------------------------------------------------------------------------


def test_host_delete_burns_file_metadata_and_cache_and_detaches_the_message(tmp_path):
    host, client, a, b, ids = _two_rooms(tmp_path)
    try:
        media = host.store.home / "media"
        blob, meta = media / ids["a_img"], media / f"{ids['a_img']}.json"
        alias = tmp_path / "alias"
        os.link(blob, alias)
        cache = host.store.home / "media_cache"
        cache.mkdir(exist_ok=True)
        (cache / f"{ids['a_img']}.png").write_bytes(b"poster" * 50)
        digest = hashlib.sha256(blob.read_bytes()).hexdigest()[:16]
        result = client.delete_room_media(a["id"], ids["a_img"])
        assert result == {"ok": True, "burned": True}
        assert not blob.exists() and not meta.exists() and alias.read_bytes() == b""
        assert not list(cache.glob(f"{ids['a_img']}*"))
        rows = [m for m in client.list_messages(a["id"]) if m["id"] == "m1"]
        assert rows[0]["media_id"] == "" and rows[0]["media_deleted"] is True
        assert ids["a_img"] not in {i["id"] for i in client.list_room_media(a["id"])}
        events = [r for r in iter_records() if r.get("event") == "media deleted"]
        assert events and events[-1]["sha256"] == digest and set(events[-1]) <= {"ts", "event", "sha256", "result"}
        # the other chat's media is untouched, and cannot be deleted through this chat
        assert (media / ids["b_img"]).exists()
        with pytest.raises(Exception) as caught:
            client.delete_room_media(a["id"], ids["b_img"])
        assert getattr(caught.value, "status", None) == 404 and (media / ids["b_img"]).exists()
    finally:
        host.stop()


def test_host_delete_hides_first_and_queues_a_stuck_burn(tmp_path, monkeypatch):
    host, client, a, b, ids = _two_rooms(tmp_path)
    try:
        real = burn._burn_once
        monkeypatch.setattr(burn.time, "sleep", lambda s: None)
        monkeypatch.setattr(burn, "_burn_once", lambda p: (_ for _ in ()).throw(PermissionError("in use")))
        result = client.delete_room_media(a["id"], ids["a_img"])
        assert result["burned"] is False
        assert ids["a_img"] not in {i["id"] for i in client.list_room_media(a["id"])}  # never shown again
        assert [m for m in client.list_messages(a["id"]) if m["id"] == "m1"][0]["media_deleted"] is True
        assert any(r.get("event") == "media deleted" and r.get("result") == "pending" for r in iter_records())
        monkeypatch.setattr(burn, "_burn_once", real)
        assert burn.retry_pending() == 0 and not (host.store.home / "media" / ids["a_img"]).exists()
    finally:
        host.stop()


# --- the bubble --------------------------------------------------------------------------------------------


def _msg(**extra):
    row = {"id": "m1", "room_id": "r", "role": "agent", "speaker_id": "a", "speaker_name": "A", "text": "Made a file.",
           "media_id": "mid1"}
    row.update(extra)
    return row


def test_bubble_menu_offers_share_and_delete_once_media_is_loaded(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(video_embed, "cache_dir", lambda: tmp_path)
    calls = []
    plain = Bubble({"id": "p", "role": "agent", "speaker_id": "a", "speaker_name": "A", "text": "hi"}, on_reply=lambda m: None, on_media=lambda *a: calls.append(a))
    qtbot.addWidget(plain)
    assert plain.menu_actions() == ["Reply", "Copy"]
    image = Bubble(_msg(), on_reply=lambda m: None, on_media=lambda n, m: calls.append((n, m["media_id"])))
    qtbot.addWidget(image)
    assert image.menu_actions() == ["Reply", "Copy"]  # nothing to share until the media is shown
    image.set_thumb(_png("red"), "image/png")
    assert image.menu_actions() == ["Reply", "Copy", "Save a copy…", "Copy image", "Delete media"]
    image.trigger("Save a copy…")
    image.trigger("Delete media")
    assert calls == [("Save a copy…", "mid1"), ("Delete media", "mid1")]
    video = Bubble(_msg(), on_reply=lambda m: None, on_media=lambda *a: None)
    qtbot.addWidget(video)
    video.set_thumb(_real_mp4(tmp_path), "video/mp4")
    assert video.menu_actions() == ["Reply", "Copy", "Save a copy…", "Delete media"]  # no 'Copy image' for a video


def test_deleted_media_shows_media_deleted_and_burns_the_cached_video(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(video_embed, "cache_dir", lambda: tmp_path)
    bubble = Bubble(_msg(), on_reply=lambda m: None, on_media=lambda *a: None)
    qtbot.addWidget(bubble)
    bubble.show()
    bubble.set_thumb(_real_mp4(tmp_path), "video/mp4")
    cached = bubble.video.path
    alias = tmp_path / "alias.mp4"
    os.link(cached, alias)
    assert not bubble.deleted_label.isVisible()
    bubble.show_deleted()
    assert bubble.deleted_label.isVisible() and bubble.deleted_label.text() == "Media deleted"
    assert bubble.video is None and not cached.exists() and alias.read_bytes() == b""
    assert bubble.menu_actions() == ["Reply", "Copy"] and bubble.message["media_id"] == ""
    # a message that was deleted earlier renders the same way from history
    old = Bubble(_msg(media_id="", media_deleted=True))
    qtbot.addWidget(old)
    old.show()
    assert old.deleted_label.isVisible()


# --- the window ----------------------------------------------------------------------------------------------


def _window(qtbot, client, monkeypatch, tmp_path):
    monkeypatch.setattr(video_embed, "cache_dir", lambda: tmp_path / "cache")
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.room_list.count() == 2 and window._media_ok, timeout=5000)
    names = [window.room_list.item(i).text() for i in range(2)]
    window.room_list.setCurrentRow(names.index("Alpha"))
    return window


def _ready(window):
    found = _bubbles(window)
    return all(found.get(i) is not None and bool(found[i].media_kind) for i in ("m1", "m3"))


def _bubbles(window):
    return {b.message.get("id"): b for b in window.transcript.findChildren(Bubble)}


def test_window_delete_asks_first_then_burns_and_replaces_the_embed(qtbot, tmp_path, monkeypatch):
    host, client, a, b, ids = _two_rooms(tmp_path)
    window = None
    try:
        window = _window(qtbot, client, monkeypatch, tmp_path)
        qtbot.waitUntil(lambda: _ready(window), timeout=8000)
        image, video = _bubbles(window)["m1"], _bubbles(window)["m3"]
        asked = []
        window._ask_delete = lambda parent: asked.append(1) or False
        image.trigger("Delete media")
        qtbot.wait(300)
        assert asked and (host.store.home / "media" / ids["a_img"]).exists() and not image.deleted_label.isVisible()
        window._ask_delete = lambda parent: True
        blob = host.store.home / "media" / ids["a_vid"]
        alias = tmp_path / "alias"
        os.link(blob, alias)
        video.trigger("Delete media")
        qtbot.waitUntil(lambda: video.deleted_label.isVisible(), timeout=5000)
        assert not blob.exists() and alias.read_bytes() == b"" and video.video is None
        assert not list((tmp_path / "cache").glob(f"{ids['a_vid']}*"))
        # reloading the room shows 'Media deleted' for it, and the other item still renders
        window.room_list.setCurrentRow(1 - window.room_list.currentRow())
        window.room_list.setCurrentRow([window.room_list.item(i).text() for i in range(2)].index("Alpha"))
        qtbot.waitUntil(lambda: _bubbles(window).get("m3") is not None and _bubbles(window)["m3"].deleted_label.isVisible(), timeout=5000)
        qtbot.waitUntil(lambda: _bubbles(window)["m1"].media_kind == "image", timeout=5000)
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_window_save_and_copy_from_the_bubble_menu(qtbot, tmp_path, monkeypatch):
    host, client, a, b, ids = _two_rooms(tmp_path)
    window = None
    try:
        window = _window(qtbot, client, monkeypatch, tmp_path)
        qtbot.waitUntil(lambda: _ready(window), timeout=8000)
        target = tmp_path / "saved"
        window._choose_save = lambda parent, suggested: str(target)
        _bubbles(window)["m3"].trigger("Save a copy…")
        qtbot.waitUntil(lambda: (tmp_path / "saved.mp4").exists(), timeout=5000)
        assert (tmp_path / "saved.mp4").read_bytes() == (host.store.home / "media" / ids["a_vid"]).read_bytes()
        QApplication.clipboard().clear()
        _bubbles(window)["m1"].trigger("Copy image")
        qtbot.waitUntil(lambda: not QApplication.clipboard().image().isNull(), timeout=5000)
    finally:
        host.stop()
        if window is not None:
            window.close()


# --- the browser ----------------------------------------------------------------------------------------------


def test_browser_menu_viewer_and_delete(qtbot, tmp_path, monkeypatch):
    from waerhouse.ui.media_browser import MediaBrowser

    monkeypatch.setattr(video_embed, "cache_dir", lambda: tmp_path / "cache")
    host, client, a, b, ids = _two_rooms(tmp_path)
    try:
        saved = []
        asked = []
        browser = MediaBrowser(client, a["id"], "Alpha", multimedia=None,
                               chooser=lambda p, s: saved.append(s) or str(tmp_path / "x"),
                               asker=lambda p: asked.append(1) or bool(len(asked) > 1))
        qtbot.addWidget(browser)
        qtbot.waitUntil(lambda: len(browser._tiles) == 2, timeout=5000)
        assert browser.menu_actions_for(ids["a_img"]) == ["Open", "Save a copy…", "Copy image", "Delete"]
        assert browser.menu_actions_for(ids["a_vid"]) == ["Open", "Save a copy…", "Delete"]
        assert browser.menu_actions_for(ids["b_img"]) == []  # another chat's item has no actions here
        browser.trigger(ids["a_img"], "Save a copy…")
        qtbot.waitUntil(lambda: (tmp_path / "x.png").exists(), timeout=5000)
        # the viewer has the same actions; Delete asks first (declined), then deletes (confirmed)
        browser.open_item(ids["a_vid"])
        qtbot.waitUntil(lambda: len(browser._viewers) == 1, timeout=5000)
        viewer = browser._viewers[0]
        assert viewer.findChild(QPushButton, "viewerSave") and not viewer.copy_button.isVisible()
        temp = Path(viewer._tmp)
        got = []
        browser.deleted.connect(got.append)
        qtbot.mouseClick(viewer.delete_button, Qt.MouseButton.LeftButton)
        qtbot.wait(300)
        assert (host.store.home / "media" / ids["a_vid"]).exists() and len(asked) == 1  # declined
        qtbot.mouseClick(viewer.delete_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: got == [ids["a_vid"]], timeout=5000)
        assert not (host.store.home / "media" / ids["a_vid"]).exists()
        assert ids["a_vid"] not in browser._tiles and not temp.exists()  # tile gone, viewer closed and burned
        assert set(browser._tiles) == {ids["a_img"]}
    finally:
        host.stop()
