"""Rejected media is burned (overwrite, unlink) and the per-chat media browser shows only its own chat.

Mock/stand-in only: no GPU, no real generation.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest
from PySide6.QtWidgets import QPushButton

from tests.test_ui import _host
from tests.test_video_embed import _real_mp4
from tests.test_worker_lifecycle import RESULT, Spy, _engine  # noqa: F401  (autouse fixture below)
from waerhouse.client import HostClient
from waerhouse.localgen import engine as eng
from waerhouse.profile import Profile
from waerhouse.safety import burn
from waerhouse.safety.audit import iter_records
from waerhouse.safety.checker import AllowChecker
from waerhouse.safety.generate import generate_media
from waerhouse.safety.output_check import block, ok, register_checker
from waerhouse.safety.prompts import SafetyRefusal
from datetime import date

pytest_plugins = ["tests.test_worker_lifecycle"]
ADULT = Profile("Ada", date(1990, 1, 1))


# --- secure delete ---------------------------------------------------------------------------------


def test_secure_delete_overwrites_in_place_then_unlinks(tmp_path):
    victim = tmp_path / "a.bin"
    victim.write_bytes(b"SECRET" * 5000)
    alias = tmp_path / "alias.bin"
    os.link(victim, alias)  # the same bytes on disk: it shows what the burn left behind
    assert burn.secure_delete(victim) is True
    assert not victim.exists()
    assert alias.read_bytes() == b""  # overwritten and truncated, not just unlinked
    assert burn.secure_delete(victim) is True  # already gone is fine


def test_overwrite_runs_before_unlink(tmp_path, monkeypatch):
    order = []
    real_over, real_unlink = burn._overwrite, os.unlink
    monkeypatch.setattr(burn, "_overwrite", lambda p: (order.append("overwrite"), real_over(p))[1])
    monkeypatch.setattr(os, "unlink", lambda p: (order.append("unlink"), real_unlink(p))[1])
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    burn.secure_delete(f)
    assert order == ["overwrite", "unlink"]


def test_a_stuck_file_is_retried_then_queued_then_burned_later(tmp_path):
    f = tmp_path / "stuck.bin"
    f.write_bytes(b"data")
    alias = tmp_path / "alias"
    os.link(f, alias)
    real, calls = burn._burn_once, []

    def flaky(path):
        calls.append(path)
        if len(calls) < 3:
            raise PermissionError("in use")
        real(path)

    burn._burn_once = flaky
    try:
        assert burn.secure_delete(f, sleep=lambda s: None) is True  # succeeds on the third try
        assert len(calls) == 3 and not f.exists()
        g = tmp_path / "locked.bin"
        g.write_bytes(b"more")
        burn._burn_once = lambda p: (_ for _ in ()).throw(PermissionError("locked"))
        assert burn.secure_delete(g, retries=2, sleep=lambda s: None) is False
        assert g.exists() and str(g) in burn.pending()  # remembered, retried later
    finally:
        burn._burn_once = real
    assert burn.retry_pending() == 0
    assert not g.exists() and burn.pending() == []


def test_tree_burn_removes_every_file_and_folder(tmp_path):
    root = tmp_path / "job"
    (root / "frames").mkdir(parents=True)
    for name in ("out.bin", "frames/0001.png", "frames/0002.png", "clip.mp4"):
        (root / name).write_bytes(b"x" * 100)
    assert burn.secure_delete_tree(root) is True and not root.exists()


# --- a rejected output leaves nothing behind -------------------------------------------------------------


class Blocker:
    name = "unit-burn"

    def check_image(self, data, mime):
        return block("age-vision-yes")


class Allower:
    name = "unit-ok"

    def check_image(self, data, mime):
        return ok()


class LocalProvider:
    """Generates through the real isolated-worker path (stand-in worker script)."""

    def __init__(self, source):
        self.media_source = source

    def generate_image(self, prompt, aspect=""):
        return _engine().generate_image(prompt), "image/png"


WORKER = (
    "import sys, json, os\n"
    "req = json.loads(sys.stdin.read())\n"
    "open(req['out'], 'wb').write(bytes.fromhex(os.environ['PNG_HEX']))\n"
    "os.makedirs(os.path.join(req['workdir'], 'frames'))\n"
    "open(os.path.join(req['workdir'], 'frames', '0001.png'), 'wb').write(b'FRAME' * 50)\n"
    "open(os.path.join(req['workdir'], 'clip.mp4'), 'wb').write(b'CLIP' * 50)\n"
    "tag = os.path.basename(req['workdir'])\n"
    "os.link(req['out'], os.environ['ALIAS'] + '.' + tag + '.alias')\n"
    "open(os.environ['ALIAS'] + '.' + tag + '.dir', 'w').write(req['workdir'])\n"
)


def _runs(tmp_path):
    """(alias file, job folder) for every worker run: the alias is a hard link to the output."""
    return [(Path(str(d)[:-4] + ".alias"), Path(d.read_text())) for d in sorted(tmp_path.glob("alias.bin.*.dir"))]


def _run_rejected(monkeypatch, tmp_path, source="unit-burn", checker=Blocker):
    register_checker(source, lambda: checker())
    monkeypatch.setenv("ALIAS", str(tmp_path / "alias.bin"))
    monkeypatch.setenv("PNG_HEX", _png("green").hex())
    Spy(monkeypatch, WORKER + RESULT)
    return LocalProvider(source)


def test_a_blocked_generation_burns_every_temp_copy_and_keeps_only_the_hash(tmp_path, monkeypatch):
    provider = _run_rejected(monkeypatch, tmp_path)
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a blue square", profile=ADULT, checker=AllowChecker(), user_text="draw a blue square")
    assert caught.value.category == "age-vision-yes"
    runs = _runs(tmp_path)
    assert runs
    for alias, workdir in runs:
        assert alias.read_bytes() == b""  # the worker's output file was overwritten, not just deleted
        assert not workdir.exists()  # output, frames and clip are gone with the job folder
    rows = [r for r in iter_records() if r.get("event") == "media burned"]
    assert rows and rows[-1]["sha256"] == hashlib.sha256(_png("green")).hexdigest()[:16]
    assert all(set(r) <= {"ts", "event", "source", "sha256", "reason", "result"} for r in rows)  # no content, only the hash
    assert burn.pending() == []


def test_an_allowed_generation_also_leaves_no_temp_files(tmp_path, monkeypatch):
    provider = _run_rejected(monkeypatch, tmp_path, "unit-ok", Allower)
    data, mime, _ = generate_media(provider, "a blue square", profile=ADULT, checker=AllowChecker(), user_text="draw a blue square")
    assert data == _png("green")
    (alias, workdir), = _runs(tmp_path)
    assert not workdir.exists() and alias.read_bytes() == b""


def test_when_a_burn_fails_it_is_logged_queued_retried_and_the_item_is_still_refused(tmp_path, monkeypatch):
    provider = _run_rejected(monkeypatch, tmp_path)
    real = burn._burn_once
    monkeypatch.setattr(burn.time, "sleep", lambda s: None)
    monkeypatch.setattr(burn, "_burn_once", lambda p: (_ for _ in ()).throw(PermissionError("antivirus has it open")))
    with pytest.raises(SafetyRefusal):  # fail closed: still refused, never returned or stored
        generate_media(provider, "a blue square", profile=ADULT, checker=AllowChecker(), user_text="draw a blue square")
    stuck = burn.pending()
    assert stuck and any(Path(p).exists() for p in stuck)
    assert any(r.get("event") == "media burned" and r.get("result") == "pending" for r in iter_records())
    monkeypatch.setattr(burn, "_burn_once", real)
    assert burn.retry_pending() == 0 and burn.pending() == []
    assert not any(Path(p).exists() for p in stuck)


def test_the_host_retries_stuck_burns_at_start(tmp_path):
    leftover = tmp_path / "leftover.bin"
    leftover.write_bytes(b"x")
    burn._queue(str(leftover))
    host = _host(tmp_path / "home")
    try:
        assert not leftover.exists() and burn.pending() == []
    finally:
        host.stop()


def test_deleting_stored_media_burns_the_cached_playable_copy_too(tmp_path):
    from waerhouse.store import Store

    store = Store(tmp_path)
    media_id = store.save_media(b"\x00\x00\x00\x18ftypmp42" + b"v" * 400, "video/mp4")
    cache = tmp_path / "media_cache"
    cache.mkdir()
    copy = cache / f"{media_id}.mp4"
    copy.write_bytes(b"copy" * 100)
    alias = tmp_path / "alias"
    os.link(copy, alias)
    store.delete_media(media_id)
    assert not copy.exists() and alias.read_bytes() == b""
    assert not (tmp_path / "media" / media_id).exists() and not (tmp_path / "media" / f"{media_id}.json").exists()


def test_the_worker_temp_clip_and_frames_are_burned_even_when_the_worker_crashes(tmp_path, monkeypatch):
    seen = {}
    code = (
        "import sys, json, os\n"
        "req = json.loads(sys.stdin.read())\n"
        "open(os.path.join(req['workdir'], 'clip.mp4'), 'wb').write(b'CLIP' * 50)\n"
        "open(os.environ['ALIAS'] + '.dir', 'w').write(req['workdir'])\n"
        "os.link(os.path.join(req['workdir'], 'clip.mp4'), os.environ['ALIAS'])\n"
        "sys.exit(3)\n"
    )
    monkeypatch.setenv("ALIAS", str(tmp_path / "a.mp4"))
    Spy(monkeypatch, code)
    with pytest.raises(Exception):
        _engine().generate_video("x")
    assert (tmp_path / "a.mp4").read_bytes() == b""
    assert not Path((tmp_path / "a.mp4.dir").read_text()).exists()
    del seen


# --- the per-chat media browser -------------------------------------------------------------------------


def _png(color):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, "PNG")
    return buf.getvalue()


def _two_rooms(tmp_path, with_video=True):
    host = _host(tmp_path / "home")
    client = HostClient(host.base_url(), host.token)
    agent = client.create_agent(name="Ada", kind="chat", provider_id="xai", model="grok-4")
    a = client.create_room("Alpha", [agent["id"]])
    b = client.create_room("Beta", [agent["id"]])
    ids = {}
    ids["a_img"] = host.store.save_media(_png("red"), "image/png")
    ids["b_img"] = host.store.save_media(_png("blue"), "image/png")
    if with_video:
        ids["a_vid"] = host.store.save_media(_real_mp4(tmp_path), "video/mp4")
    n = 0
    for room, key in ((a, "a_img"), (b, "b_img"), (a, "a_vid")):
        if key not in ids:
            continue
        n += 1
        host.store.append_message({"id": f"m{n}", "room_id": room["id"], "role": "agent", "speaker_id": agent["id"],
                                   "speaker_name": "Ada", "text": "Made a file.", "media_id": ids[key], "kind": "chat"})
    return host, client, a, b, ids


def test_the_host_lists_and_serves_only_this_rooms_media(tmp_path):
    host, client, a, b, ids = _two_rooms(tmp_path)
    try:
        listed = {item["id"]: item for item in client.list_room_media(a["id"])}
        assert set(listed) == {ids["a_img"], ids["a_vid"]} and listed[ids["a_vid"]]["kind"] == "video"
        assert {item["id"] for item in client.list_room_media(b["id"])} == {ids["b_img"]}
        data, mime = client.get_room_media(a["id"], ids["a_img"])
        assert mime == "image/png" and data[:4] == b"\x89PNG"
        with pytest.raises(Exception) as caught:  # a media id from another chat is not served through this one
            client.get_room_media(a["id"], ids["b_img"])
        assert getattr(caught.value, "status", None) == 404
    finally:
        host.stop()


def test_browser_grid_shows_only_the_current_chat_and_opens_items(qtbot, tmp_path, monkeypatch):
    from waerhouse.ui import video_embed
    from waerhouse.ui.media_browser import MediaBrowser, MediaViewer

    monkeypatch.setattr(video_embed, "cache_dir", lambda: tmp_path / "cache")
    host, client, a, b, ids = _two_rooms(tmp_path)
    try:
        browser = MediaBrowser(client, a["id"], "Alpha", multimedia=None)
        qtbot.addWidget(browser)
        qtbot.waitUntil(lambda: len(browser._tiles) == 2, timeout=5000)
        assert set(browser._tiles) == {ids["a_img"], ids["a_vid"]}  # nothing from Beta
        qtbot.waitUntil(lambda: all(not t.icon().isNull() for t in browser._tiles.values()), timeout=8000)  # posters and thumbs
        browser.open_item(ids["b_img"])  # another chat's id: ignored
        assert not browser._viewers
        browser.open_item(ids["a_vid"])
        qtbot.waitUntil(lambda: len(browser._viewers) == 1, timeout=5000)
        viewer = browser._viewers[0]
        assert isinstance(viewer, MediaViewer) and viewer.video is not None
        temp = Path(viewer._tmp)
        assert temp.is_dir() and viewer.video.path.parent == temp  # played from a private temp copy
        alias = tmp_path / "alias.mp4"
        os.link(viewer.video.path, alias)
        viewer.close()
        assert not temp.exists() and alias.read_bytes() == b""  # burned when the viewer closes
        browser.open_item(ids["a_img"])
        qtbot.waitUntil(lambda: len(browser._viewers) == 1, timeout=5000)
        assert browser._viewers[0].image_label is not None and browser._viewers[0]._tmp == ""
        thumbs = Path(browser._tmp)
        assert not list(thumbs.iterdir())  # poster extraction copies were burned right after use
        browser.close()
        assert not thumbs.exists()
    finally:
        host.stop()


def test_window_media_button_opens_a_browser_for_the_current_chat_and_closes_it_on_switch(qtbot, tmp_path, monkeypatch):
    from waerhouse.ui import video_embed
    from waerhouse.ui.main_window import MainWindow

    monkeypatch.setattr(video_embed, "cache_dir", lambda: tmp_path / "cache")
    host, client, a, b, ids = _two_rooms(tmp_path, with_video=False)
    window = None
    try:
        window = MainWindow(client)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitUntil(lambda: window.room_list.count() == 2 and window._media_ok, timeout=5000)
        names = [window.room_list.item(i).text() for i in range(2)]
        window.room_list.setCurrentRow(names.index("Alpha"))
        qtbot.waitUntil(lambda: window._room_id == a["id"], timeout=3000)
        qtbot.mouseClick(window.findChild(QPushButton, "roomMedia"), __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.MouseButton.LeftButton)
        browser = window._media_browser
        assert browser is not None and browser.room_id == a["id"]
        qtbot.waitUntil(lambda: set(browser._tiles) == {ids["a_img"]}, timeout=5000)
        window.room_list.setCurrentRow(names.index("Beta"))
        qtbot.waitUntil(lambda: window._room_id == b["id"], timeout=3000)
        assert window._media_browser is None  # Alpha's media is not left open over Beta
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_window_close_burns_cached_video_copies(qtbot, tmp_path, monkeypatch):
    from waerhouse.ui import video_embed

    cache = tmp_path / "cache"
    monkeypatch.setattr(video_embed, "cache_dir", lambda: cache.mkdir(exist_ok=True) or cache)
    cache.mkdir()
    f = cache / "old.mp4"
    f.write_bytes(b"v" * 100)
    alias = tmp_path / "alias"
    os.link(f, alias)
    assert video_embed.clear_cache() is True
    assert not f.exists() and alias.read_bytes() == b""
