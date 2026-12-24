"""Agent avatars. Pictures are generated in memory. No files from disk are opened."""

from __future__ import annotations

import hashlib
from datetime import date

import pytest
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QColor, QImage, QPainter

from waerhouse.attachments import MAX_IMAGE_BYTES
from waerhouse.avatars import avatar_path, save_avatar
from waerhouse.client import ClientError, HostClient
from waerhouse.host import Host
from waerhouse.profile import Profile, save_profile
from waerhouse.safety.checker import AllowChecker
from waerhouse.ui.main_window import Bubble, MainWindow


def _encoded(width: int, height: int, fmt: str, marker: str = "") -> bytes | None:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("#2244aa"))
    if marker:
        image.setText("Comment", marker)
        painter = QPainter(image)
        painter.fillRect(0, 0, 4, height, QColor("#ff00ff"))
        painter.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, fmt):
        return None
    return bytes(buffer.data())


def _png(width: int, height: int, color: str = "#2244aa") -> bytes:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buffer, "PNG")
    return bytes(buffer.data())


def _red_count(pixmap) -> int:
    image = pixmap.toImage()
    count = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            if pixel.alpha() > 200 and pixel.red() > 180 and pixel.green() < 50:
                count += 1
    return count


def _green_count(pixmap) -> int:
    image = pixmap.toImage()
    count = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            if pixel.alpha() > 200 and pixel.green() > 120 and pixel.red() < 80:
                count += 1
    return count


def test_png_and_jpeg_are_stored_as_a_square_png(qtbot, tmp_path):
    png_hash = save_avatar(tmp_path, "ada", _png(300, 200))
    stored = avatar_path(tmp_path, "ada")
    raw = stored.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_hash == hashlib.sha256(raw).hexdigest()[:12]
    image = QImage.fromData(raw)
    assert image.width() == 128 and image.height() == 128

    jpeg = _encoded(180, 240, "JPEG")
    assert jpeg is not None and jpeg.startswith(b"\xff\xd8\xff")
    jpeg_hash = save_avatar(tmp_path, "bram", jpeg)
    bram = QImage.fromData(avatar_path(tmp_path, "bram").read_bytes())
    assert bram.width() == 128 and bram.height() == 128
    assert jpeg_hash == hashlib.sha256(avatar_path(tmp_path, "bram").read_bytes()).hexdigest()[:12]
    assert jpeg_hash != png_hash


def test_webp_is_accepted_when_qt_can_write_it(qtbot, tmp_path):
    raw = _encoded(64, 64, "WEBP")
    if not raw:
        pytest.skip("this Qt build cannot write webp")
    try:
        digest = save_avatar(tmp_path, "web", raw)
    except ValueError as exc:
        pytest.skip(f"this Qt build cannot keep webp: {exc}")
    assert len(digest) == 12
    assert avatar_path(tmp_path, "web").read_bytes().startswith(b"\x89PNG")


def test_bad_pictures_are_refused(qtbot, tmp_path):
    with pytest.raises(ValueError, match="gif"):
        save_avatar(tmp_path, "ada", b"GIF89a" + b"\x00" * 32)
    with pytest.raises(ValueError, match="png, jpeg and webp"):
        save_avatar(tmp_path, "ada", b"this is not a picture")
    with pytest.raises(ValueError, match="too large"):
        save_avatar(tmp_path, "ada", b"\x89PNG\r\n\x1a\n" + b"\x00" * MAX_IMAGE_BYTES)
    with pytest.raises(ValueError, match="16"):
        save_avatar(tmp_path, "ada", _png(8, 8))
    with pytest.raises(ValueError, match="8192"):
        save_avatar(tmp_path, "ada", _png(8193, 16))


def test_the_stored_png_drops_text_metadata(qtbot, tmp_path):
    marker = "SECRET-EXIF-MARKER"
    raw = _encoded(300, 200, "PNG", marker=marker)
    assert raw is not None
    raw = raw + marker.encode()
    save_avatar(tmp_path, "ada", raw)
    stored = avatar_path(tmp_path, "ada").read_bytes()
    assert marker.encode() not in stored
    assert b"eXIf" not in stored
    reloaded = QImage.fromData(stored)
    assert reloaded.text("Comment") == ""


def _host(home):
    save_profile(home, Profile("Ada", date(1990, 1, 1)))
    host = Host(home, checker=AllowChecker(), provider_factory=lambda *args: None)
    host.start()
    return host


def test_avatar_routes_are_host_only_and_follow_the_agent(qtbot, tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Ada", kind="chat", model="m")
        saved = client.put_avatar(agent["id"], _png(300, 200, "#cc2244"))
        assert len(saved["avatar"]) == 12
        assert avatar_path(tmp_path, agent["id"]).is_file()
        updated = client.update_agent(agent["id"], name="Ada")
        assert updated["avatar"] == saved["avatar"]
        code = client.create_pairing_code()["code"]
        device = HostClient(host.base_url(), client.pair(code)["token"])
        for call in (
            lambda: device.put_avatar(agent["id"], _png(32, 32)),
            lambda: device.delete_avatar(agent["id"]),
            lambda: device.get_avatar(agent["id"]),
        ):
            with pytest.raises(ClientError) as caught:
                call()
            assert caught.value.status == 403
        client.delete_agent(agent["id"])
        assert not avatar_path(tmp_path, agent["id"]).exists()
    finally:
        host.stop()


class _Quiet:
    def __init__(self):
        self.png = None
        self.agents = []
        self.rooms = []
        self.messages = []
        self.settings = {"main_agent_id": "main"}

    def list_agents(self):
        return list(self.agents)

    def list_rooms(self):
        return list(self.rooms)

    def list_messages(self, room_id, limit=80):
        return [row for row in self.messages if row.get("room_id") in {room_id, "", None}]

    def queue(self):
        return {}

    def get_profile(self):
        return {"onboarded": True, "is_adult": True, "name": "Ada"}

    def get_settings(self):
        return dict(self.settings)

    def status(self):
        return {}

    def list_providers(self):
        return []

    def list_devices(self):
        return []

    def local_media_status(self):
        return {"installed": False, "gpu": {"vram_gb": 0}}

    def get_avatar(self, agent_id):
        return self.png or b""


def _fill(client: _Quiet, avatar: str) -> None:
    client.agents = [
        {"id": "main", "name": "Main", "avatar_color": "#22C55E", "enabled": True, "avatar": avatar, "model": "m"},
        {"id": "ada", "name": "Ada", "avatar_color": "#22C55E", "enabled": True, "avatar": avatar},
    ]
    client.rooms = [
        {"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
        {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True},
    ]
    client.messages = [{
        "id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "ada", "speaker_name": "Ada",
        "text": "hi", "color": "#22C55E",
    }]


def _window(qtbot, client):
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window.main_tabs.setCurrentWidget(window.agents_page)
    return window


def _ada_icon(window):
    for index in range(window.agent_list.count()):
        item = window.agent_list.item(index)
        if item.data(Qt.ItemDataRole.UserRole) == "ada":
            return item
    raise AssertionError("Ada is not in the agent list")


def _bubble(window) -> Bubble | None:
    found = [bubble for bubble in window.transcript.findChildren(Bubble) if bubble.speaker_id == "ada"]
    return found[-1] if found else None


def test_badges_fall_back_to_a_letter_and_show_a_picture_when_one_is_stored(qtbot):
    client = _Quiet()
    _fill(client, "")
    window = _window(qtbot, client)
    qtbot.waitUntil(lambda: bool(window.transcript.findChildren(Bubble)) and window.agent_list.count() == 1, timeout=3000)
    assert _green_count(window.main_card_avatar.pixmap()) > 10
    assert _red_count(window.main_card_avatar.pixmap()) == 0
    icon = _ada_icon(window).icon().pixmap(28, 28)
    assert _green_count(icon) > 10 and _red_count(icon) == 0
    chip = _bubble(window).chip.pixmap()
    assert chip.width() == 20 and chip.height() == 20
    assert _green_count(chip) > 10 and _red_count(chip) == 0

    client.png = _png(64, 64, "#ff0033")
    _fill(client, "abc123abc123")
    window.refresh()
    qtbot.waitUntil(
        lambda: _red_count(window.main_card_avatar.pixmap()) > 10
        and _red_count(_ada_icon(window).icon().pixmap(28, 28)) > 10
        and _bubble(window) is not None
        and _red_count(_bubble(window).chip.pixmap()) > 10,
        timeout=3000,
    )


def test_avatar_get_refuses_bad_and_unknown_ids(qtbot, tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Ada", kind="chat", model="m")
        # a .png outside the avatars folder that a traversal would reach
        (tmp_path / "outside.png").write_bytes(_png(32, 32))
        for bad in ("..", "..\\outside", "a\\b", "%2e%2e"):
            with pytest.raises(ClientError) as caught:
                client.request("GET", f"/api/v1/agents/{bad}/avatar", raw=True)
            assert caught.value.status in {400, 404}, bad
        # requests encodes a backslash and drops "..", so send these raw, the way any local caller could
        import http.client
        from urllib.parse import urlparse

        where = urlparse(host.base_url())
        for bad in ("..\\outside", "a\\b", "x..y"):
            conn = http.client.HTTPConnection(where.hostname, where.port, timeout=10)
            try:
                conn.request("GET", f"/api/v1/agents/{bad}/avatar", headers={"Authorization": f"Bearer {host.token}"})
                status = conn.getresponse().status
            finally:
                conn.close()
            assert status == 400, bad
        with pytest.raises(ClientError) as caught:
            client.request("GET", "/api/v1/agents/nobody/avatar", raw=True)
        assert caught.value.status == 404
        with pytest.raises(ClientError) as caught:
            client.get_avatar(agent["id"])  # a real agent with no picture yet
        assert caught.value.status == 404
        client.put_avatar(agent["id"], _png(64, 64))
        assert client.get_avatar(agent["id"])[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        host.stop()
