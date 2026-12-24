"""Ask Hero sits over the current tab. Guides post once. The tab reaches only Hero's system prompt."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton

from waerhouse.client import ClientError, HostClient
from waerhouse.host.server import Host
from waerhouse.main_agent.tab_guides import GUIDES
from waerhouse.providers.base import Turn
from waerhouse.rooms import chat_system
from waerhouse.safety.checker import AllowChecker
from tests.test_tabbed_ui import _settle
from waerhouse.ui.main_window import MainWindow


class _Client:
    def __init__(self):
        self.guides = []
        self.posts = []
        self.agents = []
        self.rooms = []
        self.settings = {"main_agent_id": "main"}

    def list_agents(self):
        return list(self.agents)

    def list_rooms(self):
        return list(self.rooms)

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

    def list_messages(self, *_args, **_kwargs):
        return []

    def post_guide(self, room_id, tab):
        self.guides.append((room_id, tab))
        return {"posted": True, "tab": tab, "message": {
            "id": f"g-{tab}-{len(self.guides)}",
            "room_id": room_id,
            "role": "agent",
            "speaker_name": "Hero",
            "text": GUIDES[tab],
            "kind": "guide",
        }}

    def post_message(self, room_id, text, images=None, reply_to="", **extra):
        self.posts.append((room_id, text, extra))
        return {"message": {"id": "u1", "room_id": room_id, "role": "user", "text": text, "kind": "chat"}, "run_id": "r"}


def _window(qtbot, client=None):
    client = client or _Client()
    payload = {
        "agents": [{"id": "main", "name": "Hero", "avatar_color": "#7c6df2", "enabled": True}],
        "rooms": [
            {"id": "dm", "name": "Private", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
            {"id": "lab", "name": "Lab", "kind": "", "member_ids": [], "sandbox_locked": True},
        ],
        "settings": {"main_agent_id": "main"},
        "queue": {},
    }
    client.agents = list(payload["agents"])
    client.rooms = list(payload["rooms"])
    client.settings = dict(payload["settings"])
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window._apply_lists(payload)
    return window, client


def test_the_tab_note_is_only_added_for_hero(qtbot):
    text = chat_system("Hero", "Be brief.", main=True, tab="models")
    assert "The owner is on the Models tab." in text
    assert GUIDES["models"].splitlines()[0] in text
    assert text.endswith("Be brief.")
    assert "The owner is on the" not in chat_system("Hero", "Be brief.", main=False, tab="models")
    assert "The owner is on the" not in chat_system("Hero", "Be brief.", main=True, tab="nope")


def test_the_corner_button_opens_the_drawer_over_the_current_tab(qtbot):
    window, _client = _window(qtbot)
    window.main_tabs.setCurrentWidget(window.models_page)
    assert window.ask_hero.isVisible() and window.ask_hero.text() == "Hero"
    assert window.current_room_id() == "lab"
    names = [window.room_list.item(i).text() for i in range(window.room_list.count())]
    assert names == ["Lab"]
    assert "Private" not in "".join(names)
    window.ask_hero.click()
    assert window.main_tabs.currentWidget() is window.models_page
    assert window.hero_drawer.isVisible()
    assert window.hero_drawer.objectName() == "heroDrawer"
    assert window.current_room_id() == "lab"
    parent = window.hero_drawer.parentWidget()
    window.resize(1100, 720)
    qtbot.waitUntil(
        lambda: window.hero_drawer.width() == 420 and window.hero_drawer.x() + 420 == parent.width(),
        timeout=3000,
    )
    assert window.hero_drawer.y() == parent.tabBar().height()
    assert window.hero_drawer.height() == parent.height() - parent.tabBar().height()
    window.findChild(QPushButton, "heroDrawerClose").click()
    assert not window.hero_drawer.isVisible()
    assert window.main_tabs.currentWidget() is window.models_page
    _settle(window)


def test_the_corner_button_is_hidden_on_the_agents_tab(qtbot):
    from PySide6.QtWidgets import QApplication

    window, _client = _window(qtbot)
    window.main_tabs.setCurrentWidget(window.chat_page)
    assert window.ask_hero.isVisible() and window.ask_hero.text() == "Hero"
    window.ask_hero.click()
    assert window.hero_drawer.isVisible()
    window.main_tabs.setCurrentWidget(window.agents_page)
    assert not window.ask_hero.isVisible()
    assert not window.hero_drawer.isVisible()  # switching to Agents closes it
    QApplication.instance().setActiveWindow(window)
    window.activateWindow()
    qtbot.keyClick(window.agents_page, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert not window.hero_drawer.isVisible()  # Ctrl+0 is a no-op on Agents
    window.main_card_dm.click()
    assert window.hero_drawer.isVisible()  # the tile's DM button is unchanged
    assert not window.ask_hero.isVisible()
    window.main_tabs.setCurrentWidget(window.settings_page)
    assert window.ask_hero.isVisible()
    assert window.hero_drawer.isVisible()  # leaving Agents does not close a drawer the tile opened
    _settle(window)


def test_ctrl_0_and_the_tile_open_the_drawer(qtbot):
    from PySide6.QtWidgets import QApplication

    window, _client = _window(qtbot)
    window.main_tabs.setCurrentIndex(1)  # the tile lives on Agents; a hidden page does not take the click
    qtbot.mouseClick(window.main_card, Qt.MouseButton.LeftButton)
    assert window.hero_drawer.isVisible()
    assert window.main_tabs.currentIndex() == 1
    assert window.current_room_id() == "lab"
    window.hero_drawer.close_drawer()
    window.main_tabs.setCurrentIndex(2)
    QApplication.instance().setActiveWindow(window)
    window.activateWindow()
    qtbot.keyClick(window.eche_page, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert window.hero_drawer.isVisible()
    assert window.main_tabs.currentIndex() == 2
    assert window.current_room_id() == "lab"
    qtbot.keyClick(window.hero_drawer, Qt.Key.Key_Escape)
    assert not window.hero_drawer.isVisible()
    assert window.main_tabs.currentIndex() == 2
    _settle(window)


def test_a_guide_is_posted_once_per_tab(qtbot):
    window, client = _window(qtbot)
    window.main_tabs.setCurrentIndex(0)
    window.ask_hero.click()
    qtbot.waitUntil(lambda: client.guides == [("dm", "chat")], timeout=3000)
    assert window.main_tabs.currentIndex() == 0
    window.ask_hero.click()
    qtbot.wait(200)
    assert client.guides == [("dm", "chat")]
    window.main_tabs.setCurrentIndex(3)
    qtbot.waitUntil(lambda: client.guides == [("dm", "chat"), ("dm", "models")], timeout=3000)
    assert window.main_tabs.currentIndex() == 3
    window.main_tabs.setCurrentIndex(0)
    qtbot.wait(200)
    assert client.guides == [("dm", "chat"), ("dm", "models")]
    window.hero_drawer.composer.setPlainText("hello")
    qtbot.keyClick(window.hero_drawer.composer, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: bool(client.posts), timeout=3000)
    assert client.posts[-1][0] == "dm"
    assert client.posts[-1][1] == "hello"
    assert client.posts[-1][2].get("ui_tab") == "chat"
    _settle(window)


def test_hero_events_update_the_drawer_and_the_tile(qtbot):
    from waerhouse.rooms import activity_icon

    window, _client = _window(qtbot)
    window.main_tabs.setCurrentWidget(window.agents_page)
    window.main_card_dm.click()  # the corner button is hidden on Agents; the tile's DM still opens the drawer
    _settle(window)
    window._on_event({
        "type": "activity", "room_id": "dm", "agent_id": "main", "state": "thinking",
    })
    assert window.main_card_icon.text() == activity_icon("thinking")
    window._on_event({
        "type": "message",
        "room_id": "dm",
        "message": {
            "id": "m1", "room_id": "dm", "role": "agent", "speaker_id": "main",
            "speaker_name": "Hero", "text": "only drawer", "kind": "chat",
        },
    })
    drawer_text = " ".join(label.text() or "" for label in window.hero_drawer.findChildren(QLabel))
    chat_text = " ".join(label.text() or "" for label in window.transcript.findChildren(QLabel))
    assert "only drawer" in drawer_text
    assert "only drawer" not in chat_text
    assert window.current_room_id() == "lab"
    _settle(window)


class _Rec:
    def __init__(self):
        self.seen = []

    def chat(self, messages=None, **kwargs):
        self.seen.append(list(messages or []))
        return Turn(text="ok")

    def list_models(self):
        return ["grok-4"]


def _wait_turn(host, rec, count):
    """The chat has been seen and that run has finished, so a later clear cannot race a follow-up hop."""
    deadline = time.time() + 8
    while time.time() < deadline:
        runs = list(host.runs.values())
        if len(rec.seen) >= count and runs and all(run.finished.is_set() for run in runs):
            return True
        time.sleep(0.05)
    return False


def test_ui_tab_reaches_only_the_hero_dm_from_the_desktop(tmp_path):
    from tests.test_host import _write_profile

    rec = _Rec()
    _write_profile(tmp_path)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda *_a, **_k: rec)
    host.start()
    try:
        hero_id = host.ensure_main_agent()
        hero = host.store.get_agent(hero_id)
        xai = next(row for row in host.store.list_providers() if row.get("kind") == "xai")
        hero["provider_id"] = xai["id"]
        hero["model"] = "grok-4"
        host.store.upsert_agent(hero)
        dm = next(row for row in host.store.list_rooms() if row.get("kind") == "dm")
        host.store.upsert_room({
            "id": "lab",
            "name": "Lab",
            "member_ids": [hero_id],
            "kind": "",
            "sandbox_locked": True,
            "default_reply": "first",
        })
        client = HostClient(host.base_url(), host.token)
        first = client.post_guide(dm["id"], "chat")
        assert first["posted"] is True
        assert first["message"]["kind"] == "guide"
        assert first["message"]["text"] == GUIDES["chat"]
        assert first["message"]["role"] == "agent"
        again = client.post_guide(dm["id"], "chat")
        assert again["posted"] is False
        assert again["message"] is None
        guides = [row for row in client.list_messages(dm["id"]) if row.get("kind") == "guide"]
        assert len(guides) == 1
        assert client.get_settings()["hero_tabs_seen"] == ["chat"]
        assert rec.seen == []
        try:
            client.post_guide(dm["id"], "gallery")
            raise AssertionError("unknown tab was accepted")
        except ClientError as exc:
            assert exc.status == 400 and "Unknown tab" in str(exc)
        try:
            client.post_guide("lab", "models")
            raise AssertionError("a guide was posted outside the Hero DM")
        except ClientError as exc:
            assert exc.status == 400 and "Hero DM" in str(exc)
        code = client.create_pairing_code()
        device = HostClient(host.base_url(), client.pair(code["code"])["token"])
        try:
            device.post_guide(dm["id"], "agents")
            raise AssertionError("a device posted a guide")
        except ClientError as exc:
            assert exc.status == 403

        client.post_message(dm["id"], "hello from the desk", ui_tab="settings")
        assert _wait_turn(host, rec, 1)
        system = rec.seen[-1][0]["content"]
        assert "The owner is on the Settings tab." in system
        assert "Cloud holds the xAI, Meta, Groq, and OpenRouter keys." in system
        transcript = "\n".join(str(item.get("content") or "") for item in rec.seen[-1] if item.get("role") == "user")
        assert "hello from the desk" in transcript
        assert "The owner is on the Settings tab." not in transcript
        assert "Cloud holds the xAI" not in transcript
        stored = next(row for row in host.store.list_messages(dm["id"]) if row.get("role") == "user")
        assert stored["text"] == "hello from the desk"
        assert "ui_tab" not in stored

        rec.seen.clear()
        client.post_message("lab", "hello lab", ui_tab="models")
        assert _wait_turn(host, rec, 1)
        assert "The owner is on the" not in rec.seen[-1][0]["content"]

        rec.seen.clear()
        device.post_message(dm["id"], "hello device", ui_tab="chat")
        assert _wait_turn(host, rec, 1)
        assert "The owner is on the" not in rec.seen[-1][0]["content"]
        device_row = next(row for row in host.store.list_messages(dm["id"]) if row.get("text") == "hello device")
        assert device_row["text"] == "hello device"

        rec.seen.clear()
        client.post_message(dm["id"], "plain", ui_tab="nope")
        assert _wait_turn(host, rec, 1)
        assert "The owner is on the" not in rec.seen[-1][0]["content"]

        rec.seen.clear()
        client.post_message(dm["id"], "on agents", ui_tab="Agents")
        assert _wait_turn(host, rec, 1)
        assert "The owner is on the Agents tab." in rec.seen[-1][0]["content"]
        assert next(row["text"] for row in host.store.list_messages(dm["id"]) if row.get("text") == "on agents") == "on agents"
    finally:
        host.stop()
