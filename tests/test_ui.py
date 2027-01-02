"""Window builds, the agent editor opens, and a fake provider reply shows up."""

from __future__ import annotations

import io
from datetime import date

from PySide6.QtCore import QDate, Qt
import re

from PySide6.QtWidgets import QCheckBox, QComboBox, QDateEdit, QDialog, QLabel, QLineEdit, QPlainTextEdit, QPushButton

from waerhouse.client import HostClient
from waerhouse.host import Host
from waerhouse.profile import Profile, load_profile, save_profile
from waerhouse.providers.base import Turn
from waerhouse.safety.checker import AllowChecker
from waerhouse.ui.main_window import MainWindow


class Hello:
    def chat(self, messages=None, **kwargs):
        return Turn(text="Hello from the lab.")

    def list_models(self):
        return ["grok-4"]

    def test_connection(self):
        return True, "connected"


def _host(tmp_path, *, profile=True, adult=True):
    if profile:
        dob = date(1990, 1, 1) if adult else date(2015, 1, 1)
        save_profile(tmp_path, Profile("Ada" if adult else "Kid", dob))
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda profile, key, session: Hello())
    host.start()
    return host


def test_window_editor_and_reply(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(
            name="Ada",
            kind="chat",
            reply_mode="always",
            provider_id="xai",
            model="grok-4",
            personality="Be brief.",
        )
        client.create_room("Lab", [agent["id"]])
        window = MainWindow(client)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitUntil(lambda: window.current_room_id() != "", timeout=5000)
        window.main_tabs.setCurrentWidget(window.agents_page)
        qtbot.mouseClick(window.findChild(QPushButton, "newAgent"), Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: window.agent_editor is not None and window.agent_editor.isVisible(), timeout=3000)
        window.main_tabs.setCurrentWidget(window.chat_page)
        box = window.findChild(QPlainTextEdit, "composer")
        box.setFocus()
        qtbot.keyClicks(box, "hello there")
        qtbot.keyClick(box, Qt.Key.Key_Return)
        qtbot.waitUntil(lambda: "Hello from the lab." in window.visible_text(), timeout=8000)
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_settings_check_models_and_quiet_labels(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        _client, window = _window(qtbot, host)
        qtbot.waitUntil(lambda: window._booted, timeout=5000)
        window.show_settings_tab()

        def ready():
            xai = window.findChild(QComboBox, "xaiCheckModel")
            local = window.findChild(QComboBox, "localCheckModel")
            return bool(
                xai is not None
                and local is not None
                and xai.text() == "grok-4.20-0309-non-reasoning"
                and local.text() == "qwen3-vl:4b-instruct"
            )

        qtbot.waitUntil(ready, timeout=5000)
        labels = [label.text() for label in window.findChildren(QLabel)]
        assert "xAI check model" in labels
        assert "Local check model" in labels
        assert "Date of birth" in labels
        for text in labels:
            if re.search(r"date of birth", text, re.I):
                assert text.strip() == "Date of birth"
            assert not (re.search(r"\b(age|adult|minor|profile)\b", text, re.I) and re.search(r"\b(media|image|video)\b", text, re.I))
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_tool_line_renders_bold_and_escapes():
    from waerhouse.ui.main_window import tool_line_html

    assert tool_line_html("*Bram* used *search*!") == "<b>Bram</b> used <b>search</b>!"
    assert "<img" not in tool_line_html("*<img src=x>* used *search*!")


def _window(qtbot, host):
    client = HostClient(host.base_url(), host.token)
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    settle(qtbot, window)
    return client, window


def settle(qtbot, window):
    """Let the window's first refresh come back before a test pokes at its state: that refresh resets the current room
    (there is none yet), and on a slower machine it lands after a test has already set `_room_id`."""
    try:
        qtbot.waitUntil(lambda: bool(window._threads) and not any(t.isRunning() for t in window._threads), timeout=3000)
    except Exception:
        return
    qtbot.wait(150)


def test_onboarding_is_first_and_rejects_bad_values(qtbot, tmp_path):
    host = _host(tmp_path, profile=False)
    window = None
    try:
        _client, window = _window(qtbot, host)
        qtbot.waitUntil(
            lambda: (dialog := window.findChild(QDialog, "onboarding")) is not None and dialog.isVisible(),
            timeout=5000,
        )
        dialog = window.findChild(QDialog, "onboarding")
        button = dialog.findChild(QPushButton, "continueButton")
        name = dialog.findChild(QLineEdit, "profileName")
        dob = dialog.findChild(QDateEdit, "profileDob")
        assert not button.isEnabled()
        assert dialog.findChild(QLabel, "profileNote") is None
        labels = [label.text() for label in dialog.findChildren(QLabel)]
        assert "Date of birth" in labels
        assert all("media" not in text.lower() for text in labels)
        assert all("available" not in text.lower() for text in labels)
        name.setText("   ")
        assert not button.isEnabled()
        name.setText("A" * 41)
        assert not button.isEnabled()
        name.setText("Ada")
        assert not button.isEnabled()
        dob.setDate(QDate(1990, 6, 15))
        assert button.isEnabled()
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: window._booted, timeout=5000)
        saved = load_profile(tmp_path)
        assert saved.name == "Ada"
        assert saved.dob.isoformat() == "1990-06-15"
        assert not dialog.isVisible()
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_closing_onboarding_closes_the_app(qtbot, tmp_path):
    host = _host(tmp_path, profile=False)
    window = None
    try:
        _client, window = _window(qtbot, host)
        qtbot.waitUntil(
            lambda: (dialog := window.findChild(QDialog, "onboarding")) is not None and dialog.isVisible(),
            timeout=5000,
        )
        window.findChild(QDialog, "onboarding").close()
        qtbot.waitUntil(lambda: window._exit_requested and not window.isVisible(), timeout=3000)
    finally:
        host.stop()
        if window is not None:
            window.close()


def _stray_adult_boxes(window) -> list:
    """Every checkbox in the window whose text or tooltip says 18+ or adult, except Eche's own
    "18+ (age-restricted channels only)" switch, matched by identity on the Eche tab."""
    form = window.eche_panel.settings_form
    allowed = getattr(form, "asset_adult_box", None) if form is not None else None
    found = []
    for box in window.findChildren(QCheckBox):
        label = f"{box.text()} {box.toolTip()}".lower()
        if "18+" not in label and "adult" not in label:
            continue
        if box is allowed and window.eche_page.isAncestorOf(box):
            continue
        found.append(box)
    return found


def test_no_adult_room_toggle(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        client = HostClient(host.base_url(), host.token)
        client.create_room("Lab", [])
        window = MainWindow(client)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitUntil(lambda: window.current_room_id() != "", timeout=5000)
        assert window.chat_page.findChildren(QCheckBox) == []
        form = window.eche_panel.settings_form
        allowed = getattr(form, "asset_adult_box", None) if form is not None else None
        if allowed is not None:
            assert window.eche_page.isAncestorOf(allowed)
        assert _stray_adult_boxes(window) == []
        # The check still catches anything else: a stray 18+/adult box on any other tab, or a second
        # "Adult assets" box on the Eche tab.
        for parent, text in ((window.settings_page, "18+ room"), (window.agents_page, "Adult only"),
                             (window.eche_page, "Adult assets")):
            stray = QCheckBox(text, parent)
            assert _stray_adult_boxes(window) == [stray]
            stray.setParent(None)
            stray.deleteLater()
        tip = QCheckBox("Room mode", window.models_page)
        tip.setToolTip("Mark this room adult")
        assert _stray_adult_boxes(window) == [tip]
        tip.setParent(None)
        tip.deleteLater()
        assert _stray_adult_boxes(window) == []
        assert "18+" not in window.visible_text()
        assert "adult" not in client.list_rooms()[0]
        assert window.findChild(QPushButton, "attachImage").isVisible()
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_minor_hides_attach_media_agents_and_thumbs(qtbot, tmp_path):
    from PIL import Image

    host = _host(tmp_path, adult=False)
    window = None
    try:
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (220, 20, 20)).save(buf, format="PNG")
        media_id = host.store.save_media(buf.getvalue(), "image/png")
        host.store.upsert_room({"id": "lab", "name": "Lab", "member_ids": []})
        host.store.append_message({
            "id": "m1",
            "room_id": "lab",
            "role": "agent",
            "speaker_name": "Cora",
            "text": "a picture",
            "kind": "media",
            "media_id": media_id,
            "color": "#F59E0B",
        })
        client, window = _window(qtbot, host)
        qtbot.waitUntil(lambda: "a picture" in window.visible_text(), timeout=5000)
        qtbot.wait(300)
        thumbs = window.findChildren(QLabel, "mediaThumb")
        assert thumbs
        assert all(not thumb.isVisible() for thumb in thumbs)
        assert not window.findChild(QPushButton, "attachImage").isVisible()
        window.main_tabs.setCurrentWidget(window.agents_page)
        qtbot.mouseClick(window.findChild(QPushButton, "newAgent"), Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: window.agent_editor is not None and window.agent_editor.isVisible(), timeout=3000)
        editor = window.agent_editor
        assert editor.findChild(QComboBox, "agentKind") is None  # the Kind dropdown is gone
        media_toggle = editor.findChild(QCheckBox, "toolMedia")
        assert media_toggle is not None and not media_toggle.isVisible()
        blob = " ".join(label.text() for label in editor.findChildren(QLabel))
        assert "unavailable" not in blob.lower()
        assert "profile" not in blob.lower()
        assert "age" not in blob.lower()
        fetched = client.get_media
        try:
            fetched(media_id)
            raise AssertionError("media bytes were returned")
        except Exception as exc:
            assert getattr(exc, "status", None) == 403
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_message_menu_offers_reply_and_copy_and_sets_target(qtbot):
    from waerhouse.ui.main_window import Bubble

    got = []
    agent_row = {"id": "m1", "role": "agent", "speaker_id": "a2", "speaker_name": "agent 2", "text": "hi"}
    bubble = Bubble(agent_row, on_reply=got.append)
    qtbot.addWidget(bubble)
    assert bubble.menu_actions() == ["Reply", "Copy"]
    bubble.trigger("Reply")
    assert got and got[0]["speaker_id"] == "a2"
    bubble.trigger("Copy")
    from PySide6.QtWidgets import QApplication

    assert QApplication.clipboard().text() == "hi"
    mine = Bubble({"id": "m2", "role": "user", "speaker_id": "user", "speaker_name": "You", "text": "yo"},
                  on_reply=got.append)
    qtbot.addWidget(mine)
    assert mine.menu_actions() == ["Reply", "Copy"]
    assert mine.can_reply() is True


def test_existing_agent_is_fully_editable_from_the_ui_and_api(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Agent", kind="chat", reply_mode="auto", provider_id="xai", model="grok-4")
        twin = client.create_agent(name="agent", kind="chat")
        assert twin["name"] == "agent 2"  # names stay unique ignoring case
        changed = client.update_agent(
            agent["id"], name="Ada", personality="Dry wit.", kind="tools", model="grok-4.20",
            temperature=0.3, reply_mode="always", tool_search=True, avatar_color="#22C55E",
        )
        for key, value in {"name": "Ada", "personality": "Dry wit.", "kind": "tools", "model": "grok-4.20",
                           "temperature": 0.3, "reply_mode": "always", "tool_search": True,
                           "avatar_color": "#22C55E"}.items():
            assert changed[key] == value, key
        client.create_room("Lab", [agent["id"], twin["id"]])
        window = MainWindow(client)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitUntil(lambda: window.agent_list.count() == 2, timeout=5000)
        window.main_tabs.setCurrentWidget(window.agents_page)
        window.agent_list.setCurrentRow(0)
        qtbot.mouseClick(window.findChild(QPushButton, "editAgent"), Qt.MouseButton.LeftButton)
        qtbot.waitUntil(
            lambda: window.agent_editor is not None and window.agent_editor.isVisible() and window.agent_editor.name.text() == "Ada",
            timeout=3000,
        )
        editor = window.agent_editor
        assert editor.name.text() == "Ada"
        assert editor.tool_search.isChecked() and not editor.tool_media.isChecked()  # kind "tools" became boxes
        combo = window.findChild(QComboBox, "defaultReply")
        assert combo.currentData() == "first"
        assert combo.findData("collab") >= 0
        assert editor.auto_approve.isChecked() is False
        window.set_reply_target({"speaker_id": twin["id"], "speaker_name": "agent 2"})
        assert window.reply_target() == twin["id"]
        assert window.reply_label.text() == "Replying to agent 2"
        window.clear_reply_target()
        assert window.reply_target() == ""
    finally:
        host.stop()
        if window is not None:
            window.close()
