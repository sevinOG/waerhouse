"""Tabbed main window. Offscreen Qt only. No GPU, no Discord, no live host."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QDockWidget, QLineEdit, QMessageBox, QPushButton, QTabWidget

from waerhouse.rooms import activity_icon
from waerhouse.ui.main_window import MainWindow
from waerhouse.ui.tray import build_tray


class _Quiet:
    def __init__(self):
        self.updated = []
        self.created = []

    def list_agents(self):
        return []

    def list_rooms(self):
        return []

    def queue(self):
        return {}

    def get_profile(self):
        return {"onboarded": True, "is_adult": True, "name": "Ada"}

    def get_settings(self):
        return {}

    def status(self):
        return {}

    def list_providers(self):
        return [{"id": "xai", "name": "xAI", "kind": "xai"}]

    def list_devices(self):
        return []

    def local_media_status(self):
        return {"installed": False, "gpu": {"vram_gb": 0}}

    def update_agent(self, agent_id, **payload):
        self.updated.append((agent_id, payload))
        return {"id": agent_id, **payload}

    def create_agent(self, **payload):
        row = {"id": "made", **payload}
        self.created.append(row)
        return row


def _window(qtbot):
    window = MainWindow(_Quiet())
    qtbot.addWidget(window)
    window.show()
    return window


def test_tabs_and_the_main_card_sit_in_the_top_left(qtbot):
    window = _window(qtbot)
    tabs = window.findChild(QTabWidget, "mainTabs")
    assert tabs is window.main_tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Chat", "Agents", "Eche ○", "Models", "Lab", "Resources", "Settings"]
    assert tabs.cornerWidget(Qt.Corner.TopLeftCorner) is None
    corner = tabs.cornerWidget(Qt.Corner.TopRightCorner)
    assert corner is None  # redesign: top tabs hidden, Hero lives in the left side menu
    assert window.ask_hero.parentWidget() is window.nav_rail
    assert window.main_tabs.tabBar().isHidden()
    assert [b.label for b in window.nav_rail.items.values()][:4] == ["Chat", "Agents", "Eche", "Resources"]
    assert window.ask_hero.objectName() == "askHero" and window.ask_hero.text() == "Hero"
    assert window.ask_hero.toolTip() == "Ask Hero about this tab (Ctrl+0)"
    assert window.ask_hero.isVisible()  # the first page is Chat
    assert window.main_card.objectName() == "heroTile"
    assert window.agents_page.layout().itemAt(0).widget() is window.main_card
    assert window.status_label.parent() is window.statusBar()


def test_the_main_card_opens_the_dm_and_hides_main_from_both_lists(qtbot):
    window = _window(qtbot)
    window.main_tabs.setCurrentWidget(window.agents_page)
    window._apply_lists({
        "agents": [
            {"id": "main", "name": "Main", "avatar_color": "#22C55E"},
            {"id": "ada", "name": "Ada"},
        ],
        "rooms": [
            {"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
            {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True},
        ],
        "queue": {},
    })
    names = [window.room_list.item(i).text() for i in range(window.room_list.count())]
    agents = [window.agent_list.item(i).text() for i in range(window.agent_list.count())]
    assert all("Main" not in name for name in names)
    assert "Lab" in "".join(names)
    assert agents == ["Ada"]
    assert window.main_card_name.text() == "Main"
    assert not window.main_card_avatar.pixmap().isNull()
    index = window.main_tabs.currentIndex()
    room = window.current_room_id()
    window.main_card_dm.click()
    assert window.main_tabs.currentIndex() == index
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() == room
    window.main_tabs.setCurrentWidget(window.settings_page)
    window.open_main_dm()
    assert window.main_tabs.currentWidget() is window.settings_page
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() == room


def test_opening_the_main_dm_clears_the_list_so_the_other_room_can_be_clicked(qtbot):
    agents = [
        {"id": "main", "name": "Main", "avatar_color": "#22C55E"},
        {"id": "ada", "name": "Ada"},
    ]
    rooms = [
        {"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
        {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True},
    ]
    client = _Quiet()
    client.list_agents = lambda: list(agents)
    client.list_rooms = lambda: list(rooms)
    client.list_messages = lambda _room_id, limit=80: []
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window._apply_lists({"agents": agents, "rooms": rooms, "queue": {}})
    assert window.room_list.count() == 1
    assert window.current_room_id() == "lab"

    def click_lab():
        item = window.room_list.item(0)
        rect = window.room_list.visualItemRect(item)
        assert rect.height() > 0
        qtbot.mouseClick(window.room_list.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())

    index = window.main_tabs.currentIndex()
    window.main_card_dm.click()
    assert window.hero_drawer.isVisible()
    assert window.main_tabs.currentIndex() == index
    assert window.current_room_id() == "lab"
    assert window.room_list.currentRow() == 0
    click_lab()
    assert window.current_room_id() == "lab"

    from PySide6.QtWidgets import QApplication

    QApplication.instance().setActiveWindow(window)
    window.activateWindow()
    qtbot.keyClick(window.room_list, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() == "lab"
    assert window.room_list.currentRow() == 0
    click_lab()
    assert window.current_room_id() == "lab"

    window.open_main_dm()
    applied = {"n": 0}
    original = window._apply_lists

    def wrapped(payload):
        applied["n"] += 1
        original(payload)

    window._apply_lists = wrapped
    window.refresh()
    qtbot.waitUntil(
        lambda: applied["n"] >= 1 and window.current_room_id() == "lab" and window.room_list.currentRow() == 0,
        timeout=3000,
    )


def _rooms_client(settings, agents, rooms):
    client = _Quiet()
    client.get_settings = lambda: dict(settings)
    client.list_agents = lambda: [dict(row) for row in agents]
    client.list_rooms = lambda: [dict(row) for row in rooms]
    client.list_messages = lambda *_args, **_kwargs: []
    client.room_writes = []
    client.update_room = lambda *args, **kwargs: client.room_writes.append(("update", args, kwargs))
    client.delete_room = lambda *args, **kwargs: client.room_writes.append(("delete", args))
    return client


def test_the_saved_main_id_keeps_a_renamed_dm_and_blocks_rename_and_delete(qtbot):
    agents = [{"id": "main", "name": "Main"}, {"id": "ada", "name": "Ada"}]
    dm = {"id": "dm", "name": "Chat with Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True}
    lab = {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True}
    client = _rooms_client({"main_agent_id": "main"}, agents, [dm, lab])
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window.refresh()
    qtbot.waitUntil(lambda: (window._main_room or {}).get("id") == "dm", timeout=3000)
    listed = [window.room_list.item(i).text() for i in range(window.room_list.count())]
    assert listed == ["Lab"]
    assert [window.agent_list.item(i).text() for i in range(window.agent_list.count())] == ["Ada"]
    window.room_panel.setVisible(True)
    window.main_card_dm.click()
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() == "lab"
    window._room_id = "dm"
    window._rename_room()
    window._delete_current_room()
    assert client.room_writes == []
    window._show_room(window._rooms[0])

    dm["member_ids"] = ["main", "ada"]
    window.refresh()
    qtbot.waitUntil(
        lambda: (window._main_room or {}).get("member_ids") == ["main", "ada"],
        timeout=3000,
    )
    assert [window.agent_list.item(i).text() for i in range(window.agent_list.count())] == ["Ada"]
    assert [window.room_list.item(i).text() for i in range(window.room_list.count())] == ["Lab"]
    window._show_room(window._rooms[0])
    assert window.current_room_id() == "lab"
    assert window.rename_btn.isVisible()
    assert window.delete_room_btn.isVisible()


def test_a_blank_main_agent_id_still_uses_the_dm_named_main(qtbot):
    agents = [{"id": "main", "name": "Main"}, {"id": "ada", "name": "Ada"}]
    rooms = [
        {"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
        {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True},
    ]
    window = MainWindow(_rooms_client({}, agents, rooms))
    qtbot.addWidget(window)
    window.show()
    window.refresh()
    qtbot.waitUntil(lambda: (window._main_room or {}).get("name") == "Main", timeout=3000)
    assert [window.room_list.item(i).text() for i in range(window.room_list.count())] == ["Lab"]
    assert [window.agent_list.item(i).text() for i in range(window.agent_list.count())] == ["Ada"]
    window.main_card_dm.click()
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() == "lab"


def test_the_main_card_icon_follows_activity_and_show_eche_switches_tabs(qtbot):
    window = _window(qtbot)
    window._apply_lists({
        "agents": [{"id": "main", "name": "Main", "avatar_color": "#8B5CF6"}],
        "rooms": [{"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True}],
        "queue": {},
    })
    window.main_tabs.setCurrentWidget(window.agents_page)
    window._on_event({"type": "activity", "agent_id": "main", "state": "thinking"})
    assert window.main_card_icon.text() == activity_icon("thinking")
    assert window.main_card_icon.isVisible()
    window.main_tabs.setCurrentWidget(window.chat_page)
    tray = build_tray(window, QIcon())
    action = window._tray_show_eche
    assert action.text() == "Show Eche"
    action.trigger()
    assert window.main_tabs.currentWidget() is window.eche_page
    tray.hide()


def _memory_settings(monkeypatch, store):
    class _MemorySettings:
        def __init__(self, *_args, **_kwargs):
            pass

        def value(self, key, default=None):
            return store.get(key, default)

        def setValue(self, key, value):
            store[key] = value

    monkeypatch.setattr("waerhouse.ui.main_window.QSettings", _MemorySettings)


def test_the_room_rail_starts_open_and_its_open_state_survives_a_rebuild(qtbot, monkeypatch):
    store = {}
    _memory_settings(monkeypatch, store)
    window = _window(qtbot)
    assert window.room_panel.isVisible() is True
    assert window.room_panel_toggle.isChecked() is True
    assert window.room_panel_toggle.objectName() == "roomPanelToggle"
    assert window.room_panel_toggle.text() == "Room ◂"
    assert window.room_name.objectName() == "Title"
    assert window.rename_btn.text() == "Rename"
    assert window.members.isVisible()
    assert window.default_reply.objectName() == "defaultReply" and window.default_reply.isVisible()
    assert window.member_add.isVisible()
    assert window.add_member_btn.text() == "Add member" and window.add_member_btn.isVisible()
    assert window.remove_member_btn.text() == "Remove" and window.remove_member_btn.isVisible()
    assert window.findChild(QPushButton, "roomMedia").text() == "Media"
    assert window.findChild(QPushButton, "deleteRoom").text() == "Delete"
    assert window._chat_splitter.indexOf(window.room_panel) == 2
    assert window._chat_splitter.sizes()[2] > 0

    window.room_panel_toggle.click()
    assert window.room_panel.isVisible() is False
    assert window.room_panel_toggle.isChecked() is False
    assert window.room_panel_toggle.text() == "Room ▸"
    window.room_panel_toggle.click()
    assert window.room_panel.isVisible() is True
    assert window._chat_splitter.sizes()[2] >= 220  # reopening gives the rail its width back
    window.room_panel_toggle.click()
    window._persist_ui = True
    window._save_dock()
    assert store.get("roomRailOpen") is False

    again = MainWindow(_Quiet())
    qtbot.addWidget(again)
    again.show()
    again._persist_ui = True
    again.restore_dock()
    assert again.room_panel.isVisible() is False
    assert again.room_panel_toggle.isChecked() is False
    again.room_panel_toggle.click()
    assert again.room_panel.isVisible() is True
    assert store.get("roomRailOpen") is True


def test_a_stale_closed_room_panel_setting_no_longer_hides_the_rail(qtbot, monkeypatch):
    store = {"roomPanelOpen": "false"}  # what a PC that never opened the old rail has saved
    _memory_settings(monkeypatch, store)
    window = _window(qtbot)
    window._persist_ui = True
    window.restore_dock()
    assert window.room_panel.isVisible() is True
    assert window.room_panel_toggle.isChecked() is True
    store["roomRailOpen"] = "false"  # QSettings on Windows hands bools back as strings
    window.restore_dock()
    assert window.room_panel.isVisible() is False
    store["roomRailOpen"] = "true"
    window.restore_dock()
    assert window.room_panel.isVisible() is True


def test_the_room_rail_adds_and_removes_members_and_sets_the_reply_mode(qtbot):
    agents = [{"id": "ada", "name": "Ada"}, {"id": "bo", "name": "Bo"}]
    lab = {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True}
    client = _rooms_client({}, agents, [lab])
    client.member_calls = []
    client.add_member = lambda room_id, agent_id: client.member_calls.append(("add", room_id, agent_id)) or lab
    client.remove_member = lambda room_id, agent_id: client.member_calls.append(("remove", room_id, agent_id)) or lab
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window.refresh()
    qtbot.waitUntil(lambda: window.current_room_id() == "lab", timeout=3000)
    assert window.room_panel.isVisible()
    assert window.members.count() == 1
    modes = [window.default_reply.itemData(i) for i in range(window.default_reply.count())]
    assert modes[:4] == ["first", "all", "none", "collab"]

    index = window.member_add.findData("bo")
    assert index >= 0
    window.member_add.setCurrentIndex(index)
    window.add_member_btn.click()
    qtbot.waitUntil(lambda: ("add", "lab", "bo") in client.member_calls, timeout=3000)

    window.members.setCurrentRow(0)
    window.remove_member_btn.click()
    qtbot.waitUntil(lambda: ("remove", "lab", "ada") in client.member_calls, timeout=3000)

    window.default_reply.setCurrentIndex(window.default_reply.findData("all"))
    window._save_default_reply()
    qtbot.waitUntil(
        lambda: any(w[0] == "update" and w[2].get("default_reply") == "all" for w in client.room_writes),
        timeout=3000,
    )


def test_the_eche_tab_has_no_empty_right_pane(qtbot):
    from PySide6.QtWidgets import QSplitter, QWidget

    window = _window(qtbot)
    window.resize(1400, 900)
    window.main_tabs.setCurrentWidget(window.eche_page)
    qtbot.waitUntil(lambda: window.eche_panel.subtabs.isVisible(), timeout=3000)
    panel = window.eche_panel
    assert panel.findChild(QSplitter, "echeSplitter") is None
    assert panel.findChild(QWidget, "echeSplitterPad") is None
    assert not hasattr(panel, "splitter")
    qtbot.waitUntil(lambda: panel.subtabs.width() > 0, timeout=3000)
    column = panel.subtabs.parentWidget()
    assert panel.subtabs.width() >= column.width() - 40  # the sub-tabs fill the column, no blank strip beside them


def test_double_clicking_a_member_selects_them_and_main_opens_settings(qtbot, monkeypatch):
    window = _window(qtbot)
    window._apply_lists({
        "agents": [
            {"id": "main", "name": "Main", "avatar_color": "#8B5CF6"},
            {"id": "ada", "name": "Ada"},
        ],
        "rooms": [
            {"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
            {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada", "main"], "sandbox_locked": True},
        ],
        "queue": {},
    })
    opened = []
    monkeypatch.setattr(window, "open_agent", lambda agent: opened.append(agent.get("id")))
    ada = window.members.item(0)
    window.members.itemDoubleClicked.emit(ada)
    assert window.main_tabs.currentWidget() is window.agents_page
    current = window.agent_list.currentItem()
    assert current is not None
    assert current.data(Qt.ItemDataRole.UserRole) == "ada"
    window.members.itemDoubleClicked.emit(window.members.item(1))
    assert opened == ["main"]


def _agents(qtbot):
    client = _Quiet()
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window._apply_lists({
        "agents": [
            {"id": "main", "name": "Main", "avatar_color": "#8B5CF6"},
            {"id": "ada", "name": "Ada", "provider_id": "xai", "model": "grok-4"},
            {"id": "bram", "name": "Bram", "provider_id": "xai", "model": "grok-4"},
        ],
        "rooms": [
            {"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
            {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True},
        ],
        "queue": {},
    })
    return client, window


def test_the_agents_tab_edits_inline_and_asks_before_leaving_unsaved_work(qtbot, monkeypatch):
    client, window = _agents(qtbot)
    monkeypatch.setattr(window, "refresh", lambda: None)
    assert [window.agent_list.item(i).text() for i in range(window.agent_list.count())] == ["Ada", "Bram"]
    window._navigate_to_agent("main")
    assert window.agent_editor is None

    window.agent_list.setCurrentRow(0)
    qtbot.waitUntil(lambda: window.agent_editor is not None and window.agent_editor.name.text() == "Ada", timeout=3000)
    editor = window.agent_editor
    editor.name.setText("Ada Grey")
    editor.save_btn.click()
    qtbot.waitUntil(
        lambda: bool(client.updated) and client.updated[-1][0] == "ada" and editor.save_status.text() == "Saved",
        timeout=3000,
    )
    assert client.updated[-1][1]["name"] == "Ada Grey"

    window.findChild(QPushButton, "newAgent").click()
    qtbot.waitUntil(lambda: window.agent_editor is not None and window.agent_editor.name.text() == "", timeout=3000)
    window.agent_editor.name.setText("Cora")
    window.agent_editor.save_btn.click()
    qtbot.waitUntil(
        lambda: bool(client.created) and client.created[-1]["name"] == "Cora" and window.agent_editor.save_status.text() == "Saved",
        timeout=3000,
    )

    window.agent_list.setCurrentRow(0)
    qtbot.waitUntil(lambda: window.agent_editor is not None and window.agent_editor.name.text() == "Ada", timeout=3000)
    window.agent_editor.name.setText("Changed")
    window.agent_editor._edited()
    asked = []

    def question(*_args, **_kwargs):
        asked.append("unsaved")
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", question)
    window.agent_list.setCurrentRow(1)
    assert asked == ["unsaved"]
    assert window.agent_editor.name.text() == "Changed"
    assert window.agent_list.currentRow() == 0
    window.main_tabs.setCurrentWidget(window.chat_page)
    assert asked == ["unsaved", "unsaved"]
    assert window.main_tabs.currentWidget() is window.agents_page


def test_eche_lives_on_its_tab_and_saving_keeps_the_owner_rules(qtbot):
    from waerhouse.ui.dialogs import SettingsDialog

    client = _Quiet()
    client.eche_calls = []
    client.settings_calls = []

    def eche_settings(changes):
        client.eche_calls.append(changes)
        return {"ok": True}

    def update_settings(**fields):
        client.settings_calls.append(fields)
        return fields

    client.eche_settings = eche_settings
    client.update_settings = update_settings
    client.list_devices = lambda: []
    client.local_media_status = lambda: {"installed": False, "gpu": {"vram_gb": 0}}
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    assert window.findChildren(QDockWidget) == []
    panel = window.eche_panel
    assert panel.platforms.count() == 1
    assert panel.platforms.item(0).text() == "Discord"
    form = panel.settings_form
    assert form.findChild(QTabWidget, "echeSettingTabs") is None
    assert form.card_titles() == [
        "Discord", "Admins", "Provider & model", "Runtime", "Reasoning", "Web search",
        "In the prompt", "Memory summarizer", "Media APIs", "Asset safety", "Backend", "Voice",
    ]
    for widget in (
        panel.run_btn, panel.stop_btn, panel.dot, panel.announce_btn, panel.reset_btn, panel.unlock_btn,
        panel.default_tools, panel.admin_tools, panel.feed, panel.float_btn, form.discord_token,
        form.home_server, form.provider, form.model, form.model_key, form.xai_key, form.search,
        form.gemini_key, form.admin_ids, form.owner_uid, form.asset_enabled, form.install_btn,
        form.update_btn, form.rollback_btn, form.progress, form.save_btn,
    ):
        assert widget is not None
    dialog = SettingsDialog(client)
    qtbot.addWidget(dialog)
    assert dialog.findChild(QLineEdit, "echeDiscordToken") is None
    assert dialog.findChild(QLineEdit, "echeOwnerUid") is None

    form.admin_ids.setText("")
    form._dirty.add("owner_id")
    form.save_btn.click()
    assert "can't be blank" in form.notice.text()
    assert client.eche_calls == []

    form.owner_uid.setText("12")
    form._dirty.add("eche_owner_uid")
    form.save_btn.click()
    assert "17 to 20" in form.notice.text()
    assert client.eche_calls == []

    form.owner_uid.setText("12345678901234567")
    form.admin_ids.setText("12345678901234567")
    form.provider.setCurrentIndex(form.provider.findData("ollama"))
    form._dirty.update({"owner_id", "provider_backend", "eche_owner_uid"})
    form.save_btn.click()
    qtbot.waitUntil(lambda: form.notice.text() == "applies on the next Eche start", timeout=3000)
    assert client.eche_calls and client.eche_calls[-1]["provider_backend"] == "ollama"
    assert client.eche_calls[-1]["owner_id"] == "12345678901234567"
    assert client.settings_calls[-1]["eche_owner_uid"] == "12345678901234567"

    panel.take_event({"event": "status", "data": {"ready": True}})
    assert window.main_tabs.tabText(window.main_tabs.indexOf(window.eche_page)) == "Eche ●"
    panel.take_event({"event": "fatal", "data": {"ready": False}})
    assert window.main_tabs.tabText(window.main_tabs.indexOf(window.eche_page)) == "Eche !"
    panel.take_event({"event": "status", "data": {"ready": False}})
    assert window.main_tabs.tabText(window.main_tabs.indexOf(window.eche_page)) == "Eche ○"

    panel.feed.setPlainText("kept")
    panel.float_btn.click()
    assert panel.feed.window() is panel._feed_pop
    assert panel.feed.toPlainText() == "kept"
    panel._feed_pop.close()
    assert panel.feed.window() is window
    assert panel.feed.toPlainText() == "kept"


def test_models_tab_holds_the_moved_rows_and_saves_only_its_keys(qtbot):
    from PySide6.QtWidgets import QCheckBox, QLineEdit, QPushButton, QSpinBox, QTabWidget

    from waerhouse.ui.dialogs import SettingsDialog

    client = _Quiet()
    client.provider_updates = []
    client.settings_calls = []

    def list_providers():
        return [{"id": "llama", "kind": "llamacpp", "name": "llama.cpp", "server_path": "old", "ctx": 4096}]

    def update_provider(provider_id, **fields):
        client.provider_updates.append((provider_id, fields))
        return {"id": provider_id, **fields}

    def update_settings(**fields):
        client.settings_calls.append(dict(fields))
        return dict(fields)

    def get_settings():
        return {
            "models_dir": "D:/models",
            "local_idle_unload_s": 120,
            "local_cpu_offload": False,
            "local_attention_slicing": True,
        }

    client.list_providers = list_providers
    client.update_provider = update_provider
    client.update_settings = update_settings
    client.get_settings = get_settings
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    tabs = window.models_page.findChild(QTabWidget, "modelsTabs")
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Local runtime", "Media models"]

    qtbot.waitUntil(lambda: window.models_binder.llamacpp_server.text() == "old", timeout=3000)
    window.main_tabs.setCurrentWidget(window.models_page)
    tabs.setCurrentIndex(0)
    local = tabs.widget(0)
    assert local.findChild(QLineEdit, "llamacppServerPath") is window.models_binder.llamacpp_server
    assert local.findChild(QSpinBox, "llamacppCtx") is window.models_binder.llamacpp_ctx
    assert local.findChild(QSpinBox, "idleUnload") is window.models_binder.idle_unload
    assert window.models_binder.llamacpp_server.isVisible()
    assert window.models_binder.llamacpp_ctx.isVisible()
    assert window.models_binder.idle_unload.isVisible()

    tabs.setCurrentIndex(1)
    media = tabs.widget(1)
    for name, kind in (
        ("installLocalMedia", QPushButton),
        ("modelsDir", QLineEdit),
        ("modelsBrowse", QPushButton),
        ("cpuOffload", QCheckBox),
        ("attentionSlicing", QCheckBox),
        ("download_sdxl-base", QPushButton),
    ):
        found = media.findChild(kind, name)
        assert found is not None and found.isVisible(), name

    dialog = SettingsDialog(client)
    qtbot.addWidget(dialog)
    dialog.show()
    for widget in (
        dialog.llamacpp_server, dialog.llamacpp_ctx, dialog.idle_unload, dialog.models_dir,
        dialog.install_local, dialog.cpu_offload, dialog.attention, dialog.model_buttons["sdxl-base"],
    ):
        assert not widget.isVisible()

    window.models_binder.llamacpp_server.setText(r"C:\llama\llama-server.exe")
    window.models_binder.llamacpp_ctx.setValue(8192)
    window.models_binder.idle_unload.setValue(42)
    local.findChild(QPushButton, "localModelsSave").click()
    qtbot.waitUntil(lambda: bool(client.provider_updates) and bool(client.settings_calls), timeout=3000)
    assert client.provider_updates[-1] == ("llama", {"server_path": r"C:\llama\llama-server.exe", "ctx": 8192})
    assert client.settings_calls[-1] == {
        "local_idle_unload_s": 42,
        "runtime_backend": "auto",
        "runtime_flash_attn": "on",
        "runtime_kv_type": "q8_0",
        "runtime_ctx": 16384,
        "llamacpp_keep_alive_s": 300,
        "runtime_extra_dirs": [],
        "runtime_import_ollama": True,
    }

    window.models_binder.models_dir.setText(r"D:\models")
    window.models_binder.cpu_offload.setChecked(True)
    window.models_binder.attention.setChecked(False)
    window.models_binder.safe_mode.setChecked(True)
    media.findChild(QPushButton, "mediaModelsSave").click()
    qtbot.waitUntil(lambda: len(client.settings_calls) >= 2, timeout=3000)
    assert client.settings_calls[-1] == {
        "models_dir": r"D:\models",
        "local_cpu_offload": True,
        "local_attention_slicing": False,
    }

    window.main_tabs.setCurrentIndex(0)
    labels = [item.text() for item in window.chat_page.findChildren(QPushButton)]
    assert "Providers" not in labels and "Settings" not in labels
    window.show_providers_tab()
    assert window.main_tabs.currentWidget() is window.settings_page
    assert window.settings_tabs.tabText(window.settings_tabs.currentIndex()) == "Cloud"


def test_settings_tab_saves_the_old_dialog_fields_without_the_model_keys(qtbot, monkeypatch):
    from PySide6.QtCore import QDate
    from PySide6.QtWidgets import QCheckBox, QWidget

    client = _Quiet()
    client.provider_updates = []
    client.settings_calls = []
    client.profile_calls = []

    def list_providers():
        return [{"id": "llama", "kind": "llamacpp", "name": "llama.cpp", "server_path": "srv", "ctx": 2048}]

    def update_provider(provider_id, **fields):
        client.provider_updates.append((provider_id, fields))
        return {"id": provider_id}

    def update_settings(**fields):
        client.settings_calls.append(dict(fields))
        return dict(fields)

    def update_profile(name, dob):
        client.profile_calls.append((name, dob))
        return {"name": name, "dob": dob}

    client.list_providers = list_providers
    client.update_provider = update_provider
    client.update_settings = update_settings
    client.update_profile = update_profile
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))

    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    binder = window.settings_binder
    qtbot.waitUntil(lambda: binder._profile_ready and binder._llamacpp_id == "llama", timeout=3000)

    window.main_tabs.setCurrentWidget(window.settings_page)
    tabs = window.settings_tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == [
        "General", "Safety", "Runs", "Devices", "Cloud", "Mobile",
    ]

    tabs.setCurrentIndex(0)
    assert binder.profile_name.isVisible() and binder.profile_dob.isVisible() and binder.data_dir.isVisible()
    assert binder.close_to_tray.isVisible() and not binder.close_to_tray.isChecked()
    tabs.setCurrentIndex(1)
    safety = tabs.widget(1)
    for name in (
        "gpuSafeMode", "checkWithChatModel", "checkOnCpu", "xaiCheckModel", "localCheckModel",
        "visionHelperModel", "imagineCheck", "uploadStyleCheck",
    ):
        found = safety.findChild(QWidget, name)
        assert found is not None and found.isVisible(), name
    assert binder.checker_model.isVisible()
    assert safety.findChild(QCheckBox, "cpuOffload") is None
    assert safety.findChild(QCheckBox, "attentionSlicing") is None
    tabs.setCurrentIndex(2)
    assert binder.max_hops.isVisible() and binder.local_planning.isVisible()
    assert binder.collab_max_tools.isVisible() and binder.collab_max_cloud_usd.isVisible()
    assert not hasattr(binder, "collab_max_minutes") and not hasattr(binder, "collab_max_gpu_minutes")
    assert binder.swarm_worker_model.isVisible() and binder.swarm_orchestrator_timeout.isVisible()
    tabs.setCurrentIndex(3)
    assert binder.remote.isVisible() and binder.pair_btn.isVisible()
    assert binder.devices.isVisible() and binder.revoke_btn.isVisible()
    assert window.settings_page.isAncestorOf(binder.save_btn) and binder.save_btn.isVisible()

    binder.profile_name.setText("Bea")
    binder.profile_dob.setDate(QDate(1991, 2, 3))
    binder.xai_check_model.setText("grok-test")
    binder.local_check_model.setText("qwen-test")
    binder.upload_style_check.setCurrentIndex(binder.upload_style_check.findData("grok"))
    binder.max_hops.setValue(4)
    binder.remote.setChecked(True)
    binder.local_planning.setChecked(False)
    binder.collab_max_tools.setValue(11)
    binder.collab_max_cloud_usd.setValue(1.25)
    binder.collab_no_progress.setValue(6)
    binder.collab_repeat.setValue(0.8)
    binder.swarm_worker_model.setText("tiny:1b")
    binder.swarm_max_rounds.setValue(7)
    binder.swarm_max_workers.setValue(3)
    binder.swarm_max_minutes.setValue(25)
    binder.swarm_task_timeout.setValue(90)
    binder.swarm_round_cap.setValue(2)
    binder.swarm_vram_margin.setValue(3.5)
    binder.swarm_ram_margin.setValue(6.5)
    binder.swarm_command_timeout.setValue(45)
    binder.swarm_orchestrator_timeout.setValue(180)
    binder.safe_mode.setChecked(True)
    binder.check_on_cpu.setChecked(False)
    binder.check_with_chat.setChecked(False)
    binder.checker_model.setText("grok-safety")
    binder.vision_helper_model.setText("qwen-vision")
    binder.models_dir.setText("SHOULD-NOT-SAVE")
    binder.idle_unload.setValue(7)
    binder.cpu_offload.setChecked(True)
    binder.attention.setChecked(True)
    binder.llamacpp_server.setText("nope")
    binder.save_btn.click()
    qtbot.waitUntil(lambda: bool(client.settings_calls) and bool(client.profile_calls), timeout=3000)

    # What Settings saved before the Models tab took its rows, for these same edits.
    expected = {
        "checker_model": "grok-safety",
        "xai_check_model": "grok-test",
        "local_check_model": "qwen-test",
        "vision_helper_model": "qwen-vision",
        "upload_style_checker": "grok",
        "max_hops": 4,
        "allow_remote": True,
        "close_to_tray": False,
        "local_planning": False,
        "collab_max_tools_per_agent": 11,
        "collab_max_cloud_usd": 1.25,
        "swarm_no_progress_rounds": 6,
        "collab_repeat_threshold": 0.8,
        "swarm_worker_model": "tiny:1b",
        "swarm_max_rounds": 7,
        "swarm_max_workers": 3,
        "swarm_max_minutes": 25,
        "swarm_task_timeout_s": 90,
        "swarm_worker_round_cap": 2,
        "swarm_vram_margin_gb": 3.5,
        "swarm_ram_margin_gb": 6.5,
        "swarm_command_timeout_s": 45,
        "swarm_orchestrator_timeout_s": 180,
        "local_gpu_safe_mode": True,
        "local_check_on_cpu": False,
        "check_with_chat_model": False,
    }
    assert client.settings_calls[-1] == expected
    assert client.profile_calls == [("Bea", "1991-02-03")]
    assert client.provider_updates == []
    for moved in ("models_dir", "local_cpu_offload", "local_attention_slicing", "local_idle_unload_s",
                  "imagine_output_checker"):
        assert moved not in client.settings_calls[-1]

    window.main_tabs.setCurrentIndex(0)
    window.show_settings_tab()
    assert window.main_tabs.currentWidget() is window.settings_page


def test_the_hero_tile_opens_the_dm_and_settings_stays_put(qtbot):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel, QWidget

    from waerhouse.rooms import activity_icon
    from waerhouse.ui.theme import SUCCESS_BORDER, TEXT_DIM

    agents = [{"id": "main", "name": "Main", "avatar_color": "#22C55E", "model": "grok-4", "enabled": True}]
    rooms = [{"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
             {"id": "lab", "name": "Lab", "kind": "", "member_ids": [], "sandbox_locked": True}]
    client = _Quiet()
    client.list_messages = lambda *_args, **_kwargs: []
    client.list_models = lambda *_args, **_kwargs: ["grok-4"]
    client.models_status = lambda *_args, **_kwargs: {"models": ["grok-4"]}
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window._apply_lists({"agents": agents, "rooms": rooms, "settings": {"main_agent_id": "main"}, "queue": {}})
    window.main_tabs.setCurrentWidget(window.agents_page)
    assert window.agents_page.layout().itemAt(0).widget() is window.main_card
    assert [window.agent_list.item(i).text() for i in range(window.agent_list.count())] == []
    assert window.main_card.cursor().shape() == Qt.CursorShape.PointingHandCursor
    assert window.main_card_name.text() == "Main"
    assert window.main_card_model.text() == "grok-4"
    assert SUCCESS_BORDER in window.hero_dot.styleSheet()
    window._set_main_activity("thinking", "working")
    assert window.main_card_icon.text() == activity_icon("thinking")
    assert window.main_card_icon.isVisible()

    index = window.main_tabs.currentIndex()
    qtbot.mouseClick(window.main_card_avatar, Qt.MouseButton.LeftButton)
    assert window.main_tabs.currentIndex() == index
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() != "dm"

    window.hero_drawer.close_drawer()
    window._show_room(window._rooms[0])
    name_pos = window.main_card_name.mapTo(window.main_card, window.main_card_name.rect().center())
    qtbot.mouseClick(window.main_card, Qt.MouseButton.LeftButton, pos=name_pos)
    assert window.main_tabs.currentWidget() is window.agents_page
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() != "dm"

    window.hero_drawer.close_drawer()
    window._show_room(window._rooms[0])
    qtbot.mouseClick(window.main_card_dm, Qt.MouseButton.LeftButton)
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() != "dm"

    window.hero_drawer.close_drawer()
    window._show_room(window._rooms[0])
    stayed = window.current_room_id()
    qtbot.mouseClick(window.main_card_settings, Qt.MouseButton.LeftButton)
    assert window.current_room_id() == stayed == "lab"
    assert not window.hero_drawer.isVisible()
    assert window._editors and window._editors[-1].isVisible()
    editor = window._editors[-1]
    editor._touched = False
    editor.close()

    window.main_card.setFocus()
    QApplication.instance().setActiveWindow(window)
    window.activateWindow()
    qtbot.keyClick(window.main_card, Qt.Key.Key_Space)
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() != "dm"

    window._show_room(window._rooms[0])
    window.main_tabs.setCurrentWidget(window.eche_page)
    eche = window.main_tabs.currentIndex()
    qtbot.keyClick(window.eche_page, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert window.main_tabs.currentIndex() == eche
    assert window.hero_drawer.isVisible()
    assert window.current_room_id() != "dm"

    window._paint_main_card({"id": "main", "name": "Main", "enabled": False, "model": ""})
    assert TEXT_DIM in window.hero_dot.styleSheet()
    assert window.main_card_model.text() == "No model set"

    allowed = {window.main_card_name, window.room_name}
    hits = []
    for widget in window.findChildren(QWidget):
        if widget in allowed or not widget.isVisible():
            continue
        values = []
        text = getattr(widget, "text", None)
        if callable(text):
            try:
                values.append(str(text()))
            except Exception:
                pass
        values.append(widget.toolTip() or "")
        for value in values:
            if "Main" in value:
                hits.append((widget.objectName(), type(widget).__name__, value))
    assert hits == []
    assert isinstance(window.main_card_name, QLabel)


def _settle(window) -> None:
    """Let this window's background calls finish and deliver before it closes, so none lands on a closed window."""
    from PySide6.QtWidgets import QApplication

    window._status_timer.stop()
    for thread in list(getattr(window, "_threads", [])) + [getattr(window, "_status_thread", None)]:
        if thread is not None:
            thread.wait(3000)
    for _ in range(5):
        QApplication.processEvents()


def _quiet_status(window) -> None:
    """The 4s status poll writes the same status line; keep it out of tests that read that line.

    The first poll starts as the window shows, so an answer may already be on its way: let it land first."""
    from PySide6.QtWidgets import QApplication

    window._status_timer.stop()
    thread = getattr(window, "_status_thread", None)
    if thread is not None:
        thread.wait(3000)
    for _ in range(5):
        QApplication.processEvents()
    window._show_status = lambda _snap: None


def test_a_missing_hero_room_retries_once(qtbot):
    window = _window(qtbot)
    qtbot.waitUntil(lambda: window._booted, timeout=5000)
    _quiet_status(window)
    calls = {"n": 0}
    original = window.refresh

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    window.refresh = wrapped
    window._main_room = None
    window.open_main_dm()
    qtbot.waitUntil(lambda: "isn't set up" in window.status_label.text(), timeout=3000)
    assert calls["n"] == 1
    assert "Hero isn't ready yet" not in window.status_label.text() or "isn't set up" in window.status_label.text()
    assert window.status_label.text() == "Hero isn't set up. Open Settings on the Agents tab to check it."


def test_settings_without_a_hero_agent_says_so(qtbot):
    window = _window(qtbot)
    window._agents = [{"id": "ada", "name": "Ada"}]
    window._main_agent_id = ""
    window._open_main_settings()
    assert window.status_label.text() == "No Hero agent found"
    assert window.main_tabs.currentWidget() is window.agents_page


def test_a_blank_main_id_finds_a_dm_named_hero_or_main(qtbot):
    agents = [{"id": "main", "name": "Main"}, {"id": "ada", "name": "Ada"}]
    for name in ("Hero", "Main"):
        rooms = [
            {"id": "dm", "name": name, "kind": "dm", "member_ids": ["main"], "sandbox_locked": True},
            {"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"], "sandbox_locked": True},
        ]
        window = MainWindow(_rooms_client({}, agents, rooms))
        qtbot.addWidget(window)
        window.show()
        window.refresh()
        qtbot.waitUntil(lambda room_name=name: (window._main_room or {}).get("name") == room_name, timeout=3000)
        assert window.current_room_id() != "dm" or window.room_list.count() == 1
        assert [window.room_list.item(i).text() for i in range(window.room_list.count())] == ["Lab"]
        _settle(window)
        window.close()


def test_a_fresh_host_names_the_agent_hero_and_the_room_main(tmp_path):
    from waerhouse.host.server import Host
    from waerhouse.safety.checker import AllowChecker

    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda *_a, **_k: None)
    try:
        agent_id = host.ensure_main_agent()
        agent = host.store.get_agent(agent_id)
        assert agent["name"] == "Hero"
        rooms = [row for row in host.store.list_rooms() if row.get("kind") == "dm"]
        assert [row.get("name") for row in rooms] == ["Main"]
        assert rooms[0]["member_ids"] == [agent_id]
    finally:
        host.stop()


class _FlakyList(_Quiet):
    """list_agents fails while `down` is set."""

    def __init__(self):
        super().__init__()
        self.down = False
        self.agents = []
        self.rooms = []

    def list_agents(self):
        if self.down:
            raise RuntimeError("host unreachable")
        return list(self.agents)

    def list_rooms(self):
        return list(self.rooms)

    def get_settings(self):
        return {"main_agent_id": "main"}

    def list_messages(self, room_id, limit=80):
        return []


def test_a_failed_hero_retry_recovers_and_never_jumps_later(qtbot):
    client = _FlakyList()
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window._booted, timeout=5000)
    _quiet_status(window)
    calls = {"n": 0}
    original = window.refresh

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    window.refresh = wrapped
    failures = []
    real_failed = window._hero_refresh_failed

    def failed(message=""):
        real_failed(message)
        failures.append(window.status_label.text())

    window._hero_refresh_failed = failed
    window._main_room = None
    client.down = True
    window.open_main_dm()
    qtbot.waitUntil(lambda: len(failures) == 1, timeout=3000)
    assert "couldn't be loaded" in failures[0]
    assert window._hero_refresh_pending is False
    assert calls["n"] == 1

    # the host comes back; an unrelated refresh finds the Hero DM but must not open it on its own
    client.down = False
    hero = {"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True}
    client.agents = [{"id": "main", "name": "Main"}, {"id": "ada", "name": "Ada"}]
    client.rooms = [{"id": "lab", "name": "Lab", "kind": "group", "member_ids": ["ada"]}, hero]
    window.main_tabs.setCurrentWidget(window.agents_page)
    original()
    qtbot.waitUntil(lambda: (window._main_room or {}).get("id") == "dm", timeout=3000)
    qtbot.wait(100)
    assert window.main_tabs.currentWidget() is window.agents_page
    assert window._room_id != "dm"  # the list's normal first pick (Lab), never the Hero DM on its own

    # a fresh click works straight away
    window.main_card_dm.click()
    assert window.main_tabs.currentWidget() is window.agents_page
    assert window.hero_drawer.isVisible()
    assert window._room_id != "dm"

    # and a click while the host is down again starts a new retry instead of being ignored
    window._main_room = None
    client.down = True
    window.open_main_dm()
    qtbot.waitUntil(lambda: len(failures) == 2, timeout=3000)
    assert "couldn't be loaded" in failures[1]
    assert calls["n"] == 2
    assert window._hero_refresh_pending is False
