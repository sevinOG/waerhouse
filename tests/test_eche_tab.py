"""Native Eche tab: 2.2.0 slots, cog commands, feed chips, and the DM drawer. Mocks only."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QInputDialog, QMessageBox

from tests.test_eche_settings_ui import _window
from tests.test_host import AllowChecker, Hello, _write_profile
from tests.test_tabbed_ui import _Quiet
from waerhouse.eche.process import EcheProcess
from waerhouse.eche.settings_client import RESTART_KEYS, RESTART_NOTICE
from waerhouse.main_agent import tools as hero_tools
from waerhouse.main_agent.allowlist import ECHE, FORBIDDEN
from waerhouse.providers.eche import STOPPED
from waerhouse.ui.eche_drawer import ensure_eche_room
from waerhouse.ui.eche_panel import _RESTART_KEYS, _scan_cog_modules
from waerhouse.ui.eche_settings import EcheSettings


_NEW_RESTART = (
    "xai_model", "meta_model", "llamacpp_model", "meta_api_key", "xai_api_key",
    "chat_ctx", "runtime_backend", "gpu_vram_gb", "gpu_reserve_gb",
)


class _Stdin:
    def __init__(self):
        self.lines = []

    def write(self, data):
        self.lines.append(data)

    def flush(self):
        return None


class _Proc:
    def __init__(self):
        self.stdin = _Stdin()

    def poll(self):
        return None


def _running(home: Path) -> EcheProcess:
    proc = EcheProcess(home)
    proc.proc = _Proc()
    return proc


def test_six_slots_show_the_matching_rows_and_send_only_edits(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    assert [form.provider.itemData(i) for i in range(form.provider.count())] == [
        "cloud", "openrouter", "ollama", "xai", "meta", "llamacpp",
    ]

    # The form already opens on Groq, so leave and come back. That is the edit.
    form.provider.setCurrentIndex(form.provider.findData("openrouter"))
    form.provider.setCurrentIndex(form.provider.findData("cloud"))
    assert form.model_key.isVisible()
    assert not form.xai_slot.isVisible()
    assert form.reasoning.isVisible()
    assert not form.use_runtime.isEnabled()
    form.model.setText("qwen/qwen3.8-27b")
    form.model_key.setText("groq-secret")
    sent = form.values()
    assert sent["provider_backend"] == "cloud"
    assert sent["cloud_model"] == "qwen/qwen3.8-27b"
    assert sent["inf_api_key"] == "groq-secret"
    assert "xai_api_key" not in sent and "meta_api_key" not in sent
    assert "ollama_num_ctx" not in sent and "memory_prompt_chars" not in sent

    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    form.provider.setCurrentIndex(form.provider.findData("ollama"))
    assert not form.model_key.isVisible()
    assert form.reasoning.isVisible()
    assert form.use_runtime.isEnabled()
    form.model.setText("llama3")
    assert form.values()["ollama_model"] == "llama3"
    assert "inf_api_key" not in form.values()

    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    form.provider.setCurrentIndex(form.provider.findData("xai"))
    assert form.xai_slot.isVisible()
    assert not form.model_key.isVisible()
    assert not form.reasoning.isVisible()
    assert not form.use_runtime.isEnabled()
    form.xai_slot.setText("xai-secret")
    assert form.xai_key.text() == "xai-secret"
    sent = form.values()
    assert sent["provider_backend"] == "xai"
    assert sent["xai_api_key"] == "xai-secret"
    assert "xai_model" not in sent
    assert "reasoning_xai" not in sent

    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    form.load({"provider_backend": "xai", "xai_model": "grok-2"})
    form.model.setText("")
    assert form.values() == {"xai_model": ""}

    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    form.provider.setCurrentIndex(form.provider.findData("meta"))
    assert form.model_key.isVisible()
    assert not form.reasoning.isVisible()
    form.model_key.setText("meta-secret")
    assert form.values()["meta_api_key"] == "meta-secret"

    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    form.provider.setCurrentIndex(form.provider.findData("llamacpp"))
    assert not form.model_key.isVisible()
    assert not form.xai_slot.isVisible()
    assert not form.reasoning.isVisible()
    assert not form.use_runtime.isEnabled()


def test_backend_card_shows_installed_and_latest_shas(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    form.set_versions("82086dba13cfadc770d13767cf7597bc4b49668f", "9789dc8d4442b29e836fb8dd7e8f48ff3a113886")
    assert form.version_label.text() == "Installed: 82086dba13cf  Latest: 9789dc8d4442"
    form.set_versions("9789dc8d4442", "9789dc8d4442b29e836fb8dd7e8f48ff3a113886")
    assert form.version_label.text() == "Installed: 9789dc8d4442 (latest)"
    form.set_versions("", "9789dc8d4442b29e836fb8dd7e8f48ff3a113886")
    assert form.version_label.text() == "Not installed  Latest: 9789dc8d4442"


def test_chat_ctx_blank_stays_blank_and_extra_dirs_can_be_saved(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.load({
        "chat_ctx": "",
        "runtime_server_path": "C:/eche/server",
        "runtime_extra_dirs": "C:/extra",
        "memory_prompt_chars": "1000",
        "ollama_num_ctx": "8192",
    })
    assert form.values() == {}
    assert form.chat_ctx.value() == 4096
    assert form.runtime_server_path.isReadOnly()
    assert not form.runtime_extra_dirs.isReadOnly()
    assert getattr(form, "runtime_path_hint", None) is None
    form.runtime_server_path.setText("C:/nope")
    assert "runtime_server_path" not in form.values()
    form.runtime_extra_dirs.setText("C:/models/gguf")
    assert form.values()["runtime_extra_dirs"] == "C:/models/gguf"
    assert "runtime_server_path" not in form.values()
    assert "memory_prompt_chars" not in form.values()
    assert "ollama_num_ctx" not in form.values()
    form.chat_ctx.setValue(100)
    assert form.chat_ctx.value() == 2048
    assert form.values()["chat_ctx"] == "2048"
    form.gpu_vram.setText("0")
    assert "outside" in form.validate()
    form.gpu_vram.setText("8")
    form.gpu_reserve.setText("2")
    assert form.validate() == ""
    sent = form.values()
    assert sent["gpu_vram_gb"] == "8"
    assert sent["gpu_reserve_gb"] == "2"
    assert sent["chat_ctx"] == "2048"


def test_restart_keys_cover_the_new_fields_and_the_save_bar_says_so(qtbot):
    for key in _NEW_RESTART:
        assert key in RESTART_KEYS
        assert key in _RESTART_KEYS
    client = _Quiet()
    client.eche_calls = []
    client.eche_settings = lambda changes: client.eche_calls.append(dict(changes)) or {"ok": True}
    window = _window(qtbot, client)
    form = window.eche_panel.settings_form
    form.chat_ctx.setValue(2048)
    form.save_btn.click()
    qtbot.waitUntil(lambda: form.notice.text() == RESTART_NOTICE, timeout=3000)
    assert client.eche_calls[-1].get("chat_ctx") == "2048"
    assert "ollama_num_ctx" not in client.eche_calls[-1]
    assert "memory_prompt_chars" not in client.eche_calls[-1]


def test_send_accepts_cog_commands_and_rejects_bad_ones(tmp_path):
    proc = _running(tmp_path)
    for command in (
        "PING", "STATUS", "LIST_COGS", "COG_LIST", "ANNOUNCE hello",
        "TOGGLE_COG cogs.music.music", "LOAD_COG core.foo", "UNLOAD_COG cogs.a_b",
    ):
        proc.send(command)
    written = [line.decode("utf-8") for line in proc.proc.stdin.lines]
    assert written[-1] == "UNLOAD_COG cogs.a_b\n"
    assert "LIST_COGS\n" in written
    for bad in (
        "NOPE", "TOGGLE_COG cogs.foo bar", "TOGGLE_COG nope", "LOAD_COG cogs.foo\n",
        "LIST_COGS extra", "TOGGLE_COG cogs.foo\r", "",
    ):
        with pytest.raises(ValueError, match="bad command"):
            proc.send(bad)


def test_feed_chips_and_cog_list_follow_panel_events(qtbot, tmp_path):
    window = _window(qtbot, _Quiet())
    panel = window.eche_panel
    assert panel.findChild(type(panel.subtabs), "echeSettingTabs") is None
    assert panel.subtabs.objectName() == "echeSubTabs"
    panel.take_event({"event": "chat", "data": {"text": "hello chat"}})
    panel.take_event({"event": "tool", "data": {"name": "search", "detail": "query"}})
    panel.take_event({"event": "log", "data": {"channel": "cogs", "message": "Refused to load denied media module: cogs.flash (denied media module)"}})
    panel.take_event({"event": "reasoning", "data": {"text": "hidden thought"}})
    panel.take_event({"event": "error", "data": {"message": "boom"}})
    text = panel.feed.toPlainText()
    assert "hello chat" in text and "search" in text and "hidden thought" in text and "boom" in text
    assert "denied media module" in panel.cog_note.text()
    panel._chips["reasoning"].setChecked(False)
    assert "hidden thought" not in panel.feed.toPlainText()
    assert "hello chat" in panel.feed.toPlainText()
    panel._chips["chat"].setChecked(False)
    assert "hello chat" not in panel.feed.toPlainText()
    assert "search" in panel.feed.toPlainText()
    panel.feed.setPlainText("kept")
    panel.take_event({"event": "status", "data": {"ready": True, "guilds": 3, "latency_ms": 12, "music_playing": False}})
    assert panel.feed.toPlainText() == "kept"
    assert "Guilds: 3" in panel.guilds_label.text()
    panel.take_event({"event": "gpu_queue", "data": {"running": {"label": "qwen"}, "waiting": 2, "loaded": ["a"]}})
    assert panel.feed.toPlainText() == "kept"
    assert "qwen" in panel.gpu_label.text() and "waiting 2" in panel.gpu_label.text()
    panel.take_event({"event": "cog_list", "data": {"loaded": ["cogs.music.music", "cogs.flash"], "count": 2}})
    names = [panel.cog_list.item(i).text() for i in range(panel.cog_list.count())]
    assert names == ["cogs.music.music"]
    assert panel.cog_list.item(0).checkState() == Qt.CheckState.Checked

    folder = tmp_path / "cogs"
    (folder / "music").mkdir(parents=True)
    (folder / "music" / "music.py").write_text("# name only\n", encoding="utf-8")
    (folder / "flash.py").write_text("# denied\n", encoding="utf-8")
    (folder / "waerhouse_eche_relay.py").write_text("# relay\n", encoding="utf-8")
    (folder / "__init__.py").write_text("", encoding="utf-8")
    assert _scan_cog_modules(tmp_path) == ["cogs.music.music"]


def test_dm_drawer_creates_one_room_shows_stopped_and_closes_hero(qtbot):
    class Client(_Quiet):
        def __init__(self):
            super().__init__()
            self.agents = []
            self.rooms = []
            self.started = []
            self.settings = {}

        def list_providers(self):
            return [{"id": "eche", "kind": "eche", "name": "Eche"}]

        def list_agents(self):
            return list(self.agents)

        def create_agent(self, **payload):
            row = {"id": "eche-agent", **payload}
            self.agents.append(row)
            self.created.append(row)
            return row

        def list_rooms(self):
            return list(self.rooms)

        def create_room(self, name, member_ids=None):
            row = {"id": "eche-room", "name": name, "kind": "dm", "member_ids": list(member_ids or [])}
            self.rooms.append(row)
            return row

        def update_settings(self, **fields):
            self.settings.update(fields)
            return dict(self.settings)

        def eche_status(self):
            return {"running": False}

        def list_messages(self, room_id, limit=80):
            return []

        def eche_start(self):
            self.started.append("start")
            return {"ok": True}

    client = Client()
    window = _window(qtbot, client)
    window.hero_drawer.show()
    window.eche_panel.dm_btn.click()
    assert window.eche_drawer.isVisible()
    assert not window.hero_drawer.isVisible()
    assert window.eche_drawer.stopped.text() == STOPPED
    assert window.eche_drawer.run_btn.isVisible()
    assert not window.eche_drawer.composer.isEnabled()
    assert client.started == []
    assert len(client.agents) == 1 and len(client.rooms) == 1
    again = ensure_eche_room(client)
    assert again["id"] == "eche-room"
    assert len(client.agents) == 1 and len(client.rooms) == 1
    assert client.settings["eche_agent_id"] == "eche-agent"
    window.eche_drawer.run_btn.click()
    qtbot.waitUntil(lambda: client.started == ["start"], timeout=3000)
    window._apply_lists({
        "agents": list(client.agents),
        "rooms": list(client.rooms) + [{"id": "lab", "name": "Lab", "kind": "", "member_ids": [], "sandbox_locked": True}],
        "settings": {"main_agent_id": "", "eche_agent_id": "eche-agent"},
        "queue": {},
    })
    labels = [window.room_list.item(i).text() for i in range(window.room_list.count())]
    assert any("Lab" in label for label in labels)
    assert all("Eche" not in label for label in labels)
    assert window.agent_list.count() == 1
    assert window.agent_list.item(0).text() == "Eche"
    window.open_main_dm()
    assert not window.eche_drawer.isVisible()


def test_host_ensure_eche_agent_is_idempotent_and_kind_dm(tmp_path):
    """Store path only. Starting the host would open a port and stopping it stops llama-servers."""
    from waerhouse.host import Host

    _write_profile(tmp_path)
    host = Host(
        tmp_path,
        checker=AllowChecker(),
        provider_factory=lambda profile, key, session: Hello(),
    )
    first = host.ensure_eche_agent()
    second = host.ensure_eche_agent()
    assert first["agent_id"] == second["agent_id"]
    assert first["room"]["id"] == second["room"]["id"]
    assert first["room"]["kind"] == "dm"
    assert first["room"]["name"] == "Eche"
    assert first["room"]["member_ids"] == [first["agent_id"]]
    assert host.store.settings()["eche_agent_id"] == first["agent_id"]
    eche_agents = [row for row in host.store.list_agents() if row.get("name") == "Eche"]
    eche_rooms = [row for row in host.store.list_rooms() if row.get("id") == first["room"]["id"]]
    assert len(eche_agents) == 1
    assert len(eche_rooms) == 1


def test_reset_and_unlock_need_confirmation_and_are_not_hero_tools(qtbot, monkeypatch):
    client = _Quiet()
    client.commands = []
    client.eche_command = lambda command: client.commands.append(command) or {"ok": True}
    window = _window(qtbot, client)
    panel = window.eche_panel
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("nope", True))
    panel.reset_btn.click()
    assert client.commands == []
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("RESET", True))
    panel.reset_btn.click()
    qtbot.waitUntil(lambda: client.commands == ["RESET_MEMORY"], timeout=3000)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.No)
    panel.unlock_btn.click()
    assert client.commands == ["RESET_MEMORY"]
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    panel.unlock_btn.click()
    qtbot.waitUntil(lambda: client.commands == ["RESET_MEMORY", "UNLOCK_MEMORY"], timeout=3000)
    assert "RESET_MEMORY" not in ECHE and "UNLOCK_MEMORY" not in ECHE
    source = Path(hero_tools.__file__).read_text(encoding="utf-8")
    allow_text = Path(__file__).resolve().parents[1].joinpath("waerhouse", "main_agent", "allowlist.py").read_text(encoding="utf-8")
    for word in ("RESET_MEMORY", "UNLOCK_MEMORY", "TOGGLE_COG", "LIST_COGS", "LOAD_COG", "UNLOAD_COG"):
        assert word not in source
        assert word not in allow_text
    assert "runtime_backend" in FORBIDDEN
    assert "chat_ctx" not in ECHE
    assert "meta_api_key" not in ECHE


def test_waerhouse_does_not_import_eche_gui():
    root = Path(__file__).resolve().parents[1] / "waerhouse"
    for path in root.rglob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            assert not stripped.startswith("import gui")
            assert not stripped.startswith("from gui")
