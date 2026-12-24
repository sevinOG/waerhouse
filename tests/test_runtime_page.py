"""Local runtime tab: discovery table, copy (never move), and a manual switch off Ollama."""

from __future__ import annotations

import pytest

from waerhouse.providers.base import Turn
from waerhouse.rooms import RoomEngine, Run
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store
from waerhouse.ui.runtime_page import copy_into_models, match_alias


def test_copy_leaves_the_source_where_it_is(tmp_path):
    src = tmp_path / "blobs" / "qwen.gguf"
    src.parent.mkdir()
    src.write_bytes(b"gguf-weights")
    before = src.stat().st_mtime_ns
    names = sorted(path.name for path in src.parent.iterdir())
    dest = copy_into_models(src, tmp_path / "gguf")
    assert dest.read_bytes() == b"gguf-weights"
    assert dest.parent == tmp_path / "gguf"
    assert src.read_bytes() == b"gguf-weights"
    assert src.stat().st_mtime_ns == before
    assert sorted(path.name for path in src.parent.iterdir()) == names
    assert not any(path.name.endswith(".gguf") and path != src for path in src.parent.iterdir())


def test_match_alias_accepts_an_ollama_name():
    rows = [{"alias": "ollama-qwen3-8b", "source": "ollama", "stem": "ollama-qwen3-8b"}]
    assert match_alias("qwen3:8b", rows) == "ollama-qwen3-8b"
    assert match_alias("other", rows) == ""


def test_the_table_fills_from_discovery_and_copy_does_not_touch_the_source(qtbot, monkeypatch, tmp_path):
    import hashlib

    from PySide6.QtWidgets import QLabel, QPushButton, QTableWidget

    from waerhouse.ui.runtime_page import RuntimePage

    src = tmp_path / "blobs" / "sha256-weights"
    src.parent.mkdir()
    payload = b"weights-v1"
    src.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    before = src.stat().st_mtime_ns
    dest = tmp_path / "models" / "gguf" / "ollama-qwen3-8b.gguf"
    folder_row = {
        "alias": "Qwen3-8B", "path": str(tmp_path / "Qwen3-8B.gguf"), "mmproj": str(tmp_path / "mmproj.gguf"),
        "size": 5_000_000_000, "source": "folder", "read_only": False, "vram_gb": 6.5, "stem": "Qwen3-8B",
    }

    def rows(_settings=None):
        copied = ""
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            copied = str(dest)
        return [
            dict(folder_row),
            {"alias": "ollama-qwen3-8b", "path": str(src), "mmproj": "", "size": len(payload),
             "source": "ollama", "read_only": True, "vram_gb": 1.2, "stem": "ollama-qwen3-8b",
             "filename": src.name, "sha256": digest, "ollama_name": "qwen3:8b", "copied": copied},
        ]

    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", rows)
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 100.0)

    class Client:
        def get_settings(self):
            return {}

        def list_providers(self):
            return [{"id": "ollama", "kind": "ollama"}, {"id": "lc", "kind": "llamacpp"}]

        def list_agents(self):
            return []

    page = RuntimePage(Client())
    qtbot.addWidget(page)
    page.show()
    table = page.findChild(QTableWidget, "runtimeModels")
    qtbot.waitUntil(lambda: table.rowCount() == 2, timeout=4000)
    assert table.item(0, 0).text() == "Qwen3-8B"
    assert table.item(0, 2).text() == "folder"
    assert table.item(0, 3).text() == "yes"
    assert table.item(0, 4).text() == "6.5 GB"
    assert table.item(1, 0).text() == "ollama-qwen3-8b"
    assert table.item(1, 2).text() == "ollama"
    assert page.findChild(QPushButton, "copyModel_0") is None
    assert page.findChild(QPushButton, "copyModel_1").text() == "Copy to Waerhouse"
    assert page.findChild(QPushButton, "removeOllama_1").text() == "Remove from Ollama"
    assert not page.findChild(QPushButton, "removeOllama_1").isEnabled()
    page.findChild(QPushButton, "copyModel_1").click()
    qtbot.waitUntil(lambda: page.findChild(QLabel, "runtimeStatus").text() == "Copied.", timeout=4000)
    qtbot.waitUntil(lambda: dest.is_file() and dest.read_bytes() == payload, timeout=4000)
    qtbot.waitUntil(lambda: page.findChild(QPushButton, "removeOllama_1") is not None
                    and page.findChild(QPushButton, "removeOllama_1").isEnabled(), timeout=4000)
    assert src.read_bytes() == payload and src.stat().st_mtime_ns == before
    assert not (tmp_path / "models" / "gguf" / "ollama-qwen3-8b.gguf.part").exists()
    page.close()


def test_move_to_the_runtime_and_revert(qtbot, monkeypatch):
    from waerhouse.ui.dialogs import AgentForm

    rows = [{"alias": "ollama-qwen3-8b", "source": "ollama", "stem": "ollama-qwen3-8b"}]
    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", lambda _settings=None: list(rows))

    class Client:
        def list_providers(self):
            return [
                {"id": "ollama", "kind": "ollama", "name": "Ollama"},
                {"id": "llamacpp", "kind": "llamacpp", "name": "Local runtime"},
                {"id": "xai", "kind": "xai", "name": "xAI"},
            ]

        def list_models(self, provider_id):
            return ["qwen3:8b"] if provider_id == "ollama" else []

        def get_settings(self):
            return {}

    form = AgentForm(
        Client(),
        {"id": "a", "name": "Qwen", "provider_id": "ollama", "model": "qwen3:8b", "toolsets_v": 1},
        media_allowed=False,
    )
    qtbot.addWidget(form)
    form.show()
    qtbot.waitUntil(lambda: form.move_runtime.isVisible(), timeout=4000)
    form.move_runtime.click()
    moved = form._payload()
    assert moved["provider_id"] == "llamacpp"
    assert moved["model"] == "ollama-qwen3-8b"
    assert moved["previous_provider"] == "ollama" and moved["previous_model"] == "qwen3:8b"
    assert form.revert_runtime.isVisible()
    form.revert_runtime.click()
    back = form._payload()
    assert back["provider_id"] == "ollama" and back["model"] == "qwen3:8b"
    assert back["previous_provider"] == "" and back["previous_model"] == ""
    form._touched = False
    form.close()


def test_a_new_agent_defaults_to_the_local_runtime(qtbot):
    from waerhouse.ui.dialogs import AgentForm

    class Client:
        def list_providers(self):
            return [
                {"id": "xai", "kind": "xai", "name": "xAI", "default_model": "grok-4"},
                {"id": "llamacpp", "kind": "llamacpp", "name": "Local runtime"},
            ]

        def list_models(self, _provider_id):
            return []

        def get_settings(self):
            return {}

    form = AgentForm(Client(), {"toolsets_v": 1}, media_allowed=False)
    qtbot.addWidget(form)
    qtbot.waitUntil(lambda: form.provider.currentData() == "llamacpp", timeout=4000)
    assert not form.move_runtime.isVisible()
    form._touched = False
    form.close()


def test_the_host_keeps_move_fields_and_an_ollama_agent_still_chats(tmp_path):
    from tests.fakes import FakeResponse, FakeSession
    from tests.test_host import _host
    from waerhouse.client import HostClient

    host = _host(tmp_path)
    try:
        host.store.upsert_provider({
            "id": "ollama", "kind": "ollama", "name": "Ollama", "base_url": "http://127.0.0.1:11434",
        })
        client = HostClient(host.base_url(), host.token)
        created = client.create_agent(name="Qwen", provider_id="ollama", model="qwen3:8b", reply_mode="always",
                                      toolsets_v=1)
        moved = client.update_agent(
            created["id"], name="Qwen", provider_id="llamacpp", model="ollama-qwen3-8b",
            previous_provider="ollama", previous_model="qwen3:8b", reply_mode="always", toolsets_v=1,
        )
        assert moved["previous_provider"] == "ollama" and moved["model"] == "ollama-qwen3-8b"
        reverted = client.update_agent(
            created["id"], name="Qwen", provider_id="ollama", model="qwen3:8b",
            previous_provider="", previous_model="", reply_mode="always", toolsets_v=1,
        )
        assert reverted["provider_id"] == "ollama" and reverted["previous_provider"] == ""
    finally:
        host.stop()

    seen = []

    class Local:
        def chat(self, messages=None, **kwargs):
            seen.append(kwargs.get("model"))
            return Turn(text="from ollama")

    def factory(profile, key, session):
        assert profile["kind"] == "ollama"
        return Local()

    store = Store(tmp_path / "chat")
    store.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://127.0.0.1:11434"})
    store.upsert_provider({"id": "llamacpp", "kind": "llamacpp", "name": "Local runtime"})
    store.upsert_agent({
        "id": "q", "name": "Qwen", "provider_id": "ollama", "model": "qwen3:8b", "kind": "chat",
        "reply_mode": "always", "enabled": True, "personality": "Be brief.", "temperature": 0.2,
        "max_tokens": 64, "toolsets_v": 1,
    })
    store.upsert_room({"id": "lab", "name": "Lab", "member_ids": ["q"], "sandbox_locked": False})
    engine = RoomEngine(
        store, Secrets(), provider_factory=factory, confirm=lambda _command: False,
        checker=AllowChecker(), session=FakeSession(lambda *args: FakeResponse(200, {})),
        publish=lambda _event: None,
    )
    engine.run(store.get_room("lab"), Run(id="r", room_id="lab"), "hi")
    assert seen and all(item == "qwen3:8b" for item in seen)
    assert store.get_agent("q")["provider_id"] == "ollama"
