"""Providers: New creates a fresh entry (the live bug: it overwrote the selected one), names are unique, the lost
Ollama provider is restored once, and an empty llama.cpp model list says why."""

from __future__ import annotations

import json

import pytest

from tests.test_host import Hello, _host
from waerhouse.client import ClientError, HostClient


class _Client:
    def __init__(self):
        self.rows = [{"id": "xai", "name": "xAI", "kind": "xai", "base_url": "https://api.x.ai/v1",
                      "default_model": "grok-4", "key_status": "set"},
                     {"id": "ollama", "name": "Ollama", "kind": "ollama", "base_url": "http://localhost:11434",
                      "default_model": "", "key_status": "not set"}]
        self.created, self.updated = [], []

    def list_providers(self):
        return [dict(r) for r in self.rows]

    def create_provider(self, **fields):
        row = dict(fields, id=f"p{len(self.rows)}")
        self.rows.append(row)
        self.created.append(fields)
        return row

    def update_provider(self, provider_id, **fields):
        self.updated.append((provider_id, fields))
        return {"id": provider_id, **fields}

    def __getattr__(self, name):
        def call(*a, **k):
            raise RuntimeError("offline")
        return call


def _settle(qtbot, dialog):
    for _ in range(5):
        for thread in list(dialog._threads):
            thread.wait(2000)
        qtbot.wait(30)


def test_there_is_no_new_provider_button_and_save_updates_the_selected_row(qtbot):
    from PySide6.QtWidgets import QPushButton

    from waerhouse.ui.dialogs import ProvidersDialog

    client = _Client()
    dialog = ProvidersDialog(client)
    qtbot.addWidget(dialog)
    _settle(qtbot, dialog)
    assert all(button.text() != "New" for button in dialog.findChildren(QPushButton))
    dialog.list.setCurrentRow(1)  # Ollama selected
    assert dialog.name.text() == "Ollama"
    dialog.name.setText("Ollama local")
    dialog._save()
    _settle(qtbot, dialog)
    assert client.created == []
    assert client.updated and client.updated[0][0] == "ollama"
    assert client.updated[0][1]["name"] == "Ollama local"
    dialog._touched = False


def test_a_duplicate_name_is_refused_in_the_dialog(qtbot):
    from waerhouse.ui.dialogs import ProvidersDialog

    client = _Client()
    dialog = ProvidersDialog(client)
    qtbot.addWidget(dialog)
    _settle(qtbot, dialog)
    dialog.list.setCurrentRow(1)
    dialog.name.setText("xAI")
    dialog._save()
    _settle(qtbot, dialog)
    assert client.created == [] and client.updated == [] and "already exists" in dialog.detail.text()
    dialog.list.setCurrentRow(0)
    dialog.list.setCurrentRow(1)  # selecting the row again restores its saved name
    assert dialog.name.text() == "Ollama"
    dialog._save()
    _settle(qtbot, dialog)
    assert client.updated and client.updated[0][0] == "ollama"
    dialog._touched = False


def test_the_host_never_reuses_an_id_and_refuses_duplicate_names(tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        before = {p["id"]: p["kind"] for p in client.list_providers()}
        with pytest.raises(ClientError, match="Providers are built in"):
            client.create_provider(id="ollama", name="My llama.cpp", kind="llamacpp")
        after = {p["id"]: p["kind"] for p in client.list_providers()}
        assert after == before
        bridge = next(p for p in client.list_providers() if p["kind"] == "bridge")
        with pytest.raises(ClientError, match="already exists"):
            client.update_provider(bridge["id"], name="xAI")
        with pytest.raises(ClientError, match="already exists"):  # the built-in Local runtime provider has that name
            client.update_provider(bridge["id"], name="Local runtime")
        assert client.update_provider(bridge["id"], name="Inkling server")["name"] == "Inkling server"
    finally:
        host.stop()


def _seed(home, rows, agents=()):
    (home / "providers.json").write_text(json.dumps({"providers": rows}), encoding="utf-8")
    (home / "agents.json").write_text(json.dumps({"agents": list(agents)}), encoding="utf-8")


def test_the_wiped_ollama_provider_is_restored_once(tmp_path):
    """The PC's state after the bug: id 'ollama' holds the llama.cpp entry; Qwen and Swarm Qwen point at 'ollama'."""
    from waerhouse.secrets import Secrets

    _seed(tmp_path, [{"id": "xai", "name": "xAI", "kind": "xai", "base_url": "https://api.x.ai/v1"},
                     {"id": "ollama", "name": "llama.ccp", "kind": "llamacpp", "base_url": "http://127.0.0.1:8081/v1"}],
          [{"id": "q", "name": "Qwen", "provider_id": "ollama", "model": "qwen3:8b"}])
    Secrets().set_key("ollama", "llama-local-key")
    host = _host(tmp_path)
    try:
        rows = {r["id"]: r for r in host.store.list_providers()}
        assert rows["ollama"]["kind"] == "ollama" and rows["ollama"]["base_url"] == "http://127.0.0.1:11434"
        assert rows["llamacpp"]["kind"] == "llamacpp" and rows["llamacpp"]["name"] == "llama.ccp"  # kept, new id
        assert Secrets().get_key("llamacpp") == "llama-local-key" and not Secrets().get_key("ollama")  # key moved
        agent = host.store.get_agent("q")
        assert host.store.get_provider(agent["provider_id"])["kind"] == "ollama"  # Qwen resolves to Ollama again
        marks = json.loads((tmp_path / "repairs.json").read_text())
        assert marks["ollama_provider_restored"].startswith("restored the Ollama provider")
    finally:
        host.stop()
    # once only: a user who later deletes Ollama on purpose does not get it back
    host.store.delete_provider("ollama")
    again = _host(tmp_path)
    try:
        assert "ollama" not in {r["id"] for r in again.store.list_providers()}
    finally:
        again.stop()


def test_no_repair_when_an_ollama_provider_exists(tmp_path):
    _seed(tmp_path, [{"id": "xai", "name": "xAI", "kind": "xai"},
                     {"id": "local", "name": "Ollama", "kind": "ollama", "base_url": "http://localhost:11434"}])
    host = _host(tmp_path)
    try:
        assert [r["id"] for r in host.store.list_providers()] == [
            "xai", "local", "meta", "groq", "openrouter", "llamacpp", "bridge", "eche",
        ]
        assert json.loads((tmp_path / "repairs.json").read_text())["ollama_provider_restored"] == "not needed"
    finally:
        host.stop()


def test_models_status_says_why_a_llamacpp_list_is_empty(tmp_path):
    import requests

    from waerhouse.host import Host
    from waerhouse.providers.base import build_provider
    from waerhouse.safety.checker import AllowChecker
    from tests.test_host import _write_profile

    class Down:
        def get(self, *a, **k):
            raise requests.ConnectionError("refused")

    _write_profile(tmp_path)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda prof, key, _s: build_provider(prof, key, Down()))
    host.start()
    try:
        client = HostClient(host.base_url(), host.token)
        row = next(p for p in client.list_providers() if p["kind"] == "llamacpp")  # the built-in one
        empty = tmp_path / "no-models"
        empty.mkdir()
        host.store.upsert_provider({**host.store.get_provider(row["id"]), "models_dir": str(empty)})
        status = client.models_status(row["id"])
        assert status == {"models": [], "error": "llama.cpp server at http://127.0.0.1:8081 isn't running — Auto-start "
                                                 "starts it on the first chat (see logs\\llama-server.log if it fails)"}
        assert client.list_models(row["id"]) == []
    finally:
        host.stop()


class _ModelsClient:
    def __init__(self, status):
        self.status = status

    def list_providers(self):
        return [{"id": "lc", "name": "llama.cpp", "kind": "llamacpp", "base_url": "http://127.0.0.1:8081/v1"}]

    def models_status(self, provider_id):
        return dict(self.status)

    def __getattr__(self, name):
        def call(*a, **k):
            raise RuntimeError("offline")
        return call


def test_agent_editor_shows_server_not_running_and_still_takes_a_typed_name(qtbot):
    from waerhouse.ui.dialogs import AgentEditor

    why = "llama.cpp server at http://127.0.0.1:8081 isn't running — start it (e.g. start-inkling.cmd)"
    editor = AgentEditor(_ModelsClient({"models": [], "error": why}),
                         {"id": "a", "name": "Ink", "toolsets_v": 1, "provider_id": "lc"}, None)
    qtbot.addWidget(editor)
    qtbot.waitUntil(lambda: editor.model_hint.text() != "", timeout=3000)
    assert why in editor.model_hint.text() and "type the model name" in editor.model_hint.text()
    assert not editor.model_hint.isHidden()
    editor.model_list.setEditText("atomic-inkling-2-mini")
    assert editor._payload()["model"] == "atomic-inkling-2-mini"
    editor._touched = False


def test_agent_editor_fills_from_the_server_and_hides_the_hint(qtbot):
    from waerhouse.ui.dialogs import AgentEditor

    editor = AgentEditor(_ModelsClient({"models": ["atomic-inkling-2-mini"], "error": ""}),
                         {"id": "a", "name": "Ink", "toolsets_v": 1, "provider_id": "lc"}, None)
    qtbot.addWidget(editor)
    qtbot.waitUntil(lambda: editor.model_list.count() == 1, timeout=3000)
    assert editor.model_list.itemText(0) == "atomic-inkling-2-mini" and editor.model_hint.isHidden()
    editor._touched = False
