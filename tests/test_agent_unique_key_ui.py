"""The Unique key box in the agent editor (offscreen, a fake client; no network, no real keys)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QCheckBox, QLineEdit, QPushButton

from waerhouse.ui.dialogs import AgentForm

OWN = "sk-UI-OWN-KEY-0123456789abcdef"
HINT = "…cdef"

ROWS = [
    {"id": "groq", "kind": "groq", "name": "Groq", "default_model": "llama-3.3-70b"},
    {"id": "ollama", "kind": "ollama", "name": "Ollama"},
    {"id": "llamacpp", "kind": "llamacpp", "name": "Local runtime"},
]


class Client:
    def __init__(self, models=None):
        self.calls = []
        self.models = models or {"models": ["m-own"], "error": ""}

    def list_providers(self):
        return [dict(row) for row in ROWS]

    def list_models(self, _provider_id):
        return ["m-global"]

    def models_status(self, _provider_id):
        return {"models": ["m-global"], "error": ""}

    def get_settings(self):
        return {}

    def create_agent(self, **fields):
        self.calls.append(("create", fields))
        return {"id": "new1", **fields, "unique_key": False, "unique_key_hint": ""}

    def update_agent(self, agent_id, **fields):
        self.calls.append(("update", agent_id, fields))
        return {"id": agent_id, **fields, "unique_key": bool(fields.get("unique_key")) and False,
                "unique_key_hint": ""}

    def set_agent_key(self, agent_id, key):
        self.calls.append(("set_key", agent_id, key))
        return {"unique_key": True, "unique_key_hint": HINT}

    def clear_agent_key(self, agent_id):
        self.calls.append(("clear_key", agent_id))
        return {"unique_key": False, "unique_key_hint": ""}

    def agent_models(self, provider_id, agent_id="", key=""):
        self.calls.append(("agent_models", provider_id, agent_id, key))
        return self.models


def _form(qtbot, client=None, agent=None):
    client = client or Client()
    row = {"id": "a1", "name": "Ada", "provider_id": "groq", "model": "llama-3.3-70b", "toolsets_v": 1}
    row.update(agent or {})
    form = AgentForm(client, row, media_allowed=False)
    qtbot.addWidget(form)
    form.show()
    qtbot.waitUntil(lambda: bool(form.provider.count() >= 1 and form._providers), timeout=4000)
    return form, client


def _teardown(form):
    form._touched = False
    form.close()


def test_the_box_shows_for_a_cloud_provider_and_the_masked_field_only_when_checked(qtbot):
    form, _client = _form(qtbot)
    box = form.findChild(QCheckBox, "uniqueKey")
    field = form.findChild(QLineEdit, "uniqueKeyField")
    assert box.isVisibleTo(form) and not box.isChecked()
    assert not field.isVisibleTo(form)
    box.setChecked(True)
    assert field.isVisibleTo(form)
    assert field.echoMode() == QLineEdit.EchoMode.Password  # masked as typed
    box.setChecked(False)
    assert not field.isVisibleTo(form)
    _teardown(form)


def test_the_box_is_hidden_for_a_provider_without_a_key(qtbot):
    form, _client = _form(qtbot, agent={"provider_id": "ollama", "model": "qwen"})
    assert form.provider.currentData() == "ollama"
    assert not form.findChild(QCheckBox, "uniqueKey").isVisibleTo(form)
    assert "unique_key" not in form._payload()
    _teardown(form)


def test_a_saved_key_shows_only_the_masked_suffix_and_a_blank_field(qtbot):
    form, _client = _form(qtbot, agent={"unique_key": True, "unique_key_hint": HINT})
    box = form.findChild(QCheckBox, "uniqueKey")
    field = form.findChild(QLineEdit, "uniqueKeyField")
    assert box.isChecked() and field.text() == ""
    assert HINT in field.placeholderText()
    assert HINT in form.unique_key_status.text()
    assert form.findChild(QPushButton, "uniqueKeyClear").isVisibleTo(form)
    _teardown(form)


def test_saving_a_typed_key_sends_it_to_the_key_route_not_the_agent_payload(qtbot):
    form, client = _form(qtbot)
    form.unique_key.setChecked(True)
    form.unique_key_field.setText(OWN)
    payload = form._payload()
    assert payload["unique_key"] is True
    assert OWN not in repr(payload)  # the agent row never carries the key
    saved = form._save()
    assert ("set_key", "a1", OWN) in client.calls
    assert saved["unique_key"] is True and saved["unique_key_hint"] == HINT
    assert OWN not in repr(saved)
    form._unique_key_saved()
    assert form.unique_key_field.text() == ""  # the field empties after a save
    assert HINT in form.unique_key_status.text()
    _teardown(form)


def test_unchecking_and_saving_asks_the_host_to_drop_the_key(qtbot):
    form, client = _form(qtbot, agent={"unique_key": True, "unique_key_hint": HINT})
    form.unique_key.setChecked(False)
    form._save()
    update = [c for c in client.calls if c[0] == "update"][-1]
    assert update[2]["unique_key"] is False
    assert not any(c[0] == "set_key" for c in client.calls)
    _teardown(form)


def test_the_clear_button_removes_the_key_and_falls_back(qtbot):
    form, client = _form(qtbot, agent={"unique_key": True, "unique_key_hint": HINT})
    form.findChild(QPushButton, "uniqueKeyClear").click()
    qtbot.waitUntil(lambda: ("clear_key", "a1") in client.calls, timeout=4000)
    qtbot.waitUntil(lambda: not form.agent.get("unique_key"), timeout=4000)
    assert not form.findChild(QPushButton, "uniqueKeyClear").isVisibleTo(form)
    assert "provider's key" in form.unique_key_status.text()
    _teardown(form)


def test_refresh_uses_the_agents_key_when_the_box_is_checked_and_the_global_key_when_not(qtbot):
    form, client = _form(qtbot, agent={"unique_key": True, "unique_key_hint": HINT})
    client.calls.clear()
    form._refresh_models(True)
    qtbot.waitUntil(lambda: any(c[0] == "agent_models" for c in client.calls), timeout=4000)
    assert ("agent_models", "groq", "a1", "") in client.calls  # the saved key, resolved by the host
    form.unique_key_field.setText(OWN)
    client.calls.clear()
    form._refresh_models(True)
    qtbot.waitUntil(lambda: any(c[0] == "agent_models" for c in client.calls), timeout=4000)
    assert ("agent_models", "groq", "a1", OWN) in client.calls  # a key typed but not saved yet
    form.unique_key.setChecked(False)
    form.unique_key_field.clear()
    client.calls.clear()
    form._refresh_models(True)
    qtbot.wait(300)
    assert not any(c[0] == "agent_models" for c in client.calls)  # the global key's path
    _teardown(form)
