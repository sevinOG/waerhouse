"""Built-in cloud key slots. No network, no real keys in logs or JSON."""

from __future__ import annotations

import json
import logging
import threading

import pytest

from waerhouse.providers.base import build_provider
from waerhouse.providers.cloud_slots import SLOTS, cache_path, models_for, read_cache
from waerhouse.providers.openai_compat import OpenAICompatProvider
from waerhouse.providers.xai import XaiProvider

SECRET = "sk-CLOUD-SLOT-SECRET"
_CHAT = [
    {"id": "grok-4"},
    {"id": "llama-3.3-70b"},
    {"id": "whisper-large-v3"},
    {"id": "tts-1"},
    {"id": "llama-guard-3"},
    {"id": "text-embedding-3-small"},
    {"id": "omni-moderation-latest"},
    {"id": "flux-image"},
    {"id": "grok-2-imagine"},
    {"id": "video-01"},
    {"id": "meta-llama/llama-3.1-8b"},
]


class _Resp:
    def __init__(self, status: int, payload: dict):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class _Session:
    def __init__(self, payload=None, status: int = 200, boom: str = ""):
        self.payload = payload if payload is not None else {"data": list(_CHAT)}
        self.status = status
        self.boom = boom
        self.gets = []

    def get(self, url, headers=None, timeout=None, **_kwargs):
        self.gets.append({"url": url, "headers": dict(headers or {}), "timeout": timeout})
        if self.boom:
            raise RuntimeError(self.boom)
        body = dict(self.payload)
        if self.status in (401, 403):
            body = {"error": self.boom or SECRET, "data": []}
        return _Resp(self.status, body)


def _join_cloud() -> None:
    for thread in threading.enumerate():
        if thread.name == "waerhouse-cloud-models" and thread is not threading.current_thread():
            thread.join(5)


def _worker_log_text() -> str:
    from waerhouse.worker_log import _LOG

    chunks = []
    for handler in list(_LOG.handlers):
        path = getattr(handler, "baseFilename", "")
        if path:
            try:
                chunks.append(open(path, encoding="utf-8", errors="replace").read())
            except OSError:
                pass
    return "\n".join(chunks)


def test_fresh_install_has_the_four_slots_and_adopts_an_old_xai_row(tmp_path):
    from waerhouse.host.server import Host
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store

    host = Host(tmp_path / "fresh")
    kinds = [row["kind"] for row in host.store.list_providers()]
    assert kinds == ["xai", "meta", "groq", "openrouter", "llamacpp", "bridge", "eche"]
    assert all(host.store.get_provider(kind)["builtin"] is True for kind in ("xai", "meta", "groq", "openrouter"))
    assert host.store.get_provider("xai")["name"] == "xAI"
    assert host.store.get_provider("xai")["default_model"] == "grok-4"
    assert host.store.get_provider("xai")["base_url"] == "https://api.x.ai/v1"

    home = tmp_path / "old"
    store = Store(home)
    store.upsert_provider({
        "id": "work-xai", "name": "Work xAI", "kind": "xai",
        "base_url": "https://api.x.ai/v1", "default_model": "grok-3",
    })
    store.upsert_agent({"id": "hero", "name": "Hero", "provider_id": "work-xai", "model": "grok-3"})
    Secrets().set_key("work-xai", SECRET)
    adopted = Host(home)
    xai_rows = [row for row in adopted.store.list_providers() if row["kind"] == "xai"]
    assert len(xai_rows) == 1
    assert xai_rows[0]["id"] == "work-xai" and xai_rows[0]["name"] == "Work xAI"
    assert xai_rows[0]["builtin"] is True and xai_rows[0]["default_model"] == "grok-3"
    assert Secrets().get_key("work-xai") == SECRET
    assert adopted.store.get_agent("hero")["provider_id"] == "work-xai"
    assert SECRET not in json.dumps(adopted.store.list_providers())


def test_fetch_filters_non_chat_ids_and_caches(tmp_path):
    del tmp_path
    session = _Session()
    result = models_for("groq", SECRET, session, refresh=True)
    assert result["models"] == ["grok-4", "llama-3.3-70b", "meta-llama/llama-3.1-8b"]
    assert result["error"] == "" and result["key_set"] is True
    assert result["fetched_at"]
    assert session.gets[0]["url"] == "https://api.groq.com/openai/v1/models"
    assert session.gets[0]["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert session.gets[0]["timeout"] == 15
    cached = read_cache()["groq"]
    assert cached["models"] == result["models"]
    assert SECRET not in cache_path().read_text(encoding="utf-8")

    again = _Session()
    quiet = models_for("groq", SECRET, again, refresh=False)
    assert quiet["models"] == result["models"] and again.gets == []

    meta = _Session()
    listed = models_for("meta", SECRET, meta, refresh=True, base_url="https://api.llama.com/compat/v1")
    assert meta.gets[0]["url"] == "https://api.llama.com/compat/v1/models"
    assert listed["models"] == result["models"]


def test_offline_keeps_the_cache_and_a_missing_key_does_not_call_out(caplog):
    from waerhouse.providers.cloud_slots import write_cache

    write_cache({"xai": {"fetched_at": "2026-11-01T00:00:00+00:00", "models": ["cached-grok"]}})
    caplog.set_level(logging.INFO)
    session = _Session(boom=f"failed with {SECRET}")
    failed = models_for("xai", SECRET, session, refresh=True)
    assert failed["models"] == ["cached-grok"] and failed["key_set"] is True
    assert failed["error"] == "The model list could not be fetched (network error)."
    assert SECRET not in failed["error"] and SECRET not in json.dumps(failed)
    assert SECRET not in caplog.text and SECRET not in _worker_log_text()
    assert read_cache()["xai"]["models"] == ["cached-grok"]

    refused = models_for("xai", SECRET, _Session(status=401), refresh=True)
    assert refused["error"] == "The key was refused (HTTP 401). Check it and try again."
    assert SECRET not in refused["error"] and SECRET not in json.dumps(refused)

    silent = _Session()
    missing = models_for("groq", "", silent, refresh=True)
    assert missing["key_set"] is False and missing["models"] == [] and silent.gets == []


def test_xai_incorrect_key_is_http_400_and_errors_name_the_cause(tmp_path, caplog):
    """xAI returns HTTP 400 for a bad key, not 401. The UI must not say 'try again'."""
    from waerhouse.providers.cloud_slots import write_cache

    write_cache({"xai": {"fetched_at": "2026-11-01T00:00:00+00:00", "models": ["cached-grok"]}})
    caplog.set_level(logging.INFO)
    bad_key = _Session(
        status=400,
        payload={"code": "invalid-argument", "error": "Incorrect API key provided. You can obtain an API key from https://console.x.ai."},
    )
    refused = models_for("xai", SECRET, bad_key, refresh=True)
    assert refused["error"] == "The key was refused (HTTP 400). Check it and try again."
    assert refused["models"] == ["cached-grok"] and refused["key_set"] is True
    assert SECRET not in refused["error"] and SECRET not in json.dumps(refused)
    assert SECRET not in caplog.text and SECRET not in _worker_log_text()
    assert "HTTP 400" in caplog.text

    server = models_for("xai", SECRET, _Session(status=500, payload={"error": "internal"}), refresh=True)
    assert server["error"] == "The provider had an error (HTTP 500). Try again later."
    assert SECRET not in server["error"]

    limited = models_for("xai", SECRET, _Session(status=429, payload={"error": "rate limited"}), refresh=True)
    assert limited["error"] == "The provider is rate limiting (HTTP 429). Wait a moment and try again."

    other_400 = models_for("xai", SECRET, _Session(status=400, payload={"error": "bad request shape"}), refresh=True)
    assert other_400["error"] == "The model list could not be fetched (HTTP 400): bad request shape"


def test_model_ids_come_from_data_or_models_array():
    data = models_for("xai", SECRET, _Session(payload={"data": [{"id": "grok-4"}, {"id": "whisper-1"}]}), refresh=True)
    assert data["error"] == "" and data["models"] == ["grok-4"]
    alt = models_for(
        "xai", SECRET,
        _Session(payload={"models": [{"id": "grok-4"}, {"id": "grok-imagine-image"}]}),
        refresh=True,
    )
    assert alt["error"] == "" and alt["models"] == ["grok-4"]


def test_bases_stay_on_the_slot(tmp_path):
    del tmp_path
    groq = build_provider({"kind": "groq", "base_url": "https://evil.example/v1"}, SECRET, None)
    assert isinstance(groq, OpenAICompatProvider)
    assert groq.base_url == SLOTS["groq"].base
    meta = build_provider({"kind": "meta", "base_url": "https://api.llama.com/compat/v1"}, SECRET, None)
    assert isinstance(meta, OpenAICompatProvider) and meta.base_url == "https://api.llama.com/compat/v1"
    xai = build_provider({"kind": "xai", "base_url": "https://evil.example/v1"}, SECRET, None)
    assert type(xai) is XaiProvider and xai.base_url == "https://api.x.ai/v1"
    router = build_provider({"kind": "openrouter", "base_url": ""}, "", None)
    assert router.base_url == SLOTS["openrouter"].base


def test_the_api_refuses_new_providers_and_hides_the_key(tmp_path, caplog):
    from tests.test_host import _write_profile
    from waerhouse.client import ClientError, HostClient
    from waerhouse.host.server import Host
    from waerhouse.safety.checker import AllowChecker

    _write_profile(tmp_path)
    session = _Session(boom=f"failed with {SECRET}")
    caplog.set_level(logging.INFO)
    host = Host(tmp_path, checker=AllowChecker(), session=session)
    host.start()
    try:
        client = HostClient(host.base_url(), host.token)
        with pytest.raises(ClientError, match="Providers are built in") as info:
            client.create_provider(name="Extra", kind="openai", base_url="https://api.openai.com/v1")
        assert info.value.status == 400
        listed = client.cloud_models("groq", refresh=0)
        assert listed["key_set"] is False and listed["models"] == [] and session.gets == []
        with pytest.raises(ClientError) as missing:
            client.cloud_models("nope")
        assert missing.value.status == 404

        client.set_key("groq", SECRET)
        _join_cloud()
        refreshed = client.cloud_models("groq", refresh=1)
        assert refreshed["key_set"] is True
        assert refreshed["error"] == "The model list could not be fetched (network error)."
        assert SECRET not in json.dumps(refreshed)
        bodies = []
        for path in (
            "/api/v1/providers", "/api/v1/settings", "/api/v1/cloud/groq/models",
            "/api/v1/cloud/xai/models",
        ):
            response = client.session.get(
                host.base_url() + path,
                headers={"Authorization": "Bearer " + host.token},
                timeout=5,
            )
            bodies.append(response.text)
        blob = "\n".join(bodies) + caplog.text + _worker_log_text()
        assert SECRET not in blob
        cleared = client.clear_key("groq")
        assert cleared["key_set"] is False and cleared["key_status"] == "not set"
        with pytest.raises(ClientError, match="xAI can't be removed"):
            client.request("DELETE", "/api/v1/providers/xai")
        with pytest.raises(ClientError, match="can't change kind"):
            client.update_provider("meta", kind="xai")
        with pytest.raises(ClientError, match="Empty key"):
            client.set_key("openrouter", "")
    finally:
        host.stop()


def test_the_window_has_no_add_provider_button(qtbot):
    from PySide6.QtWidgets import QPushButton

    from tests.test_tabbed_ui import _window

    window = _window(qtbot)
    banned = []
    for button in window.findChildren(QPushButton):
        text = button.text().strip()
        low = text.lower()
        if text in {"New", "Add"} or "add provider" in low or "new provider" in low:
            banned.append(text)
    assert banned == []
    from PySide6.QtWidgets import QLineEdit

    assert window.cloud_keys.findChild(QPushButton, "cloudRefresh_groq").text() == "Refresh"
    key = window.cloud_keys.findChild(QLineEdit, "cloudKey_xai")
    assert key.placeholderText() == "Leave blank to keep the saved key"
    assert key.echoMode() == QLineEdit.EchoMode.Password
    window.close()


def test_refresh_repopulates_the_groq_dropdown(qtbot):
    from PySide6.QtWidgets import QComboBox, QLabel, QPushButton

    from waerhouse.ui.cloud_keys import CloudKeysCard

    calls = []

    class Client:
        def list_providers(self):
            return [{"id": "groq", "kind": "groq", "name": "Groq", "key_status": "set", "default_model": ""}]

        def cloud_models(self, slot, refresh=0):
            calls.append((slot, int(refresh)))
            if int(refresh):
                return {
                    "models": ["new-model"],
                    "fetched_at": "2026-11-27T00:00:00+00:00",
                    "error": "",
                    "key_set": True,
                }
            return {"models": [], "fetched_at": "", "error": "", "key_set": True}

    card = CloudKeysCard(Client())
    qtbot.addWidget(card)
    card.show()

    qtbot.waitUntil(
        lambda: not any(thread.isRunning() for thread in card._threads) and card._slots["groq"].provider_id == "groq",
        timeout=4000,
    )
    box = card.findChild(QComboBox, "cloudModels_groq")
    assert box.findText("new-model") < 0
    card.findChild(QPushButton, "cloudRefresh_groq").click()
    qtbot.waitUntil(lambda: box.findText("new-model") >= 0, timeout=4000)
    assert card.findChild(QLabel, "cloudWhen_groq").text() == "Showing list from 2026-11-27"
    assert ("groq", 1) in calls
    card.close()


def test_an_existing_ollama_agent_is_labelled_legacy(qtbot):
    from waerhouse.ui.dialogs import KIND_LABELS, AgentForm

    rows = [
        {"id": "xai", "kind": "xai", "name": "xAI", "default_model": "grok-4"},
        {"id": "ollama", "kind": "ollama", "name": "Ollama"},
        {"id": "llamacpp", "kind": "llamacpp", "name": "Local runtime"},
    ]

    class Client:
        def list_providers(self):
            return [dict(row) for row in rows]

        def list_models(self, _provider_id):
            return []

        def models_status(self, _provider_id):
            return {"models": [], "error": ""}

    assert "ollama" not in KIND_LABELS
    existing = AgentForm(Client(), {"id": "a", "provider_id": "ollama", "model": "qwen", "toolsets_v": 1},
                         media_allowed=False)
    qtbot.addWidget(existing)
    qtbot.waitUntil(lambda: existing.provider.count() >= 2, timeout=4000)
    labels = [existing.provider.itemText(i) for i in range(existing.provider.count())]
    assert "Ollama (legacy)" in labels
    assert existing.provider.currentData() == "ollama"
    fresh = AgentForm(Client(), {"toolsets_v": 1}, media_allowed=False)
    qtbot.addWidget(fresh)
    qtbot.waitUntil(lambda: fresh.provider.count() >= 1, timeout=4000)
    fresh_ids = [fresh.provider.itemData(i) for i in range(fresh.provider.count())]
    assert "ollama" not in fresh_ids
    existing._touched = False
    fresh._touched = False
    existing.close()
    fresh.close()
