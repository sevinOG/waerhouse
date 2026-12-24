"""Registered Grok Bot bridge bots: the registry file (no key in it), the CLI, the migration of a saved provider
webhook, the agent's bot choice reaching the webhook ping, the built-in llama.cpp and bridge providers, and the agent
editor's dropdown. Everything local; no network."""

from __future__ import annotations

import io
import json

import pytest

from tests.fakes import FakeResponse, FakeSession
from tests.test_rooms import _agent
from waerhouse.agents import agent_from_dict
from waerhouse.bridge import bots
from waerhouse.providers.bridge import KEY_HEADER, BridgeProvider
from waerhouse.rooms import RoomEngine
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store

KEY = "sk-test-0123456789abcdef7f3a"


def test_register_keeps_the_key_out_of_the_file(tmp_path):
    row = bots.register("Routine Bot", "https://example.test/hook", KEY, home=tmp_path)
    assert row == {"id": "routine-bot", "name": "Routine Bot", "url": "https://example.test/hook",
                   "key_set": True, "key_hint": "…7f3a"}
    text = bots.bots_path(tmp_path).read_text(encoding="utf-8")
    assert KEY not in text and "0123456789" not in text
    assert bots.bot_key("routine-bot", Secrets()) == KEY  # in the keyring
    again = bots.register("routine bot", "https://example.test/hook2", "", home=tmp_path)  # same name: update
    assert again["id"] == "routine-bot" and again["key_set"] and len(bots.list_bots(tmp_path)) == 1
    assert bots.get_bot("ROUTINE BOT", tmp_path)["url"] == "https://example.test/hook2"
    with pytest.raises(ValueError):
        bots.register("x", "file:///etc/passwd", home=tmp_path)
    with pytest.raises(ValueError):
        bots.register("  ", "https://a.test", home=tmp_path)
    assert bots.unregister("routine-bot", home=tmp_path) and not bots.list_bots(tmp_path)
    assert bots.bot_key("routine-bot", Secrets()) == ""
    assert bots.mask("short") == "set"


def test_cli_register_reads_the_key_from_stdin_and_never_prints_it(tmp_path, monkeypatch, capsys):
    from waerhouse.bridge.__main__ import main

    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    monkeypatch.setattr("sys.stdin", io.StringIO(KEY + "\n"))
    assert main(["register", "--name", "Routine", "--url", "https://example.test/hook", "--key-stdin"]) == 0
    out = capsys.readouterr().out
    assert "Registered Routine" in out and KEY not in out and "…7f3a" in out
    assert main(["bots"]) == 0
    listed = capsys.readouterr().out
    assert '"name": "Routine"' in listed and KEY not in listed
    assert main(["register", "--name", "Bad", "--url", "ftp://x"]) == 2 and "http" in capsys.readouterr().err
    assert main(["unregister", "Routine"]) == 0 and main(["unregister", "Routine"]) == 2


def test_saved_provider_webhook_is_migrated_once(tmp_path):
    store = Store(tmp_path)
    secrets = Secrets()
    store.upsert_provider({"id": "gb", "name": "Grok Bot", "kind": "bridge", "base_url": "https://example.test/old"})
    secrets.set_key("gb", KEY)
    assert bots.migrate_providers(store, secrets, tmp_path) == 1
    row = bots.list_bots(tmp_path)[0]
    assert row["name"] == "Grok Bot" and row["url"] == "https://example.test/old" and row["key_set"]
    assert bots.bot_key(row["id"], secrets) == KEY and secrets.get_key("gb") == KEY  # the provider keeps its key
    assert store.get_provider("gb")["base_url"] == "https://example.test/old"
    assert bots.migrate_providers(store, secrets, tmp_path) == 0 and len(bots.list_bots(tmp_path)) == 1
    assert KEY not in bots.bots_path(tmp_path).read_text(encoding="utf-8")


def test_agent_with_a_bot_pings_that_bot_with_its_key(tmp_path):
    from waerhouse.providers.base import build_provider

    store = Store(tmp_path)
    store.upsert_provider({"id": "gb", "name": "Grok Bot", "kind": "bridge", "base_url": "https://example.test/prov",
                           "reply_timeout_s": 30})
    Secrets().set_key("gb", "provider-key-000000000")
    bots.register("Routine", "https://example.test/bot", KEY, home=tmp_path)
    built = []

    def factory(profile, key, sess):
        provider = build_provider(profile, key, sess)
        built.append(provider)
        return provider

    engine = RoomEngine(store, Secrets(), provider_factory=factory, confirm=lambda c: False, checker=AllowChecker(),
                        session=FakeSession(lambda *a: FakeResponse(200, {})), publish=lambda e: None)
    with_bot = agent_from_dict(_agent("lead", "Lead", provider_id="gb", bridge_bot="routine"))
    provider = engine._provider(with_bot)
    assert provider.webhook_url == "https://example.test/bot" and provider._key == KEY
    assert KEY not in repr(provider)
    plain = agent_from_dict(_agent("lead2", "Lead 2", provider_id="gb"))
    assert engine._provider(plain).webhook_url == "https://example.test/prov"  # no bot: the provider's own
    gone = agent_from_dict(_agent("lead3", "Lead 3", provider_id="gb", bridge_bot="deleted-bot"))
    p3 = engine._provider(gone)
    assert p3.webhook_url == "https://example.test/prov" and p3._key == "provider-key-000000000"


def test_ping_sends_the_bot_key_only_as_a_header(tmp_path):
    sent = []
    session = FakeSession(lambda method, url, body, headers: (sent.append((url, body, headers)),
                                                               FakeResponse(200, {}))[1])
    provider = BridgeProvider(session, api_key=KEY, base_url="https://example.test/bot", home=tmp_path)
    provider.bind_run(agent_name="Lead", room_id="lab")
    provider._ping("abc123")
    url, body, headers = sent[0]
    assert url == "https://example.test/bot" and headers[KEY_HEADER] == KEY
    assert KEY not in json.dumps(body)


def test_builtin_providers_are_there_by_default(tmp_path):
    from waerhouse.host.server import Host

    host = Host(tmp_path)
    kinds = {r["kind"]: r for r in host.store.list_providers()}
    assert {"xai", "meta", "groq", "openrouter", "llamacpp", "bridge", "eche"} <= set(kinds)
    assert "ollama" not in kinds
    assert kinds["xai"]["builtin"] is True and kinds["llamacpp"]["name"] == "Local runtime"
    assert kinds["llamacpp"]["base_url"] == "http://127.0.0.1:8081/v1" and kinds["llamacpp"]["auto_start"] is True
    assert kinds["bridge"]["name"] == "Grok Bot bridge" and kinds["bridge"]["default_model"] == "grok-bot"
    assert kinds["eche"]["default_model"] == "eche"
    Host(tmp_path)  # idempotent
    assert len(host.store.list_providers()) == 7


def test_existing_providers_of_those_kinds_are_left_alone(tmp_path):
    from waerhouse.host.server import Host

    store = Store(tmp_path)
    store.upsert_provider({"id": "xai", "name": "xAI", "kind": "xai", "base_url": "https://api.x.ai/v1"})
    store.upsert_provider({"id": "mine", "name": "My llama", "kind": "llamacpp", "base_url": "http://127.0.0.1:9000/v1"})
    store.upsert_provider({"id": "llamacpp", "name": "llama.cpp", "kind": "openai", "base_url": "https://x.test/v1"})
    host = Host(tmp_path)
    rows = host.store.list_providers()
    assert [r for r in rows if r["kind"] == "llamacpp"] == [store.get_provider("mine")]
    bridge_rows = [r for r in rows if r["kind"] == "bridge"]
    assert len(bridge_rows) == 1 and bridge_rows[0]["id"] == "bridge"
    assert store.get_provider("llamacpp")["kind"] == "openai"  # an id in use is never overwritten


def test_bots_endpoint_lists_names_not_keys(tmp_path):
    from tests.test_host import _write_profile
    from waerhouse.host.server import Host

    _write_profile(tmp_path)
    host = Host(tmp_path)
    host.start(0)
    try:
        bots.register("Routine", "https://example.test/bot", KEY, home=tmp_path)
        from waerhouse.client import HostClient

        client = HostClient(f"http://127.0.0.1:{host.httpd.server_address[1]}", host.token)
        rows = client.bridge_bots()
        assert rows[0]["name"] == "Routine" and KEY not in json.dumps(rows)
    finally:
        host.stop()


_APP = None


def test_agent_editor_shows_the_bot_dropdown_for_the_bridge():
    from PySide6.QtWidgets import QApplication

    from waerhouse.ui.dialogs import AgentEditor

    global _APP
    _APP = QApplication.instance() or QApplication([])

    class Client:
        def list_providers(self):
            return [{"id": "xai", "name": "xAI", "kind": "xai"}, {"id": "gb", "name": "Grok Bot", "kind": "bridge"}]

        def bridge_bots(self):
            return [{"id": "routine", "name": "Routine", "url": "https://example.test/bot", "key_set": True,
                     "key_hint": "…7f3a"}]

        def __getattr__(self, name):
            def call(*a, **k):
                raise RuntimeError("offline")
            return call

    dialog = AgentEditor(Client(), {"id": "a1", "name": "Lead", "provider_id": "gb", "bridge_bot": "routine"})
    try:
        for thread in list(dialog._threads):
            thread.wait(1500)
        dialog._bridge_bots = Client().bridge_bots()
        dialog._fill_providers(Client().list_providers())
        dialog._on_provider()
        assert not dialog.bridge_bot.isHidden() and dialog.bridge_bot.currentData() == "routine"
        text = dialog.bridge_bot.currentText()
        items = [(dialog.bridge_bot.itemText(i), dialog.bridge_bot.itemData(i)) for i in range(dialog.bridge_bot.count())]
        assert "Routine" in text and KEY not in text, f"text={text!r} items={items!r} bots={dialog._bridge_bots!r}"
        assert dialog._payload()["bridge_bot"] == "routine"
        dialog.provider.setCurrentIndex(dialog.provider.findData("xai"))
        assert dialog.bridge_bot.isHidden() and "bridge_bot" not in dialog._payload()
    finally:
        dialog._touched = False
        dialog.close()
        dialog.deleteLater()


def test_ping_sends_bearer_and_the_old_header_with_a_json_body(tmp_path):
    sent = []
    session = FakeSession(lambda method, url, body, headers: (sent.append((method, url, body, headers)),
                                                               FakeResponse(200, {}))[1])
    provider = BridgeProvider(session, api_key=KEY, base_url="https://example.test/bot", home=tmp_path)
    provider.bind_run(agent_name="Lead", room_id="lab", room_name="Lab")
    provider._ping("abc123")
    method, url, body, headers = sent[0]
    assert method == "POST" and headers["Authorization"] == f"Bearer {KEY}" and headers[KEY_HEADER] == KEY
    assert headers["Content-Type"] == "application/json"
    assert body == {"id": "abc123", "agent": "Lead", "room": "Lab"}  # sent as json=: a JSON body, no key in it
    assert json.loads(json.dumps(body)) == body


def test_no_key_means_no_auth_headers(tmp_path):
    sent = []
    session = FakeSession(lambda m, u, b, h: (sent.append(h), FakeResponse(200, {}))[1])
    BridgeProvider(session, base_url="https://example.test/bot", home=tmp_path)._ping("abc123")
    assert "Authorization" not in sent[0] and KEY_HEADER not in sent[0]


def _worker_log(tmp_path):
    import logging

    for handler in logging.getLogger("waerhouse.worker").handlers:
        handler.flush()
    path = tmp_path / "logs" / "worker.log"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_non_2xx_is_logged_without_the_key(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="waerhouse.worker")
    session = FakeSession(lambda m, u, b, h: FakeResponse(401, {"error": f"bad token Bearer {KEY}"}))
    provider = BridgeProvider(session, api_key=KEY, base_url="https://example.test/bot", home=tmp_path)
    provider._ping("abc123")  # never raises
    text = caplog.text + _worker_log(tmp_path)
    assert "bridge-webhook-rejected" in text and "HTTP 401" in text and "id=abc123" in text
    assert KEY not in text


def test_failed_ping_is_logged_without_the_key(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="waerhouse.worker")

    def boom(*a):
        raise ConnectionError(f"refused Authorization: Bearer {KEY}")

    BridgeProvider(FakeSession(boom), api_key=KEY, base_url="https://example.test/bot", home=tmp_path)._ping("abc1")
    text = caplog.text + _worker_log(tmp_path)
    assert "bridge-webhook-failed" in text and KEY not in text


def test_redaction_covers_bearer_and_the_bridge_header():
    from waerhouse.safety.audit import redact
    from waerhouse.worker_log import log

    assert redact(f"Authorization: Bearer {KEY}") == "Authorization: Bearer [redacted]"
    assert redact("authorization: bearer unknown-token-xyz") == "authorization: bearer [redacted]"
    assert KEY not in redact(json.dumps({KEY_HEADER: KEY}))
    assert redact("plain text stays") == "plain text stays"
    BridgeProvider(FakeSession(lambda *a: FakeResponse(200, {})), api_key=KEY)  # registers the key as a live secret
    assert redact(f"oops {KEY} leaked") == "oops [redacted] leaked"
    log("x", "t", detail=f"Bearer {KEY}")  # fields are redacted too; must not raise
