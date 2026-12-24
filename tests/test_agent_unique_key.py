"""The agent editor's Unique key: an agent's own API key. Mocked; nothing real, nothing printed."""

from __future__ import annotations

import json
import logging

import keyring
import pytest

from waerhouse import agent_keys, worker_log
from waerhouse.agents import agent_from_dict
from waerhouse.client import HostClient
from waerhouse.host import Host
from waerhouse.providers.base import ProviderError, Turn
from waerhouse.safety.checker import AllowChecker

GLOBAL = "sk-GLOBAL-KEY-aaaa1111bbbb2222"
OWN = "sk-AGENT-OWN-KEY-cccc3333dddd4444"
OWN_HINT_TAIL = OWN[-4:]


class Rec:
    """A provider that records which key it was built with, and fails like a real one when told to."""

    def __init__(self, profile, key, fail=None):
        self.profile, self.key, self.fail = profile, key, fail

    def chat(self, messages=None, **kwargs):
        if self.fail:
            raise self.fail
        return Turn(text=f"hello via {self.profile.get('id') or self.profile.get('kind')}")

    def list_models(self):
        return ["m1"]

    def test_connection(self):
        return True, "connected"


class Session:
    """Records the Authorization header of every model-list request."""

    def __init__(self, answers=None):
        self.auth = []
        self.answers = answers

    def get(self, url, headers=None, timeout=None, **_kw):
        self.auth.append((headers or {}).get("Authorization", ""))

        class R:
            status_code = 200
            text = "{}"

            def json(self_inner):
                return {"data": [{"id": "llama-3.3-70b"}]}

        return R()


@pytest.fixture
def made():
    return []


@pytest.fixture
def host(tmp_path, made):
    from datetime import date

    from waerhouse.profile import Profile, save_profile

    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))

    def factory(profile, key, session):
        provider = Rec(profile, key)
        made.append(provider)
        return provider

    h = Host(tmp_path, checker=AllowChecker(), provider_factory=factory, session=Session())
    h.start()
    yield h
    h.stop()


@pytest.fixture
def client(host):
    return HostClient(host.base_url(), host.token)


def _make_agent(client, provider="groq", **extra):
    return client.create_agent(name="Ada", provider_id=provider, model="llama-3.3-70b", **extra)


def _keyring_has(user):
    return keyring.get_password("waerhouse", user)


# --- persistence --------------------------------------------------------------------------------------------------

def test_the_key_is_stored_in_the_keyring_like_the_global_keys_and_never_in_agents_json(host, client):
    agent = _make_agent(client)
    reply = client.set_agent_key(agent["id"], OWN)
    assert reply["unique_key"] is True and reply["unique_key_hint"].endswith(OWN_HINT_TAIL)
    assert OWN not in json.dumps(reply)
    assert _keyring_has(f"agent-key:{agent['id']}") == OWN
    # the agents file records only the flag and the masked hint
    raw = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in host.store.home.rglob("*.json"))
    assert OWN not in raw
    row = host.store.get_agent(agent["id"])
    assert row["unique_key"] is True and row["unique_key_hint"] == reply["unique_key_hint"]
    # persistence: a new Host on the same home still knows it
    again = Host(host.store.home, checker=AllowChecker(), provider_factory=lambda p, k, s: Rec(p, k))
    assert again.store.get_agent(agent["id"])["unique_key"] is True
    assert agent_keys.stored_key(agent["id"], again.secrets) == OWN


def test_an_empty_key_is_refused_and_stores_nothing(host, client):
    agent = _make_agent(client)
    with pytest.raises(Exception):
        client.set_agent_key(agent["id"], "   ")
    assert _keyring_has(f"agent-key:{agent['id']}") is None
    assert host.store.get_agent(agent["id"])["unique_key"] is False


def test_the_agent_list_and_get_show_only_the_masked_hint(host, client):
    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    listed = json.dumps(client.list_agents())
    assert OWN not in listed and OWN[:-4] not in listed
    assert "unique_key_hint" in listed


# --- override and fallback ----------------------------------------------------------------------------------------

def test_the_agent_uses_its_own_key_and_others_keep_the_global_one(host, client, made):
    host.secrets.set_key("groq", GLOBAL)
    own = _make_agent(client)
    plain = client.create_agent(name="Bram", provider_id="groq", model="llama-3.3-70b")
    client.set_agent_key(own["id"], OWN)
    assert host.engine._provider(agent_from_dict(host.store.get_agent(own["id"]))).key == OWN
    assert host.engine._provider(agent_from_dict(host.store.get_agent(plain["id"]))).key == GLOBAL


def test_unchecking_or_clearing_falls_back_to_the_global_key_and_deletes_the_stored_key(host, client):
    host.secrets.set_key("groq", GLOBAL)
    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    # saving with the box off (what the editor sends when it is unchecked) clears the key
    saved = client.update_agent(agent["id"], unique_key=False)
    assert saved["unique_key"] is False and saved["unique_key_hint"] == ""
    assert _keyring_has(f"agent-key:{agent['id']}") is None
    assert host.engine._provider(agent_from_dict(host.store.get_agent(agent["id"]))).key == GLOBAL
    # the Clear key button
    client.set_agent_key(agent["id"], OWN)
    client.clear_agent_key(agent["id"])
    assert _keyring_has(f"agent-key:{agent['id']}") is None
    assert host.engine._provider(agent_from_dict(host.store.get_agent(agent["id"]))).key == GLOBAL


def test_a_patch_can_switch_the_box_off_but_never_on_or_set_the_hint(host, client):
    agent = _make_agent(client)
    client.update_agent(agent["id"], unique_key=True, unique_key_hint="…evil")
    row = host.store.get_agent(agent["id"])
    assert row["unique_key"] is False and row["unique_key_hint"] == ""
    client.set_agent_key(agent["id"], OWN)
    client.update_agent(agent["id"], name="Renamed")  # an ordinary save keeps the key
    assert host.store.get_agent(agent["id"])["unique_key"] is True
    assert _keyring_has(f"agent-key:{agent['id']}") == OWN


def test_deleting_the_agent_deletes_its_key(host, client):
    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    client.delete_agent(agent["id"])
    assert _keyring_has(f"agent-key:{agent['id']}") is None


def test_a_flag_without_a_stored_key_or_on_a_keyless_provider_uses_the_global_key(host):
    host.secrets.set_key("groq", GLOBAL)
    row = {"id": "a1", "provider_id": "groq", "unique_key": True}
    assert agent_keys.effective_key(row, {"id": "groq", "kind": "groq"}, host.secrets) == GLOBAL  # nothing stored
    host.secrets.set_key(agent_keys.ref("a1"), OWN)
    assert agent_keys.effective_key(row, {"id": "groq", "kind": "groq"}, host.secrets) == OWN
    assert agent_keys.effective_key(row, {"id": "llama", "kind": "ollama"}, host.secrets) == ""  # not a keyed kind
    assert agent_keys.effective_key({**row, "unique_key": False}, {"id": "groq", "kind": "groq"}, host.secrets) == GLOBAL


# --- Test and model-list Refresh use the agent's key ---------------------------------------------------------------

def test_the_test_button_uses_the_agent_key(host, client, made):
    host.secrets.set_key("groq", GLOBAL)
    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    assert client.test_agent(agent["id"])["ok"] is True
    assert made[-1].key == OWN
    client.clear_agent_key(agent["id"])
    client.test_agent(agent["id"])
    assert made[-1].key == GLOBAL


def test_a_failed_agent_test_says_why_instead_of_a_bare_error(host, client, monkeypatch):
    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    monkeypatch.setattr(host, "provider_factory", lambda p, k, s: Rec(p, k, fail=ProviderError(f"HTTP 401: bad {k}", status=401, kind="key")))
    host.engine.provider_factory = host.provider_factory
    result = client.test_agent(agent["id"])
    assert result["ok"] is False and "rejected the API key" in result["text"] and OWN not in result["text"]


def test_model_refresh_uses_typed_key_then_agent_key_then_global_key(host, client):
    host.secrets.set_key("groq", GLOBAL)
    agent = _make_agent(client)
    session = host.session
    assert client.agent_models("groq", agent["id"])["models"] == ["llama-3.3-70b"]
    assert session.auth[-1] == f"Bearer {GLOBAL}"  # no own key yet: the global one
    client.set_agent_key(agent["id"], OWN)
    client.agent_models("groq", agent["id"])
    assert session.auth[-1] == f"Bearer {OWN}"
    typed = "sk-TYPED-NOT-SAVED-eeee5555ffff6666"
    client.agent_models("groq", agent["id"], typed)
    assert session.auth[-1] == f"Bearer {typed}"
    assert _keyring_has(f"agent-key:{agent['id']}") == OWN  # typing a key to refresh does not save it
    client.agent_models("groq", "", "")
    assert session.auth[-1] == f"Bearer {GLOBAL}"


def test_the_agent_model_refresh_does_not_touch_the_slots_global_cache(host, client):
    from waerhouse.providers.cloud_slots import read_cache

    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    client.agent_models("groq", agent["id"])
    assert "groq" not in read_cache()


# --- masking: nothing leaks to logs, errors or exports ------------------------------------------------------------

def test_the_key_is_a_live_secret_so_errors_logs_and_exports_mask_it(host, client):
    from waerhouse.lab.datasets import scrub
    from waerhouse.providers.base import public_error
    from waerhouse.safety.audit import redact

    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    text = f"the call failed with {OWN} in the url"
    assert OWN not in redact(text)
    assert OWN not in public_error(text)
    assert OWN not in scrub(text)


def test_agent_keys_are_registered_as_secrets_when_the_host_starts(host, client):
    from waerhouse.safety import audit

    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    audit._live_secrets.clear()  # a new session: nothing loaded yet
    again = Host(host.store.home, checker=AllowChecker(), provider_factory=lambda p, k, s: Rec(p, k))
    assert again.store.get_agent(agent["id"])["unique_key"] is True
    assert OWN not in audit.redact(f"leaked {OWN}")


def test_no_key_in_the_worker_log_or_python_logging(host, client, monkeypatch, caplog):
    lines: list[str] = []

    class Grab(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    monkeypatch.setattr(worker_log, "_READY", True)
    monkeypatch.setattr(worker_log._LOG, "handlers", [Grab()])
    monkeypatch.setattr(worker_log._LOG, "level", logging.INFO)
    caplog.set_level(logging.DEBUG)
    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    monkeypatch.setattr(host, "provider_factory", lambda p, k, s: Rec(p, k, fail=ProviderError(f"HTTP 401: {k} refused", status=401, kind="key")))
    host.engine.provider_factory = host.provider_factory
    client.test_agent(agent["id"])
    client.agent_models("groq", agent["id"], OWN)
    everything = "\n".join(lines) + "\n" + caplog.text
    assert "agent-test" in everything  # the failure was logged...
    assert OWN not in everything and OWN[:-4] not in everything  # ...without the key


def test_the_reply_failure_in_a_room_names_the_reason_without_the_key(host, client, monkeypatch):
    agent = _make_agent(client)
    client.set_agent_key(agent["id"], OWN)
    monkeypatch.setattr(host, "provider_factory", lambda p, k, s: Rec(p, k, fail=ProviderError(f"HTTP 401 {k}", status=401, kind="key")))
    host.engine.provider_factory = host.provider_factory
    from waerhouse.rooms import short_reason

    exc = ProviderError(f"HTTP 401 {OWN}", status=401, kind="key")
    assert OWN not in str(exc) and "rejected the API key" in short_reason(exc)


def test_the_main_agent_cannot_read_or_set_the_unique_key_settings():
    from waerhouse.main_agent.allowlist import FORBIDDEN

    assert {"unique_key", "unique_key_hint"} <= set(FORBIDDEN)


def test_kinds_that_take_a_key():
    assert all(agent_keys.takes_key(k) for k in ("xai", "meta", "groq", "openrouter", "openai"))
    assert not any(agent_keys.takes_key(k) for k in ("ollama", "llamacpp", "bridge", "eche", ""))
    assert agent_keys.hint(OWN).endswith(OWN_HINT_TAIL) and OWN not in agent_keys.hint(OWN)
