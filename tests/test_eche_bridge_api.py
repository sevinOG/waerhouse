"""Tests for the Waerhouse <-> Eche Channel Bridge HTTP API (Contract v1)."""

from __future__ import annotations

import hashlib
import io
import json
import secrets
import sys
import threading
import time
from datetime import date
from types import ModuleType, SimpleNamespace

import pytest
import requests

from waerhouse.eche import process as eche_process
from waerhouse.eche.bridge_api import (
    BRIDGE_URL_ENV,
    BridgeRateLimiter,
    BridgeRunBuffer,
    IdempotencyCache,
    MAX_TEXT_CHARS,
    derive_bridge_token,
    validate_bridge_url,
)
import importlib.util
import os
from pathlib import Path
from waerhouse.host import Host
from waerhouse.host.server import Handler
from waerhouse.profile import Profile, save_profile
from waerhouse.providers.base import Turn
from waerhouse.safety.audit import audit_path, set_home
from waerhouse.safety.checker import AllowChecker


class _FakeProvider:
    def __init__(self, label: str, *, delay: float = 0.02, calls: list[str] | None = None):
        self.label = label
        self.delay = delay
        self.calls = calls if calls is not None else []

    def chat(self, messages=None, **kwargs):
        if self.delay:
            time.sleep(self.delay)
        self.calls.append(self.label)
        return Turn(text=f"Reply from {self.label}")

    def list_models(self):
        return ["fake-model"]

    def test_connection(self):
        return True, "ok"


class _FakeProc:
    def __init__(self, alive: bool = True):
        self._alive = alive

    def poll(self):
        return None if self._alive else 0


def _write_profile(home):
    save_profile(home, Profile("Owner", date(1990, 1, 1)))


def _make_world(tmp_path, *, onboarded: bool = True, delay: float = 0.02, allow_remote: bool = False):
    if onboarded:
        _write_profile(tmp_path)
    set_home(tmp_path)
    calls: list[str] = []

    def provider_factory(profile, key, session):
        return _FakeProvider(str(profile.get("name") or profile.get("id") or "p"), delay=delay, calls=calls)

    host = Host(tmp_path, checker=AllowChecker(), provider_factory=provider_factory)
    host.store.save_settings({"allow_remote": allow_remote, "eche_owner_uid": "999888777666555444"})
    host.remote = allow_remote

    # Providers
    host.store.upsert_provider({"id": "p-eche", "name": "Eche", "kind": "eche"})
    host.store.upsert_provider({"id": "p-res", "name": "Researcher", "kind": "ollama", "base_url": "http://127.0.0.1:11434"})
    host.store.upsert_provider({"id": "p-cod", "name": "Coder", "kind": "ollama", "base_url": "http://127.0.0.1:11434"})
    host.store.upsert_provider({"id": "p-main", "name": "Hero", "kind": "ollama", "base_url": "http://127.0.0.1:11434"})

    # Agents
    host.store.upsert_agent({"id": "a-main", "name": "Orca", "provider_id": "p-main", "model": "fake", "enabled": True})
    host.store.upsert_agent({"id": "a-eche", "name": "Eche", "provider_id": "p-eche", "model": "fake", "enabled": True})
    host.store.upsert_agent({"id": "a-res", "name": "Researcher", "provider_id": "p-res", "model": "fake", "enabled": True})
    host.store.upsert_agent({"id": "a-cod", "name": "Coder", "provider_id": "p-cod", "model": "fake", "enabled": True})
    host.store.save_settings({"main_agent_id": "a-main", "eche_agent_id": "a-eche"})

    # Rooms
    host.store.upsert_room({
        "id": "r-hero", "name": "Main", "kind": "dm", "default_reply": "first", "member_ids": ["a-main"],
    })
    host.store.upsert_room({
        "id": "r-dev", "name": "Dev Chat", "kind": "group", "default_reply": "all",
        "member_ids": ["a-eche", "a-res", "a-cod"],
    })
    host.store.upsert_room({
        "id": "r-alpha", "name": "Alpha Lab", "kind": "group", "default_reply": "all",
        "member_ids": ["a-eche", "a-res"],
    })
    host.store.upsert_room({
        "id": "r-eche-dm", "name": "Eche", "kind": "dm", "default_reply": "first",
        "member_ids": ["a-eche"],
    })
    host.store.upsert_room({
        "id": "r-no-eche", "name": "Private", "kind": "group", "default_reply": "all",
        "member_ids": ["a-res", "a-cod"],
    })
    host.store.upsert_room({
        "id": "r-deleg", "name": "Delegation Scratch", "kind": "group", "mode": "delegation",
        "default_reply": "all", "member_ids": ["a-eche", "a-res"],
    })

    relay_key = secrets.token_hex(32)
    host.eche.proc = _FakeProc(alive=True)
    host.eche.key = relay_key
    bridge_token = derive_bridge_token(relay_key)

    host.start(port=0)
    return host, relay_key, bridge_token, calls


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _wait_run(host: Host, token: str, run_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        r = requests.get(f"{host.base_url()}/api/v1/eche-bridge/runs/{run_id}", headers=_headers(token), timeout=3)
        assert r.status_code == 200
        last = r.json()
        if last.get("finished"):
            return last
        time.sleep(0.02)
    return last


# --- 1. Auth & Scope -----------------------------------------------------------------


def test_auth_and_scope_enforced(tmp_path):
    host, relay_key, bridge_token, _ = _make_world(tmp_path)
    try:
        base = host.base_url()

        # Raw relay key is rejected
        r = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(relay_key), timeout=3)
        assert r.status_code == 401
        assert r.json()["error"] == "unauthorized"

        # Derived bridge token authenticates /api/v1/eche-bridge/*
        r = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(bridge_token), timeout=3)
        assert r.status_code == 200
        assert "application/json; charset=utf-8" in r.headers.get("Content-Type", "").lower()

        # Host token is also allowed on /api/v1/eche-bridge/*
        r = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(host.token), timeout=3)
        assert r.status_code == 200

        # eche_bridge token is forbidden on all non-bridge endpoints
        for forbidden_path in (
            "/api/v1/settings",
            "/api/v1/rooms",
            "/api/v1/eche/settings",
            "/api/v1/agents",
            "/api/v1/profile",
            "/api/v1/openapi.json",
            "/api/v1/events",
        ):
            res = requests.get(f"{base}{forbidden_path}", headers=_headers(bridge_token), timeout=3)
            assert res.status_code == 403, f"expected 403 for {forbidden_path}, got {res.status_code}"
            assert res.json()["error"] == "forbidden"

        # Paired device token gets 403 on /api/v1/eche-bridge/*
        dev_token = secrets.token_hex(24)
        host.store.save_devices([{
            "id": "phone-1",
            "name": "Phone",
            "token_hash": hashlib.sha256(dev_token.encode()).hexdigest(),
        }])
        res = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(dev_token), timeout=3)
        assert res.status_code == 403
        assert res.json()["error"] == "forbidden"

        res = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(dev_token),
            json={"text": "hi"},
            timeout=3,
        )
        assert res.status_code == 403

        # Stopping Eche invalidates the bridge token
        host.eche.proc = _FakeProc(alive=False)
        res = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(bridge_token), timeout=3)
        assert res.status_code == 401
    finally:
        host.stop()


def test_non_loopback_client_refused_even_when_allow_remote(tmp_path):
    host, _, bridge_token, _ = _make_world(tmp_path, allow_remote=True)
    try:
        sent: list[tuple[int, dict]] = []

        handler = Handler.__new__(Handler)
        handler.server = SimpleNamespace(host=host)
        handler.client_address = ("192.168.1.42", 51234)
        handler.headers = {"Authorization": f"Bearer {bridge_token}"}
        handler._send = lambda code, payload, content_type="application/json": sent.append((code, payload))

        ok = handler._guard("/api/v1/eche-bridge/rooms")
        assert ok is False
        assert sent and sent[0][0] == 403
        assert sent[0][1]["error"] == "forbidden"
    finally:
        host.stop()


def test_unonboarded_returns_409(tmp_path):
    host, _, bridge_token, _ = _make_world(tmp_path, onboarded=False)
    try:
        r = requests.get(f"{host.base_url()}/api/v1/eche-bridge/rooms", headers=_headers(bridge_token), timeout=3)
        assert r.status_code == 409
        assert r.json()["error"] == "onboarding_required"
    finally:
        host.stop()


# --- 2. Agent & Room Isolation -------------------------------------------------------


def test_room_list_ordering_and_isolation(tmp_path):
    host, _, bridge_token, _ = _make_world(tmp_path)
    try:
        base = host.base_url()
        r = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(bridge_token), timeout=3)
        assert r.status_code == 200
        body = r.json()
        assert body["agent"] == {"id": "a-eche", "name": "Eche"}
        room_ids = [rm["id"] for rm in body["rooms"]]
        # Non-DM alphabetical first, then is_eche_dm=True; hero, delegation, and non-member rooms excluded
        assert room_ids == ["r-alpha", "r-dev", "r-eche-dm"]
        assert body["rooms"][0]["is_eche_dm"] is False
        assert body["rooms"][1]["is_eche_dm"] is False
        assert body["rooms"][2]["is_eche_dm"] is True
        # Member projection contains only {id, name, enabled, is_self}
        for rm in body["rooms"]:
            for m in rm["members"]:
                assert set(m.keys()) == {"id", "name", "enabled", "is_self"}

        # Forbidden rooms return 403 on send and read
        for bad_room in ("r-hero", "r-deleg", "r-no-eche"):
            r_post = requests.post(
                f"{base}/api/v1/eche-bridge/rooms/{bad_room}/messages",
                headers=_headers(bridge_token),
                json={"text": "ping"},
                timeout=3,
            )
            assert r_post.status_code == 403, f"expected 403 POST for {bad_room}, got {r_post.status_code}"
            r_get = requests.get(
                f"{base}/api/v1/eche-bridge/rooms/{bad_room}/messages",
                headers=_headers(bridge_token),
                timeout=3,
            )
            assert r_get.status_code == 403, f"expected 403 GET for {bad_room}, got {r_get.status_code}"

        # Unknown room returns 404
        r_unk = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-does-not-exist/messages",
            headers=_headers(bridge_token),
            json={"text": "ping"},
            timeout=3,
        )
        assert r_unk.status_code == 404
        assert r_unk.json()["error"] == "not_found"
    finally:
        host.stop()


def test_main_agent_never_chosen_and_disabled_eche_returns_409(tmp_path):
    host, _, bridge_token, _ = _make_world(tmp_path)
    try:
        base = host.base_url()
        # Disable Eche agent and point eche_agent_id at main_agent_id (even if main uses eche provider!)
        host.store.upsert_agent({"id": "a-eche", "name": "Eche", "provider_id": "p-eche", "model": "fake", "enabled": False})
        host.store.upsert_agent({"id": "a-main", "name": "Orca", "provider_id": "p-eche", "model": "fake", "enabled": True})
        host.store.save_settings({"main_agent_id": "a-main", "eche_agent_id": "a-main"})
        before_count = len(host.store.list_agents())

        r = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(bridge_token), timeout=3)
        assert r.status_code == 409
        assert r.json()["error"] == "no_eche_agent"
        # Never creates an agent on read
        assert len(host.store.list_agents()) == before_count
    finally:
        host.stop()


# --- 3. Send, Poll, Idempotency, Rate Limits, Validation -----------------------------


def test_send_poll_self_exclusion_and_messages(tmp_path):
    host, _, bridge_token, calls = _make_world(tmp_path, delay=0.03)
    try:
        base = host.base_url()
        dc_id = "123456789012345678"
        dm_id = "987654321098765432"

        r = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={
                "text": "check latest build status",
                "client_request_id": "req_01-abc",
                "discord_channel_id": dc_id,
                "discord_message_id": dm_id,
            },
            timeout=3,
        )
        assert r.status_code == 202
        sent = r.json()
        assert sent["status"] == "run_started"
        assert sent["room"] == {"id": "r-dev", "name": "Dev Chat"}
        assert sent["agent"] == {"id": "a-eche", "name": "Eche"}
        assert sent["message"]["speaker_id"] == "a-eche"
        assert sent["message"]["role"] == "agent"
        assert sent["run_id"]
        assert sent["after_message_id"] == sent["message"]["id"]

        # Verify Run metadata
        run_obj = host.runs.get(sent["run_id"]) or host._bridge_runs.get(sent["run_id"])
        assert run_obj is not None
        assert run_obj.posted_by == "a-eche"
        assert run_obj.origin == "owner"
        assert run_obj.source == "eche"
        assert run_obj.discord_channel_id == dc_id
        assert run_obj.discord_message_id == dm_id

        # Idempotency replay returns cached response and does not post twice
        r2 = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "check latest build status", "client_request_id": "req_01-abc"},
            timeout=3,
        )
        assert r2.status_code == 202
        assert r2.json() == sent

        # Wait for run completion
        done = _wait_run(host, bridge_token, sent["run_id"])
        assert done["status"] == "completed"
        assert done["finished"] is True
        assert done["cancelled"] is False
        assert done["superseded"] is False
        speakers = {m["speaker_id"] for m in done["messages"]}
        assert speakers == {"a-res", "a-cod"}
        # Eche never replied to itself
        assert "a-eche" not in speakers
        assert "Eche" not in calls

        # Simulate _start_run pruning finished runs from host.runs: polling still works via _bridge_runs
        host.runs.pop(sent["run_id"], None)
        still = requests.get(f"{base}/api/v1/eche-bridge/runs/{sent['run_id']}", headers=_headers(bridge_token), timeout=3)
        assert still.status_code == 200
        assert still.json()["status"] == "completed"

        # Read room messages with after cursor
        hist = requests.get(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages?after={sent['after_message_id']}&limit=10",
            headers=_headers(bridge_token),
            timeout=3,
        )
        assert hist.status_code == 200
        assert len(hist.json()["messages"]) == 2

        # Tool rows omitted by default, included when include_tools=1
        host.store.append_message({
            "id": "m-tool-1", "room_id": "r-dev", "role": "agent", "speaker_id": "a-res",
            "speaker_name": "Researcher", "text": "tool trace", "kind": "tool",
            "run_id": sent["run_id"], "ts": "2026-12-28T15:10:05Z",
        })
        no_tools = requests.get(f"{base}/api/v1/eche-bridge/runs/{sent['run_id']}", headers=_headers(bridge_token), timeout=3)
        assert all(m["kind"] != "tool" for m in no_tools.json()["messages"])
        with_tools = requests.get(
            f"{base}/api/v1/eche-bridge/runs/{sent['run_id']}?include_tools=1",
            headers=_headers(bridge_token),
            timeout=3,
        )
        assert any(m["id"] == "m-tool-1" for m in with_tools.json()["messages"])
    finally:
        host.stop()


def test_sole_member_dm_and_run_false_and_validation(tmp_path):
    host, _, bridge_token, _ = _make_world(tmp_path)
    try:
        base = host.base_url()

        # Sole-member DM -> 200 posted_no_other_members
        dm = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-eche-dm/messages",
            headers=_headers(bridge_token),
            json={"text": "note to self"},
            timeout=3,
        )
        assert dm.status_code == 200
        assert dm.json()["status"] == "posted_no_other_members"
        assert dm.json()["run_id"] == ""

        # run=false -> 200 posted
        posted = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "silent update", "run": False},
            timeout=3,
        )
        assert posted.status_code == 200
        assert posted.json()["status"] == "posted"
        assert posted.json()["run_id"] == ""

        # Empty text -> 400
        assert requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "   "},
            timeout=3,
        ).status_code == 400

        # >4000 chars -> 413
        r_big = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "x" * (MAX_TEXT_CHARS + 1)},
            timeout=3,
        )
        assert r_big.status_code == 413
        assert r_big.json()["error"] == "payload_too_large"

        # Invalid client_request_id -> 400
        assert requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "hi", "client_request_id": "bad id with spaces!"},
            timeout=3,
        ).status_code == 400

        # Malformed JSON -> 400
        r_bad_json = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers={**_headers(bridge_token), "Content-Type": "application/json"},
            data="{not json",
            timeout=3,
        )
        assert r_bad_json.status_code == 400
        assert r_bad_json.json()["error"] == "bad_request"
    finally:
        host.stop()


def test_rate_limits_return_429_with_retry_after(tmp_path):
    host, _, bridge_token, _ = _make_world(tmp_path)
    try:
        base = host.base_url()
        # 6 sends in one room succeed, 7th gets 429
        for i in range(6):
            r = requests.post(
                f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
                headers=_headers(bridge_token),
                json={"text": f"msg {i}", "run": False},
                timeout=3,
            )
            assert r.status_code == 200
        r7 = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "msg 6", "run": False},
            timeout=3,
        )
        assert r7.status_code == 429
        body = r7.json()
        assert body["error"] == "rate_limited"
        assert isinstance(body["retry_after_s"], int) and body["retry_after_s"] >= 1
    finally:
        host.stop()


def test_audit_records_without_secrets_or_message_text(tmp_path):
    host, relay_key, bridge_token, _ = _make_world(tmp_path)
    try:
        base = host.base_url()
        secret_text = "ULTRA_PRIVATE_BRIDGE_MESSAGE_9911"
        requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(bridge_token), timeout=3)
        sent = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-alpha/messages",
            headers=_headers(bridge_token),
            json={"text": secret_text},
            timeout=3,
        ).json()
        _wait_run(host, bridge_token, sent["run_id"])
        requests.get(f"{base}/api/v1/eche-bridge/rooms/r-alpha/messages", headers=_headers(bridge_token), timeout=3)

        raw_audit = audit_path().read_text(encoding="utf-8")
        events = [json.loads(line)["event"] for line in raw_audit.splitlines() if line.strip()]
        for expected_event in ("eche_bridge_rooms", "eche_bridge_send", "eche_bridge_run", "eche_bridge_messages"):
            assert expected_event in events
        assert secret_text not in raw_audit
        assert bridge_token not in raw_audit
        assert relay_key not in raw_audit
        assert "999888777666555444" not in raw_audit
    finally:
        host.stop()


# --- 4. Launcher & Env Injection -----------------------------------------------------


def test_child_env_bridge_url_validation(tmp_path):
    pointer = tmp_path / "pointer"
    # Valid loopback URL included
    env = eche_process._child_env(tmp_path, pointer, bridge_url="http://127.0.0.1:43210")
    assert env[BRIDGE_URL_ENV] == "http://127.0.0.1:43210"
    # No token or relay key in env
    assert not any("TOKEN" in k.upper() or "SECRET" in k.upper() for k in env)

    # Non-loopback / invalid URLs are omitted (fail-closed)
    for bad in (
        "",
        "http://0.0.0.0:8080",
        "http://localhost:8080",
        "https://127.0.0.1:8080",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:8080/api",
        "http://192.168.1.5:8080",
    ):
        assert validate_bridge_url(bad) == ""
        env_bad = eche_process._child_env(tmp_path, pointer, bridge_url=bad)
        assert BRIDGE_URL_ENV not in env_bad


def _load_launcher(monkeypatch, relay_key: str):
    monkeypatch.setattr(sys, "stdin", io.StringIO(relay_key + "\n"))
    path = Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "runtime" / "waerhouse_eche_launcher.py"
    spec = importlib.util.spec_from_file_location("waerhouse_eche_launcher_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_launcher_pops_env_derives_token_and_tolerates_import_error(monkeypatch):
    relay_key = secrets.token_hex(32)
    expected_token = derive_bridge_token(relay_key)
    launcher = _load_launcher(monkeypatch, relay_key)
    captured = {}

    fake_core = ModuleType("core")
    fake_wb = ModuleType("core.waerhouse_bridge")
    fake_wb.configure = lambda *, base_url, token: captured.update({"base_url": base_url, "token": token})
    fake_core.waerhouse_bridge = fake_wb

    monkeypatch.setitem(sys.modules, "core", fake_core)
    monkeypatch.setitem(sys.modules, "core.waerhouse_bridge", fake_wb)
    monkeypatch.setenv(BRIDGE_URL_ENV, "http://127.0.0.1:51234")

    ok = launcher._configure_waerhouse_bridge(relay_key)
    assert ok is True
    assert BRIDGE_URL_ENV not in os.environ
    assert captured == {"base_url": "http://127.0.0.1:51234", "token": expected_token}

    # ImportError tolerated cleanly (older Eche checkout)
    monkeypatch.setitem(sys.modules, "core.waerhouse_bridge", None)
    monkeypatch.setenv(BRIDGE_URL_ENV, "http://127.0.0.1:51234")
    assert launcher._configure_waerhouse_bridge(relay_key) is False
    assert BRIDGE_URL_ENV not in os.environ


# --- 5. Mock Self-Test Parity Against Real Host --------------------------------------


def test_mock_self_test_semantics_match_real_host(tmp_path):
    """Run the exact 7-step flow from mock_waerhouse_bridge.py:_self_test() against real Host."""
    host, relay_key, bridge_token, _ = _make_world(tmp_path, delay=0.02)
    try:
        base = host.base_url()
        # 1. Raw relay key rejected
        assert requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(relay_key), timeout=3).status_code == 401
        # 2. Scope enforced
        assert requests.get(f"{base}/api/v1/settings", headers=_headers(bridge_token), timeout=3).status_code == 403
        # 3. List rooms (3 eligible rooms, Eche DM last)
        r = requests.get(f"{base}/api/v1/eche-bridge/rooms", headers=_headers(bridge_token), timeout=3)
        assert r.status_code == 200
        rooms = r.json()["rooms"]
        assert len(rooms) == 3 and rooms[-1]["is_eche_dm"] is True
        # 4. Hero DM forbidden
        assert requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-hero/messages",
            headers=_headers(bridge_token),
            json={"text": "hi"},
            timeout=3,
        ).status_code == 403
        # 5. Send + idempotency + poll
        r1 = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "check status", "client_request_id": "req-1"},
            timeout=3,
        )
        assert r1.status_code == 202
        sent = r1.json()
        assert sent["status"] == "run_started" and sent["run_id"]
        r2 = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages",
            headers=_headers(bridge_token),
            json={"text": "check status", "client_request_id": "req-1"},
            timeout=3,
        )
        assert r2.status_code == 202 and r2.json()["run_id"] == sent["run_id"]
        run = _wait_run(host, bridge_token, sent["run_id"])
        assert run["status"] == "completed" and len(run["messages"]) == 2
        # 6. Sole-member DM
        dm = requests.post(
            f"{base}/api/v1/eche-bridge/rooms/r-eche-dm/messages",
            headers=_headers(bridge_token),
            json={"text": "note to self"},
            timeout=3,
        )
        assert dm.status_code == 200 and dm.json()["status"] == "posted_no_other_members"
        # 7. Read messages after cursor
        hist = requests.get(
            f"{base}/api/v1/eche-bridge/rooms/r-dev/messages?after={sent['after_message_id']}",
            headers=_headers(bridge_token),
            timeout=3,
        )
        assert hist.status_code == 200 and len(hist.json()["messages"]) == 2
    finally:
        host.stop()


def test_run_in_ineligible_room_returns_404(tmp_path):
    host, _, bridge_token, _ = _make_world(tmp_path)
    try:
        from waerhouse.rooms import Run

        run = Run(id="run-private-1", room_id="r-no-eche")
        run.finished.set()
        host.runs[run.id] = run
        r = requests.get(
            f"{host.base_url()}/api/v1/eche-bridge/runs/{run.id}",
            headers=_headers(bridge_token),
            timeout=3,
        )
        assert r.status_code == 404
        assert r.json()["error"] == "not_found"
    finally:
        host.stop()


def test_global_rate_limit_enforced():
    now = [100.0]
    lim = BridgeRateLimiter(clock=lambda: now[0])
    # 5 sends in each of 3 rooms = 15 global sends
    for room in ("r1", "r2", "r3"):
        for _ in range(5):
            ok, _ = lim.check_send(room)
            assert ok is True
    # 16th send in a 4th room hits global limit
    ok, retry = lim.check_send("r4")
    assert ok is False and retry >= 1
    # Advancing clock past 60s resets window
    now[0] += 61.0
    ok2, _ = lim.check_send("r4")
    assert ok2 is True


def test_eche_process_passes_bridge_url_to_child_env(tmp_path, monkeypatch):
    captured_env = {}

    class _Lock:
        def __init__(self, path):
            pass
        def acquire(self):
            return True
        def release(self):
            pass

    class _Job:
        def assign(self, proc):
            pass
        def close(self):
            pass

    class _Proc:
        pid = 12345
        def __init__(self):
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"")
        def poll(self):
            return 0

    def fake_popen(argv, **kwargs):
        captured_env.update(kwargs.get("env") or {})
        return _Proc()

    monkeypatch.setattr(eche_process, "active_backend", lambda home: tmp_path)
    monkeypatch.setattr(eche_process, "active_python", lambda home: tmp_path / "python")
    monkeypatch.setattr(eche_process, "child_may_not_touch", lambda backend: None)

    proc = eche_process.EcheProcess(
        tmp_path,
        popen=fake_popen,
        job_factory=_Job,
        lock_factory=_Lock,
        bridge_url=lambda: "http://127.0.0.1:45678",
    )
    proc.start()
    try:
        assert captured_env.get(BRIDGE_URL_ENV) == "http://127.0.0.1:45678"
    finally:
        proc.stop()
