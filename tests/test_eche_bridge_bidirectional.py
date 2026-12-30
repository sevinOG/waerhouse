"""Regression tests for bidirectional Eche <-> Waerhouse bridge (Items 1 & 3)."""

from __future__ import annotations

import json
import threading
from datetime import date
import time
import urllib.error
import urllib.request

import pytest

from waerhouse.agents import agent_from_dict
from waerhouse.eche.bridge_api import (
    DiscordOutboxBridge,
    derive_bridge_token,
)
from waerhouse.eche.discord_tools import tool_discord_channels, tool_discord_post
from waerhouse.host.server import Host
from waerhouse.profile import Profile, save_profile
from waerhouse.safety.audit import set_home
from waerhouse.safety.checker import AllowChecker
from waerhouse.providers.base import Turn
from waerhouse.rooms import Run, allowed_tool_names
from waerhouse.eche.discord_tools import install_discord_bridge_tools


RELAY_KEY = "b" * 64


def _http_json(url: str, *, method: str = "GET", token: str = "", body: dict | None = None) -> tuple[int, dict]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return exc.code, parsed


class _FakeProc:
    def poll(self):
        return None


class _RecordingProvider:
    def __init__(self, label: str, seen: list[tuple[str, str]]):
        self.label = label
        self.seen = seen

    def chat(self, messages=None, **kwargs):
        self.seen.append((self.label, str(messages[-1].get("content") or "") if messages else ""))
        return Turn(text=f"reply from {self.label}")

    def list_models(self):
        return ["fake-model"]

    def test_connection(self):
        return True, "ok"


def _make_host_with_eche(tmp_path):
    save_profile(tmp_path, Profile("Owner", date(1990, 1, 1)))
    set_home(tmp_path)
    host = Host(tmp_path, checker=AllowChecker())
    host.store.save_settings({
        **host.store.settings(),
        "onboarded": True,
        "eche_agent_id": "a-eche",
    })
    host.store.upsert_provider({"id": "p-eche", "name": "Eche", "kind": "eche", "base_url": ""})
    host.store.upsert_provider({"id": "p-xai", "name": "xAI", "kind": "xai", "base_url": "https://api.x.ai/v1"})
    host.store.upsert_agent({
        "id": "a-eche",
        "name": "Eche",
        "provider_id": "p-eche",
        "model": "eche",
        "reply_mode": "always",
        "enabled": True,
        "avatar_color": "#38BDF8",
    })
    host.store.upsert_agent({
        "id": "a-muse",
        "name": "Super Muse",
        "provider_id": "p-xai",
        "model": "grok-4",
        "reply_mode": "auto",
        "enabled": True,
        "avatar_color": "#A78BFA",
    })
    host.store.upsert_agent({
        "id": "a-nova",
        "name": "Nova",
        "provider_id": "p-xai",
        "model": "grok-4",
        "reply_mode": "auto",
        "enabled": True,
        "avatar_color": "#34D399",
    })
    host.eche.proc = _FakeProc()
    host.eche.key = RELAY_KEY
    host.start(port=0)
    return host, derive_bridge_token(RELAY_KEY)


def _wait_for(pred, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


# ---------------------------------------------------------------------------
# Item 1: Bridge post wakes room agents in every reply mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("default_reply,text,expected_speakers", [
    ("first", "hey from discord", ["a-muse"]),
    ("all", "hey everyone", ["a-muse", "a-nova"]),
    ("collab", "let us brainstorm", ["a-muse", "a-nova"]),
    ("none", "just a quiet note", []),
    ("none", "@Nova can you check this?", ["a-nova"]),
    ("a-nova", "hey default target", ["a-nova"]),
    ("a-eche", "fallback when eche is default", ["a-muse"]),
])
def test_bridge_post_wakes_other_agents_in_all_reply_modes(tmp_path, default_reply, text, expected_speakers):
    """Eche (reply_mode='always', first in member_ids) must never swallow hop-0 selection."""
    host, token = _make_host_with_eche(tmp_path)
    try:
        room = {
            "id": "r-test",
            "name": "Testing",
            "kind": "group",
            "member_ids": ["a-eche", "a-muse", "a-nova"],
            "default_reply": default_reply,
            "max_hops": 1,
        }
        host.store.upsert_room(room)

        seen: list[tuple[str, str]] = []
        host.engine._provider = lambda agent: _RecordingProvider(agent.id, seen)

        code, body = _http_json(
            f"{host.base_url()}/api/v1/eche-bridge/rooms/r-test/messages",
            method="POST",
            token=token,
            body={"text": text, "run": True},
        )
        assert code == 202
        run_id = body["run_id"]
        assert run_id

        assert _wait_for(lambda: host.runs.get(run_id) is None or host.runs[run_id].finished.is_set())
        # Verify Eche never answered its own post on hop 0
        speakers = [label for label, _ in seen]
        if default_reply == "collab":
            assert "a-eche" not in speakers[:len(expected_speakers)]
            assert set(speakers[:len(expected_speakers)]) == set(expected_speakers)
        else:
            assert "a-eche" not in speakers
            assert set(speakers) == set(expected_speakers)
        if expected_speakers:
            code2, run_data = _http_json(
                f"{host.base_url()}/api/v1/eche-bridge/runs/{run_id}",
                token=token,
            )
            assert code2 == 200
            assert run_data["status"] == "completed"
            reply_speakers = [m["speaker_id"] for m in run_data["messages"]]
            assert set(expected_speakers).issubset(set(reply_speakers))
    finally:
        host.stop()


def test_owner_eche_bridge_post_hop0_is_not_from_bot(tmp_path):
    """Owner-originated Eche bridge posts treat hop 0 as an owner prompt (from_bot=False)."""
    host, token = _make_host_with_eche(tmp_path)
    try:
        room = {
            "id": "r-first",
            "name": "Testing",
            "kind": "group",
            "member_ids": ["a-eche", "a-muse"],
            "default_reply": "first",
            "max_hops": 1,
        }
        host.store.upsert_room(room)

        captured_trigs = []
        orig_trigger = host.engine._trigger_or_skip

        def spy_trigger(*args, **kwargs):
            trig = orig_trigger(*args, **kwargs)
            if trig is not None:
                captured_trigs.append((kwargs.get("hop"), trig))
            return trig

        host.engine._trigger_or_skip = spy_trigger
        host.engine._provider = lambda agent: _RecordingProvider(agent.id, [])

        code, body = _http_json(
            f"{host.base_url()}/api/v1/eche-bridge/rooms/r-first/messages",
            method="POST",
            token=token,
            body={"text": "hey", "run": True},
        )
        assert code == 202
        run_id = body["run_id"]
        assert _wait_for(lambda: host.runs.get(run_id) is None or host.runs[run_id].finished.is_set())
        assert captured_trigs
        hop0_trig = captured_trigs[0][1]
        assert hop0_trig.from_bot is False
    finally:
        host.stop()


# ---------------------------------------------------------------------------
# Item 3: Reverse direction (Waerhouse agent -> Discord via bridge outbox)
# ---------------------------------------------------------------------------

def test_discord_bridge_endpoints_require_eche_bridge_token(tmp_path):
    host, token = _make_host_with_eche(tmp_path)
    try:
        for method, path, body in [
            ("PUT", "/api/v1/eche-bridge/discord/catalog", {"guilds": []}),
            ("GET", "/api/v1/eche-bridge/discord/outbox", None),
            ("POST", "/api/v1/eche-bridge/discord/outbox/dp_1/ack", {"status": "sent"}),
        ]:
            code, _ = _http_json(f"{host.base_url()}{path}", method=method, body=body)
            assert code == 401
            code_host, _ = _http_json(f"{host.base_url()}{path}", method=method, token=host.token, body=body)
            assert code_host == 403
        # Valid bridge token succeeds on catalog and outbox
        code, res = _http_json(
            f"{host.base_url()}/api/v1/eche-bridge/discord/catalog",
            method="PUT",
            token=token,
            body={"guilds": []},
        )
        assert code == 200 and res["ok"] is True
        code2, out = _http_json(
            f"{host.base_url()}/api/v1/eche-bridge/discord/outbox",
            method="GET",
            token=token,
        )
        assert code2 == 200 and out == {"items": []}
    finally:
        host.stop()


def test_discord_tools_roundtrip_and_safety_and_rate_limit(tmp_path):
    install_discord_bridge_tools()
    host, token = _make_host_with_eche(tmp_path)
    try:
        # Before catalog sync: fail closed, engine does not offer discord tools
        muse = agent_from_dict(host.store.get_agent("a-muse"))
        eche = agent_from_dict(host.store.get_agent("a-eche"))
        assert host.engine._discord_bridge_ready(muse) is False
        assert "discord_post" not in allowed_tool_names(muse, discord_bridge=False)

        ctx = {
            "discord_bridge": host._discord_bridge,
            "agent_id": "a-muse",
            "agent_name": "Super Muse",
            "room_id": "r-test",
            "room_name": "Testing",
            "discord_post_timeout_s": 3.0,
        }
        empty_res = tool_discord_channels(ctx, {})
        assert empty_res.status == "empty"

        # Eche syncs eligible guild/channel catalog
        code, cat_res = _http_json(
            f"{host.base_url()}/api/v1/eche-bridge/discord/catalog",
            method="PUT",
            token=token,
            body={
                "guilds": [
                    {
                        "id": "900000000000000001",
                        "name": "Home Server",
                        "channels": [
                            {"id": "800000000000000010", "name": "general", "category": "Chat"},
                            {"id": "800000000000000011", "name": "dev-notes", "category": "Work"},
                        ],
                    }
                ]
            },
        )
        assert code == 200 and cat_res["channel_count"] == 2
        assert host.engine._discord_bridge_ready(muse) is True
        assert host.engine._discord_bridge_ready(eche) is False  # Eche itself never gets reverse tools
        assert "discord_channels" in allowed_tool_names(muse, discord_bridge=True)
        assert "discord_post" in allowed_tool_names(muse, discord_bridge=True)

        # Listing channels works
        ch_res = tool_discord_channels(ctx, {})
        assert ch_res.status == "ok" and "#general" in ch_res.text and "800000000000000010" in ch_res.text

        # Attachments/images rejected
        att_res = tool_discord_post(ctx, {"channel_id": "800000000000000010", "text": "hi", "image": "pic.png"})
        assert att_res.declined is True and att_res.status == "not_allowed"

        # Unknown channel rejected (fail closed)
        bad_ch = tool_discord_post(ctx, {"channel_id": "800000000000009999", "text": "hi"})
        assert bad_ch.status == "needs_channel"

        # Simulate Eche polling and acking in background thread
        def fake_eche_worker(ack_status: str, detail: str = ""):
            for _ in range(50):
                c, data = _http_json(f"{host.base_url()}/api/v1/eche-bridge/discord/outbox", token=token)
                if c == 200 and data["items"]:
                    item = data["items"][0]
                    _http_json(
                        f"{host.base_url()}/api/v1/eche-bridge/discord/outbox/{item['id']}/ack",
                        method="POST",
                        token=token,
                        body={"status": ack_status, "detail": detail, "discord_message_id": "700000000000000001"},
                    )
                    return
                time.sleep(0.02)

        # 1) Sent
        t = threading.Thread(target=fake_eche_worker, args=("sent",), daemon=True)
        t.start()
        sent = tool_discord_post(ctx, {"channel": "general", "text": "Hello from Super Muse!"})
        t.join(timeout=3)
        assert sent.status == "sent" and "#general" in sent.text

        # 2) Blocked by Eche safety filter
        t2 = threading.Thread(target=fake_eche_worker, args=("blocked", "safety"), daemon=True)
        t2.start()
        blocked = tool_discord_post(ctx, {"channel_id": "800000000000000010", "text": "blocked text"})
        t2.join(timeout=3)
        assert blocked.status == "blocked" and blocked.declined is True

        # 3) Denied by Eche allowlist
        t3 = threading.Thread(target=fake_eche_worker, args=("denied", "not allowed"), daemon=True)
        t3.start()
        denied = tool_discord_post(ctx, {"channel_id": "800000000000000011", "text": "hi"})
        t3.join(timeout=3)
        assert denied.status == "denied" and denied.declined is True

        # 4) 4th post succeeds, 5th post hits per-agent rate limit (4/60s)
        t4 = threading.Thread(target=fake_eche_worker, args=("sent",), daemon=True)
        t4.start()
        r4 = tool_discord_post(ctx, {"channel_id": "800000000000000011", "text": "post 4"})
        t4.join(timeout=3)
        assert r4.status == "sent"

        r5 = tool_discord_post(ctx, {"channel_id": "800000000000000011", "text": "post 5"})
        assert r5.status == "rate_limited"
    finally:
        host.stop()
