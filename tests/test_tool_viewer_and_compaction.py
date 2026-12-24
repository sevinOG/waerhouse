"""Tool-call viewer API and the context summarizer keeping tool work and the latest request."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from waerhouse import context_compact as cc
from waerhouse import tool_trace
from waerhouse.host.server import EventBus
from waerhouse.mobile.runtime import MobileRuntime
from waerhouse.store import Store


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class Box:
    def __init__(self, home: Path):
        self.store = Store(home)
        self.bus = EventBus()
        self.engine = SimpleNamespace(reply_listener=None)
        self.calls: list = []


@pytest.fixture
def phone(tmp_path):
    host = Box(tmp_path / "home")
    host.store.upsert_agent({"id": "ada", "name": "Ada", "model": "m", "enabled": True})
    host.store.upsert_room({"id": "room1", "name": "Main", "kind": "dm", "member_ids": ["ada"]})
    host.store.append_message({
        "id": "u1", "room_id": "room1", "role": "user", "speaker_id": "user", "speaker_name": "You",
        "text": "why is the pane blank?", "kind": "chat", "ts": "2026-12-21T07:57:38Z",
    })
    host.store.append_message({
        "id": "t1", "room_id": "room1", "role": "system", "speaker_id": "ada", "speaker_name": "Ada",
        "text": "used 3 tools", "kind": "tool", "run_id": "run-a", "ts": "2026-12-21T08:23:20Z",
    })
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], ping_interval=20)
    snap = runtime.apply({"mobile_enabled": True, "mobile_port": port, "mobile_allow_loopback": True,
                          "mobile_tls_cert": "", "mobile_tls_key": ""})
    assert snap["running"], snap["status"]
    try:
        yield host, runtime, port
    finally:
        runtime.stop()


async def _get(session, url, token="", expect=200):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with session.get(url, headers=headers) as resp:
        data = json.loads((await resp.read()).decode() or "null")
        assert resp.status == expect, (resp.status, data)
        return data


def test_tool_viewer_endpoints(phone):
    host, runtime, port = phone
    home = Path(host.store.home)
    for i, (name, status) in enumerate([("files_list", "ok"), ("files_read", "ok"), ("grep", "error")]):
        tool_trace.record_call(home, room_id="room1", run_id="run-a", agent_id="ada", agent_name="Ada",
                               call_id=f"c{i}", name=name, arguments={"path": f"f{i}.js"},
                               result=f"result {i} " + "x" * 900, status=status, duration_ms=5 + i)
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as session:
            await _get(session, base + "/api/v1/chats/room1/tools/run-a", expect=401)
            code = runtime.snapshot()["code"]
            async with session.post(base + "/api/v1/pair", json={"code": code, "device_name": "Phone"}) as resp:
                token = (await resp.json())["token"]
            page = await _get(session, base + "/api/v1/chats/room1/messages", token)
            used = next(m for m in page["messages"] if m["id"] == "t1")
            assert used["tools"] == {"run_id": "run-a", "count": 3, "agent_id": "ada"}
            assert "tools" not in next(m for m in page["messages"] if m["id"] == "u1")
            runs = await _get(session, base + "/api/v1/chats/room1/tools", token)
            assert runs["latest_run_id"] == "run-a" and runs["runs"][0]["count"] == 3
            data = await _get(session, base + "/api/v1/chats/room1/tools/run-a", token)
            assert data["count"] == 3 and data["errors"] == 1 and data["source"] == "trace"
            assert [c["name"] for c in data["calls"]] == ["files_list", "files_read", "grep"]
            assert [c["n"] for c in data["calls"]] == [1, 2, 3]
            assert json.loads(data["calls"][0]["arguments"]) == {"path": "f0.js"}
            assert data["calls"][2]["status"] == "error"
            assert data["calls"][0]["ts"].endswith("Z") and data["calls"][1]["duration_ms"] == 6
            latest = await _get(session, base + "/api/v1/chats/room1/tools/latest", token)
            assert latest["run_id"] == "run-a" and latest["count"] == 3
            await _get(session, base + "/api/v1/chats/nope/tools", token, expect=404)

    asyncio.run(go())


def test_tool_viewer_falls_back_to_audit_for_older_runs(phone):
    host, runtime, port = phone
    home = Path(host.store.home)
    logs = home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = [
        {"ts": "2026-12-21T08:24:22Z", "event": "tool_call", "room_id": "room1", "run_id": "old-run",
         "agent_name": "Ada", "tool": "waerhouse_files_list", "status": "ok"},
        {"ts": "2026-12-21T08:24:36Z", "event": "tool_call", "room_id": "room1", "run_id": "old-run",
         "agent_name": "Ada", "tool": "waerhouse_grep", "status": "ok"},
    ]
    (logs / "audit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    calls = tool_trace.audit_calls_for_run(home, "room1", "old-run")
    assert [c["name"] for c in calls] == ["waerhouse_files_list", "waerhouse_grep"]
    assert calls[0]["details_saved"] is False


def test_trace_redacts_and_caps(tmp_path):
    big = "y" * 20000
    row = tool_trace.record_call(tmp_path, room_id="r", run_id="x", name="shell",
                                 arguments={"command": "echo hi", "api_key": "abc"}, result=big)
    assert row["result_truncated"] is True and len(row["result"]) == tool_trace.RESULT_CAP
    digest = tool_trace.findings_digest(tmp_path, "r")
    assert "shell" in digest and len(digest) < 3200
    assert tool_trace.record_call(tmp_path, room_id="../etc", run_id="x") is None


# --- summarizer ---------------------------------------------------------------------------------------------

REQUEST = "Could you try and figure out why the chat pane in the eche tab doesnt display anything in the apk"
CLOSING = ("You cannot call any more tools for this reply. Do not write a tool call. Using only what the tool "
           "results above show, answer the user now in plain words.")


def _tool_turn(rounds=20, size=3500, closing=False, history=True):
    msgs = [{"role": "system", "content": "System prompt. " * 200}]
    if history:
        msgs += [{"role": "user", "content": "hey"}, {"role": "assistant", "content": "Hi!"}]
    msgs.append({"role": "user", "content": REQUEST})
    for i in range(rounds):
        cid = f"c{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": "waerhouse_files_read", "arguments": json.dumps({"path": f"mobile_web/js/f{i}.js"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"FINDING_{i} " + "x" * size})
    if closing:
        msgs.append({"role": "user", "content": CLOSING})
    return msgs


def _fits(limit):
    return lambda msgs: cc.estimate_messages(msgs, max_tokens=1024) < limit


def _all_text(msgs):
    parts = []
    for m in msgs:
        parts.append(cc.message_text(m))
    return "\n".join(parts)


@pytest.mark.parametrize("closing", [False, True])
def test_tool_turn_compaction_keeps_request_and_findings(closing):
    msgs = _tool_turn(closing=closing)
    fits = _fits(11468)
    assert not fits(msgs)
    seen = []

    def summarize(excerpt):
        seen.append(excerpt)
        return "Earlier: greetings."

    out = cc.shrink_messages(msgs, fits=fits, summarize=summarize)
    assert fits(out)
    text = _all_text(out)
    assert REQUEST in text, "the latest user request must stay"
    if closing:
        assert CLOSING in text
    assert "FINDING_19" in text, "the newest tool result must stay"
    # Every earlier round is still represented, by its own (shortened) result or by the digest.
    missing = [i for i in range(19) if f"FINDING_{i}" not in text]
    assert not missing, missing
    calls = json.dumps([m.get("tool_calls") for m in out if m.get("tool_calls")])
    assert "mobile_web/js/f3.js" in calls or "mobile_web/js/f3.js" in text


def test_closing_nudge_no_longer_drops_the_turn():
    # Before the fix the closing nudge counted as the latest user turn, so the request and all
    # 20 tool rounds were folded into one summary and only the nudge stayed.
    msgs = _tool_turn(closing=True)
    out = cc.shrink_messages(msgs, fits=_fits(11468), summarize=lambda ex: "summary")
    roles = [m.get("role") for m in out]
    assert roles.count("tool") >= 1
    assert out[-1]["role"] == "user" and out[-1]["content"] == CLOSING


def test_excerpt_keeps_start_and_newest_lines():
    rows = [{"speaker_name": "You", "text": "START_REQUEST"}]
    rows += [{"speaker_name": "tool", "text": f"line {i} " + "z" * 100} for i in range(200)]
    rows.append({"speaker_name": "tool", "text": "NEWEST_FINDING"})
    text = cc._excerpt("", rows, 3000)
    assert len(text) <= 3000
    assert "START_REQUEST" in text and "NEWEST_FINDING" in text
