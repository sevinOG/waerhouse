"""Phone-control model list and chat completions on the Mobile server."""

from __future__ import annotations

import asyncio
import json
import socket

import aiohttp
import pytest

from waerhouse.mobile.runtime import MobileRuntime
from waerhouse.providers.base import Turn, ToolCall
from tests.test_mobile import Box, _json, _on, _seed, _session


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class FakeProvider:
    def __init__(self):
        self.calls = []

    def list_models(self):
        return ["grok-4"]

    def chat(self, messages, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model: str = "",
             timeout=None, stream: bool = False, total_timeout=None):
        self.calls.append({
            "messages": messages,
            "tools": tools,
            "model": model,
            "temperature": temperature,
        })
        return Turn(
            text="",
            tool_calls=[ToolCall(id="call_1", name="tap", arguments={"index": 3})],
            finish_reason="tool_calls",
        )


class PhoneHost(Box):
    def __init__(self, home):
        super().__init__(home)
        self.session = None
        self.secrets = _Secrets()
        self.provider = FakeProvider()
        self.provider_factory = lambda row, key, session: self.provider

    def agent_model_list(self, provider_id: str, agent_id: str = "", typed_key: str = "") -> dict:
        if self.store.get_provider(provider_id) is None:
            raise KeyError(provider_id)
        return {"models": ["grok-4"], "error": ""}


class _Secrets:
    def get_key(self, provider_id: str) -> str:
        return "stored-key-not-returned"

    def has_key(self, provider_id: str) -> bool:
        return True


@pytest.fixture
def phone_control_server(tmp_path):
    host = PhoneHost(tmp_path / "home")
    _seed(host)
    host.store.upsert_provider({
        "id": "xai",
        "name": "xAI",
        "kind": "xai",
        "default_model": "grok-4",
    })
    host.store.upsert_agent({
        "id": "ada",
        "name": "Ada",
        "model": "grok-4",
        "provider_id": "xai",
        "enabled": True,
        "toolsets_v": 1,
        "gen_v": 1,
        "gen": {},
    })
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], ping_interval=20)
    snap = runtime.apply(_on(port))
    assert snap["running"], snap["status"]
    try:
        yield host, runtime, port
    finally:
        runtime.stop()


def _run(coro):
    return asyncio.run(coro)


def test_phone_control_requires_a_pairing_token(phone_control_server):
    _host, runtime, port = phone_control_server
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with _session() as session:
            denied = await _json(session, "GET", base + "/api/v1/phone-control/models", expect=401)
            assert denied["error"] == "unauthorized"
            denied_chat = await _json(
                session, "POST", base + "/api/v1/phone-control/chat",
                body={"model": "xai/grok-4", "messages": [{"role": "user", "content": "hi"}]},
                expect=401,
            )
            assert denied_chat["error"] == "unauthorized"

    _run(go())
    assert runtime.running


def test_phone_control_lists_models_and_runs_chat_without_returning_keys(phone_control_server):
    host, runtime, port = phone_control_server
    base = f"http://127.0.0.1:{port}"
    code = runtime.snapshot()["code"]

    async def go():
        async with _session() as session:
            paired = await _json(session, "POST", base + "/api/v1/pair",
                                 body={"code": code, "device_name": "Phone"})
            token = paired["token"]
            catalog = await _json(session, "GET", base + "/api/v1/phone-control/models", token=token)
            ids = [row["id"] for row in catalog["data"]]
            assert "xai/grok-4" in ids
            dumped = json.dumps(catalog)
            assert "stored-key-not-returned" not in dumped
            reply = await _json(
                session, "POST", base + "/api/v1/phone-control/chat", token=token,
                body={
                    "model": "xai/grok-4",
                    "messages": [{"role": "user", "content": "tap the button"}],
                    "tools": [{"type": "function", "function": {"name": "tap"}}],
                    "temperature": 0.2,
                },
            )
            choice = reply["choices"][0]["message"]
            assert choice["tool_calls"][0]["function"]["name"] == "tap"
            assert host.provider.calls[0]["model"] == "grok-4"
            assert host.provider.calls[0]["tools"]
            missing = await _json(
                session, "POST", base + "/api/v1/phone-control/chat", token=token,
                body={"messages": [{"role": "user", "content": "hi"}]},
                expect=400,
            )
            assert missing["error"] == "bad_request"

    _run(go())
