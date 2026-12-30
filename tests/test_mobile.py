"""The phone server: pairing, the Tailscale bind guard, REST, streamed deltas, and the desktop send path.

Nothing here calls a real model or reads a real key. The host is a fake that records
Host.post_message, which is the method the desktop composer ends in.
"""

from __future__ import annotations

import asyncio
import os
import base64
import inspect
import json
import logging
import socket
import stat
import threading
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from waerhouse import attachments as attachment_rules
from waerhouse.host.server import EventBus, Handler, Host
from waerhouse.profile import Profile, save_profile
from waerhouse.mobile.auth import InvalidCode, PairingStore, RateLimited
from waerhouse.mobile.bind import BindError, choose_addresses, pair_url
from waerhouse.mobile.runtime import MobileRuntime
from waerhouse.store import Store


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class _Clock:
    def __init__(self):
        self.now = 1_700_000_000.0

    def __call__(self):
        return self.now


class Box:
    """Enough of a host for the phone server. post_message is the desktop send path."""

    def __init__(self, home: Path):
        self.store = Store(home)
        self.bus = EventBus()
        self.engine = SimpleNamespace(reply_listener=None)
        self.calls: list = []
        self._n = 0
        self._drop_room_workspace = Host._drop_room_workspace.__get__(self, Box)
        self._workspace_claimed = Host._workspace_claimed.__get__(self, Box)

    def remove_room(self, room_id: str) -> None:
        """The desktop Delete button ends in Host.remove_room. Record it, then run that method."""
        self.calls.append(("remove_room", room_id))
        Host.remove_room(self, room_id)

    def post_message(self, room_id, text, images=None, **kwargs):
        self.calls.append(("post", room_id, text, images, kwargs))
        self._n += 1
        msg = {
            "id": f"sent{self._n}",
            "room_id": room_id,
            "role": "user",
            "speaker_id": "user",
            "speaker_name": "You",
            "text": text,
            "kind": "chat",
            "ts": "2026-12-15T00:00:00Z",
        }
        self.store.append_message(msg)
        self.bus.publish({"type": "message", "room_id": room_id, "message": msg})
        return {"message": msg, "run_id": "run1"}

    def cancel(self, room_id, run_id=""):
        self.calls.append(("cancel", room_id, run_id))
        return 1


def _seed(host: Box) -> None:
    host.store.upsert_agent({
        "id": "ada",
        "name": "Ada",
        "model": "grok-4",
        "enabled": True,
        "toolsets_v": 1,
        "gen_v": 1,
        "gen": {},
    })
    host.store.upsert_room({"id": "room1", "name": "Lab", "kind": "dm", "member_ids": ["ada"]})
    host.store.upsert_room({"id": "room2", "name": "Other", "kind": "group", "member_ids": ["ada"]})
    for i, text in enumerate(("one", "two", "three"), start=1):
        host.store.append_message({
            "id": f"m{i}",
            "room_id": "room1",
            "role": "user" if i < 3 else "agent",
            "speaker_id": "user" if i < 3 else "ada",
            "speaker_name": "You" if i < 3 else "Ada",
            "text": text,
            "kind": "chat",
            "ts": f"2026-12-15T00:00:0{i}Z",
        })
    media_id = host.store.save_media(b"PNGDATA", "image/png", name="pic.png")
    host.store.append_message({
        "id": "m4",
        "room_id": "room1",
        "role": "user",
        "speaker_id": "user",
        "speaker_name": "You",
        "text": "picture",
        "kind": "chat",
        "media_id": media_id,
        "ts": "2026-12-15T00:00:04Z",
    })
    host.media_id = media_id
    avatar = Path(host.store.home) / "avatars"
    avatar.mkdir(parents=True, exist_ok=True)
    (avatar / "ada.png").write_bytes(b"\x89PNG\r\n")


def _on(port: int, **extra) -> dict:
    fields = {
        "mobile_enabled": True,
        "mobile_port": port,
        "mobile_allow_loopback": True,
        "mobile_tls_cert": "",
        "mobile_tls_key": "",
    }
    fields.update(extra)
    return fields


@pytest.fixture
def phone(tmp_path):
    host = Box(tmp_path / "home")
    _seed(host)
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], ping_interval=20)
    snap = runtime.apply(_on(port))
    assert snap["running"], snap["status"]
    try:
        yield host, runtime, port
    finally:
        runtime.stop()


def _session():
    return aiohttp.ClientSession(trust_env=False)


async def _json(session, method, url, *, token="", body=None, expect=200):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with session.request(method, url, headers=headers, json=body) as resp:
        raw = await resp.read()
        try:
            data = json.loads(raw.decode() or "null")
        except ValueError:
            data = raw
        assert resp.status == expect, (resp.status, data)
        return data


def _run(coro):
    return asyncio.run(coro)


# --- bind guard -----------------------------------------------------------------------------------------------


def test_choose_addresses_keeps_only_tailscale():
    found = ["100.100.20.30", "fd7a:115c:a1e0::32", "0.0.0.0", "::", "192.168.1.5", "127.0.0.1"]
    assert choose_addresses(lambda: found) == ["100.100.20.30", "fd7a:115c:a1e0::32"]
    assert choose_addresses(lambda: found, allow_loopback=True) == [
        "100.100.20.30", "fd7a:115c:a1e0::32", "127.0.0.1",
    ]


def test_choose_addresses_refuses_an_empty_or_wildcard_set():
    with pytest.raises(BindError):
        choose_addresses(lambda: [])
    with pytest.raises(BindError):
        choose_addresses(lambda: ["0.0.0.0", "::", "192.168.1.5"])
    with pytest.raises(BindError):
        choose_addresses(lambda: ["127.0.0.1"])
    assert choose_addresses(lambda: [], allow_loopback=True) == ["127.0.0.1"]


def test_pair_url_brackets_ipv6_and_adds_the_code():
    assert pair_url("fd7a:115c:a1e0::32", 7488, tls=False, code="123456") == (
        "http://[fd7a:115c:a1e0::32]:7488/?code=123456"
    )
    assert pair_url("100.100.20.30", 7488, tls=True) == "https://100.100.20.30:7488/"


def test_start_refuses_when_there_is_no_tailscale_address(tmp_path):
    runtime = MobileRuntime(Box(tmp_path), detect=lambda: ["0.0.0.0", "192.168.1.5", "::"])
    snap = runtime.apply(_on(7488, mobile_allow_loopback=False))
    assert snap["running"] is False
    assert "Tailscale" in snap["status"]
    assert snap["addresses"] == []
    runtime.stop()


def test_a_tailscale_address_that_is_not_local_does_not_fall_back_to_every_interface(tmp_path):
    port = _free_port()
    runtime = MobileRuntime(Box(tmp_path), detect=lambda: ["100.100.20.30", "0.0.0.0"])
    snap = runtime.apply(_on(port, mobile_allow_loopback=False))
    try:
        assert "0.0.0.0" not in snap["addresses"]
        assert "::" not in snap["addresses"]
        if snap["running"]:
            assert snap["addresses"] == ["100.100.20.30"]
        else:
            assert "Could not listen" in snap["status"] or "Tailscale" in snap["status"]
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=0.3)
    finally:
        runtime.stop()


def test_loopback_start_and_stop_close_the_port(tmp_path):
    port = _free_port()
    runtime = MobileRuntime(Box(tmp_path), detect=lambda: ["0.0.0.0"])
    snap = runtime.apply(_on(port))
    assert snap["running"] is True
    assert snap["addresses"] == ["127.0.0.1"]
    socket.create_connection(("127.0.0.1", port), timeout=1).close()
    stopped = runtime.apply(_on(port, mobile_enabled=False))
    assert stopped["running"] is False
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=0.4)
    runtime.stop()


# --- pairing --------------------------------------------------------------------------------------------------


def test_pairing_is_single_use_hashed_and_rate_limited(tmp_path):
    clock = _Clock()
    store = PairingStore(tmp_path, clock=clock)
    code = store.ensure_code()
    assert len(code) == 6 and code.isdigit()
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(4):
        with pytest.raises(InvalidCode):
            store.pair(wrong, "Phone", "9.9.9.9")
    with pytest.raises(InvalidCode):
        store.pair("12", "Phone", "9.9.9.9")  # wrong length still counts, and does not throw
    with pytest.raises(RateLimited):
        store.pair(code, "Phone", "9.9.9.9")
    clock.now += 61
    issued = store.pair(code, "Galaxy", "9.9.9.9")
    token = issued["token"]
    assert len(token) >= 32
    raw = (tmp_path / "mobile_devices.json").read_text(encoding="utf-8")
    assert token not in raw
    assert "token_hash" in raw
    mode = stat.S_IMODE((tmp_path / "mobile_devices.json").stat().st_mode)
    if os.name != "nt":  # Windows has no POSIX permission bits (st_mode is always 0o666)
        assert mode == 0o600
    with pytest.raises(InvalidCode):
        store.pair(code, "Galaxy", "9.9.9.9")
    assert store.device_for_token(token)["name"] == "Galaxy"
    assert store.device_for_token("nope") is None
    assert store.revoke(issued["device_id"]) is True
    assert store.device_for_token(token) is None


def test_settings_default_off_and_round_trip(tmp_path):
    store = Store(tmp_path)
    assert store.settings()["mobile_enabled"] is False
    assert store.settings()["mobile_port"] == 7488
    saved = store.save_settings({
        "mobile_enabled": True,
        "mobile_port": 99999,
        "mobile_allow_loopback": True,
        "mobile_tls_cert": "/tmp/cert.pem",
        "mobile_tls_key": "/tmp/key.pem",
        "not_a_mobile_key": "no",
    })
    assert saved["mobile_enabled"] is True
    assert saved["mobile_port"] == 65535
    assert saved["mobile_allow_loopback"] is True
    assert "not_a_mobile_key" not in saved
    assert store.settings()["mobile_tls_cert"] == "/tmp/cert.pem"


# --- REST -----------------------------------------------------------------------------------------------------


def test_health_placeholder_and_auth_wall(phone):
    _host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with _session() as session:
            health = await _json(session, "GET", base + "/api/v1/health")
            assert health["ok"] is True and health["version"]
            async with session.get(base + "/") as page:
                text = await page.text()
                assert page.status == 200
                assert "Waerhouse" in text
            denied = await _json(session, "GET", base + "/api/v1/me", expect=401)
            assert denied["error"] == "unauthorized"
            bad = await _json(session, "POST", base + "/api/v1/pair", body={"code": "000000"}, expect=400)
            assert bad["error"] == "invalid_code"

    _run(go())
    assert runtime.running


def test_pair_lists_messages_and_media(phone):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    code = runtime.snapshot()["code"]

    async def go():
        async with _session() as session:
            paired = await _json(session, "POST", base + "/api/v1/pair",
                                 body={"code": code, "device_name": "Galaxy"})
            token = paired["token"]
            again = await _json(session, "POST", base + "/api/v1/pair",
                                body={"code": code, "device_name": "Galaxy"}, expect=400)
            assert again["error"] == "invalid_code"
            me = await _json(session, "GET", base + "/api/v1/me", token=token)
            assert me["device_id"] == paired["device_id"]
            assert me["device_name"] == "Galaxy"
            agents = await _json(session, "GET", base + "/api/v1/agents", token=token)
            ada = next(row for row in agents if row["id"] == "ada")
            assert ada["name"] == "Ada" and ada["model"] == "grok-4"
            assert ada["status"] == "idle" and ada["avatar_url"].endswith("/avatar/ada")
            chats = await _json(session, "GET", base + "/api/v1/chats", token=token)
            lab = next(row for row in chats if row["id"] == "room1")
            assert lab["kind"] == "dm" and lab["title"] == "Lab"
            assert lab["agent_ids"] == ["ada"] and lab["unread"] == 0
            assert lab["last_message"]["text"] == "picture"
            page = await _json(session, "GET", base + "/api/v1/chats/room1/messages?limit=2", token=token)
            assert [row["id"] for row in page["messages"]] == ["m3", "m4"]
            assert page["has_more"] is True
            assert page["messages"][0]["author"]["kind"] == "agent"
            older = await _json(session, "GET", base + "/api/v1/chats/room1/messages?before=m3&limit=2", token=token)
            assert [row["id"] for row in older["messages"]] == ["m1", "m2"]
            assert older["has_more"] is False
            shot = next(row for row in page["messages"] if row["id"] == "m4")
            assert shot["attachments"][0]["kind"] == "image"
            url = base + shot["attachments"][0]["url"]
            async with session.get(url) as naked:
                assert naked.status == 401
            async with session.get(url, headers={"Authorization": f"Bearer {token}"}) as ok:
                assert ok.status == 200
                assert await ok.read() == b"PNGDATA"
            async with session.get(base + "/api/v1/media/avatar/ada",
                                   headers={"Authorization": f"Bearer {token}"}) as avatar:
                assert avatar.status == 200
                assert (await avatar.read()).startswith(b"\x89PNG")
            missing = await _json(session, "GET", base + "/api/v1/chats/nope/messages", token=token, expect=404)
            assert missing["error"] == "not_found"
            return token

    token = _run(go())
    assert token not in (Path(host.store.home) / "mobile_devices.json").read_text(encoding="utf-8")


def test_unread_starts_at_pairing_and_grows_afterward(phone):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    code = runtime.snapshot()["code"]

    async def go():
        async with _session() as session:
            paired = await _json(session, "POST", base + "/api/v1/pair", body={"code": code, "device_name": "P"})
            token = paired["token"]
            before = await _json(session, "GET", base + "/api/v1/chats", token=token)
            lab = next(row for row in before if row["id"] == "room1")
            assert lab["unread"] == 0
            host.store.append_message({
                "id": "fresh",
                "room_id": "room1",
                "role": "agent",
                "speaker_id": "ada",
                "speaker_name": "Ada",
                "text": "new on the desktop",
                "kind": "chat",
                "ts": "2026-12-15T00:05:00Z",
            })
            after = await _json(session, "GET", base + "/api/v1/chats", token=token)
            lab = next(row for row in after if row["id"] == "room1")
            assert lab["unread"] == 1
            await _json(session, "GET", base + "/api/v1/chats/room1/messages?limit=50", token=token)
            cleared = await _json(session, "GET", base + "/api/v1/chats", token=token)
            lab = next(row for row in cleared if row["id"] == "room1")
            assert lab["unread"] == 0

    _run(go())


def test_a_phone_message_to_the_eche_dm_stays_out_of_the_main_dm(tmp_path):
    host = PipelineBox(tmp_path / "home")
    save_profile(host.store.home, Profile("Alex", date(1990, 1, 1)))
    host.store.upsert_agent({"id": "orca", "name": "Orca", "provider_id": "p-llama", "enabled": True, "toolsets_v": 1})
    host.store.upsert_agent({"id": "eche", "name": "Eche", "provider_id": "p-eche", "enabled": True, "toolsets_v": 1})
    host.store.save_settings({"main_agent_id": "orca"})
    host.store.upsert_room({"id": "main-dm", "name": "Main", "kind": "dm", "member_ids": ["orca"], "default_reply": "orca"})
    host.store.upsert_room({"id": "eche-dm", "name": "Eche", "kind": "dm", "member_ids": ["eche"], "default_reply": "eche"})
    runtime = MobileRuntime(host, detect=lambda: [], ping_interval=20)
    sent = runtime.send_chat_message("eche-dm", "hey eche")
    assert sent["message"]["room_id"] == "eche-dm"
    assert [row["text"] for row in host.store.list_messages("eche-dm")] == ["hey eche"]
    assert host.store.list_messages("main-dm") == []
    assert host.calls[0][:3] == ("post", "eche-dm", "hey eche")


def test_dropped_http_client_does_not_traceback(monkeypatch, capsys):
    from http.server import BaseHTTPRequestHandler

    from waerhouse.host.server import BoundServer
    from waerhouse.runtime.gateway import _Server

    def boom(self):
        raise ConnectionAbortedError()

    monkeypatch.setattr(BaseHTTPRequestHandler, "handle", boom)
    handler = Handler.__new__(Handler)
    handler.close_connection = False
    handler.handle()
    assert handler.close_connection is True
    assert "Traceback" not in capsys.readouterr().err

    class _Sink:
        def write(self, _body):
            raise ConnectionAbortedError()

    handler = Handler.__new__(Handler)
    handler.close_connection = False
    handler.wfile = _Sink()
    handler.send_response = lambda *_a, **_k: None
    handler.send_header = lambda *_a, **_k: None
    handler.end_headers = lambda *_a, **_k: None
    handler._send(200, {"ok": True})
    assert handler.close_connection is True

    server = BoundServer.__new__(BoundServer)
    try:
        raise ConnectionResetError()
    except ConnectionResetError:
        server.handle_error(None, ("127.0.0.1", 9))
    assert "Traceback" not in capsys.readouterr().err
    gateway = _Server.__new__(_Server)
    try:
        raise ConnectionAbortedError()
    except ConnectionAbortedError:
        gateway.handle_error(None, ("127.0.0.1", 9))
    assert "Traceback" not in capsys.readouterr().err
    try:
        raise ValueError("boom-marker")
    except ValueError:
        server.handle_error(None, ("127.0.0.1", 9))
    err = capsys.readouterr().err
    assert "Traceback" in err and "boom-marker" in err


def test_phone_send_uses_host_post_message_and_client_id_is_idempotent(phone):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    code = runtime.snapshot()["code"]
    # The desktop composer ends in Handler._post, which calls Host.post_message.
    # do_POST only dispatches to _post. The phone calls that same method in-process.
    desktop = inspect.getsource(Handler._post)
    phone_send = inspect.getsource(MobileRuntime.send_chat_message)
    assert "self._post(" in inspect.getsource(Handler.do_POST)
    assert "host.post_message(" in desktop
    assert 'source=source' in desktop
    assert '"desktop"' in desktop
    assert "self.host.post_message(" in phone_send
    assert 'source="desktop"' in phone_send

    async def go():
        async with _session() as session:
            paired = await _json(session, "POST", base + "/api/v1/pair", body={"code": code, "device_name": "P"})
            token = paired["token"]
            sent = await _json(
                session, "POST", base + "/api/v1/chats/room1/messages", token=token,
                body={"text": "  from the phone  ", "client_id": "c1"}, expect=202,
            )
            assert sent["client_id"] == "c1" and sent["message_id"]
            again = await _json(
                session, "POST", base + "/api/v1/chats/room1/messages", token=token,
                body={"text": "from the phone", "client_id": "c1"}, expect=202,
            )
            assert again["message_id"] == sent["message_id"]
            empty = await _json(
                session, "POST", base + "/api/v1/chats/room1/messages", token=token,
                body={"text": "   "}, expect=400,
            )
            assert empty["error"] == "empty"
            unknown = await _json(
                session, "POST", base + "/api/v1/chats/missing/messages", token=token,
                body={"text": "hi"}, expect=404,
            )
            assert unknown["error"] == "not_found"
            stopped = await _json(session, "POST", base + "/api/v1/chats/room1/stop", token=token, expect=202)
            assert stopped["stopped"] is True

    _run(go())
    posts = [row for row in host.calls if row[0] == "post"]
    assert len(posts) == 1
    assert posts[0][1] == "room1"
    assert posts[0][2] == "from the phone"
    assert posts[0][4]["source"] == "desktop"
    assert ("cancel", "room1", "") in host.calls


def test_stop_is_501_when_the_host_cannot_cancel(tmp_path):
    host = Box(tmp_path)
    _seed(host)
    host.cancel = None
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [])
    assert runtime.apply(_on(port))["running"]
    try:
        code = runtime.snapshot()["code"]

        async def go():
            async with _session() as session:
                paired = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                     body={"code": code, "device_name": "P"})
                return await _json(
                    session, "POST", f"http://127.0.0.1:{port}/api/v1/chats/room1/stop",
                    token=paired["token"], expect=501,
                )

        body = _run(go())
        assert body["error"] == "not_supported"
    finally:
        runtime.stop()


def test_static_pwa_is_served_when_mobile_web_exists(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<html><title>PWA</title>hello phone</html>", encoding="utf-8")
    (web / "app.js").write_text("console.log(1)", encoding="utf-8")
    host = Box(tmp_path / "home")
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], web_root=web)
    assert runtime.apply(_on(port))["running"]
    try:
        async def go():
            async with _session() as session:
                async with session.get(f"http://127.0.0.1:{port}/") as page:
                    assert "hello phone" in await page.text()
                async with session.get(f"http://127.0.0.1:{port}/app.js") as script:
                    assert await script.text() == "console.log(1)"
                async with session.get(f"http://127.0.0.1:{port}/chat/room1") as spa:
                    assert "hello phone" in await spa.text()

        _run(go())
    finally:
        runtime.stop()


def test_five_bad_codes_lock_the_address(tmp_path):
    host = Box(tmp_path)
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [])
    assert runtime.apply(_on(port))["running"]
    try:
        code = runtime.snapshot()["code"]

        async def go():
            async with _session() as session:
                for _ in range(5):
                    bad = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                      body={"code": "000000" if code != "000000" else "111111"}, expect=400)
                    assert bad["error"] == "invalid_code"
                locked = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                     body={"code": code}, expect=429)
                assert locked["error"] == "rate_limited"

        _run(go())
    finally:
        runtime.stop()


def test_tokens_and_codes_are_not_logged(phone, caplog):
    import logging

    _host, runtime, port = phone
    code = runtime.snapshot()["code"]
    caplog.set_level(logging.DEBUG)

    async def go():
        async with _session() as session:
            paired = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                 body={"code": code, "device_name": "Quiet"})
            await _json(session, "GET", f"http://127.0.0.1:{port}/api/v1/me", token=paired["token"])
            return paired["token"]

    token = _run(go())
    text = caplog.text
    assert token not in text
    assert code not in text


# --- WebSocket ------------------------------------------------------------------------------------------------


async def _take(ws, count, timeout=3):
    out = []
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while len(out) < count and loop.time() < deadline:
        try:
            msg = await ws.receive(timeout=max(0.1, deadline - loop.time()))
        except (asyncio.TimeoutError, TimeoutError):
            break
        if msg.type == aiohttp.WSMsgType.TEXT:
            out.append(json.loads(msg.data))
        elif msg.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR}:
            break
    return out


def test_websocket_streams_deltas_then_done(phone):
    host, runtime, port = phone
    code = runtime.snapshot()["code"]

    async def go():
        async with _session() as session:
            paired = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                 body={"code": code, "device_name": "P"})
            token = paired["token"]
            async with session.ws_connect(f"http://127.0.0.1:{port}/api/v1/stream?token={token}") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello" and hello["server_version"]
                host.bus.publish({
                    "type": "reply_delta", "room_id": "room1", "agent_id": "ada", "agent_name": "Ada",
                    "run_id": "r", "message_id": "stream1", "delta": "Hel",
                })
                host.bus.publish({
                    "type": "reply_delta", "room_id": "room1", "agent_id": "ada", "agent_name": "Ada",
                    "run_id": "r", "message_id": "stream1", "delta": "lo",
                })
                host.bus.publish({
                    "type": "message", "room_id": "room1",
                    "message": {
                        "id": "stream1", "room_id": "room1", "role": "agent", "speaker_id": "ada",
                        "speaker_name": "Ada", "text": "Hello", "kind": "chat", "ts": "2026-12-15T00:01:00Z",
                    },
                })
                frames = await _take(ws, 5)
            return frames

    frames = _run(go())
    kinds = [frame["type"] for frame in frames]
    assert kinds[:5] == ["message.created", "message.delta", "message.delta", "message.done", "chat.updated"]
    assert frames[0]["message"]["status"] == "streaming"
    assert frames[0]["message"]["text"] == ""
    assert frames[1]["delta"] == "Hel" and frames[2]["delta"] == "lo"
    assert frames[3]["message"]["text"] == "Hello" and frames[3]["message"]["status"] == "done"
    assert frames[4]["chat"]["id"] == "room1"
    assert frames[4]["chat"]["last_message"]["chat_id"] == "room1"
    assert frames[4]["chat"]["last_message"]["id"]

    async def aborted():
        async with _session() as session:
            fresh = runtime.snapshot()["code"]
            paired = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                 body={"code": fresh, "device_name": "P2"})
            async with session.ws_connect(
                f"http://127.0.0.1:{port}/api/v1/stream?token={paired['token']}",
            ) as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                host.bus.publish({
                    "type": "reply_delta", "room_id": "room1", "agent_id": "ada", "agent_name": "Ada",
                    "run_id": "r2", "message_id": "cut1", "delta": "Got it. ",
                })
                host.bus.publish({
                    "type": "reply_aborted", "room_id": "room1", "agent_id": "ada",
                    "message_id": "cut1", "error": "cancelled",
                })
                frames = await _take(ws, 3)
            return frames

    stopped = _run(aborted())
    assert [frame["type"] for frame in stopped[:3]] == ["message.created", "message.delta", "message.done"]
    assert stopped[2]["message"]["text"] == "Got it. "
    assert stopped[2]["message"]["status"] == "done"


def test_websocket_auth_frame_subscribe_status_and_ping(tmp_path):
    host = Box(tmp_path)
    _seed(host)
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], ping_interval=0.2)
    assert runtime.apply(_on(port))["running"]
    try:
        _assert_stream_filters(host, runtime, port)
    finally:
        runtime.stop()


def _assert_stream_filters(host, runtime, port):
    code = runtime.snapshot()["code"]

    async def go():
        async with _session() as session:
            paired = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                 body={"code": code, "device_name": "P"})
            token = paired["token"]
            async with session.ws_connect(f"http://127.0.0.1:{port}/api/v1/stream?token=nope") as bad:
                err = await bad.receive_json()
                assert err["error"] == "unauthorized"
                closing = await bad.receive()
                assert closing.type == aiohttp.WSMsgType.CLOSE
                assert closing.data == 1008
            async with session.ws_connect(f"http://127.0.0.1:{port}/api/v1/stream") as ws:
                await ws.send_json({"type": "auth", "token": token})
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                await ws.send_json({"type": "subscribe", "chat_ids": ["room1"]})
                host.bus.publish({
                    "type": "activity", "room_id": "room2", "agent_id": "ada", "state": "thinking",
                })
                host.bus.publish({
                    "type": "message", "room_id": "room2",
                    "message": {
                        "id": "other", "room_id": "room2", "role": "user", "speaker_id": "user",
                        "speaker_name": "You", "text": "hidden", "kind": "chat", "ts": "2026-12-15T00:02:00Z",
                    },
                })
                host.bus.publish({
                    "type": "message", "room_id": "room1",
                    "message": {
                        "id": "shown", "room_id": "room1", "role": "user", "speaker_id": "user",
                        "speaker_name": "You", "text": "visible", "kind": "chat", "ts": "2026-12-15T00:02:01Z",
                    },
                })
                frames = await _take(ws, 4, timeout=3)
            return frames

    frames = _run(go())
    types = [frame["type"] for frame in frames]
    assert "agent.status" in types
    assert any(frame.get("message", {}).get("id") == "shown" for frame in frames if isinstance(frame.get("message"), dict))
    assert not any(frame.get("message", {}).get("id") == "other" for frame in frames if isinstance(frame.get("message"), dict))
    status = next(frame for frame in frames if frame["type"] == "agent.status")
    assert status["agent_id"] == "ada" and status["status"] == "thinking"
    assert "ping" in types


# --- the desktop turn is the stream ---------------------------------------------------------------------------


def test_room_engine_streams_the_same_turn_the_desktop_runs(tmp_path):
    from waerhouse.providers.base import Turn
    from waerhouse.reply_stream import note_delta
    from waerhouse.rooms import RoomEngine, Run
    from waerhouse.safety.checker import AllowChecker
    from waerhouse.secrets import Secrets
    from tests.fakes import FakeResponse, FakeSession
    from tests.test_rooms import _agent, _profile, _room

    class Streaming:
        media_source = "unit-scripted"

        def chat(self, messages=None, **kwargs):
            note_delta("Hel")
            note_delta("lo")
            return Turn(text="Hello")

    _profile(tmp_path)
    ada = _agent("ada", "Ada", reply="always")
    store = Store(tmp_path)
    events = []
    engine = RoomEngine(
        store, Secrets(),
        provider_factory=lambda profile, key, session: Streaming(),
        confirm=lambda _c: False,
        checker=AllowChecker(),
        session=FakeSession(lambda *a: FakeResponse(200, {})),
        publish=events.append,
    )
    engine.reply_listener = events.append
    room = _room(store, [ada], max_hops=1)
    engine.run(room, Run(id="r1", room_id="lab"), "hello")
    deltas = [event for event in events if event.get("type") == "reply_delta"]
    assert [event["delta"] for event in deltas[:2]] == ["Hel", "lo"]
    assert len({event["message_id"] for event in deltas}) == 1
    stored = [row for row in store.list_messages("lab", limit=20) if row.get("role") == "agent" and row.get("kind") == "chat"]
    assert stored[-1]["text"] == "Hello"
    assert stored[-1]["id"] == deltas[0]["message_id"]
    assert stored[-1]["ts"]


def test_a_provider_that_does_not_stream_still_emits_one_delta(tmp_path):
    from waerhouse.providers.base import Turn
    from waerhouse.rooms import RoomEngine, Run
    from waerhouse.safety.checker import AllowChecker
    from waerhouse.secrets import Secrets
    from tests.fakes import FakeResponse, FakeSession
    from tests.test_rooms import _agent, _profile, _room

    class Plain:
        media_source = "unit-scripted"

        def chat(self, messages=None, **kwargs):
            return Turn(text="Hello")

    _profile(tmp_path)
    ada = _agent("ada", "Ada", reply="always")
    store = Store(tmp_path)
    events = []
    engine = RoomEngine(
        store, Secrets(),
        provider_factory=lambda profile, key, session: Plain(),
        confirm=lambda _c: False,
        checker=AllowChecker(),
        session=FakeSession(lambda *a: FakeResponse(200, {})),
        publish=events.append,
    )
    engine.reply_listener = events.append
    room = _room(store, [ada], max_hops=1)
    engine.run(room, Run(id="r1", room_id="lab"), "hello")
    deltas = [event for event in events if event.get("type") == "reply_delta"]
    assert [event["delta"] for event in deltas] == ["Hello"]
    stored = [row for row in store.list_messages("lab", limit=20) if row.get("role") == "agent" and row.get("kind") == "chat"]
    assert stored[-1]["id"] == deltas[0]["message_id"]


def test_xai_stream_pushes_deltas_through_the_tap():
    import requests

    from waerhouse.providers.xai import XaiProvider
    from waerhouse.reply_stream import ReplyTap

    body = b"".join(
        b"data: " + json.dumps({"choices": [{"delta": {"content": part}}]}).encode() + b"\n\n"
        for part in ("Hel", "lo")
    ) + b"data: [DONE]\n\n"

    class Raw:
        def __init__(self, data: bytes):
            self.parts = [data]

        def read(self, n=None, **kw):
            return self.parts.pop(0) if self.parts else b""

        def stream(self, n=None, decode_content=True):
            while self.parts:
                yield self.parts.pop(0)

        def close(self):
            pass

    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "text/event-stream"
    response.raw = Raw(body)

    class Sess:
        trust_env = False

        def post(self, *args, **kwargs):
            return response

    chunks = []
    tap = ReplyTap("m", "room", "ada", "run", listener=lambda event: chunks.append(event["delta"]), agent_name="Ada")
    provider = XaiProvider(Sess(), api_key="sk-test")
    turn = provider._chat_stream({"model": "grok", "messages": []}, idle=5, total=None, tap=tap)
    assert turn.text == "Hello"
    assert chunks == ["Hel", "lo"]


def test_llamacpp_deltas_survive_the_worker_thread(monkeypatch):
    import requests

    from waerhouse.providers.llamacpp import LlamaCppProvider
    from waerhouse.reply_stream import ReplyTap, arm, reset_tap

    body = b"".join(
        b"data: " + json.dumps({"choices": [{"delta": {"content": part}}]}).encode() + b"\n\n"
        for part in ("Hel", "lo")
    ) + b"data: [DONE]\n\n"

    class Raw:
        def __init__(self, data: bytes):
            self.parts = [data]

        def read(self, n=None, **kw):
            return self.parts.pop(0) if self.parts else b""

        def stream(self, n=None, decode_content=True):
            while self.parts:
                yield self.parts.pop(0)

        def close(self):
            pass

    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "text/event-stream"
    response.raw = Raw(body)

    class Sess:
        trust_env = False

        def post(self, *args, **kwargs):
            return response

    class Sched:
        def run(self, _name, fn, **kwargs):
            box = {}

            def work():
                box["turn"] = fn()

            thread = threading.Thread(target=work)
            thread.start()
            thread.join(5)
            assert not thread.is_alive()
            return box["turn"]

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: Sched())
    provider = LlamaCppProvider(Sess(), auto_start=False, base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(provider, "_ensure_server", lambda model: None)
    monkeypatch.setattr(provider, "_check_loaded", lambda alias: None)
    chunks = []
    tap = ReplyTap("m", "room", "ada", "run", listener=lambda event: chunks.append(event["delta"]), agent_name="Ada")
    token = arm(tap)
    try:
        turn = provider.chat([{"role": "user", "content": "hi"}], model="demo", timeout=5)
    finally:
        reset_tap(token)
    assert turn.text == "Hello"
    assert chunks == ["Hel", "lo"]


# --- create, delete, and agents -------------------------------------------------------------------------------


def _base(port: int) -> str:
    return f"http://127.0.0.1:{port}"


async def _token(session, runtime, port: int) -> str:
    paired = await _json(
        session, "POST", _base(port) + "/api/v1/pair",
        body={"code": runtime.snapshot()["code"], "device_name": "Phone"},
    )
    return paired["token"]


def test_chat_and_agent_writes_require_a_token(phone):
    _host, _runtime, port = phone
    base = _base(port)

    async def go():
        async with _session() as session:
            for method, path, body in (
                ("POST", "/api/v1/chats", {"kind": "dm", "agent_ids": ["ada"]}),
                ("PATCH", "/api/v1/chats/room2", {"title": "Nope"}),
                ("POST", "/api/v1/chats/room2/members", {"agent_id": "ada"}),
                ("DELETE", "/api/v1/chats/room2/members/ada", None),
                ("DELETE", "/api/v1/chats/room2", None),
                ("POST", "/api/v1/agents", {"name": "Nope"}),
                ("PATCH", "/api/v1/agents/ada", {"name": "Ada"}),
                ("GET", "/api/v1/agents/ada", None),
                ("GET", "/api/v1/agent-editor", None),
            ):
                denied = await _json(session, method, base + path, body=body, expect=401)
                assert denied["error"] == "unauthorized"

    _run(go())


def test_phone_creates_a_direct_chat_and_a_room(phone):
    host, runtime, port = phone
    host.store.upsert_agent({
        "id": "beck", "name": "Beck", "model": "local", "enabled": True, "toolsets_v": 1,
    })
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            made = await _json(
                session, "POST", base + "/api/v1/chats", token=token,
                body={"kind": "dm", "agent_ids": ["ada"]}, expect=201,
            )
            chat = made["chat"]
            assert chat["kind"] == "dm" and chat["title"] == "Ada" and chat["agent_ids"] == ["ada"]
            assert chat["deletable"] is True
            stored = host.store.get_room(chat["id"])
            assert stored["kind"] == "dm" and stored["member_ids"] == ["ada"]
            assert stored["default_reply"] == "ada"
            room = await _json(
                session, "POST", base + "/api/v1/chats", token=token,
                body={
                    "kind": "room", "title": "Night shift", "agent_ids": ["ada", "beck"],
                    "default_reply": "Collaboration",
                },
                expect=201,
            )
            assert room["chat"]["kind"] == "room" and room["chat"]["title"] == "Night shift"
            assert room["chat"]["agent_ids"] == ["ada", "beck"]
            stored_room = host.store.get_room(room["chat"]["id"])
            assert stored_room["kind"] == "" and stored_room["default_reply"] == "collab"
            listed = await _json(session, "GET", base + "/api/v1/chats", token=token)
            ids = {item["id"] for item in listed}
            assert chat["id"] in ids and room["chat"]["id"] in ids

    _run(go())


def test_phone_chat_create_rejects_a_bad_body(phone):
    host, runtime, port = phone
    host.store.upsert_agent({
        "id": "beck", "name": "Beck", "model": "local", "enabled": True, "toolsets_v": 1,
    })
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            cases = [
                ({}, "Pick a chat or a room."),
                ({"kind": "dm", "agent_ids": ["ada", "beck"]}, "one agent"),
                ({"kind": "dm", "agent_ids": ["nobody"]}, "does not exist"),
                ({"kind": "room", "title": "  ", "agent_ids": ["ada"]}, "needs a name"),
                ({"kind": "room", "title": "Night", "agent_ids": ["ada"], "default_reply": "sometimes"}, "reply"),
                ({"kind": "room", "title": "Eval", "agent_ids": ["ada"], "mode": "eval"}, "Lab"),
                ({"kind": "dm", "agent_ids": ["ada"], "mode": "delegation"}, "direct message"),
            ]
            before = {row["id"] for row in host.store.list_rooms()}
            for body, needle in cases:
                denied = await _json(session, "POST", base + "/api/v1/chats", token=token, body=body, expect=400)
                assert denied["error"] == "bad_request"
                assert needle in denied["detail"]
            assert {row["id"] for row in host.store.list_rooms()} == before

    _run(go())


def test_phone_delete_uses_remove_room_and_keeps_the_main_chat(phone):
    host, runtime, port = phone
    host.store.append_message({
        "id": "gone1", "room_id": "room2", "role": "user", "speaker_id": "user", "speaker_name": "You",
        "text": "temporary", "kind": "chat", "ts": "2026-12-15T00:00:09Z",
    })
    messages = host.store._message_path("room2")
    assert messages.is_file()
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            missing = await _json(session, "DELETE", base + "/api/v1/chats/nope", token=token, expect=404)
            assert missing["error"] == "not_found"
            host.store.save_settings({"main_agent_id": "ada"})
            protected = await _json(session, "DELETE", base + "/api/v1/chats/room1", token=token, expect=403)
            assert protected["error"] == "forbidden"
            assert "main chat" in protected["detail"]
            removed = await _json(session, "DELETE", base + "/api/v1/chats/room2", token=token)
            assert removed == {"ok": True}
            return protected

    _run(go())
    assert host.store.get_room("room1") is not None
    assert host.store._message_path("room1").is_file()
    assert ("remove_room", "room1") not in host.calls
    assert host.store.get_room("room2") is None
    assert not messages.is_file()
    assert host.calls.count(("remove_room", "room2")) == 1


def test_room_rename_and_members_keep_history_and_publish(tmp_path):
    """Desktop rename / add / remove. Messages stay. A direct chat cannot gain a member."""
    import queue

    from waerhouse.host.records import add_room_member, remove_room_member, rename_room

    host = Box(tmp_path)
    host.store.upsert_agent({"id": "ada", "name": "Ada", "enabled": True, "toolsets_v": 1})
    host.store.upsert_agent({"id": "beck", "name": "Beck", "enabled": True, "toolsets_v": 1})
    host.store.upsert_room({"id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada"]})
    host.store.upsert_room({"id": "dm", "name": "Ada", "kind": "dm", "member_ids": ["ada"]})
    host.store.append_message({
        "id": "keep", "room_id": "lab", "role": "user", "speaker_id": "user", "speaker_name": "You",
        "text": "keep this", "kind": "chat", "ts": "2026-12-15T00:00:00Z",
    })
    sub = host.bus.subscribe()
    try:
        rename_room(host, "lab", "Bench")
        add_room_member(host, "lab", "beck")
        add_room_member(host, "lab", "beck")
        with pytest.raises(PermissionError, match="nobody else"):
            add_room_member(host, "dm", "beck")
        with pytest.raises(KeyError):
            add_room_member(host, "lab", "missing")
        remove_room_member(host, "lab", "ada")
        room = host.store.get_room("lab")
        assert room["name"] == "Bench"
        assert room["member_ids"] == ["beck"]
        assert host.store.get_room("dm")["member_ids"] == ["ada"]
        assert [row["text"] for row in host.store.list_messages("lab", limit=10)] == ["keep this"]
        events = []
        while True:
            try:
                events.append(sub.get_nowait())
            except queue.Empty:
                break
        assert [event.get("type") for event in events] == ["rooms_changed"] * 4
        assert all(event.get("action") == "updated" and event.get("room_id") == "lab" for event in events)
    finally:
        host.bus.unsubscribe(sub)


def test_phone_renames_a_room_and_changes_members_without_dropping_messages(phone):
    host, runtime, port = phone
    host.store.upsert_agent({
        "id": "beck", "name": "Beck", "model": "local", "enabled": True, "toolsets_v": 1,
    })
    host.store.append_message({
        "id": "keep2", "room_id": "room2", "role": "user", "speaker_id": "user", "speaker_name": "You",
        "text": "keep this", "kind": "chat", "ts": "2026-12-15T00:00:09Z",
    })
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            blank = await _json(
                session, "PATCH", base + "/api/v1/chats/room2", token=token,
                body={"title": "   "}, expect=400,
            )
            assert blank["error"] == "bad_request"
            too_long = await _json(
                session, "PATCH", base + "/api/v1/chats/room2", token=token,
                body={"name": "x" * 81}, expect=400,
            )
            assert "too long" in too_long["detail"]
            missing = await _json(
                session, "PATCH", base + "/api/v1/chats/nope", token=token,
                body={"title": "Nope"}, expect=404,
            )
            assert missing["error"] == "not_found"
            async with session.ws_connect(base + f"/api/v1/stream?token={token}") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                renamed = await _json(
                    session, "PATCH", base + "/api/v1/chats/room2", token=token,
                    body={"title": "  Night desk  "},
                )
                assert renamed["chat"]["title"] == "Night desk"
                assert renamed["chat"]["agent_ids"] == ["ada"]
                added = await _json(
                    session, "POST", base + "/api/v1/chats/room2/members", token=token,
                    body={"agent_id": "beck"},
                )
                assert added["chat"]["agent_ids"] == ["ada", "beck"]
                again = await _json(
                    session, "POST", base + "/api/v1/chats/room2/members", token=token,
                    body={"agent_id": "beck"},
                )
                assert again["chat"]["agent_ids"] == ["ada", "beck"]
                denied = await _json(
                    session, "POST", base + "/api/v1/chats/room1/members", token=token,
                    body={"agent_id": "beck"}, expect=403,
                )
                assert denied["error"] == "forbidden"
                assert "nobody else" in denied["detail"]
                unknown = await _json(
                    session, "POST", base + "/api/v1/chats/room2/members", token=token,
                    body={"agent_id": "missing"}, expect=404,
                )
                assert unknown["error"] == "not_found"
                await _json(
                    session, "POST", base + "/api/v1/chats/room2/members", token=token,
                    body={"agent_id": ""}, expect=400,
                )
                removed = await _json(
                    session, "DELETE", base + "/api/v1/chats/room2/members/beck", token=token,
                )
                assert removed["chat"]["title"] == "Night desk"
                assert removed["chat"]["agent_ids"] == ["ada"]
                frames = await _take(ws, 8, timeout=2)
                titles = [
                    frame.get("chat", {}).get("title")
                    for frame in frames if frame.get("type") == "chat.updated"
                ]
                members = [
                    tuple(frame.get("chat", {}).get("agent_ids") or [])
                    for frame in frames if frame.get("type") == "chat.updated"
                ]
                assert "Night desk" in titles
                assert ("ada", "beck") in members
                assert ("ada",) in members
            listed = await _json(session, "GET", base + "/api/v1/chats", token=token)
            row = next(item for item in listed if item["id"] == "room2")
            assert row["title"] == "Night desk" and row["agent_ids"] == ["ada"]
            page = await _json(session, "GET", base + "/api/v1/chats/room2/messages?limit=50", token=token)
            assert any(item["text"] == "keep this" for item in page["messages"])

    _run(go())
    assert host.store.get_room("room2")["name"] == "Night desk"
    assert host.store.get_room("room2")["member_ids"] == ["ada"]
    assert host.store.get_room("room1")["member_ids"] == ["ada"]
    assert [row["text"] for row in host.store.list_messages("room2", limit=20)][-1] == "keep this"


def test_phone_agent_create_and_edit_reuse_save_agent(phone):
    from datetime import date

    from waerhouse.profile import Profile, save_profile

    host, runtime, port = phone
    host.store.upsert_agent({
        "id": "ada",
        "name": "Ada",
        "model": "grok-4",
        "enabled": True,
        "personality": "Keep this voice",
        "tool_search": True,
        "toolsets_v": 1,
        "api_key": "planted-key",
        "unique_key_hint": "planted-hint",
        "unique_key": True,
    })
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            missing_name = await _json(session, "POST", base + "/api/v1/agents", token=token, body={}, expect=400)
            assert missing_name["error"] == "bad_request"
            hot = await _json(
                session, "POST", base + "/api/v1/agents", token=token,
                body={"name": "Painter", "tool_media": True, "api_key": "nope"}, expect=403,
            )
            assert hot["error"] == "forbidden" and hot["detail"] == "Not available."
            bad_temp = await _json(
                session, "POST", base + "/api/v1/agents", token=token,
                body={"name": "Nova", "temperature": 3}, expect=400,
            )
            assert "Temperature" in bad_temp["detail"]
            unknown = await _json(
                session, "POST", base + "/api/v1/agents", token=token,
                body={"name": "Nova", "provider_id": "missing"}, expect=400,
            )
            assert "provider" in unknown["detail"]
            created = await _json(
                session, "POST", base + "/api/v1/agents", token=token,
                body={
                    "name": "Nova",
                    "personality": "Be brief.",
                    "model": "grok-4",
                    "tool_search": True,
                    "temperature": 0.4,
                    "max_tokens": 256,
                    "reply_mode": "mention",
                    "api_key": "secret-value",
                    "unique_key_hint": "hint",
                    "unique_key": True,
                },
                expect=201,
            )
            shown = await _json(session, "GET", base + "/api/v1/agents/ada", token=token)
            catalog = await _json(session, "GET", base + "/api/v1/agent-editor", token=token)
            patched = await _json(
                session, "PATCH", base + "/api/v1/agents/ada", token=token,
                body={"name": "Ada Voss", "personality": "A new voice", "model": "grok-4.1", "tool_fetch": True},
            )
            kept = await _json(
                session, "PATCH", base + "/api/v1/agents/ada", token=token,
                body={"name": "Ada Voss"},
            )
            save_profile(host.store.home, Profile("Sam", date(1990, 1, 1)))
            adult = await _json(
                session, "POST", base + "/api/v1/agents", token=token,
                body={"name": "Painter", "tool_media": True}, expect=201,
            )
            return created, shown, catalog, patched, kept, adult

    created, shown, catalog, patched, kept, adult = _run(go())
    painters = [row for row in host.store.list_agents() if row.get("name") == "Painter"]
    assert len(painters) == 1 and painters[0]["id"] == adult["id"]
    stored = host.store.get_agent(created["id"])
    assert stored["name"] == "Nova" and stored["personality"] == "Be brief."
    assert stored["model"] == "grok-4" and stored["tool_search"] is True
    assert stored["temperature"] == 0.4 and stored["max_tokens"] == 256
    assert stored["reply_mode"] == "mention" and stored["toolsets_v"] == 1
    assert stored["unique_key"] is False
    assert "api_key" not in stored and "secret-value" not in json.dumps(created)
    blob = json.dumps({"shown": shown, "created": created, "patched": patched, "catalog": catalog})
    assert "planted-key" not in blob and "planted-hint" not in blob
    assert "unique_key_hint" not in blob and "api_key" not in blob
    assert shown["unique_key"] is True and shown["name"] == "Ada"
    assert catalog["media_allowed"] is False
    assert patched["name"] == "Ada Voss" and patched["personality"] == "A new voice"
    assert patched["model"] == "grok-4.1" and patched["tool_fetch"] is True
    ada = host.store.get_agent("ada")
    assert ada["tool_search"] is True and kept["tool_fetch"] is True
    assert ada["personality"] == "A new voice"
    assert adult["tool_media"] is True
    assert host.store.get_agent(adult["id"])["tool_media"] is True


def test_websocket_reports_chat_and_agent_changes_to_every_phone(phone):
    host, runtime, port = phone
    host.store.append_message({
        "id": "side1", "room_id": "room2", "role": "user", "speaker_id": "user", "speaker_name": "You",
        "text": "side", "kind": "chat", "ts": "2026-12-15T00:00:08Z",
    })
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            async with session.ws_connect(base + f"/api/v1/stream?token={token}") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                await ws.send_json({"type": "subscribe", "chat_ids": ["room1"]})
                quiet = 0
                for _ in range(12):
                    await asyncio.sleep(0.05)
                    host.bus.publish({
                        "type": "message", "room_id": "room2",
                        "message": {
                            "id": "filtered", "room_id": "room2", "role": "user", "speaker_id": "user",
                            "speaker_name": "You", "text": "hidden", "kind": "chat", "ts": "2026-12-15T00:02:00Z",
                        },
                    })
                    frames = await _take(ws, 3, timeout=0.35)
                    hit = any(
                        frame.get("chat_id") == "room2" or (frame.get("chat") or {}).get("id") == "room2"
                        for frame in frames
                    )
                    quiet = 0 if hit else quiet + 1
                    if quiet >= 2:
                        break
                assert quiet >= 2, "subscribe did not filter the other chat"
                made = await _json(
                    session, "POST", base + "/api/v1/chats", token=token,
                    body={"kind": "dm", "agent_ids": ["ada"]}, expect=201,
                )
                created = await _take(ws, 4, timeout=3)
                assert any(
                    frame.get("type") == "chat.created" and frame.get("chat", {}).get("id") == made["chat"]["id"]
                    for frame in created
                )
                await _json(session, "DELETE", base + "/api/v1/chats/room2", token=token)
                deleted = await _take(ws, 4, timeout=3)
                assert any(frame.get("type") == "chat.deleted" and frame.get("chat_id") == "room2" for frame in deleted)
                await _json(
                    session, "PATCH", base + "/api/v1/agents/ada", token=token,
                    body={"name": "Ada Voss", "personality": "Secret voice"},
                )
                updated = await _take(ws, 4, timeout=3)
                agent_frames = [frame for frame in updated if frame.get("type") == "agent.updated"]
                assert agent_frames and agent_frames[-1]["agent"]["id"] == "ada"
                assert agent_frames[-1]["agent"]["name"] == "Ada Voss"
                assert "personality" not in agent_frames[-1]["agent"]
                assert "Secret voice" not in json.dumps(agent_frames)

    _run(go())


# --- attachments ----------------------------------------------------------------------------------------------


def _synthetic_png() -> bytes:
    """PNG magic plus a marker. Not a picture of a person."""
    return b"\x89PNG\r\n\x1a\nSYNTH9f3c"


def _synthetic_mp4() -> bytes:
    return b"\x00\x00\x00\x18ftypmp42" + b"clip" + b"0" * 8


def _media_ids(home: Path) -> set[str]:
    folder = Path(home) / "media"
    if not folder.is_dir():
        return set()
    return {path.name for path in folder.iterdir() if path.is_file() and not path.name.endswith(".json")}


class PipelineBox(Box):
    """Box whose post_message is the real desktop method, with no model thread."""

    def __init__(self, home: Path):
        super().__init__(home)
        self.runs = {}
        self._user_message = Host._user_message.__get__(self, PipelineBox)
        self._text_reply_fields = Host._text_reply_fields.__get__(self, PipelineBox)
        self._hero_dm = Host._hero_dm.__get__(self, PipelineBox)
        self._accept_ui_tab = Host._accept_ui_tab.__get__(self, PipelineBox)

    def _start_run(self, room, text, reply_to, run):
        self.calls.append(("run", text))
        return run

    def post_message(self, room_id, text, images=None, reply_to="", reply_media_id="",
                     reply_message_id="", target_agent_id="", *, source="desktop", ui_tab="",
                     phone_apk=False):
        self.calls.append(("post", room_id, text, images, {"source": source}))
        return Host.post_message(
            self, room_id, text, images, reply_to, reply_media_id, reply_message_id,
            target_agent_id, source=source, ui_tab=ui_tab, phone_apk=phone_apk,
        )


def _pipeline(tmp_path, *, adult=True):
    host = PipelineBox(tmp_path / "home")
    _seed(host)
    born = date(1990, 1, 1) if adult else date(2015, 1, 1)
    save_profile(host.store.home, Profile("Alex", born))
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], ping_interval=20)
    snap = runtime.apply(_on(port))
    assert snap["running"], snap["status"]
    return host, runtime, port


def _form(*files, text="look", client_id=""):
    form = aiohttp.FormData()
    form.add_field("text", text)
    form.add_field("client_id", client_id)
    for raw, name in files:
        form.add_field("file", raw, filename=name, content_type="application/octet-stream")
    return form


async def _post_form(session, url, form, token="", expect=202):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with session.post(url, data=form, headers=headers) as resp:
        raw = await resp.read()
        try:
            data = json.loads(raw.decode() or "null")
        except ValueError:
            data = raw
        assert resp.status == expect, (resp.status, data)
        return data


def test_attachment_upload_requires_a_token(phone, caplog):
    host, _runtime, port = phone
    caplog.set_level(logging.DEBUG)
    base = f"http://127.0.0.1:{port}"
    before = len(host.calls)
    media_before = _media_ids(host.store.home)

    async def go():
        async with _session() as session:
            denied = await _post_form(
                session, base + "/api/v1/chats/room1/messages",
                _form((_synthetic_png(), "note.png"), text="nope"),
                expect=401,
            )
            assert denied["error"] == "unauthorized"
            also = await _json(
                session, "POST", base + "/api/v1/chats/room1/messages",
                body={"text": "nope", "attachments": [{
                    "name": "note.png",
                    "b64": base64.b64encode(_synthetic_png()).decode("ascii"),
                }]},
                expect=401,
            )
            assert also["error"] == "unauthorized"

    _run(go())
    assert len(host.calls) == before
    assert _media_ids(host.store.home) == media_before
    assert b"SYNTH9f3c".decode() not in caplog.text


def test_attachment_upload_uses_the_desktop_pipeline(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    host, runtime, port = _pipeline(tmp_path, adult=True)
    seen = {"n": 0}
    real_clean = attachment_rules.clean

    def _clean(items):
        seen["n"] += 1
        return real_clean(items)

    monkeypatch.setattr(attachment_rules, "clean", _clean)
    base = f"http://127.0.0.1:{port}"
    try:
        code = runtime.snapshot()["code"]

        async def go():
            async with _session() as session:
                paired = await _json(session, "POST", base + "/api/v1/pair",
                                     body={"code": code, "device_name": "Phone"})
                token = paired["token"]
                url = base + "/api/v1/chats/room1/messages"
                async with session.ws_connect(base + f"/api/v1/stream?token={token}") as ws:
                    hello = await ws.receive_json()
                    assert hello["type"] == "hello"
                    sent = await _post_form(
                        session, url,
                        _form(
                            (_synthetic_png(), "../../quiet-note.png"),
                            (_synthetic_mp4(), "clip.mp4"),
                            text="look", client_id="c-files",
                        ),
                        token=token,
                    )
                    assert sent["client_id"] == "c-files" and sent["message_id"]
                    again = await _post_form(
                        session, url,
                        _form((_synthetic_png(), "quiet-note.png"), text="look", client_id="c-files"),
                        token=token,
                    )
                    assert again["message_id"] == sent["message_id"]
                    frames = await _take(ws, 6, timeout=3)
                page = await _json(session, "GET", base + "/api/v1/chats/room1/messages?limit=20", token=token)
                named = [
                    row for row in page["messages"]
                    if any(att.get("name") in {"quiet-note.png", "clip.mp4"} for att in row["attachments"])
                ]
                assert [row["text"] for row in named] == ["look", ""]
                assert named[0]["attachments"][0]["kind"] == "image"
                assert named[1]["attachments"][0]["kind"] == "file"
                assert named[1]["attachments"][0]["name"] == "clip.mp4"
                shot = base + named[0]["attachments"][0]["url"]
                async with session.get(shot, headers={"Authorization": f"Bearer {token}"}) as ok:
                    assert ok.status == 200
                    assert await ok.read() == _synthetic_png()
                solo = await _json(
                    session, "POST", url, token=token,
                    body={"text": "", "client_id": "c-json", "attachments": [{
                        "name": "other.png",
                        "mime": "text/plain",
                        "b64": base64.b64encode(_synthetic_png()).decode("ascii"),
                    }]},
                    expect=202,
                )
                assert solo["message_id"]
                return token, frames

        token, frames = _run(go())
    finally:
        runtime.stop()

    posts = [row for row in host.calls if row[0] == "post"]
    assert len(posts) == 2  # the retry reused client_id and did not send again
    assert posts[0][2] == "look"
    assert posts[0][4]["source"] == "desktop"
    decoded = [base64.b64decode(item["b64"]) for item in posts[0][3]]
    assert decoded == [_synthetic_png(), _synthetic_mp4()]
    assert [item["name"] for item in posts[0][3]] == ["quiet-note.png", "clip.mp4"]
    assert seen["n"] == 2  # multipart send and the JSON send; the retry did not call clean
    created = [
        frame["message"] for frame in frames
        if frame.get("type") == "message.created"
        and any(att.get("name") == "quiet-note.png" for att in frame.get("message", {}).get("attachments") or [])
    ]
    assert created and created[0]["attachments"][0]["kind"] == "image"
    assert created[0]["status"] == "done"
    blob = _synthetic_png().decode("latin1")
    assert "SYNTH9f3c" not in caplog.text
    assert token not in caplog.text
    assert blob not in json.dumps(frames)


def test_attachment_upload_enforces_limits_and_the_age_gate(tmp_path, monkeypatch):
    image_cap = attachment_rules.MAX_IMAGE_BYTES
    video_cap = attachment_rules.MAX_VIDEO_BYTES
    host, runtime, port = _pipeline(tmp_path, adult=True)
    seen = {"n": 0}
    real_clean = attachment_rules.clean

    def _clean(items):
        seen["n"] += 1
        return real_clean(items)

    monkeypatch.setattr(attachment_rules, "clean", _clean)
    base = f"http://127.0.0.1:{port}/api/v1/chats/room1/messages"
    try:
        code = runtime.snapshot()["code"]

        async def go():
            async with _session() as session:
                paired = await _json(session, "POST", f"http://127.0.0.1:{port}/api/v1/pair",
                                     body={"code": code, "device_name": "Phone"})
                token = paired["token"]
                junk = await _post_form(
                    session, base, _form((b"not a picture or a clip", "notes.pdf"), text="no"),
                    token=token, expect=400,
                )
                assert junk["error"] == "bad_request"
                assert "only pictures" in junk["detail"]
                too_many = await _post_form(
                    session, base,
                    _form(*[(_synthetic_png(), f"n{i}.png") for i in range(attachment_rules.MAX_ATTACHMENTS + 1)]),
                    token=token, expect=400,
                )
                assert "at most" in too_many["detail"]
                return token

        token = _run(go())
        assert seen["n"] == 2
        assert _media_ids(host.store.home) == {host.media_id}
        assert [row["id"] for row in host.store.list_messages("room1")] == ["m1", "m2", "m3", "m4"]

        # Under the clip ceiling, so the bytes reach attachments.clean, which applies the picture ceiling.
        monkeypatch.setattr(attachment_rules, "MAX_IMAGE_BYTES", 8)

        async def oversized():
            async with _session() as session:
                refused = await _post_form(
                    session, base, _form((_synthetic_png(), "big.png"), text="too big"),
                    token=token, expect=400,
                )
                assert refused["error"] == "bad_request"
                assert "too large" in refused["detail"]

        _run(oversized())
        assert seen["n"] == 3
        assert _media_ids(host.store.home) == {host.media_id}

        # A clip past the desktop clip ceiling is refused before it is copied into the send list.
        monkeypatch.setattr(attachment_rules, "MAX_VIDEO_BYTES", 4)
        seen["before_clip"] = seen["n"]

        async def clip_cap():
            async with _session() as session:
                refused = await _post_form(
                    session, base, _form((_synthetic_mp4(), "clip.mp4"), text="clip"),
                    token=token, expect=400,
                )
                assert refused["error"] == "bad_request"
                assert "too large" in refused["detail"]

        _run(clip_cap())
        assert seen["n"] == seen["before_clip"]
        assert _media_ids(host.store.home) == {host.media_id}
    finally:
        runtime.stop()

    monkeypatch.setattr(attachment_rules, "MAX_IMAGE_BYTES", image_cap)
    monkeypatch.setattr(attachment_rules, "MAX_VIDEO_BYTES", video_cap)
    minor_host, minor_runtime, minor_port = _pipeline(tmp_path / "minor", adult=False)
    calls = {"n": 0}

    def _clean_minor(items):
        calls["n"] += 1
        return real_clean(items)

    monkeypatch.setattr(attachment_rules, "clean", _clean_minor)
    try:
        code = minor_runtime.snapshot()["code"]
        before = _media_ids(minor_host.store.home)

        async def minor():
            async with _session() as session:
                paired = await _json(
                    session, "POST", f"http://127.0.0.1:{minor_port}/api/v1/pair",
                    body={"code": code, "device_name": "Phone"},
                )
                token = paired["token"]
                url = f"http://127.0.0.1:{minor_port}/api/v1/chats/room1/messages"
                refused = await _post_form(
                    session, url, _form((_synthetic_png(), "note.png")),
                    token=token, expect=403,
                )
                assert refused["error"] == "forbidden"
                allowed = await _json(session, "POST", url, token=token, body={"text": "just words"}, expect=202)
                assert allowed["message_id"]

        _run(minor())
        assert calls["n"] == 0
        assert _media_ids(minor_host.store.home) == before
    finally:
        minor_runtime.stop()


def test_settings_toggle_starts_and_stops(qtbot, tmp_path):
    from waerhouse.mobile.service import MobileService
    from waerhouse.ui.mobile_settings import MobileSettingsPanel

    host = Box(tmp_path)
    service = MobileService(host)
    panel = MobileSettingsPanel(service)
    qtbot.addWidget(panel)
    port = _free_port()
    panel.port.setValue(port)
    panel.loopback.setChecked(True)
    assert service.runtime.running is False
    panel.toggle.setChecked(True)
    qtbot.waitUntil(lambda: service.runtime.running, timeout=8000)
    assert "127.0.0.1" in panel.bound.text()
    assert panel.code.text().isdigit() and len(panel.code.text()) == 6
    assert panel.qr.pixmap() is not None and not panel.qr.pixmap().isNull()
    saved = host.store.settings()
    assert saved["mobile_enabled"] is True
    assert saved["mobile_allow_loopback"] is True
    assert saved["mobile_port"] == port
    panel.toggle.setChecked(False)
    qtbot.waitUntil(lambda: not service.runtime.running, timeout=8000)
    assert host.store.settings()["mobile_enabled"] is False
    service.stop()
