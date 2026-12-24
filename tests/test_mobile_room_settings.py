"""Phone room settings: chat mode and sandbox, mirroring the desktop room header."""

import pytest

from tests.test_mobile import _base, _json, _run, _session, _token, phone  # noqa: F401


def _seed_more(host):
    for agent_id, name in (("beck", "Beck"), ("nia", "Nia")):
        host.store.upsert_agent({"id": agent_id, "name": name, "model": "local", "enabled": True, "toolsets_v": 1})
    room = host.store.get_room("room2")
    room["sandbox_locked"] = True
    host.store.upsert_room(room)


def test_room_settings_need_a_token(phone):
    host, runtime, port = phone
    base = _base(port)

    async def go():
        async with _session() as session:
            await _json(session, "GET", base + "/api/v1/chats/room2/settings", expect=401)
            await _json(session, "PATCH", base + "/api/v1/chats/room2/settings",
                        body={"chat_mode": "all"}, expect=401)

    _run(go())


def test_room_settings_show_desktop_chat_modes(phone):
    host, runtime, port = phone
    _seed_more(host)
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            got = await _json(session, "GET", base + "/api/v1/chats/room2/settings", token=token)
            s = got["settings"]
            assert [o["label"] for o in s["chat_mode_options"]] == [
                "First agent replies", "All agents reply", "Nobody replies", "Collaboration", "Delegation",
            ]
            assert s["chat_mode"] == "first"
            assert s["sandbox_locked"] is True
            assert s["workspace_is_default"] is True
            dm = await _json(session, "GET", base + "/api/v1/chats/room1/settings", token=token)
            assert "Delegation" not in [o["label"] for o in dm["settings"]["chat_mode_options"]]
            await _json(session, "GET", base + "/api/v1/chats/nope/settings", token=token, expect=404)

    _run(go())


def test_room_settings_change_chat_mode_and_delegation(phone):
    host, runtime, port = phone
    _seed_more(host)
    base = _base(port)
    url = base + "/api/v1/chats/room2/settings"

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            for mode in ("all", "none", "collab", "first"):
                got = await _json(session, "PATCH", url, token=token, body={"chat_mode": mode})
                assert got["settings"]["chat_mode"] == mode
                assert host.store.get_room("room2")["default_reply"] == mode
            for bad in ({"chat_mode": "eval"}, {"chat_mode": "party"}, {"chat_mode": 3}, {"chat_mode": "beck"}, {}):
                await _json(session, "PATCH", url, token=token, body=bad, expect=400)
            await _json(session, "PATCH", url, token=token, body={"chat_mode": "all", "name": "x"}, expect=400)
            await _json(session, "PATCH", url, token=token, body={"delegation": {}}, expect=400)
            # Delegation needs a Worker and a Delegator, like the desktop switch dialog.
            await _json(session, "PATCH", url, token=token, body={"chat_mode": "delegation"}, expect=400)
            await _json(session, "PATCH", url, token=token, body={
                "chat_mode": "delegation", "delegation": {"worker_id": "ada", "delegator_id": "ada"}}, expect=400)
            got = await _json(session, "PATCH", url, token=token, body={
                "chat_mode": "delegation",
                "delegation": {"worker_id": "ada", "delegator_id": "nia", "max_rounds": 3},
            })
            assert got["settings"]["chat_mode"] == "delegation"
            assert "nia" in got["settings"]["member_ids"]  # desktop adds the Delegator to the chat
            room = host.store.get_room("room2")
            assert room["mode"] == "delegation"
            assert room["delegation"]["delegator_id"] == "nia"
            assert room["delegation"]["max_rounds"] == 3
            assert "Delegation chat" in got["settings"]["chat_mode_note"]
            # Leaving delegation clears the mode, as the desktop does.
            got = await _json(session, "PATCH", url, token=token, body={"chat_mode": "all"})
            assert got["settings"]["chat_mode"] == "all"
            assert str(host.store.get_room("room2").get("mode") or "") == ""
            await _json(session, "PATCH", base + "/api/v1/chats/room1/settings", token=token,
                        body={"chat_mode": "delegation"}, expect=400)
            await _json(session, "PATCH", base + "/api/v1/chats/nope/settings", token=token,
                        body={"chat_mode": "all"}, expect=404)

    _run(go())


def test_room_settings_sandbox_unlock_needs_confirm(phone, tmp_path):
    host, runtime, port = phone
    _seed_more(host)
    base = _base(port)
    url = base + "/api/v1/chats/room2/settings"

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            await _json(session, "PATCH", url, token=token, body={"sandbox_locked": False}, expect=400)
            assert host.store.get_room("room2")["sandbox_locked"] is True
            await _json(session, "PATCH", url, token=token,
                        body={"sandbox_locked": "no", "confirm_unlock": True}, expect=400)
            got = await _json(session, "PATCH", url, token=token,
                              body={"sandbox_locked": False, "confirm_unlock": True})
            assert got["settings"]["sandbox_locked"] is False
            assert host.store.get_room("room2")["sandbox_locked"] is False
            got = await _json(session, "PATCH", url, token=token, body={"sandbox_locked": True})
            assert got["settings"]["sandbox_locked"] is True
            # Workspace uses the desktop refusal rules.
            await _json(session, "PATCH", url, token=token, body={"workspace": "/"}, expect=400)
            await _json(session, "PATCH", url, token=token, body={"workspace": 5}, expect=400)
            folder = str(tmp_path / "ws_room2")
            got = await _json(session, "PATCH", url, token=token, body={"workspace": folder})
            assert got["settings"]["workspace"] == folder
            assert host.store.get_room("room2")["workspace"] == folder
            got = await _json(session, "PATCH", url, token=token, body={"workspace": ""})
            assert got["settings"]["workspace_is_default"] is True
            # A refused change writes nothing else from the same request.
            await _json(session, "PATCH", url, token=token,
                        body={"chat_mode": "none", "sandbox_locked": False}, expect=400)
            assert host.store.get_room("room2").get("default_reply", "first") == "first"

    _run(go())


def test_eval_chat_mode_is_locked(phone):
    host, runtime, port = phone
    _seed_more(host)
    room = host.store.get_room("room2")
    room["mode"] = "eval"
    host.store.upsert_room(room)
    base = _base(port)

    async def go():
        async with _session() as session:
            token = await _token(session, runtime, port)
            got = await _json(session, "GET", base + "/api/v1/chats/room2/settings", token=token)
            assert got["settings"]["chat_mode"] == "eval"
            assert got["settings"]["chat_mode_enabled"] is False
            await _json(session, "PATCH", base + "/api/v1/chats/room2/settings", token=token,
                        body={"chat_mode": "all"}, expect=400)

    _run(go())
