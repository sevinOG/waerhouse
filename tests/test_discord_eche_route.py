"""Discord owner traffic is filed in the Eche DM. Mocks only: no Discord, no model, no image generation."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from tests.test_eche_phase1 import RELAY_KEY, UID, UID2, _Msg, _dm
from tests.test_rooms import _agent
from waerhouse import bridge
from waerhouse.agents import agent_from_dict
from waerhouse.eche.runtime import waerhouse_eche_relay as relay
from waerhouse.providers.eche import EcheProvider, set_running
from waerhouse.rooms import RoomEngine, Run

CHANNEL = "155555555555555555"
MESSAGE = "166666666666666666"
HOME = "111"
PHRASE = "private phrase from discord"
TOKEN_URL = "https://cdn.discordapp.com/attachments/secret-token"


def _install(tmp_path, monkeypatch, *, agents, providers, rooms, settings=None):
    monkeypatch.setattr(relay, "default_home", lambda: tmp_path)
    monkeypatch.setenv("HOME_SERVER_ID", HOME)
    (tmp_path / "agents.json").write_text(json.dumps({"agents": agents}), encoding="utf-8")
    (tmp_path / "providers.json").write_text(json.dumps({"providers": providers}), encoding="utf-8")
    (tmp_path / "rooms.json").write_text(json.dumps({"rooms": rooms}), encoding="utf-8")
    if settings is not None:
        (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"


def _clear_posts():
    relay._POSTS["dir"] = None


def _eche_world():
    return (
        [
            {"id": "orca", "name": "Orca", "provider_id": "p-llama", "kind": "chat"},
            {"id": "eche", "name": "Eche", "provider_id": "p-eche", "kind": "chat"},
        ],
        [
            {"id": "p-llama", "kind": "llamacpp"},
            {"id": "p-eche", "kind": "eche"},
        ],
        [
            {"id": "main-room", "name": "Main", "kind": "room", "member_ids": ["orca"]},
            {"id": "main-dm", "name": "Main", "kind": "dm", "member_ids": ["orca"]},
        ],
    )


def _stamp(message):
    message.id = int(MESSAGE)
    channel = getattr(message, "channel", None)
    if channel is not None and not getattr(channel, "id", None):
        channel.id = int(CHANNEL)
    return message


def _guild(content, *, channel_type=0):
    message = _dm(UID, content)
    message.guild = _Msg(id=int(HOME))
    message.channel = _Msg(type=channel_type, id=int(CHANNEL))
    message.id = int(MESSAGE)
    return message


def _accept(message):
    return relay.accept_owner_message(message, UID, key=RELAY_KEY, nonce="ab" * 16, created=1_700_000_000.0)


def _posts(tmp_path):
    root = tmp_path / "bridge" / "posts"
    if not root.is_dir():
        return []
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob("*.json"))]


def _rooms(tmp_path):
    return json.loads((tmp_path / "rooms.json").read_text(encoding="utf-8"))["rooms"]


def test_a_home_guild_mention_is_routed_to_the_eche_dm_not_main(tmp_path, monkeypatch, capsys):
    agents, providers, rooms = _eche_world()
    rooms.append({"id": "eche-dm", "name": "Eche", "kind": "dm", "member_ids": ["eche"]})
    _install(tmp_path, monkeypatch, agents=agents, providers=providers, rooms=rooms)
    try:
        post = _accept(_guild(f"@Eche {PHRASE}"))
        assert post is not None
        assert post["room"] == "eche-dm"
        assert post["room"] != "main-dm"
        assert post["discord_channel_id"] == CHANNEL
        assert post["discord_message_id"] == MESSAGE
        err = capsys.readouterr().err
        assert "Discord message routed to chat_id=eche-dm via=guild" in err
        assert PHRASE not in err
        assert TOKEN_URL not in err
        assert RELAY_KEY not in err
    finally:
        _clear_posts()


def test_a_discord_dm_is_routed_to_the_eche_dm_not_main(tmp_path, monkeypatch, capsys):
    agents, providers, rooms = _eche_world()
    rooms.append({"id": "eche-dm", "name": "Eche", "kind": "dm", "member_ids": ["eche"]})
    _install(tmp_path, monkeypatch, agents=agents, providers=providers, rooms=rooms)
    try:
        shapes = []
        direct = _dm(UID, PHRASE)
        direct.channel = _Msg(type="dm", id=int(CHANNEL))
        shapes.append(direct)

        class _Kind:
            value = 1
            name = "private"

        private = _dm(UID, PHRASE)
        private.channel = _Msg(type=_Kind(), id=int(CHANNEL))
        private.guild = None
        shapes.append(private)

        class DMChannel:
            def __init__(self):
                self.id = int(CHANNEL)
                self.type = None

        named = _dm(UID, PHRASE)
        named.channel = DMChannel()
        named.guild = None
        shapes.append(named)

        group = _dm(UID, PHRASE)
        group.channel = _Msg(type=3, id=int(CHANNEL))
        group.guild = None
        shapes.append(group)

        for message in shapes:
            _stamp(message)
            post = _accept(message)
            assert post is not None
            assert post["room"] == "eche-dm"
            assert post["room"] != "main-dm"
        err = capsys.readouterr().err
        assert err.count("Discord message routed to chat_id=eche-dm via=dm") == 4
        assert "via=guild" not in err
        assert PHRASE not in err
        assert "main-dm" not in err
    finally:
        _clear_posts()


def test_a_missing_eche_dm_is_created_and_main_is_left_alone(tmp_path, monkeypatch, capsys):
    agents, providers, rooms = _eche_world()
    _install(tmp_path, monkeypatch, agents=agents, providers=providers, rooms=rooms,
             settings={"main_agent_id": "orca", "eche_room_id": "main-dm"})
    try:
        first = relay.resolve_eche_dm()
        second = relay.resolve_eche_dm()
        assert first[0] and first[0] != "main-dm" and first[0] == second[0]
        assert first[1] == ""
        stored = _rooms(tmp_path)
        main = next(row for row in stored if row["id"] == "main-dm")
        assert main["member_ids"] == ["orca"] and main["name"] == "Main"
        created = [row for row in stored if row["id"] == first[0]]
        assert len(created) == 1
        assert created[0]["member_ids"] == ["eche"]
        assert created[0]["kind"] == "dm"
        assert created[0]["name"] == "Eche"
        settings = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
        assert settings["eche_room_id"] == first[0]
        assert settings["eche_agent_id"] == "eche"
        assert settings["main_agent_id"] == "orca"
        post = _accept(_stamp(_dm(UID, PHRASE)))
        assert post["room"] == first[0]
        err = capsys.readouterr().err
        assert f"Discord message routed to chat_id={first[0]} via=dm" in err
        assert PHRASE not in err
        assert len([row for row in _rooms(tmp_path) if row.get("member_ids") == ["eche"]]) == 1
    finally:
        _clear_posts()


def test_eche_sharing_main_does_not_use_main(tmp_path, monkeypatch):
    """The old fallback returned the first room that merely contained Eche, which was Main."""
    agents, providers, _rooms_unused = _eche_world()
    rooms = [
        {"id": "main-dm", "name": "Main", "kind": "dm", "member_ids": ["orca", "eche"]},
        {"id": "lab", "name": "Lab", "kind": "room", "member_ids": ["orca", "eche"]},
    ]
    _install(tmp_path, monkeypatch, agents=agents, providers=providers, rooms=rooms,
             settings={"main_agent_id": "orca"})
    try:
        room_id, why = relay.resolve_eche_dm()
        assert why == ""
        assert room_id not in {"main-dm", "lab"}
        stored = _rooms(tmp_path)
        chosen = next(row for row in stored if row["id"] == room_id)
        assert chosen["member_ids"] == ["eche"]
        assert chosen["kind"] == "dm"
        main = next(row for row in stored if row["id"] == "main-dm")
        assert main["member_ids"] == ["orca", "eche"]
        again, _why = relay.resolve_eche_dm()
        assert again == room_id
    finally:
        _clear_posts()


def test_no_eche_agent_fails_closed_and_a_corrupt_file_is_not_overwritten(tmp_path, monkeypatch, capsys):
    _install(
        tmp_path, monkeypatch,
        agents=[{"id": "orca", "name": "Orca", "provider_id": "p-llama", "kind": "chat"}],
        providers=[{"id": "p-llama", "kind": "llamacpp"}],
        rooms=[{"id": "main-dm", "name": "Main", "kind": "dm", "member_ids": ["orca"]}],
        settings={"main_agent_id": "orca"},
    )
    try:
        room_id, why = relay.resolve_eche_dm()
        assert room_id == "" and why == "no Eche agent"
        post = _accept(_dm(UID, PHRASE))
        assert post is None
        assert _posts(tmp_path) == []
        assert _rooms(tmp_path) == [{"id": "main-dm", "name": "Main", "kind": "dm", "member_ids": ["orca"]}]
        err = capsys.readouterr().err
        assert "Discord message skipped: no Eche agent" in err
        assert PHRASE not in err
        assert "main-dm" not in err

        (tmp_path / "rooms.json").write_text("{", encoding="utf-8")
        (tmp_path / "agents.json").write_text(json.dumps({"agents": [
            {"id": "eche", "name": "Eche", "provider_id": "p-eche", "kind": "chat"},
        ]}), encoding="utf-8")
        (tmp_path / "providers.json").write_text(json.dumps({"providers": [
            {"id": "p-eche", "kind": "eche"},
        ]}), encoding="utf-8")
        room_id, why = relay.resolve_eche_dm()
        assert room_id == "" and "could not read" in why
        assert (tmp_path / "rooms.json").read_text(encoding="utf-8") == "{"
        assert _accept(_guild(PHRASE)) is None
        assert _posts(tmp_path) == []
    finally:
        _clear_posts()


def test_an_attachment_and_a_quoted_reply_stay_in_the_eche_dm(tmp_path, monkeypatch, capsys):
    agents, providers, rooms = _eche_world()
    _install(tmp_path, monkeypatch, agents=agents, providers=providers, rooms=rooms)
    try:
        attachment = _dm(UID, "")
        attachment.attachments = [_Msg(filename="photo.png", url=TOKEN_URL)]
        post = _accept(_stamp(attachment))
        assert post is not None and post["room"] != "main-dm"
        assert post["text"] == "[attachment: photo.png]"
        raw = json.dumps(post)
        assert TOKEN_URL not in raw
        assert "secret-token" not in raw

        quoted = _dm(UID, "my words", quoted="someone else said this")
        quoted_post = _accept(_stamp(quoted))
        assert quoted_post["room"] == post["room"]
        assert '<untrusted source="discord">someone else said this</untrusted>' in quoted_post["text"]
        assert "my words" in quoted_post["text"]
        forwarded = relay.forward_message(
            _stamp(_dm(UID, "through the forwarder")), UID, room="main-dm", key=RELAY_KEY, nonce="cd" * 16, created=1_700_000_001.0,
        )
        assert forwarded["room"] == post["room"]
        assert forwarded["room"] != "main-dm"
        err = capsys.readouterr().err
        assert TOKEN_URL not in err and "secret-token" not in err
        assert "photo.png" not in err
        assert "someone else said this" not in err
        assert "my words" not in err
        assert f"Discord message routed to chat_id={post['room']} via=dm" in err
    finally:
        _clear_posts()


def test_the_owner_gate_still_skips_other_people_and_other_guilds(tmp_path, monkeypatch, capsys):
    agents, providers, rooms = _eche_world()
    rooms.append({"id": "eche-dm", "name": "Eche", "kind": "dm", "member_ids": ["eche"]})
    _install(tmp_path, monkeypatch, agents=agents, providers=providers, rooms=rooms)
    try:
        stranger = _dm(UID2, PHRASE)
        assert _accept(stranger) is None
        elsewhere = _dm(UID, PHRASE)
        elsewhere.guild = _Msg(id=222)
        elsewhere.channel = _Msg(type=0, id=int(CHANNEL))
        assert _accept(elsewhere) is None
        assert _posts(tmp_path) == []
        err = capsys.readouterr().err
        assert "Discord message skipped: not the owner" in err
        assert "Discord message skipped: not the home server" in err
        assert "Discord message routed" not in err
        assert PHRASE not in err
        assert _rooms(tmp_path)[-1]["id"] == "eche-dm"
    finally:
        _clear_posts()


def test_an_owner_reply_is_sent_back_to_discord_and_a_non_owner_request_is_not(tmp_path, monkeypatch, capsys):
    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    sent = []

    class _Channel:
        def send(self, text):
            sent.append(text)

    class _Bot:
        def get_channel(self, channel_id):
            assert channel_id == int(CHANNEL)
            return _Channel()

    def build(*_args, **_kwargs):
        return "prompt"

    def call(*_args, **_kwargs):
        return _Msg(reply="model reply text", quota=None)

    try:
        reply = asyncio.run(relay.handle_request(
            _Bot(),
            {
                "id": "r-back",
                "origin": "owner",
                "run_id": "run-back",
                "room": "Eche",
                "room_id": "eche-dm",
                "discord_channel_id": CHANNEL,
                "discord_message_id": MESSAGE,
                "messages": [{"role": "user", "content": PHRASE}],
            },
            owner_uid=UID, username="owner", state=relay.TurnState(), call=call, build=build,
        ))
        assert reply == "model reply text"
        assert sent == ["model reply text"]
        refused = asyncio.run(relay.handle_request(
            _Bot(),
            {
                "id": "r-no",
                "origin": "agent",
                "run_id": "run-no",
                "room": "Eche",
                "room_id": "eche-dm",
                "discord_channel_id": CHANNEL,
                "messages": [{"role": "user", "content": PHRASE}],
            },
            owner_uid=UID, username="owner", state=relay.TurnState(), call=call, build=build,
        ))
        assert refused == relay.REFUSAL
        assert sent == ["model reply text"]
        err = capsys.readouterr().err
        assert "Discord reply sent for chat_id=eche-dm" in err
        assert "model reply text" not in err
        assert PHRASE not in err
        assert RELAY_KEY not in err
    finally:
        _clear_posts()


def test_a_discord_turn_keeps_its_channel_until_the_next_bind(tmp_path):
    saved = []

    def sleep(_seconds):
        for row in bridge.list_requests(tmp_path, bot="eche"):
            if row.get("replied"):
                continue
            bridge.write_reply(row["id"], {"role": "assistant", "content": "pong"}, tmp_path)
            saved.append(bridge.load_request(row["id"], tmp_path))
            return

    set_running(lambda: True)
    try:
        provider = EcheProvider(object(), home=tmp_path, poll_s=0.01, clock=lambda: 0.0, sleep=sleep)
        provider.reply_timeout_s = 30
        agent = agent_from_dict(_agent("eche", "Eche", provider_id="p-eche", bridge_bot="eche"))
        room = {"id": "eche-dm", "name": "Eche"}
        engine = SimpleNamespace(_emit_activity=lambda *_args: None)
        RoomEngine._bind_provider(
            engine, provider, room, agent,
            Run(id="run-1", room_id="eche-dm", origin="owner", source="eche",
                discord_channel_id=CHANNEL, discord_message_id=MESSAGE),
        )
        assert provider.chat([{"role": "user", "content": "hi"}]).text == "pong"
        assert provider.discord_channel_id == CHANNEL
        assert provider.chat([{"role": "user", "content": "and the tool result"}]).text == "pong"
        assert [row.get("discord_channel_id") for row in saved] == [CHANNEL, CHANNEL]
        assert [row.get("discord_message_id") for row in saved] == [MESSAGE, MESSAGE]
        assert [row.get("room_id") for row in saved] == ["eche-dm", "eche-dm"]
        assert all(row.get("origin") == "owner" for row in saved)

        RoomEngine._bind_provider(
            engine, provider, room, agent,
            Run(id="run-2", room_id="eche-dm", origin="owner", source="desktop"),
        )
        assert provider.discord_channel_id == ""
        assert provider.chat([{"role": "user", "content": "local"}]).text == "pong"
        assert "discord_channel_id" not in saved[-1]
        assert saved[-1]["room_id"] == "eche-dm"
    finally:
        set_running(lambda: False)
