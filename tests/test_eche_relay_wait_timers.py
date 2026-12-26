"""Hosted Eche relay wait timers. Fakes only: no Discord, no broker, no model."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

from tests.test_eche_phase1 import RELAY_KEY, UID, _dm
from waerhouse.eche.runtime import waerhouse_eche_relay as relay

CHANNEL = "155555555555555555"
OTHER = "177777777777777777"
MESSAGE = "166666666666666666"
JOB = "job_wait_1"


class _Posted:
    def __init__(self, channel, text):
        self.channel = channel
        self.content = text
        self.edits = []
        self.deleted = False

    def edit(self, content=None, **_kwargs):
        self.content = content
        self.edits.append(content)

    def delete(self):
        self.deleted = True
        if self in self.channel.sent:
            self.channel.sent.remove(self)


class _Channel:
    def __init__(self, channel_id):
        self.id = int(channel_id)
        self.sent = []

    def send(self, text):
        posted = _Posted(self, text)
        self.sent.append(posted)
        return posted


class _Bot:
    def __init__(self, *channels):
        self.channels = {int(channel.id): channel for channel in channels}
        self.lookups = []

    def get_channel(self, channel_id):
        self.lookups.append(int(channel_id))
        return self.channels.get(int(channel_id))


def _hint(channel_id=CHANNEL, message_id=MESSAGE):
    return {
        "platform": "discord",
        "channel_id": channel_id,
        "thread_id": None,
        "message_id": message_id,
        "label": None,
    }


def _event(kind, **data):
    payload = {"job_id": JOB, "position": 2, "eta_s": 22.0, "channel_hint": _hint()}
    payload.update(data)
    return {"event": kind, "data": payload}


def _reset():
    relay.reset_wait_notices()
    relay._MONO["now"] = None


def test_channel_hint_comes_from_the_signed_post_channel():
    post = {
        "discord_channel_id": CHANNEL,
        "discord_message_id": MESSAGE,
        "room": "eche-dm",
    }
    hint = relay.channel_hint_from_signed_post(post)
    assert hint["platform"] == "discord"
    assert hint["channel_id"] == CHANNEL
    assert hint["message_id"] == MESSAGE
    assert relay.channel_hint_from_signed_post({"discord_channel_id": ""}) is None
    assert relay.channel_hint_from_signed_post({}) is None


def test_a_hosted_turn_binds_channel_hint_from_the_inbox_request(tmp_path):
    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    seen = []
    bound = []

    fake_origin = ModuleType("core.turn_origin")

    def bind_hosted(**fields):
        bound.append(fields)

        class _Bind:
            def __enter__(self):
                return fields

            def __exit__(self, *_args):
                return False

        return _Bind()

    fake_origin.bind_hosted = bind_hosted
    fake_core = ModuleType("core")
    previous_core = sys.modules.get("core")
    previous_origin = sys.modules.get("core.turn_origin")
    sys.modules["core"] = fake_core
    sys.modules["core.turn_origin"] = fake_origin

    def build(*_args, **_kwargs):
        return "prompt"

    def call(*_args, **_kwargs):
        seen.append(relay.current_hosted_channel_hint())
        return SimpleNamespace(reply="ok", quota=None)

    try:
        reply = asyncio.run(relay.handle_request(
            None,
            {
                "id": "hosted-1",
                "origin": "owner",
                "run_id": "run-hosted",
                "room": "Eche",
                "room_id": "eche-dm",
                "discord_channel_id": CHANNEL,
                "discord_message_id": MESSAGE,
                "messages": [{"role": "user", "content": "hello"}],
            },
            owner_uid=UID, username="owner", state=relay.TurnState(), call=call, build=build,
        ))
        assert reply == "ok"
        assert seen == [{
            "platform": "discord",
            "channel_id": CHANNEL,
            "thread_id": None,
            "message_id": MESSAGE,
            "label": None,
        }]
        assert bound and bound[0]["discord_channel_id"] == CHANNEL
        assert bound[0]["discord_message_id"] == MESSAGE
        assert relay.current_hosted_channel_hint() is None
    finally:
        relay._POSTS["dir"] = None
        if previous_core is None:
            sys.modules.pop("core", None)
        else:
            sys.modules["core"] = previous_core
        if previous_origin is None:
            sys.modules.pop("core.turn_origin", None)
        else:
            sys.modules["core.turn_origin"] = previous_origin
        _reset()


def _retired_test_wait_timer_posts_only_to_the_hinted_channel():
    hinted = _Channel(CHANNEL)
    other = _Channel(OTHER)
    bot = _Bot(hinted, other)
    _reset()
    try:
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer")))
        assert len(hinted.sent) == 1
        assert other.sent == []
        assert "position 2" in hinted.sent[0].content
        assert "about 22s" in hinted.sent[0].content
        assert bot.lookups == [int(CHANNEL)]
        assert OTHER not in {str(item) for item in bot.lookups}
    finally:
        _reset()


def test_missing_channel_hint_posts_nothing():
    hinted = _Channel(CHANNEL)
    other = _Channel(OTHER)
    bot = _Bot(hinted, other)
    _reset()
    try:
        asyncio.run(relay.forward_scheduler_event(
            bot, _event("job.wait_timer", channel_hint=None),
        ))
        asyncio.run(relay.forward_scheduler_event(
            bot, {"event": "job.wait_timer", "data": {"job_id": JOB, "position": 1, "eta_s": 5}},
        ))
        asyncio.run(relay.forward_scheduler_event(
            bot, _event("job.wait_timer", channel_hint={"platform": "discord"}),
        ))
        assert hinted.sent == []
        assert other.sent == []
        assert bot.lookups == []
    finally:
        _reset()


def _retired_test_wait_notice_edits_are_rate_limited():
    hinted = _Channel(CHANNEL)
    bot = _Bot(hinted)
    clock = {"t": 100.0}
    relay.reset_wait_notices()
    relay._MONO["now"] = lambda: clock["t"]
    try:
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer", position=3, eta_s=40)))
        assert len(hinted.sent) == 1
        first = hinted.sent[0]
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer", position=2, eta_s=20)))
        assert first.edits == []
        clock["t"] = 104.9
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer", position=1, eta_s=8)))
        assert first.edits == []
        clock["t"] = 105.0
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer", position=1, eta_s=8)))
        assert first.edits
        assert "next in line" in first.edits[-1]
        assert "about 8s" in first.edits[-1]
        assert len(hinted.sent) == 1
    finally:
        _reset()


def _retired_test_wait_notice_is_removed_on_granted_started_or_failure():
    hinted = _Channel(CHANNEL)
    bot = _Bot(hinted)
    _reset()
    try:
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer")))
        posted = hinted.sent[0]
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.granted", channel_hint=_hint())))
        assert posted.deleted is True
        assert hinted.sent == []

        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer", job_id="job_wait_2")))
        started = hinted.sent[0]
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.started", job_id="job_wait_2")))
        assert started.deleted is True

        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer", job_id="job_wait_3")))
        failed = hinted.sent[0]
        asyncio.run(relay.forward_scheduler_event(
            bot, _event("job.failed", job_id="job_wait_3", error_code="queue-timeout"),
        ))
        assert failed.deleted is True or failed.content == "The wait ended."
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer", job_id="job_wait_3")))
        assert failed.deleted is True or failed.content == "The wait ended."
    finally:
        _reset()


def _retired_test_a_later_hint_for_another_channel_does_not_move_the_notice():
    hinted = _Channel(CHANNEL)
    other = _Channel(OTHER)
    bot = _Bot(hinted, other)
    _reset()
    try:
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.wait_timer")))
        asyncio.run(relay.forward_scheduler_event(
            bot, _event("job.wait_timer", channel_hint=_hint(OTHER), position=1, eta_s=4),
        ))
        assert len(hinted.sent) == 1
        assert other.sent == []
        assert hinted.sent[0].edits == []
    finally:
        _reset()


def test_owner_routing_and_gate_are_unchanged(tmp_path, monkeypatch):
    from tests.test_discord_eche_route import HOME, _install, _clear_posts, _eche_world, _guild

    agents, providers, rooms = _eche_world()
    rooms.append({"id": "eche-dm", "name": "Eche", "kind": "dm", "member_ids": ["eche"]})
    _install(tmp_path, monkeypatch, agents=agents, providers=providers, rooms=rooms)
    try:
        post = relay.accept_owner_message(
            _guild("hello from discord"), UID, key=RELAY_KEY, nonce="ab" * 16, created=1_700_000_000.0,
        )
        assert post is not None
        assert post["room"] == "eche-dm"
        assert post["discord_channel_id"] == CHANNEL
        hint = relay.channel_hint_from_signed_post(post)
        assert hint["channel_id"] == CHANNEL
        stranger = _dm("223456789012345678", "nope")
        assert relay.accept_owner_message(stranger, UID, key=RELAY_KEY, nonce="cd" * 16) is None
        elsewhere = _dm(UID, "nope")
        elsewhere.guild = SimpleNamespace(id=222)
        elsewhere.channel = SimpleNamespace(type=0, id=int(CHANNEL))
        monkeypatch.setenv("HOME_SERVER_ID", HOME)
        assert relay.owner_skip_reason(elsewhere, UID) == "not the home server"
    finally:
        _clear_posts()


# --- hourglass-only: the relay posts no wait text at all -------------------

def _assert_nothing_sent(*channels):
    for channel in channels:
        assert channel.sent == []


def test_zero_wait_queued_event_posts_no_text_notice():
    """Eche emits job.queued (position 1, behind false) for every local job."""
    hinted = _Channel(CHANNEL)
    bot = _Bot(hinted)
    _reset()
    try:
        asyncio.run(relay.forward_scheduler_event(
            bot, _event("job.queued", position=1, eta_s=20.0, behind=False),
        ))
        asyncio.run(relay.forward_scheduler_event(bot, _event("job.started")))
        _assert_nothing_sent(hinted)
        assert bot.lookups == []
    finally:
        _reset()


def test_short_and_long_waits_post_no_text_notice_either():
    hinted = _Channel(CHANNEL)
    other = _Channel(OTHER)
    bot = _Bot(hinted, other)
    _reset()
    try:
        for kind in ("job.queued", "job.wait_timer", "queued", "wait_timer"):
            asyncio.run(relay.forward_scheduler_event(
                bot, _event(kind, position=3, eta_s=40.0, behind=True),
            ))
        for kind in ("job.granted", "job.started", "job.failed", "job.released"):
            asyncio.run(relay.forward_scheduler_event(bot, _event(kind)))
        _assert_nothing_sent(hinted, other)
        assert bot.lookups == []
        assert relay._WAIT_NOTICES == {}
    finally:
        _reset()


def test_relay_source_has_no_wait_text_send_path_reachable():
    import inspect

    src = inspect.getsource(relay.forward_scheduler_event)
    body = src.split('"""', 2)[-1]
    assert "return" in body.split("kind, data")[0]
