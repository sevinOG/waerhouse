"""Phone Eche live feed: read-only, cursor polling, kinds filter, bounded buffer, text only."""

from __future__ import annotations

import asyncio
import queue

import aiohttp

from tests.test_eche_mobile import FakeEche, _pair, fake_eche  # noqa: F401
from tests.test_mobile import phone  # noqa: F401
from waerhouse.eche import feed as feedlib
from waerhouse.eche.process import FEED_LIMIT, EcheProcess
from waerhouse.mobile import eche_view


class FeedEche(FakeEche):
    def __init__(self):
        super().__init__()
        self.epoch = "e1"
        self.rows = []
        self.seq = 0
        self.q = queue.Queue()

    def add(self, event):
        self.seq += 1
        self.rows.append((self.seq, 1797800000 + self.seq, event))
        self.rows = self.rows[-FEED_LIMIT:]
        self.q.put(event)

    def feed_snapshot(self):
        return self.epoch, self.seq, list(self.rows)

    def events(self):
        return self.q


def _seed(eche):
    eche.add({"event": "chat", "data": {"text": "Joey: hello there"}})
    eche.add({"event": "chat", "data": {"text": "Bot: hi Joey"}})
    eche.add({"event": "tool", "data": {"name": "web_search", "user": "joey",
                                         "detail": 'arguments: {"query": "snow"}\n\n3 results'}})
    eche.add({"event": "log", "data": {"message": "Replied to Joey", "channel": "chat"}})
    eche.add({"event": "error", "data": {"text": "something broke"}})
    eche.add({"event": "status", "data": {"ready": True}})


def test_feed_needs_auth(phone, fake_eche):
    _, runtime, port = phone
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as s:
            async with s.get(base + "/api/v1/eche/feed") as r:
                assert r.status == 401

    asyncio.run(go())


def test_feed_default_kinds_and_cursor(phone, fake_eche):
    host, runtime, port = phone
    host.eche = FeedEche()
    _seed(host.eche)
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as s:
            h = await _pair(s, base, runtime)
            async with s.get(base + "/api/v1/eche/feed", headers=h) as r:
                assert r.status == 200
                body = await r.json()
            assert [e["chip"] for e in body["entries"]] == ["chat", "chat", "tool"]
            first, second, tool = body["entries"]
            assert first["direction"] == "in" and first["author"] == "Joey" and first["text"] == "hello there"
            assert second["direction"] == "out" and second["author"] == "Eche" and second["text"] == "hi Joey"
            assert tool["tool"] == "web_search" and tool["args"] == '{"query": "snow"}' and tool["result"] == "3 results"
            assert first["ts"].endswith("Z")
            cursor = body["cursor"]
            assert cursor == "e1:6"
            # nothing new
            async with s.get(base + f"/api/v1/eche/feed?since={cursor}", headers=h) as r:
                again = await r.json()
            assert again["entries"] == [] and again["reset"] is False
            host.eche.add({"event": "chat", "data": {"text": "Mika: yo"}})
            host.eche.add({"event": "log", "data": {"message": "later", "channel": "bridge"}})
            async with s.get(base + f"/api/v1/eche/feed?since={cursor}", headers=h) as r:
                inc = await r.json()
            assert [e["author"] for e in inc["entries"]] == ["Mika"]
            assert inc["cursor"] == "e1:8"
            # all kinds
            async with s.get(base + "/api/v1/eche/feed?kinds=all", headers=h) as r:
                every = await r.json()
            assert [e["chip"] for e in every["entries"]] == ["chat", "chat", "tool", "log", "errors", "chat", "log"]
            async with s.get(base + "/api/v1/eche/feed?kinds=log,errors", headers=h) as r:
                logs = await r.json()
            assert [e["chip"] for e in logs["entries"]] == ["log", "errors", "log"]
            # stale epoch -> reset with the full buffer
            async with s.get(base + "/api/v1/eche/feed?since=old:2", headers=h) as r:
                stale = await r.json()
            assert stale["reset"] is True and len(stale["entries"]) == 4

    asyncio.run(go())
    # the desktop queue is untouched
    assert host.eche.q.qsize() == 8


def test_feed_buffer_is_bounded_and_reports_gap(phone, fake_eche):
    host = fake_eche
    eche = EcheProcess(host.store.home)
    host.eche = eche
    for i in range(FEED_LIMIT + 25):
        event = {"event": "chat", "data": {"text": f"Bot: line {i}"}}
        eche.events().put(event)
        eche._keep_for_feed(event)
    epoch, latest, rows = eche.feed_snapshot()
    assert len(rows) == FEED_LIMIT and latest == FEED_LIMIT + 25
    assert eche.events().qsize() == FEED_LIMIT + 25
    out = eche_view.feed(host, "", "chat")
    assert len(out["entries"]) == FEED_LIMIT
    gap = eche_view.feed(host, f"{epoch}:3", "chat")
    assert gap["reset"] is True and len(gap["entries"]) == FEED_LIMIT
    ok = eche_view.feed(host, f"{epoch}:{latest - 2}", "chat")
    assert ok["reset"] is False and len(ok["entries"]) == 2


def test_feed_is_text_only_truncated_and_redacted():
    long = "Bot: " + "word " * 300
    row = feedlib.entry_for(1, 0, {"event": "chat", "data": {"text": long}})
    assert len(row["text"]) <= feedlib.MAX_TEXT and row["text"].endswith("…")
    media = feedlib.entry_for(2, 0, {"event": "chat", "data": {
        "text": "Joey: look ![pic](http://x/y.png) [media: 2 images] <img src=a> https://cdn.discordapp.com/attachments/1/2/z.png",
        "attachments": 1}})
    assert "![" not in media["text"] and "<img" not in media["text"] and "http" not in media["text"]
    assert "[attachment]" in media["text"]
    assert "<script>" in feedlib.entry_for(3, 0, {"event": "chat", "data": {"text": "A: <script>x</script>"}})["text"]
    secret = feedlib.entry_for(4, 0, {"event": "log", "data": {"message": "key " + "a" * 64}})
    assert "a" * 64 not in secret["line"]
    assert feedlib.entry_for(5, 0, {"event": "ready", "data": {}}) is None


def test_structured_fields_pass_through():
    row = feedlib.entry_for(1, 0, {"event": "chat", "data": {
        "text": "hello", "direction": "incoming", "author": "Joey", "guild_name": "Snow Lodge", "channel_name": "general"}})
    assert row["direction"] == "in" and row["server"] == "Snow Lodge" and row["channel"] == "general"
    assert row["author"] == "Joey" and row["text"] == "hello"


def test_feed_without_process_is_empty(phone, fake_eche):
    host = fake_eche
    out = eche_view.feed(host)
    assert out["entries"] == [] and out["running"] is False


def _panel_read(eche, lines):
    """Feed stdout lines through the real reader thread."""
    import io

    class Proc:
        stdout = io.BytesIO(b"".join((line + "\n").encode("utf-8") for line in lines))

    eche.proc = Proc()
    eche._read()
    eche.proc = None


def test_status_polls_do_not_push_chat_out_of_feed(phone, fake_eche):
    """The desktop Eche tab sends STATUS every 10 s; each reply is a 'status' event the feed never shows.

    Before the fix those filled the 500-event ring in about 83 minutes and the phone feed went empty.
    """
    import json

    host = fake_eche
    eche = EcheProcess(host.store.home)
    host.eche = eche
    lines = [
        json.dumps({"event": "ready", "data": {"user": "eche#0000"}}),
        json.dumps({"event": "chat", "data": {"text": "Joey: hey eche"}}),
        json.dumps({"event": "chat", "data": {"text": "Bot: hey Joey"}}),
        json.dumps({"event": "tool", "data": {"name": "web_search", "user": "joey", "detail": "arguments: {}\n\nok"}}),
    ]
    # About 3 hours of STATUS polls, as on the live PC between the restart and the phone check.
    for _ in range(3 * FEED_LIMIT):
        lines.append(json.dumps({"event": "status", "data": {"ready": True, "busy": False}}))
        lines.append(json.dumps({"event": "gpu_queue", "data": {}}))
    _panel_read(eche, lines)
    # The desktop queue still gets every panel event, status included.
    assert eche.events().qsize() == 4 + 6 * FEED_LIMIT
    out = eche_view.feed(host, "", "chat,tool")
    assert [(e["chip"], e["direction"]) for e in out["entries"]] == [("chat", "in"), ("chat", "out"), ("tool", "")]
    _, _, rows = eche.feed_snapshot()
    assert [ev["event"] for _, _, ev in rows] == ["chat", "chat", "tool"]
