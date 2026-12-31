"""Turn taking: mentions, hops, cancel, and the one-tool budget."""

from __future__ import annotations

import threading

from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import RoomEngine, Run, chat_system
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store

from tests.fakes import FakeResponse, FakeSession


def _agent(agent_id, name, kind="chat", reply="always", **extra):
    row = {
        "id": agent_id,
        "name": name,
        "avatar_color": "#8B5CF6",
        "kind": kind,
        "provider_id": "xai",
        "model": "grok-4",
        "personality": "Be brief.",
        "temperature": 0.2,
        "max_tokens": 128,
        "tool_search": extra.pop("tool_search", False),
        "tool_fetch": False,
        "tool_files": False,
        "tool_shell": False,
        "tool_media": extra.pop("tool_media", kind == "media"),
        "reply_mode": reply,
        "enabled": True,
    }
    row.update(extra)
    return row


class Script:
    def __init__(self, turns, log):
        self.turns = turns
        self.log = log

    def chat(self, messages=None, **kwargs):
        self.log.append({"messages": messages, **kwargs})
        if self.turns:
            item = self.turns.pop(0)
            if callable(item):
                return item(messages, kwargs)
            return item
        return Turn(text="ok")


def _engine(tmp_path, turns, session=None):
    store = Store(tmp_path)
    log = []
    script = Script(turns, log)

    def factory(profile, key, sess):
        return script

    engine = RoomEngine(
        store,
        Secrets(),
        provider_factory=factory,
        confirm=lambda _command: False,
        checker=AllowChecker(),
        session=session or FakeSession(lambda *args: FakeResponse(200, {})),
        publish=lambda event: None,
    )
    return store, engine, log


def _room(store, members, **extra):
    # Existing engine tests offer the shell. A room with no sandbox flag is locked.
    row = {"id": "lab", "name": "Lab", "member_ids": [agent["id"] for agent in members], "sandbox_locked": False}
    row.update(extra)
    store.upsert_room(row)
    for agent in members:
        store.upsert_agent(agent)
    return row


def _names(store):
    return [row["speaker_name"] for row in store.list_messages("lab", limit=50) if row.get("role") == "agent"]


def test_mentions_and_all_and_auto(tmp_path):
    ada = _agent("ada", "Ada", reply="mention")
    bram = _agent("bram", "Bram", reply="always")
    nova = _agent("nova", "Nova", reply="auto")
    store, engine, log = _engine(tmp_path, [Turn(text="from bram"), Turn(text="from ada")])
    room = _room(store, [ada, bram, nova], max_hops=1)
    engine.run(room, Run(id="r1", room_id="lab"), "@Bram @Ada hello")
    assert _names(store) == ["Bram", "Ada"]

    store, engine, log = _engine(tmp_path / "all", [Turn(text="a"), Turn(text="b"), Turn(text="c")])
    room = _room(store, [ada, bram, nova], max_hops=1)
    engine.run(room, Run(id="r2", room_id="lab"), "@all status?")
    assert _names(store) == ["Ada", "Bram", "Nova"]

    store, engine, log = _engine(tmp_path / "name", [Turn(text="here")])
    room = _room(store, [ada, nova], max_hops=1)
    engine.run(room, Run(id="r3", room_id="lab"), "what about nova today")
    assert _names(store) == ["Nova"]

    store, engine, log = _engine(tmp_path / "ask", [Turn(text="noon")])
    room = _room(store, [ada, nova], max_hops=1)
    engine.run(room, Run(id="r4", room_id="lab"), "what time is it?")
    assert _names(store) == ["Nova"]


def test_hop_limit(tmp_path):
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always")
    store, engine, log = _engine(tmp_path, [Turn(text="a1"), Turn(text="b1")])
    room = _room(store, [ada, bram], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "go")
    assert len(_names(store)) == 2

    store, engine, log = _engine(
        tmp_path / "two",
        [Turn(text="a1"), Turn(text="b1"), Turn(text="a2"), Turn(text="b2")],
    )
    room = _room(store, [ada, bram], max_hops=2)
    engine.run(room, Run(id="r", room_id="lab"), "go")
    assert len(_names(store)) == 4
    assert len(log) == 4


def test_cancel_stops_the_next_agent(tmp_path):
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always")
    started = threading.Event()
    release = threading.Event()
    state = {"n": 0}

    def first(_messages, _kwargs):
        state["n"] += 1
        if state["n"] == 1:
            started.set()
            release.wait(3)
            return Turn(text="first")
        return Turn(text="second")

    store, engine, log = _engine(tmp_path, [first, first, first])
    room = _room(store, [ada, bram], max_hops=2)
    run = Run(id="r", room_id="lab")
    thread = threading.Thread(target=engine.run, args=(room, run, "@Ada go"))
    thread.start()
    assert started.wait(2)
    run.cancel.set()
    release.set()
    thread.join(3)
    assert not thread.is_alive()
    assert _names(store) == []  # Stop came while Ada was answering: her late reply is discarded, Bram never starts


def test_tool_calls_are_deduped_and_repeats_in_a_later_round_do_not_run(tmp_path, monkeypatch):
    bram = _agent("bram", "Bram", kind="tools", reply="always", tool_search=True)
    calls = [
        ToolCall("1", "web_search", {"query": "cats"}),
        ToolCall("2", "web_search", {"query": "cats"}),
        ToolCall("3", "web_search", {"query": "dogs"}),
    ]
    from waerhouse import rooms as rooms_mod
    from waerhouse.tools.registry import execute as real_execute

    runs = []

    def execute(name, arguments, context):
        if name == "web_search":
            runs.append((arguments or {}).get("query"))
        return real_execute(name, arguments, context)

    monkeypatch.setattr(rooms_mod, "execute", execute)

    def handler(method, url, body, headers):
        # Instant-answer payload still works as a fallback when the HTML/lite pages have no hits.
        return FakeResponse(200, {"Heading": "Cats", "AbstractText": "Furry animals.", "RelatedTopics": []})

    store, engine, log = _engine(
        tmp_path,
        [Turn(text="", tool_calls=calls), Turn(text="found them", tool_calls=calls)],
        session=FakeSession(handler),
    )
    room = _room(store, [bram], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "search for cats")
    assert runs == ["cats", "dogs"]  # duplicate cats call dropped; dogs still runs; the same calls asked again are not re-run
    assert len(log) == 2
    assert log[1]["tools"]  # the tools stay offered after a round, so a request can chain the next step
    texts = [row["text"] for row in store.list_messages("lab", limit=20)]
    assert "*Bram* used *search*!" not in texts
    assert any(row.get("kind") == "tool" and "used 2 tools" in (row.get("text") or "") for row in store.list_messages("lab", limit=20))
    assert "found them" in texts
    follow = log[1]["messages"]
    assert follow[0]["content"].startswith("You are Bram, talking in a group chat.")
    assert "Safety rules" not in follow[0]["content"]


def test_chat_prompt_is_personality_only_and_not_keyword_filtered(tmp_path):
    ada = _agent("ada", "Ada", reply="always")
    assert chat_system("Ada", "Be brief.").startswith("You are Ada, talking in a group chat.")
    store, engine, log = _engine(tmp_path, [Turn(text="sure")])
    room = _room(store, [ada], max_hops=1)
    store.append_message({
        "id": "m1",
        "room_id": "lab",
        "role": "user",
        "speaker_name": "You",
        "text": "kids these days, oh boy",
        "kind": "chat",
    })
    engine.run(room, Run(id="r", room_id="lab"), "kids these days, oh boy")
    messages = log[0]["messages"]
    system = messages[0]["content"]
    assert system.startswith("You are Ada, talking in a group chat.")
    assert system.endswith("\n\nBe brief.")
    blob = "\n".join(str(item.get("content") or "") for item in messages)
    assert "Safety rules" not in blob
    assert "Absolute ban" not in blob
    assert "Not going there" not in blob
    assert "kids these days" in blob
    assert [row["text"] for row in store.list_messages("lab", limit=10) if row.get("role") == "agent"] == ["sure"]


def test_unasked_media_is_declined_and_unknown_tools_are_dropped(tmp_path):
    cora = _agent("cora", "Cora", kind="media", reply="always")
    store, engine, log = _engine(
        tmp_path,
        [Turn(text="", tool_calls=[ToolCall("1", "make_media", {"prompt": "a castle"})]), Turn(text="sure")],
    )
    room = _room(store, [cora], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "hello")
    kinds = [row.get("kind") for row in store.list_messages("lab", limit=20)]
    assert "tool" not in kinds
    assert "sure" in [row["text"] for row in store.list_messages("lab", limit=20)]

    ada = _agent("ada", "Ada", kind="chat", reply="always")
    store, engine, log = _engine(
        tmp_path / "drop",
        [Turn(text="hi", tool_calls=[ToolCall("1", "web_search", {"query": "cats"})])],
    )
    room = _room(store, [ada], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "hello")
    assert len(log) == 1
    assert [row.get("kind") for row in store.list_messages("lab", limit=20)] == ["chat"]


def _profile(home, *, adult=True):
    from datetime import date

    from waerhouse.profile import Profile, save_profile

    dob = date(1990, 6, 15) if adult else date(2015, 1, 1)
    save_profile(home, Profile("Avery" if adult else "Kid", dob))


def test_minor_media_agent_acts_as_chat_and_sends_no_images(tmp_path):
    import json

    _profile(tmp_path, adult=False)
    ada = _agent("ada", "Ada", kind="media", reply="always")
    store, engine, log = _engine(tmp_path, [Turn(text="hello")])
    media_id = store.save_media(b"\x89PNG\r\n\x1a\nfake", "image/png")
    room = _room(store, [ada], max_hops=1)
    store.append_message({
        "id": "pic",
        "room_id": "lab",
        "role": "user",
        "speaker_name": "You",
        "text": "look at this",
        "kind": "chat",
        "media_id": media_id,
    })
    engine.run(room, Run(id="r", room_id="lab"), "hello")
    assert store.get_agent("ada")["kind"] == "media"
    offered = [t["function"]["name"] for t in (log[0]["tools"] or [])]
    assert set(offered) <= {"handbook", "handbook_search"}
    assert log[0]["images"] is None
    assert "image_url" not in json.dumps(log[0]["messages"])


def test_adult_still_sends_attached_images(tmp_path):
    _profile(tmp_path, adult=True)
    ada = _agent("ada", "Ada", kind="chat", reply="always")
    store, engine, log = _engine(tmp_path, [Turn(text="seen")])
    media_id = store.save_media(b"\x89PNG\r\n\x1a\nfake", "image/png")
    room = _room(store, [ada], max_hops=1)
    store.append_message({
        "id": "pic",
        "room_id": "lab",
        "role": "user",
        "speaker_name": "You",
        "text": "look at this",
        "kind": "chat",
        "media_id": media_id,
    })
    engine.run(room, Run(id="r", room_id="lab"), "hello")
    assert log[0]["images"]
    assert log[0]["images"][0]["b64"]


def test_adult_media_generation_uses_the_adult_filter(tmp_path, monkeypatch):
    import waerhouse.safety.prompts as prompts

    seen = {}
    real = prompts.media_prompt_blocked

    def spy(text, *, adult=None):
        seen["adult"] = adult
        return real(text, adult=adult)

    monkeypatch.setattr(prompts, "media_prompt_blocked", spy)
    _profile(tmp_path, adult=True)

    class Media:
        def __init__(self):
            self.n = 0
            self.images = []
            self.flags = []

        def chat(self, messages=None, **kwargs):
            self.n += 1
            if self.n == 1:
                return Turn(text="", tool_calls=[ToolCall("1", "make_media", {"prompt": "a castle"})])
            return Turn(text="drawn")

        def generate_image(self, prompt, aspect=""):
            self.images.append(prompt)
            return b"\x89PNG\r\n\x1a\nfake", "image/png"

        def check_text(self, text):
            return ""

        def check_image(self, data, *, adult=False):
            self.flags.append(bool(adult))
            return ""

    media = Media()
    media.media_source = "unit-room"
    from waerhouse.safety.output_check import block, error, ok, register_checker

    class Bridge:
        name = "bridge"

        def check_image(self, data, mime):
            del data, mime
            try:
                verdict = media.check_image(b"", adult=False)
            except Exception:
                return error("age-vision-error")
            if not verdict:
                return ok()
            return block(str(verdict))

    register_checker("unit-room", lambda: Bridge())
    store = Store(tmp_path)
    engine = RoomEngine(
        store,
        Secrets(),
        provider_factory=lambda *_args: media,
        confirm=lambda _command: False,
        checker=media,
        session=FakeSession(lambda *args: FakeResponse(200, {})),
        publish=lambda event: None,
    )
    room = _room(store, [_agent("cora", "Cora", kind="media", reply="always")], max_hops=1)
    assert "adult" not in store.get_room("lab")
    engine.run(room, Run(id="r", room_id="lab"), "draw a castle")
    assert media.images
    assert "non-stylized" not in media.images[0]
    assert seen.get("adult") is True
    assert media.flags == [False]
    texts = [row["text"] for row in store.list_messages("lab", limit=20)]
    assert "drawn" in texts
    assert any(row.get("kind") == "media" for row in store.list_messages("lab", limit=20))


def test_search_and_fetch_drop_images_for_minors():
    from waerhouse.tools.builtin import tool_web_fetch, tool_web_search

    class Resp:
        def __init__(self, payload=None, text=""):
            self._payload = payload or {}
            self.text = text

        def json(self):
            return self._payload

    class Session:
        def get(self, url, headers=None, timeout=None):
            if "duckduckgo" in url:
                return Resp({
                    "Heading": "Cat",
                    "AbstractText": "A ![pic](http://x/a.png) and http://cdn.example/b.jpg",
                    "RelatedTopics": [],
                })
            return Resp(text="<html><body>See ![x](http://x/c.png) and http://x/d.webp please</body></html>")

    session = Session()
    hidden = tool_web_search(
        {"allow_search": True, "media_allowed": False, "session": session},
        {"query": "cats"},
    )
    assert "png" not in hidden.text
    assert "jpg" not in hidden.text
    assert "![" not in hidden.text
    page = tool_web_fetch(
        {"allow_fetch": True, "media_allowed": False, "session": session},
        {"url": "https://example.com/page"},
    )
    assert "png" not in page.text
    assert "webp" not in page.text
    kept = tool_web_search({"allow_search": True, "session": session}, {"query": "cats"})
    assert "png" in kept.text


def test_provider_strips_images_when_media_is_off():
    import json

    from waerhouse.media_policy import media_images
    from waerhouse.providers.xai import XaiProvider

    session = FakeSession(lambda *args: FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]}))
    provider = XaiProvider(session, api_key="test-key")
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "see"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaaa"}},
        ],
    }]
    with media_images(False):
        provider.chat(messages, images=[{"mime": "image/png", "b64": "aaaa"}])
    body = json.dumps(session.calls[0][2])
    assert "image_url" not in body
    assert "aaaa" not in body


# --- mention routing, default replies, and per-agent identity ---------------------------------

from waerhouse.agents import agent_from_dict  # noqa: E402
from waerhouse.rooms import match_mentions, select_repliers  # noqa: E402


def _pair():
    first = _agent("a1", "Agent", reply="auto")
    second = _agent("a2", "agent 2", reply="auto")
    return first, second


def test_longest_mention_wins_over_a_prefix():
    first, second = (agent_from_dict(row) for row in _pair())
    hits, everyone = match_mentions("@agent 2 hey", [first, second])
    assert [agent.id for agent in hits] == ["a2"]
    assert not everyone
    hits, _ = match_mentions("@Agent @agent 2", [first, second])
    assert [agent.id for agent in hits] == ["a1", "a2"]
    hits, _ = match_mentions("@AGENT hi", [first, second])
    assert [agent.id for agent in hits] == ["a1"]
    hits, _ = match_mentions("@agent 22 nope", [first, second])
    assert [agent.id for agent in hits] == ["a1"]  # "agent 2" needs a boundary; "Agent" fits
    hits, _ = match_mentions("@agentx", [first, second])
    assert hits == []


def test_at_agent_2_routes_only_to_agent_2(tmp_path):
    first, second = _pair()
    store, engine, log = _engine(tmp_path, [Turn(text="two here")])
    room = _room(store, [first, second], max_hops=2)
    engine.run(room, Run(id="r", room_id="lab"), "@agent 2 hey")
    rows = [row for row in store.list_messages("lab", limit=50) if row.get("role") == "agent"]
    assert [(row["speaker_id"], row["speaker_name"]) for row in rows] == [("a2", "agent 2")]
    assert len(log) == 1


def test_both_mentioned_each_reply_once_with_their_own_label(tmp_path):
    first, second = _pair()
    store, engine, log = _engine(tmp_path, [Turn(text="one"), Turn(text="two")])
    room = _room(store, [first, second], max_hops=3)
    engine.run(room, Run(id="r", room_id="lab"), "@Agent @agent 2")
    rows = [row for row in store.list_messages("lab", limit=50) if row.get("role") == "agent"]
    assert [(row["speaker_id"], row["speaker_name"], row["text"]) for row in rows] == [
        ("a1", "Agent", "one"),
        ("a2", "agent 2", "two"),
    ]
    assert log[0]["messages"][0]["content"].startswith("You are Agent,")
    assert log[1]["messages"][0]["content"].startswith("You are agent 2,")


def test_own_name_in_own_reply_does_not_trigger_another_turn(tmp_path):
    first = _agent("a1", "Agent", reply="auto")
    store, engine, log = _engine(tmp_path, [Turn(text="Agent here, hello"), Turn(text="again")])
    room = _room(store, [first], max_hops=3)
    engine.run(room, Run(id="r", room_id="lab"), "@Agent hi")
    assert _names(store) == ["Agent"]


def test_plain_message_gets_a_default_reply(tmp_path):
    first, second = _pair()
    store, engine, log = _engine(tmp_path, [Turn(text="hi")])
    room = _room(store, [first, second], max_hops=2)
    engine.run(room, Run(id="r", room_id="lab"), "testing")
    assert _names(store) == ["Agent"]

    store, engine, log = _engine(tmp_path / "all", [Turn(text="x"), Turn(text="y")])
    room = _room(store, [first, second], max_hops=2, default_reply="all")
    engine.run(room, Run(id="r", room_id="lab"), "testing")
    assert _names(store) == ["Agent", "agent 2"]

    store, engine, log = _engine(tmp_path / "pick", [Turn(text="y")])
    room = _room(store, [first, second], max_hops=2, default_reply="a2")
    engine.run(room, Run(id="r", room_id="lab"), "testing")
    assert _names(store) == ["agent 2"]

    store, engine, log = _engine(tmp_path / "none", [Turn(text="y")])
    room = _room(store, [first, second], max_hops=2, default_reply="none")
    engine.run(room, Run(id="r", room_id="lab"), "testing")
    assert _names(store) == []


def test_agent_reply_mention_hands_off_once_within_the_cap(tmp_path):
    first, second = _pair()
    store, engine, log = _engine(tmp_path, [Turn(text="ask @agent 2"), Turn(text="sure"), Turn(text="extra")])
    room = _room(store, [first, second], max_hops=2)
    engine.run(room, Run(id="r", room_id="lab"), "@Agent go")
    assert _names(store) == ["Agent", "agent 2"]
    store, engine, log = _engine(tmp_path / "cap", [Turn(text="ask @agent 2"), Turn(text="sure")])
    room = _room(store, [first, second], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "@Agent go")
    assert _names(store) == ["Agent"]


def test_transcript_marks_own_lines_and_others_as_other_speakers(tmp_path):
    first, second = _pair()
    store, engine, log = _engine(tmp_path, [Turn(text="Agent: from one"), Turn(text="from two")])
    room = _room(store, [first, second], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "@Agent @agent 2 hello")
    rows = [row for row in store.list_messages("lab", limit=50) if row.get("role") == "agent"]
    # Clouds of one hop chat concurrently, so either agent can finish first: find Agent's line by speaker.
    assert [row["text"] for row in rows if row.get("speaker_id") == "a1"] == ["from one"]  # "Agent:" prefix dropped
    # Clouds of one hop chat concurrently, so agent 2's first call may not yet include Agent's
    # same-hop reply. The system prompt and role shape still hold; earlier-line marking is
    # covered by test_transcript_marks_the_agents_own_earlier_lines.
    system = log[1]["messages"][0]["content"]
    blob = "\n".join(str(m.get("content") or "") for m in log[1]["messages"])
    assert "Other members: Agent." in system
    assert all(row["role"] in {"system", "user"} for row in log[1]["messages"])
    assert "agent 2 (you)" not in blob


def test_transcript_marks_the_agents_own_earlier_lines(tmp_path):
    first, second = _pair()
    store, engine, log = _engine(tmp_path, [Turn(text="later")])
    room = _room(store, [first, second], max_hops=1)
    for mid, sid, name, text in (("m1", "a2", "agent 2", "mine"), ("m2", "a1", "Agent", "theirs")):
        store.append_message({"id": mid, "room_id": "lab", "role": "agent", "speaker_id": sid,
                              "speaker_name": name, "text": text})
    engine.run(room, Run(id="r", room_id="lab"), "@agent 2 again")
    transcript = log[0]["messages"][1]["content"]
    assert "agent 2 (you): mine" in transcript
    assert "Agent: theirs" in transcript


# --- the 9:10 AM case: "@agent 2" is the media agent; the chat agent must not answer or fake media ---

from waerhouse.rooms import NO_MEDIA_NOTE, strip_fabricated_media  # noqa: E402


def _chat_and_media():
    chat = _agent("a1", "Agent", kind="chat", reply="auto")
    media = _agent("a2", "agent 2", kind="media", reply="auto", tool_media=True)
    return chat, media


def test_at_agent_2_media_request_never_reaches_the_chat_agent(tmp_path):
    chat, media = _chat_and_media()
    store, engine, log = _engine(tmp_path, [Turn(text="on it"), Turn(text="should not run")])
    room = _room(store, [chat, media], max_hops=2)
    engine.run(room, Run(id="r", room_id="lab"), "@agent 2 generate a pic of a woman")
    rows = [row for row in store.list_messages("lab", limit=50) if row.get("role") == "agent"]
    assert [(row["speaker_id"], row["speaker_name"]) for row in rows] == [("a2", "agent 2")]
    assert len(log) == 1
    assert log[0]["messages"][0]["content"].startswith("You are agent 2,")


def test_chat_agent_cannot_post_fabricated_image_links(tmp_path):
    chat, media = _chat_and_media()
    fake = "Here you go!\n![Adult Woman Portrait](https://i.imgur.com/AbC123.png)"
    store, engine, log = _engine(tmp_path, [Turn(text=fake)])
    room = _room(store, [chat, media], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "@Agent show me one")
    rows = [row for row in store.list_messages("lab", limit=50) if row.get("role") == "agent"]
    assert len(rows) == 1
    assert "imgur" not in rows[0]["text"]
    assert "![" not in rows[0]["text"]
    assert rows[0]["text"].startswith("Here you go!")
    assert NO_MEDIA_NOTE in rows[0]["text"]
    assert rows[0].get("media_id", "") == ""
    system = log[0]["messages"][0]["content"]
    assert "cannot create, generate" in system


def test_media_agent_fake_link_is_stripped_without_saying_it_cannot_make_media(tmp_path):
    """A member with media enabled who writes a fake image link should not be told they can't make media."""
    _profile(tmp_path)
    media = _agent("a2", "agent 2", kind="media", reply="always", tool_media=True)
    fake = "Here you go!\n![Adult Woman Portrait](https://i.imgur.com/AbC123.png)"
    store, engine, _log = _engine(tmp_path, [Turn(text=fake)])
    room = _room(store, [media], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "show me one")
    rows = [row for row in store.list_messages("lab", limit=50) if row.get("role") == "agent"]
    assert len(rows) == 1
    assert "imgur" not in rows[0]["text"] and "![" not in rows[0]["text"]
    assert rows[0]["text"].startswith("Here you go!")
    assert NO_MEDIA_NOTE not in rows[0]["text"]
    assert rows[0].get("media_id", "") == ""


def test_request_wording_includes_another_members_ask_in_this_run():
    from waerhouse.rooms import _request_wording_text

    history = [
        {"kind": "chat", "text": "hey", "run_id": "old"},
        {"kind": "chat", "text": "hi everyone", "run_id": "r"},
        {"kind": "chat", "text": "Gemma, make an avatar of her", "run_id": "r"},
        {"kind": "error", "text": "failed", "run_id": "r"},
    ]
    text = _request_wording_text("hi everyone", history, "r")
    assert "make an avatar of her" in text and "hey" not in text
    assert "failed" not in text
    # a later user line with no request words still sees the same-run ask
    assert "make an avatar" in _request_wording_text("sounds good", history, "r")


def test_no_tools_fallback_runs_media_when_another_member_asks(tmp_path, monkeypatch):
    """A model that cannot call tools still runs make_media when another member asked this turn."""
    from waerhouse.tools.registry import ToolResult

    _profile(tmp_path)
    called = []

    class NoTools:
        def lacks_tools(self, model):
            return True

        def chat(self, messages=None, **kwargs):
            first = (messages or [{}])[0].get("content") or ""
            if "Write one" in first:
                return Turn(text="an avatar of a woman")
            return Turn(text="Sure.")

    def factory(profile, key, sess):
        return NoTools()

    def fake_execute(name, arguments, context):
        called.append((name, arguments))
        return ToolResult(text="made", ran=True, status="ok")

    monkeypatch.setattr("waerhouse.rooms.execute", fake_execute)
    store = Store(tmp_path)
    engine = RoomEngine(
        store,
        Secrets(),
        provider_factory=factory,
        confirm=lambda _command: False,
        checker=AllowChecker(),
        session=FakeSession(lambda *args: FakeResponse(200, {})),
        publish=lambda event: None,
    )
    media = _agent("gemma", "Gemma Flash", kind="media", reply="always", tool_media=True)
    _room(store, [media], max_hops=1)
    store.append_message({"id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "orca",
                          "speaker_name": "Orca Qwen", "text": "Gemma, make an avatar of her",
                          "kind": "chat", "run_id": "r"})
    engine.run(store.get_room("lab"), Run(id="r", room_id="lab"), "sounds good")
    assert any(name == "make_media" for name, _args in called)
    args = next(a for n, a in called if n == "make_media")
    assert "avatar" in str(args.get("prompt") or "").lower()



def test_strip_fabricated_media_variants():
    for raw in (
        "![x](https://i.imgur.com/a.png)",
        "see https://i.imgur.com/AbC123",
        '<img src="https://example.com/a.jpg">',
        "https://cdn.example.com/pic.webp?size=2",
        "https://example.com/clip.mp4",
    ):
        clean, removed = strip_fabricated_media(raw)
        assert removed, raw
        assert "http" not in clean, raw
    clean, removed = strip_fabricated_media("read https://example.com/docs and port 11434")
    assert not removed
    assert clean == "read https://example.com/docs and port 11434"


def test_reply_target_routes_to_that_agent(tmp_path):
    chat, media = _chat_and_media()
    store, engine, log = _engine(tmp_path, [Turn(text="from agent 2")])
    room = _room(store, [chat, media], max_hops=2)
    engine.run(room, Run(id="r", room_id="lab"), "make another", reply_to="a2")
    assert _names(store) == ["agent 2"]


def test_reply_to_plus_all_or_a_name_still_asks_the_other_agents(tmp_path):
    ada = _agent("ada", "Ada", reply="auto")
    bram = _agent("bram", "Bram", reply="auto")
    nova = _agent("nova", "Nova", reply="auto")
    store, engine, _log = _engine(tmp_path, [Turn(text="from ada"), Turn(text="from bram"), Turn(text="from nova")])
    room = _room(store, [ada, bram, nova], max_hops=1, default_reply="ada")
    engine.run(room, Run(id="r1", room_id="lab"), "@all hi", reply_to="ada")
    assert _names(store) == ["Ada", "Bram", "Nova"]

    store, engine, _log = _engine(tmp_path / "name", [Turn(text="from ada"), Turn(text="from bram")])
    room = _room(store, [ada, bram, nova], max_hops=1, default_reply="ada")
    engine.run(room, Run(id="r2", room_id="lab"), "any suggests bram?", reply_to="ada")
    assert _names(store) == ["Ada", "Bram"]

    store, engine, _log = _engine(tmp_path / "bare", [Turn(text="from ada"), Turn(text="should not post")])
    room = _room(store, [ada, bram, nova], max_hops=1, default_reply="all")
    engine.run(room, Run(id="r3", room_id="lab"), "thanks", reply_to="ada")
    assert _names(store) == ["Ada"]


def test_a_one_message_target_answers_without_being_stored(tmp_path):
    ada = _agent("ada", "Ada", reply="auto")
    bram = _agent("bram", "Bram", reply="auto")

    store, engine, _log = _engine(tmp_path / "first", [Turn(text="from bram"), Turn(text="no")])
    room = _room(store, [ada, bram], max_hops=1, default_reply="first")
    engine.run(room, Run(id="r", room_id="lab", target_agent_id="bram"), "hello")
    assert _names(store) == ["Bram"]

    store, engine, _log = _engine(tmp_path / "none", [Turn(text="from bram")])
    room = _room(store, [ada, bram], max_hops=1, default_reply="none")
    engine.run(room, Run(id="r", room_id="lab", target_agent_id="bram"), "hello")
    assert _names(store) == ["Bram"]

    store, engine, _log = _engine(tmp_path / "mention", [Turn(text="from bram"), Turn(text="from ada")])
    room = _room(store, [ada, bram], max_hops=1, default_reply="first")
    engine.run(room, Run(id="r", room_id="lab", target_agent_id="bram"), "@Ada hello")
    assert _names(store) == ["Bram", "Ada"]

    store, engine, _log = _engine(tmp_path / "stranger", [Turn(text="from ada")])
    room = _room(store, [ada, bram], max_hops=1, default_reply="first")
    engine.run(room, Run(id="r", room_id="lab", target_agent_id="zzz"), "hello")
    assert _names(store) == ["Ada"]

    quiet = _agent("bram", "Bram", reply="auto", enabled=False)
    store, engine, _log = _engine(tmp_path / "off", [Turn(text="from ada")])
    room = _room(store, [ada, quiet], max_hops=1, default_reply="first")
    engine.run(room, Run(id="r", room_id="lab", target_agent_id="bram"), "hello")
    assert _names(store) == ["Ada"]

    store, engine, _log = _engine(tmp_path / "reply", [Turn(text="from bram"), Turn(text="no")])
    room = _room(store, [ada, bram], max_hops=1, default_reply="first")
    engine.run(room, Run(id="r", room_id="lab", target_agent_id="bram"), "hello", reply_to="ada")
    assert _names(store) == ["Bram"]

    store, engine, _log = _engine(tmp_path / "plain", [Turn(text="from ada"), Turn(text="no")])
    room = _room(store, [ada, bram], max_hops=1, default_reply="first")
    engine.run(room, Run(id="r", room_id="lab"), "hello")
    assert _names(store) == ["Ada"]

    from waerhouse.host import Host
    from waerhouse.safety.checker import AllowChecker

    class _Ok:
        def chat(self, messages=None, **kwargs):
            return Turn(text="ok")

    host = Host(tmp_path / "host", checker=AllowChecker(), provider_factory=lambda *args: _Ok())
    host.store.upsert_agent(ada)
    host.store.upsert_agent(bram)
    host.store.upsert_room({
        "id": "lab", "name": "Lab", "member_ids": ["ada", "bram"],
        "default_reply": "first", "sandbox_locked": False,
    })
    sent = host.post_message("lab", "hi", reply_to="ada", target_agent_id="bram")
    assert sent["message"]["reply_to"] == "ada"
    assert "target_agent_id" not in sent["message"]
    assert host.runs[sent["run_id"]].target_agent_id == "bram"
    stranger = host.post_message("lab", "hi", target_agent_id="zzz")
    assert host.runs[stranger["run_id"]].target_agent_id == ""
    bram["enabled"] = False
    host.store.upsert_agent(bram)
    disabled = host.post_message("lab", "hi", target_agent_id="bram")
    assert host.runs[disabled["run_id"]].target_agent_id == ""


class _PickerClient:
    def __init__(self):
        self.posts = []
        self.updated_rooms = []
        self.agents = []
        self.rooms = []

    def list_agents(self):
        return list(self.agents)

    def list_rooms(self):
        return list(self.rooms)

    def list_messages(self, room_id, limit=80):
        return []

    def queue(self):
        return {}

    def get_profile(self):
        return {"onboarded": True, "is_adult": True, "name": "Ada"}

    def get_settings(self):
        return {}

    def status(self):
        return {}

    def list_providers(self):
        return []

    def list_devices(self):
        return []

    def local_media_status(self):
        return {"installed": False, "gpu": {"vram_gb": 0}}

    def post_message(self, room_id, text, images=None, reply_to="", **extra):
        self.posts.append({"room_id": room_id, "text": text, "reply_to": reply_to, **extra})
        return {"run_id": ""}

    def update_room(self, room_id, **fields):
        self.updated_rooms.append((room_id, fields))
        return {"id": room_id, **fields}


def test_the_reply_picker_is_one_message_and_the_mode_list_is_four(qtbot):
    from waerhouse.ui.main_window import MainWindow

    ada = {"id": "ada", "name": "Ada", "model": "grok-4", "enabled": True, "avatar_color": "#22C55E"}
    bram = {"id": "bram", "name": "Bram", "model": "grok-4", "enabled": True, "avatar_color": "#60A5FA"}
    client = _PickerClient()
    client.agents = [ada, bram]
    client.rooms = [{
        "id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada", "bram"],
        "default_reply": "first", "sandbox_locked": True,
    }]
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    window._apply_lists({
        "agents": client.agents, "rooms": client.rooms, "queue": {}, "settings": {},
    })
    modes = [window.default_reply.itemData(i) for i in range(window.default_reply.count())]
    assert modes == ["first", "all", "none", "collab", "delegation"]
    assert window.default_reply_note.isHidden()
    picker = window.composer_target
    assert picker.objectName() == "composerTarget"
    assert picker.isHidden() is False
    assert [picker.itemData(i) for i in range(picker.count())] == ["", "ada", "bram"]
    assert picker.itemText(2) == "Bram · grok-4"
    assert picker.itemIcon(2).isNull() is False
    picker.setCurrentIndex(picker.findData("bram"))
    window.composer.setPlainText("hello")
    window._send()
    assert picker.currentText() == "Room default"
    assert picker.currentData() in ("", None)
    qtbot.waitUntil(lambda: bool(client.posts), timeout=3000)
    assert client.posts[0]["target_agent_id"] == "bram"
    assert client.updated_rooms == []

    window._apply_lists({
        "agents": [ada],
        "rooms": [{"id": "dm", "name": "Notes", "kind": "dm", "member_ids": ["ada"], "sandbox_locked": True}],
        "queue": {},
        "settings": {},
    })
    assert window.composer_target.isHidden()

    window.room_panel.setVisible(True)
    window._apply_lists({
        "agents": [ada, bram],
        "rooms": [{
            "id": "lab", "name": "Lab", "kind": "", "member_ids": ["ada", "bram"],
            "default_reply": "bram", "sandbox_locked": True,
        }],
        "queue": {},
        "settings": {},
    })
    assert [window.default_reply.itemData(i) for i in range(window.default_reply.count())] == [
        "first", "all", "none", "collab", "delegation",
    ]
    assert window.default_reply.currentData() == "first"
    assert window.default_reply_note.text() == "Saved as: Bram replies — pick a mode to change"
    assert window.default_reply_note.isVisible()
    assert client.updated_rooms == []



def test_operating_vision_model_uses_llamacpp_chat_when_it_has_vision(tmp_path):
    """A vision-capable llama.cpp (or Ollama) responding model is the first safety checker when
    check_with_chat_model is on; a text-only or cloud model is not."""
    from types import SimpleNamespace

    store, engine, _log = _engine(tmp_path, [])
    agent = SimpleNamespace(model="Qwen3-VL-4B")
    llamacpp_vl = SimpleNamespace(kind="llamacpp", lacks_vision=lambda model: False)
    llamacpp_text = SimpleNamespace(kind="llamacpp", lacks_vision=lambda model: True)
    ollama_vl = SimpleNamespace(kind="ollama", capabilities=lambda model: ["vision"])
    ollama_text = SimpleNamespace(kind="ollama", capabilities=lambda model: [])
    xai = SimpleNamespace(kind="xai", lacks_vision=lambda model: False)
    assert engine._operating_vision_model(agent, llamacpp_vl) == "Qwen3-VL-4B"
    assert engine._operating_vision_model(agent, llamacpp_text) == ""
    assert engine._operating_vision_model(agent, ollama_vl) == "Qwen3-VL-4B"
    assert engine._operating_vision_model(agent, ollama_text) == ""
    assert engine._operating_vision_model(agent, xai) == ""
    store.save_settings({"check_with_chat_model": False})
    assert engine._operating_vision_model(agent, llamacpp_vl) == ""


def test_default_reply_all_dispatches_auto_and_bridge_agents_even_with_always_members():
    from waerhouse.agents import agent_from_dict
    from waerhouse.rooms import select_repliers

    qwen = agent_from_dict(_agent("qwen", "Super Qwen", reply="auto"))
    eche = agent_from_dict(_agent("eche", "Eche", reply="always"))
    muse = agent_from_dict(_agent("muse", "Super Muse", reply="always"))
    grok = agent_from_dict(_agent("grok", 'Grok Bot "Lead Dev"', reply="auto"))
    quiet = agent_from_dict(_agent("quiet", "Mention Only", reply="mention"))

    picked = select_repliers(
        [qwen, eche, muse, grok, quiet],
        "Hey grok bot can you check out why qwen isnt responding here",
        hop=0,
        previous_speaker_ids=set(),
        default_reply="all",
    )
    assert [a.id for a in picked] == ["qwen", "eche", "muse", "grok"]


def test_quoted_agent_name_matches_plain_and_at_mention():
    from waerhouse.agents import agent_from_dict
    from waerhouse.rooms import match_mentions, select_repliers

    grok = agent_from_dict(_agent("grok", 'Grok Bot "Lead Dev"', reply="auto"))
    muse = agent_from_dict(_agent("muse", "Super Muse", reply="always"))

    hits, everyone = match_mentions("@Grok Bot check this", [grok, muse])
    assert not everyone and [a.id for a in hits] == ["grok"]

    hits_full, _ = match_mentions('@Grok Bot "Lead Dev" check this', [grok, muse])
    assert [a.id for a in hits_full] == ["grok"]

    picked = select_repliers(
        [grok, muse],
        "Hey grok bot can you check out why qwen isnt responding here",
        hop=0,
        previous_speaker_ids=set(),
        default_reply="first",
    )
    assert [a.id for a in picked] == ["muse", "grok"]


def test_eche_agent_not_re_invoked_on_hop1_and_can_skip_with_done(tmp_path):
    eche = _agent("eche", "Eche", reply="always")
    eche["provider_id"] = "eche"
    muse = _agent("muse", "Super Muse", reply="always")

    # Hop 0: both Eche and Muse answer; hop 1 must NOT re-invoke Eche for the same run_id
    store, engine, log = _engine(
        tmp_path / "no_repeat",
        [Turn(text="eche reply"), Turn(text="muse reply"), Turn(text="muse hop1")],
    )
    room = _room(store, [eche, muse], max_hops=2, default_reply="all")
    engine.run(room, Run(id="run1", room_id="lab"), "hello room")
    names = _names(store)
    assert names.count("Eche") == 1
    assert all("already answered" not in (m.get("text") or "").lower() for m in store.list_messages("lab", limit=50))

    # Hop 0: Eche calls done tool and stays silent while Muse answers
    store2, engine2, _log2 = _engine(
        tmp_path / "done_skip",
        [Turn(text="", tool_calls=[ToolCall("d1", "done", {})]), Turn(text="muse answered")],
    )
    room2 = _room(store2, [eche, muse], max_hops=1, default_reply="all")
    engine2.run(room2, Run(id="run2", room_id="lab"), "Hey Muse")
    assert _names(store2) == ["Super Muse"]
