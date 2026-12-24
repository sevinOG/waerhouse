"""Context compaction: estimate, summarize, persist, and retry an overflow. No real model calls."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from waerhouse.context_compact import (
    NOTE,
    SETTING,
    SUMMARY_FRAME,
    SUMMARY_HEADING,
    SUMMARY_PREFIX,
    SUMMARIZE_SYSTEM,
    clamp_threshold,
    context_window,
    estimate_messages,
    estimate_text,
    fold_summary,
    is_context_overflow,
    message_text,
    repair_model_messages,
    rows_after,
    shrink_limit,
    shrink_messages,
    summarize_with_model,
    trigger_limit,
    truncation_summary,
)
from waerhouse.providers.xai import _with_images
from waerhouse.main_agent.allowlist import coerce
from waerhouse.mobile.runtime import MobileRuntime
from waerhouse.providers.base import ProviderError, Turn
from waerhouse.rooms import RoomEngine, Run
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store

from tests.fakes import FakeResponse, FakeSession
from tests.test_rooms import _agent, _room


OVERFLOW = "HTTP 400: request (17099 tokens) exceeds the available context size (16384 tokens)"


def test_threshold_default_and_allowlist(tmp_path):
    store = Store(tmp_path)
    assert store.settings()[SETTING] == 0.85
    assert store.save_settings({SETTING: 0.9})[SETTING] == 0.9
    assert store.save_settings({SETTING: 2})[SETTING] == 0.95
    assert store.save_settings({SETTING: "nope"})[SETTING] == 0.85
    assert coerce(SETTING, 0.85) == 0.85
    assert coerce(SETTING, 0.5) == 0.5
    with pytest.raises(ValueError):
        coerce(SETTING, 0.1)
    assert clamp_threshold(float("nan")) == 0.85


def test_context_window_uses_runtime_ctx_for_llamacpp():
    provider = SimpleNamespace(kind="llamacpp", ctx=32768)
    assert context_window(kind="llamacpp", settings={"runtime_ctx": 4096}, provider=provider) == 4096
    assert context_window(kind="llamacpp", settings={}, provider=provider) == 32768
    assert context_window(kind="ollama", settings={"ollama_num_ctx": 12345}) == 12345
    assert context_window(kind="ollama", settings={}) == 8192
    assert context_window(kind="xai", settings={}) == 8192


def test_estimate_counts_reserved_output_and_overflow_is_not_every_400():
    messages = [{"role": "user", "content": "a" * 300}]
    assert estimate_text("a" * 300) == 100
    assert estimate_messages(messages, max_tokens=50) == estimate_messages(messages) + 50
    assert is_context_overflow(ProviderError(OVERFLOW, status=400))
    assert not is_context_overflow(ProviderError("HTTP 400: Incorrect API key provided", status=400, kind="key"))
    assert "OLD_TOKEN" not in truncation_summary("", [{"speaker_name": "You", "text": "x" * 400 + " OLD_TOKEN"}], max_chars=200)


def test_summarize_falls_back_when_the_call_fails_or_would_not_fit():
    def boom(messages, max_tokens, model):
        raise RuntimeError("down")

    text = summarize_with_model(boom, "", [{"speaker_name": "You", "text": "hello there"}], model="m", window=8192, limit=4000)
    assert "hello there" in text

    def unused(messages, max_tokens, model):
        raise AssertionError("model should not be called")

    huge = [{"speaker_name": "You", "text": "y" * 5000}]
    fallback = summarize_with_model(unused, "", huge, model="m", window=512, limit=200)
    assert fallback
    assert rows_after([{"id": "a"}, {"id": "b"}, {"id": "c"}], "b") == [{"id": "c"}]


class _Script:
    def __init__(self, chat):
        self.kind = "llamacpp"
        self.ctx = 32768
        self._chat = chat

    def chat(self, messages=None, **kwargs):
        return self._chat(messages, kwargs)


def _run(tmp_path, chat, *, settings=None, kind="llamacpp"):
    store = Store(tmp_path)
    if settings:
        store.save_settings(settings)
    events = []
    logged = []

    def capture(event, text="", **fields):
        logged.append((event, text, fields))

    script = _Script(chat)
    script.kind = kind

    def factory(profile, key, sess):
        return script

    engine = RoomEngine(
        store, Secrets(), provider_factory=factory, confirm=lambda _command: False,
        checker=AllowChecker(), session=FakeSession(lambda *args: FakeResponse(200, {})),
        publish=events.append,
    )
    ada = _agent("ada", "Ada", reply="always", max_tokens=128)
    room = _room(store, [ada], max_hops=1)
    return store, engine, room, events, logged, capture


def _blob(messages):
    return "\n".join(str((item or {}).get("content") or "") for item in messages or [])


def _is_summary(messages):
    return SUMMARIZE_SYSTEM in _blob(messages)


def test_short_chat_is_not_compacted(tmp_path, monkeypatch):
    calls = []

    def chat(messages, kwargs):
        calls.append(messages)
        return Turn(text="ok")

    store, engine, room, events, _logged, _capture = _run(tmp_path, chat, kind="")
    store.append_message({"id": "m1", "room_id": "lab", "role": "user", "speaker_name": "You", "text": "PLAIN_TOKEN", "kind": "chat"})
    engine.run(room, Run(id="r", room_id="lab"), "PLAIN_TOKEN")
    assert len(calls) == 1
    assert "PLAIN_TOKEN" in _blob(calls[0])
    assert not store.context_compaction("lab")["summary"]
    assert not any(NOTE in str(event) for event in events)


def test_long_chat_is_summarized_once_and_originals_stay(tmp_path, monkeypatch):
    calls = []

    def chat(messages, kwargs):
        calls.append(messages)
        if _is_summary(messages):
            return Turn(text="SHORT_SUMMARY")
        return Turn(text="ok")

    store, engine, room, events, logged, capture = _run(
        tmp_path, chat, settings={"runtime_ctx": 16384},
    )
    monkeypatch.setattr("waerhouse.worker_log.log", capture)
    for index in range(8):
        text = ("x" * 8000) + (" OLD_TOKEN" if index == 0 else "")
        store.append_message({
            "id": f"old{index}", "room_id": "lab", "role": "user", "speaker_name": "You",
            "text": text, "kind": "chat",
        })
    store.append_message({
        "id": "new", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "NEW_TOKEN please answer", "kind": "chat",
    })
    engine.run(room, Run(id="r1", room_id="lab"), "NEW_TOKEN please answer")
    summaries = [messages for messages in calls if _is_summary(messages)]
    replies = [messages for messages in calls if not _is_summary(messages)]
    assert len(summaries) == 1
    assert replies
    reply = _blob(replies[0])
    assert "SHORT_SUMMARY" in reply
    assert "NEW_TOKEN" in reply
    assert "OLD_TOKEN" not in reply
    assert SUMMARY_FRAME in reply
    kept = store.context_compaction("lab")
    assert kept["summary"] == "SHORT_SUMMARY"
    assert kept["through_id"] and kept["through_id"] != "new"
    assert any(row.get("text", "").endswith("OLD_TOKEN") for row in store.list_messages("lab", limit=200))
    assert any(row.get("text") == NOTE and row.get("context_note") for row in store.all_messages("lab"))
    assert any(event.get("type") == "message" and (event.get("message") or {}).get("text") == NOTE for event in events)
    compact_logs = [item for item in logged if item[0] == "context-compact"]
    assert compact_logs
    assert all(item[1] == "" and "OLD_TOKEN" not in str(item[2]) for item in compact_logs)

    before = len(summaries)
    store.append_message({
        "id": "second", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "SECOND_TOKEN", "kind": "chat",
    })
    engine.run(room, Run(id="r2", room_id="lab"), "SECOND_TOKEN")
    summaries_after = [messages for messages in calls if _is_summary(messages)]
    assert len(summaries_after) == before
    later = [messages for messages in calls if not _is_summary(messages)][-1]
    assert "OLD_TOKEN" not in _blob(later)
    assert "SECOND_TOKEN" in _blob(later)
    assert "SHORT_SUMMARY" in _blob(later)


def test_summarize_failure_still_sends_a_shortened_prompt(tmp_path):
    calls = []

    def chat(messages, kwargs):
        if _is_summary(messages):
            raise RuntimeError("summarizer down")
        calls.append(messages)
        return Turn(text="ok")

    store, engine, room, _events, _logged, _capture = _run(tmp_path, chat, settings={"runtime_ctx": 16384})
    store.append_message({
        "id": "old", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "x" * 8000 + " OLD_TOKEN", "kind": "chat",
    })
    for index in range(6):
        store.append_message({
            "id": f"mid{index}", "room_id": "lab", "role": "user", "speaker_name": "You",
            "text": "y" * 8000, "kind": "chat",
        })
    store.append_message({
        "id": "new", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "NEW_TOKEN", "kind": "chat",
    })
    engine.run(room, Run(id="r", room_id="lab"), "NEW_TOKEN")
    assert calls
    blob = _blob(calls[0])
    assert "NEW_TOKEN" in blob
    assert "OLD_TOKEN" not in blob
    assert store.context_compaction("lab")["through_id"]


def test_provider_overflow_compacts_once_and_retries(tmp_path):
    calls = []

    def chat(messages, kwargs):
        calls.append(messages)
        if len(calls) == 1:
            raise ProviderError(OVERFLOW, status=400)
        return Turn(text="recovered")

    store, engine, room, events, _logged, _capture = _run(tmp_path, chat, kind="xai")
    store.append_message({
        "id": "old", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "x" * 400 + " OLD_TOKEN", "kind": "chat",
    })
    store.append_message({
        "id": "mid", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "middle turn", "kind": "chat",
    })
    store.append_message({
        "id": "new", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "NEW_TOKEN", "kind": "chat",
    })
    engine.run(room, Run(id="r", room_id="lab"), "NEW_TOKEN")
    assert len(calls) == 2
    assert "OLD_TOKEN" in _blob(calls[0])
    assert "OLD_TOKEN" not in _blob(calls[1])
    assert "NEW_TOKEN" in _blob(calls[1])
    assert not any(_is_summary(messages) for messages in calls)
    assert any((event.get("message") or {}).get("text") == NOTE for event in events)
    assert store.context_compaction("lab")["through_id"] == "mid"


def test_overflow_is_not_retried_forever_and_a_key_error_is_not_compacted(tmp_path):
    overflow_calls = []

    def always_overflow(messages, kwargs):
        overflow_calls.append(1)
        raise ProviderError(OVERFLOW, status=400)

    store, engine, room, _events, _logged, _capture = _run(tmp_path, always_overflow, kind="xai")
    store.append_message({
        "id": "old", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "x" * 400 + " OLD_TOKEN", "kind": "chat",
    })
    store.append_message({
        "id": "new", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "NEW_TOKEN", "kind": "chat",
    })
    engine.run(room, Run(id="r", room_id="lab"), "NEW_TOKEN")
    assert len(overflow_calls) == 2
    texts = [row.get("text") or "" for row in store.list_messages("lab", limit=20)]
    assert any(text.startswith("Couldn't reply:") for text in texts)

    key_calls = []

    def bad_key(messages, kwargs):
        key_calls.append(1)
        raise ProviderError("HTTP 400: Incorrect API key provided", status=400, kind="key")

    store2, engine2, room2, events2, _logged2, _capture2 = _run(tmp_path / "key", bad_key, kind="xai")
    store2.append_message({
        "id": "only", "room_id": "lab", "role": "user", "speaker_name": "You", "text": "hi", "kind": "chat",
    })
    engine2.run(room2, Run(id="r", room_id="lab"), "hi")
    assert key_calls == [1]
    assert not any((event.get("message") or {}).get("text") == NOTE for event in events2)


def test_mobile_stream_frame_includes_the_compaction_note(tmp_path):
    class Dummy:
        def __init__(self):
            self.host = SimpleNamespace(store=SimpleNamespace(home=tmp_path))
            self._open = {}

    frames = MobileRuntime._message_frames(Dummy(), {
        "id": "n1",
        "room_id": "lab",
        "role": "system",
        "speaker_id": "",
        "speaker_name": "Waerhouse",
        "text": NOTE,
        "kind": "tool",
        "context_note": True,
    })
    assert frames[0]["type"] == "message.created"
    assert frames[0]["message"]["text"] == NOTE
    assert frames[0]["message"]["author"]["kind"] == "system"


def _roles(messages):
    return [str((item or {}).get("role") or "") for item in messages or []]


def _alternates(messages):
    """user/assistant alternate. tool results sit only after their assistant call."""
    previous = None
    for message in messages or []:
        role = str(message.get("role") or "")
        if role == "system":
            assert previous is None
        elif role == "tool":
            assert previous in {"assistant", "tool"}
        elif role in {"user", "assistant"}:
            assert role != previous
        previous = role
    return True


def test_shrink_puts_the_summary_in_the_system_prompt_and_keeps_the_tool_pair():
    messages = [
        {"role": "system", "content": "You are Ada."},
        {"role": "user", "content": "HUGE " + ("x" * 4000)},
        {"role": "user", "content": "KEEP_USER"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "files_read", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "RESULT_TOKEN"},
        {"role": "user", "content": "LATEST_ASK"},
    ]

    def fits(msgs):
        return "HUGE" not in "\n".join(message_text(item) for item in msgs)

    out = shrink_messages(messages, fits=fits, summarize=lambda _excerpt: "SUM_OF_OLD")
    assert _roles(out) == ["system", "user", "assistant", "tool", "user"]
    assert _alternates(out)
    assert SUMMARY_FRAME in out[0]["content"] and "SUM_OF_OLD" in out[0]["content"]
    assert out[1]["content"] == "KEEP_USER"
    assert out[2].get("tool_calls") and out[3]["content"] == "RESULT_TOKEN"
    assert out[-1]["content"] == "LATEST_ASK"
    assert all(SUMMARY_FRAME not in str(item.get("content") or "") for item in out[1:])
    assert all(not str(item.get("content") or "").startswith(SUMMARY_HEADING) for item in out[1:])


def test_shrink_does_not_split_a_tool_call_from_its_result():
    call = {"id": "c1", "type": "function", "function": {"name": "files_read", "arguments": "{}"}}
    messages = [
        {"role": "system", "content": "You are Ada."},
        {"role": "user", "content": "OLD_BLOCK " + ("y" * 2000)},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "RESULT_TOKEN " + ("z" * 2000)},
        {"role": "user", "content": "LATEST_ASK"},
    ]

    def fits(msgs):
        blob = "\n".join(message_text(item) for item in msgs)
        return "OLD_BLOCK" not in blob and "RESULT_TOKEN" not in blob and "LATEST_ASK" in blob

    out = shrink_messages(messages, fits=fits, summarize=lambda _excerpt: "SUM_OF_PAIR")
    assert _roles(out) == ["system", "user"]
    assert out[-1]["content"] == "LATEST_ASK"
    assert "SUM_OF_PAIR" in out[0]["content"]
    assert not any(item.get("tool_calls") or item.get("role") == "tool" for item in out)
    repaired = repair_model_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": SUMMARY_PREFIX + "echo me"},
        {"role": "user", "content": "Room transcript:\nUser: LATEST_ASK"},
    ])
    assert _roles(repaired) == ["system", "user"]
    assert repaired[-1]["content"].endswith("LATEST_ASK")
    assert "echo me" in repaired[0]["content"]
    assert SUMMARY_FRAME in repaired[0]["content"]
    assert "echo me" not in repaired[-1]["content"]


def test_pictures_attach_to_the_last_user_message():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "older turn"},
        {"role": "assistant", "content": "older reply"},
        {"role": "user", "content": "LATEST_ASK"},
    ]
    wired = _with_images(messages, [{"mime": "image/png", "b64": "AAAA"}])
    assert wired[-1]["role"] == "user"
    assert wired[-1]["content"][0]["text"] == "LATEST_ASK"
    assert wired[-1]["content"][1]["type"] == "image_url"
    assert "AAAA" in wired[-1]["content"][1]["image_url"]["url"]
    assert all(not isinstance(item.get("content"), list) for item in wired[:-1])


def test_compacted_reply_answers_the_latest_user_message_not_the_summary(tmp_path):
    """The summary is context. The newest user turn, with its picture, is what the model answers."""
    from waerhouse.reply_stream import note_delta as push

    calls = []
    deltas = []

    def chat(messages, kwargs):
        calls.append((messages, kwargs))
        if _is_summary(messages):
            push("SUMMARY_OF_OLD")
            return Turn(text="SUMMARY_OF_OLD")
        push("MODEL_ANSWER")
        return Turn(text="MODEL_ANSWER")

    store, engine, room, _events, _logged, _capture = _run(
        tmp_path, chat, settings={"runtime_ctx": 16384, "local_planning": False},
    )
    from tests.test_rooms import _profile

    _profile(tmp_path, adult=True)
    engine.reply_listener = deltas.append
    for index in range(8):
        store.append_message({
            "id": f"old{index}", "room_id": "lab", "role": "user", "speaker_name": "You",
            "text": ("x" * 8000) + (" lineup of models" if index == 0 else ""),
            "kind": "chat",
        })
    media = store.save_media(b"\x89PNG\r\n\x1a\nfake", "image/png")
    store.append_message({
        "id": "new", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "LATEST_ASK fix the dead space", "kind": "chat", "media_id": media,
    })
    engine.run(room, Run(id="r1", room_id="lab"), "LATEST_ASK fix the dead space")

    answers = [(messages, kwargs) for messages, kwargs in calls if not _is_summary(messages)]
    assert answers
    messages, kwargs = answers[-1]
    assert messages[0]["role"] == "system" and messages[-1]["role"] == "user"
    roles = _roles(messages)
    assert roles in (["system", "user"], ["system", "user", "user"])
    if roles == ["system", "user", "user"]:
        assert str(messages[1]["content"]).startswith("Room transcript:")
        assert not str(messages[-1]["content"]).startswith("Room transcript:")
    else:
        assert _alternates(messages)
    assert SUMMARY_FRAME in messages[0]["content"]
    assert "SUMMARY_OF_OLD" in messages[0]["content"]
    assert messages[-1]["role"] == "user"
    last_line = str(messages[-1]["content"]).strip().splitlines()[-1]
    assert "LATEST_ASK" in last_line
    assert "SUMMARY_OF_OLD" not in messages[-1]["content"]
    assert all(
        not str(item.get("content") or "").startswith(SUMMARY_HEADING)
        for item in messages
        if item.get("role") != "system"
    )
    assert kwargs.get("images") and kwargs["images"][0]["b64"]
    wired = _with_images(messages, kwargs["images"])
    assert isinstance(wired[-1]["content"], list)
    assert wired[-1]["content"][0]["text"].strip().splitlines()[-1] == last_line
    assert any(part.get("type") == "image_url" for part in wired[-1]["content"])
    assert not any(
        isinstance(item.get("content"), list)
        and any(isinstance(part, dict) and part.get("type") == "image_url" for part in item["content"])
        for item in wired[:-1]
    )

    posted = [row.get("text") for row in store.all_messages("lab") if row.get("role") == "agent"]
    assert posted == ["MODEL_ANSWER"]
    assert all(row.get("text") != "SUMMARY_OF_OLD" for row in store.all_messages("lab"))
    assert all("SUMMARY_OF_OLD" not in str(event.get("delta") or "") for event in deltas)
    assert any("MODEL_ANSWER" in str(event.get("delta") or "") for event in deltas)

    before = len([messages for messages, _kwargs in calls if _is_summary(messages)])
    store.append_message({
        "id": "second", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "SECOND_ASK", "kind": "chat",
    })
    engine.run(room, Run(id="r2", room_id="lab"), "SECOND_ASK")
    assert len([messages for messages, _kwargs in calls if _is_summary(messages)]) == before
    later, _later_kwargs = [pair for pair in calls if not _is_summary(pair[0])][-1]
    assert later[0]["role"] == "system" and later[-1]["role"] == "user"
    assert "SECOND_ASK" in str(later[-1]["content"]).strip().splitlines()[-1]
    assert "SUMMARY_OF_OLD" not in str(later[-1]["content"])
    assert SUMMARY_FRAME in later[0]["content"]
    assert "SUMMARY_OF_OLD" in later[0]["content"]
    assert [row.get("text") for row in store.all_messages("lab") if row.get("role") == "agent"] == [
        "MODEL_ANSWER", "MODEL_ANSWER",
    ]


def test_trigger_leaves_room_under_eighty_five_percent_of_runtime_ctx():
    """85% of 16384 starts compaction. The shrink target sits far enough below that one short turn does not."""
    window = 16384
    trigger = trigger_limit(window, 0.85)
    target = shrink_limit(window, 0.85)
    assert trigger == int(window * 0.85)
    assert trigger - target >= 1024
    assert target <= int(window * 0.70) + 1
    packed = [{"role": "user", "content": "x" * (trigger * 3)}]
    assert estimate_messages(packed) >= trigger
    greeting = [{"role": "system", "content": "You are Gemma Flash."}, {"role": "user", "content": "Hey hows it going"}]
    assert estimate_messages(greeting, max_tokens=1024) < trigger


def test_summary_is_background_and_the_latest_user_turn_stays_last():
    """The summary is framed as history. It is not merged into the message the model answers."""
    stale = "the screenshot you shared shows waerhouse/attachments.py already making progress with video format recognition"
    system = fold_summary("You are Gemma Flash.", stale)
    assert system.startswith("You are Gemma Flash.")
    assert SUMMARY_FRAME in system
    assert "Do not treat as the user's current message" in system
    assert "the screenshot you shared" not in system.lower()
    assert "attachments.py" in system
    assert system.count("Background: summary of earlier conversation") == 1
    again = fold_summary(system, stale)
    assert again.count("Background: summary of earlier conversation") == 1

    messages = repair_model_messages([
        {"role": "system", "content": system},
        {"role": "user", "content": "Room transcript:\nUser: earlier line about the file"},
        {"role": "user", "content": "User: Hey hows it going"},
    ])
    assert [item["role"] for item in messages] == ["system", "user", "user"]
    assert messages[-1]["content"] == "User: Hey hows it going"
    assert "screenshot" not in messages[-1]["content"].lower()
    assert "attachments.py" not in messages[-1]["content"]
    assert SUMMARY_FRAME in messages[0]["content"]
    assert "Hey hows it going" not in messages[0]["content"]
    assert all(SUMMARY_FRAME not in str(item.get("content") or "") for item in messages[1:])


def test_resummary_does_not_treat_an_old_screenshot_as_just_shared():
    seen = {}

    def chat(messages, max_tokens, model):
        seen["messages"] = messages
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"
        assert SUMMARY_FRAME in messages[0]["content"]
        assert "the screenshot you shared" not in messages[0]["content"].lower()
        assert "just shared" not in messages[-1]["content"].lower()
        assert "Hey hows it going" not in messages[-1]["content"]
        assert "build finished" in messages[-1]["content"]
        return "the screenshot you shared is the current request and was just shared"

    text = summarize_with_model(
        chat,
        "Background: summary of earlier conversation. Do not treat as the user's current message; respond to the latest user message.\n"
        "The user just shared a screenshot of waerhouse/attachments.py.",
        [{"speaker_name": "You", "text": "the build finished"}],
        model="gemma",
        window=16384,
        limit=8000,
    )
    assert seen["messages"][-1]["role"] == "user"
    assert "the screenshot you shared" not in text.lower()
    assert "just shared" not in text.lower()
    assert "attachments.py" not in text  # the model did not repeat the file; the phrase was about the screenshot
    assert text.count("Background:") == 0
    folded = fold_summary("You are Gemma Flash.", text)
    assert folded.count("Background: summary of earlier conversation") == 1

    truncated = truncation_summary(
        "the screenshot you shared shows attachments.py. The user just shared it.",
        [{"speaker_name": "You", "text": "next line"}],
        max_chars=800,
    )
    assert "the screenshot you shared" not in truncated.lower()
    assert "just shared" not in truncated.lower()
    assert "attachments.py" in truncated
    assert "next line" in truncated
    assert "Background:" not in truncated


def test_greeting_after_summary_answers_the_greeting_not_the_old_screenshot(tmp_path):
    """A short follow-up does not compact again, and an old picture is not reattached as current."""
    calls = []

    def chat(messages, kwargs):
        calls.append((messages, kwargs))
        if _is_summary(messages):
            user = messages[-1]["content"]
            assert "Hey hows it going" not in user
            assert "the screenshot you shared" not in user.lower()
            return Turn(text=(
                "the screenshot you shared shows waerhouse/attachments.py "
                "already making progress with video format recognition"
            ))
        return Turn(text="Doing well.")

    store, engine, room, events, _logged, _capture = _run(
        tmp_path, chat, settings={"runtime_ctx": 16384, "local_planning": False},
    )
    from tests.test_rooms import _profile

    _profile(tmp_path, adult=True)
    media = store.save_media(b"\x89PNG\r\n\x1a\nold-screenshot", "image/png")
    store.append_message({
        "id": "shot", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "look at this screenshot of attachments.py", "kind": "chat", "media_id": media,
    })
    for index in range(8):
        store.append_message({
            "id": f"old{index}", "room_id": "lab", "role": "user", "speaker_name": "You",
            "text": "x" * 8000, "kind": "chat",
        })
    store.append_message({
        "id": "hey", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "Hey hows it going", "kind": "chat",
    })
    engine.run(room, Run(id="r1", room_id="lab"), "Hey hows it going")

    notes = [event for event in events if (event.get("message") or {}).get("text") == NOTE]
    assert len(notes) == 1
    answers = [(messages, kwargs) for messages, kwargs in calls if not _is_summary(messages)]
    assert answers
    messages, kwargs = answers[-1]
    assert messages[0]["role"] == "system" and messages[-1]["role"] == "user"
    assert SUMMARY_FRAME in messages[0]["content"]
    assert "the screenshot you shared" not in messages[0]["content"].lower()
    assert "attachments.py" in messages[0]["content"]
    assert "Hey hows it going" in messages[-1]["content"]
    assert "screenshot" not in messages[-1]["content"].lower()
    assert SUMMARY_FRAME not in messages[-1]["content"]
    assert not kwargs.get("images")
    saved = store.context_compaction("lab")["summary"].lower()
    assert "the screenshot you shared" not in saved
    assert "just shared" not in saved

    store.append_message({
        "id": "next", "room_id": "lab", "role": "user", "speaker_name": "You",
        "text": "still here", "kind": "chat",
    })
    engine.run(room, Run(id="r2", room_id="lab"), "still here")
    assert len([event for event in events if (event.get("message") or {}).get("text") == NOTE]) == 1
    later, later_kwargs = [pair for pair in calls if not _is_summary(pair[0])][-1]
    assert later[-1]["role"] == "user"
    assert "still here" in later[-1]["content"]
    assert "the screenshot you shared" not in str(later[-1]["content"]).lower()
    assert not later_kwargs.get("images")
