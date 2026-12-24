"""Gemma 4 through llama.cpp: tool calls the model writes as text become real, gated calls and never show; a
peg-gemma4 HTTP 500 is retried once; the tool-less closing call can't leak a call. Mocks only: no server, no network."""

from __future__ import annotations

import json

import pytest

from tests.fakes import FakeSession, FakeResponse
from tests.test_rooms import _agent, _room
from waerhouse.providers.base import ProviderError, ToolCall, Turn
from waerhouse.providers.llamacpp import LlamaCppProvider, finish_turn, is_parse_failure
from waerhouse.providers.text_tools import extract, has_gemma_markup, strip_gemma
from waerhouse.rooms import CLOSING_NUDGE, RoomEngine, Run
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store
from waerhouse.workspace import room_workspace

Q = '<|"|>'
MODEL = "gemma-4-26B-A4B-it-ARA-heresy.Q4_K_M"
PEG_500 = ('{"error":{"code":500,"message":"The model produced output that does not match the expected peg-gemma4 '
           'format","type":"server_error"}}')


def _tool(name, **props):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}}}}


READ = _tool("files_read", path="string", offset="integer")
TOOLS = [READ, _tool("files_list", path="string")]


def _call(name, **args):
    body = ",".join(f"{k}:{Q + v + Q if isinstance(v, str) else json.dumps(v)}" for k, v in args.items())
    return f"<|tool_call>call:{name}{{{body}}}<tool_call|>"


# --- the parser ------------------------------------------------------------------------------------------------------

def test_the_screenshot_call_becomes_a_real_call_and_no_markup_is_left():
    text, calls = extract(_call("files_read", path="waerhouse/ui/main_window.py"), TOOLS)
    assert text == ""
    assert [(c.name, c.arguments) for c in calls] == [("files_read", {"path": "waerhouse/ui/main_window.py"})]


def test_several_calls_values_and_surrounding_words():
    raw = ("Let me look. " + _call("files_read", path="a, b}.py", offset=40) + _call("files_list", path="src")
           + " Then I will summarise.")
    text, calls = extract(raw, TOOLS)
    assert text == "Let me look.  Then I will summarise."
    assert [(c.name, c.arguments) for c in calls] == [
        ("files_read", {"path": "a, b}.py", "offset": 40}), ("files_list", {"path": "src"})]
    assert len({c.id for c in calls}) == 2


def test_values_follow_the_schema_nested_values_quoted_keys_and_plain_quotes():
    raw = (f'<|tool_call>call:files_read{{path:{Q}12{Q},offset:"7"}}<tool_call|>'
           f'<|tool_call>call:files_list{{{Q}path{Q}:{Q}x{Q}}}<tool_call|>')
    _text, calls = extract(raw, TOOLS)
    assert calls[0].arguments == {"path": "12", "offset": 7}
    assert calls[1].arguments == {"path": "x"}
    _t, got = extract(f"<|tool_call>call:t{{a:[1,true,null,{Q}s{Q}],b:{{c:2.5}}}}<tool_call|>", [_tool("t")])
    assert got[0].arguments == {"a": [1, True, None, "s"], "b": {"c": 2.5}}


def test_a_missing_closing_tag_is_still_read_when_the_arguments_are_complete():
    text, calls = extract(f"<|tool_call>call:files_read{{path:{Q}a.py{Q}}}", TOOLS)
    assert text == "" and calls[0].arguments == {"path": "a.py"}


@pytest.mark.parametrize("raw", [
    f"<|tool_call>call:files_read{{path:{Q}a.py",                # cut off
    f"<|tool_call>call:files_read{{path:{Q}a.py{Q}",             # cut off before the brace
    f"<|tool_call>call:files_read{{path:{Q}a.py{Q}}} junk<tool_call|>",
    f"<|tool_call>call:shell{{command:{Q}rm -rf /{Q}}}<tool_call|>",  # not a tool this request offered
    "<|tool_call>call:files_read[1,2]<tool_call|>",
    "<|tool_call>call:files_read{}}<tool_call|>",
])
def test_a_call_that_is_cut_off_malformed_or_not_offered_is_dropped_and_hidden(raw):
    text, calls = extract(raw, TOOLS)
    assert calls == [] and text == "" and not has_gemma_markup(text)


def test_thoughts_made_up_tool_responses_and_stray_tokens_never_show():
    raw = ("<|channel>thought\nI should read it.<channel|>Reading.<|tool_call>call:files_list{}<tool_call|>"
           f"<|tool_response>response:files_list{{value:{Q}fake{Q}}}<tool_response|><turn|> done<channel|>")
    text, calls = extract(raw, TOOLS)
    assert text == "Reading. done" and [c.name for c in calls] == ["files_list"]
    assert strip_gemma("<|channel>thought\nnever closed and then <|tool_call>call:x{}<tool_call|>ok") == "ok"
    assert strip_gemma("a <|channel>thought\nunfinished") == "a "


def test_no_tools_offered_strips_the_markup_and_makes_no_call():
    text, calls = extract("Sure. " + _call("files_read", path="a"), None)
    assert text == "Sure." and calls == []


def test_the_qwen_xml_form_still_works_next_to_it():
    raw = "<tool_call><function=files_read><parameter=path>a.py</parameter></function></tool_call>"
    text, calls = extract(raw, TOOLS)
    assert text == "" and calls[0].arguments == {"path": "a.py"}


# --- the provider ----------------------------------------------------------------------------------------------------

def _sse(*deltas):
    return [("data: " + json.dumps({"choices": [{"delta": d}]})) for d in deltas] + ["data: [DONE]"]


class _Stream:
    def __init__(self, lines=None, status=200, text=""):
        self.lines, self.status_code, self.text = lines or [], status, text

    def iter_lines(self, decode_unicode=True):
        yield from self.lines

    def close(self):
        pass


class _Session:
    """POST /chat/completions pops the next scripted reply: a list of SSE lines, ('500', text) or ('json', dict)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.posts = []

    def post(self, url, json=None, headers=None, timeout=None, stream=False, **kw):
        self.posts.append({"json": json, "stream": stream, "headers": dict(headers or {})})
        item = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(item, tuple) and item[0] == "500":
            return _Stream(status=500, text=item[1])
        if isinstance(item, tuple) and item[0] == "json":
            return FakeResponse(200, item[1])
        return _Stream(item)

    def get(self, url, headers=None, timeout=None, **kw):
        return FakeResponse(200, {"data": [{"id": MODEL}]})


class _Sched:
    def run(self, key, fn, **kw):
        return fn()

    def touch(self):
        pass

    def set_phase(self, text):
        pass


@pytest.fixture(autouse=True)
def sched(monkeypatch):
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: _Sched())


def _provider(session):
    return LlamaCppProvider(session, auto_start=False)


def test_a_streamed_text_call_is_returned_as_a_call_with_clean_text():
    raw = "<|tool_call>call:files_read{path:" + Q + "waerhouse/ui/main_window.py" + Q + "}<tool_call|>"
    session = _Session([_sse({"content": raw[:20]}, {"content": raw[20:]})])
    turn = _provider(session).chat([{"role": "user", "content": "read it"}], tools=TOOLS, model=MODEL)
    assert turn.text == ""
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [("files_read", {"path": "waerhouse/ui/main_window.py"})]


def test_structured_calls_win_and_the_thought_goes_with_them():
    session = _Session([_sse(
        {"reasoning_content": "I need the file."},
        {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "files_read", "arguments": '{"path": "a.py"}'}}]},
    )])
    turn = _provider(session).chat([{"role": "user", "content": "x"}], tools=TOOLS, model=MODEL)
    assert [(c.id, c.name, c.reasoning) for c in turn.tool_calls] == [("c1", "files_read", "I need the file.")]
    assert turn.text == "" and turn.reasoning == "I need the file."


def test_without_tools_a_written_call_is_stripped_and_never_becomes_a_call():
    session = _Session([_sse({"content": "Here you go. " + _call("files_read", path="a.py")})])
    turn = _provider(session).chat([{"role": "user", "content": "x"}], tools=None, model=MODEL)
    assert turn.text == "Here you go." and turn.tool_calls == []


def test_old_markup_in_the_history_is_not_sent_back_to_the_model():
    history = [
        {"role": "user", "content": "read it"},
        {"role": "assistant", "content": _call("files_read", path="a.py")},           # leaked in an earlier turn
        {"role": "assistant", "content": "I read it. " + _call("files_list") + " Done."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
                                                              "function": {"name": "files_read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "the file mentions <|tool_call> in a comment"},
    ]
    session = _Session([_sse({"content": "ok"})])
    _provider(session).chat(history, model=MODEL)
    sent = session.posts[0]["json"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "assistant", "tool"]
    assert sent[1]["content"] == "I read it.  Done."
    assert sent[3]["content"] == "the file mentions <|tool_call> in a comment"  # a tool result is data: untouched
    assert "<|tool_call>" not in json.dumps(sent[:3])


def test_a_peg_gemma4_500_is_retried_once_without_streaming():
    session = _Session([("500", "HTTP 500 " + PEG_500),
                        ("json", {"choices": [{"message": {"content": "Here is the summary.",
                                                           "reasoning_content": "thinking"}}]})])
    turn = _provider(session).chat([{"role": "user", "content": "x"}], tools=TOOLS, model=MODEL, max_tokens=256)
    assert turn.text == "Here is the summary."
    first, second = (p["json"] for p in session.posts)
    assert first["stream"] is True and "parallel_tool_calls" not in first
    assert second["stream"] is False and session.posts[1]["stream"] is False
    assert second["parallel_tool_calls"] is False and second["tools"] == TOOLS
    assert second["chat_template_kwargs"]["enable_thinking"] is True
    assert second["max_tokens"] >= 2048


def test_the_retry_can_carry_a_call_written_as_text():
    session = _Session([("500", PEG_500), ("json", {"choices": [{"message": {"content": _call("files_list")}}]})])
    turn = _provider(session).chat([{"role": "user", "content": "x"}], tools=TOOLS, model=MODEL)
    assert [c.name for c in turn.tool_calls] == ["files_list"] and turn.text == ""


def test_a_second_peg_failure_is_an_error_and_other_errors_are_not_retried():
    session = _Session([("500", PEG_500)])
    with pytest.raises(ProviderError):
        _provider(session).chat([{"role": "user", "content": "x"}], tools=TOOLS, model=MODEL)
    assert len(session.posts) == 2  # exactly one retry
    other = _Session([("500", "HTTP 500 out of memory")])
    with pytest.raises(ProviderError):
        _provider(other).chat([{"role": "user", "content": "x"}], tools=TOOLS, model=MODEL)
    assert len(other.posts) == 1
    assert is_parse_failure(ProviderError("stream error: peg-gemma4 format")) and not is_parse_failure(ProviderError("boom"))


def test_finish_turn_leaves_a_plain_reply_alone():
    assert finish_turn(Turn(text="hello"), TOOLS) == Turn(text="hello")


# --- the room --------------------------------------------------------------------------------------------------------

def _engine(tmp_path, session, *, locked=True):
    store = Store(tmp_path)
    provider = LlamaCppProvider(session, auto_start=False)
    engine = RoomEngine(store, Secrets(), provider_factory=lambda profile, key, sess: provider,
                        confirm=lambda _c: False, checker=AllowChecker(),
                        session=FakeSession(lambda *a: FakeResponse(200, {})), publish=lambda event: None)
    agent = _agent("g", "Gemma Flash", model=MODEL, tool_files=True, toolsets_v=1, max_tokens=512)
    room = _room(store, [agent], max_hops=1, sandbox_locked=locked)
    return store, engine, room


def _said(store):
    return [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent" and r["kind"] == "chat"]


def _run(engine, room, text="read it"):
    engine.run(room, Run(id="r", room_id="lab"), text)


def test_a_written_call_runs_the_tool_and_the_answer_is_clean(tmp_path):
    session = _Session([_sse({"content": _call("files_read", path="note.txt")}),
                        _sse({"content": "The note says hello."})])
    store, engine, room = _engine(tmp_path, session)
    (room_workspace(store.home, room, create=True) / "note.txt").write_text("hello from the note", encoding="utf-8")
    _run(engine, room)
    assert _said(store) == ["The note says hello."]
    second = session.posts[1]["json"]["messages"]
    assistant = next(m for m in second if m.get("tool_calls"))
    result = next(m for m in second if m["role"] == "tool")
    assert result["tool_call_id"] == assistant["tool_calls"][0]["id"] and "hello from the note" in result["content"]
    assert "<|tool_call>" not in json.dumps(_said(store))


def test_a_written_call_goes_through_the_sandbox_like_any_other(tmp_path):
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")
    session = _Session([_sse({"content": _call("files_read", path=str(outside))}), _sse({"content": "I can't open it."})])
    store, engine, room = _engine(tmp_path, session, locked=True)
    _run(engine, room)
    assert "TOP SECRET" not in json.dumps(session.posts[1]["json"]["messages"])
    result = next(m for m in session.posts[1]["json"]["messages"] if m["role"] == "tool")
    assert "rejected" in result["content"].lower()


def test_a_written_call_to_a_tool_the_agent_does_not_have_does_not_run(tmp_path):
    session = _Session([_sse({"content": "Ok. " + _call("shell", command="echo hi")})])
    store, engine, room = _engine(tmp_path, session)
    _run(engine, room)
    assert len(session.posts) == 1  # nothing ran, so there was no follow-up
    assert _said(store) == ["Ok."]


def test_the_assistant_message_carries_the_thought_back_for_llama_cpp(tmp_path):
    session = _Session([
        _sse({"reasoning_content": "Need the note."},
             {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "files_read",
                                                                 "arguments": '{"path": "note.txt"}'}}]}),
        _sse({"content": "Done."}),
    ])
    store, engine, room = _engine(tmp_path, session)
    _run(engine, room)
    sent = session.posts[1]["json"]["messages"]
    assistant = next(m for m in sent if m.get("tool_calls"))
    assert assistant["reasoning_content"] == "Need the note."
    assert next(m for m in sent if m["role"] == "tool")["tool_call_id"] == "c1"


def test_when_the_rounds_run_out_the_closing_call_asks_for_words_and_never_leaks_a_call(tmp_path, monkeypatch):
    import waerhouse.rooms as rooms_mod
    monkeypatch.setattr(rooms_mod, "MAX_TOOL_ROUNDS", 4)
    calls = [_sse({"content": _call("files_read", path=f"f{i}.txt")}) for i in range(4)]
    # the closing call (no tools) writes another call as text anyway, then the nudge call answers
    closing = [_sse({"content": _call("files_read", path="again.txt")}), _sse({"content": "Found nothing yet."})]
    session = _Session(calls + closing + [_sse({"content": "x"})])
    store, engine, room = _engine(tmp_path, session)
    _run(engine, room)
    bodies = [p["json"] for p in session.posts]
    tool_less = [b for b in bodies if "tools" not in b]
    assert tool_less and tool_less[0]["messages"][-1] == {"role": "user", "content": CLOSING_NUDGE}
    said = _said(store)
    assert said == ["Found nothing yet."]
    assert "<|tool_call>" not in json.dumps(said)
