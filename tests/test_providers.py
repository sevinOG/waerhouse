"""Provider request shapes. No network."""

from __future__ import annotations
import time

import pytest

from waerhouse.providers.base import USER_AGENT
from waerhouse.providers.ollama import lacks_vision, system_first_messages
from waerhouse.providers.xai import XaiProvider
from waerhouse.providers.ollama import OllamaProvider

from tests.fakes import FakeResponse, FakeSession


def test_xai_chat_shape():
    def handler(method, url, body, headers):
        assert method == "POST"
        assert url == "https://api.x.ai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer sk-unit"
        assert headers["User-Agent"] == USER_AGENT
        assert body["model"] == "grok-4"
        assert body["tools"][0]["function"]["name"] == "web_search"
        assert body["tool_choice"] == "auto"
        return FakeResponse(200, {
            "choices": [{
                "message": {
                    "content": "<think>hidden</think>Hello",
                    "reasoning": "also hidden",
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "web_search", "arguments": "{\"query\": \"cats\"}"},
                    }],
                }
            }]
        })

    session = FakeSession(handler)
    provider = XaiProvider(session, api_key="sk-unit")
    turn = provider.chat(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
    )
    assert turn.text == "Hello"
    assert turn.tool_calls[0].name == "web_search"
    assert turn.tool_calls[0].arguments == {"query": "cats"}


def test_xai_image_body():
    seen = {}

    def handler(method, url, body, headers):
        seen["url"] = url
        seen["body"] = body
        return FakeResponse(200, {"data": [{"b64_json": "aGVsbG8="}]})

    provider = XaiProvider(FakeSession(handler), api_key="sk-unit")
    data, mime = provider.generate_image("a red cube", aspect="1:1")
    assert seen["url"].endswith("/images/generations")
    assert seen["body"]["model"] == "grok-imagine-image-2.0"
    assert seen["body"]["aspect_ratio"] == "1:1"
    assert data == b"hello"
    assert mime == "image/png"


def test_ollama_system_first_fallback_and_vision():
    calls = {"chat": 0}

    def handler(method, url, body, headers):
        assert headers["User-Agent"] == USER_AGENT
        if url.endswith("/api/show"):
            return FakeResponse(200, {"capabilities": ["completion", "tools"]})
        if url.endswith("/api/tags"):
            return FakeResponse(200, {"models": [{"name": "llama3.1"}]})
        if url.endswith("/api/generate"):
            return FakeResponse(200, {"done": True})  # the cold-load step
        calls["chat"] += 1
        if calls["chat"] == 1:
            return FakeResponse(500, text='{"error":"System message must be at the beginning"}')
        roles = [item["role"] for item in body["messages"]]
        assert roles[0] == "system"
        assert roles.count("system") == 1
        assert any(str(item.get("content") or "").startswith("[System instruction]") for item in body["messages"])
        assert body["stream"] is True
        assert any("cannot see images" in str(item.get("content") or "") for item in body["messages"])
        assert "thinking" not in body
        return FakeResponse(200, {"message": {"content": "<think>x</think>Ready", "thinking": "nope"}})

    provider = OllamaProvider(FakeSession(handler), base_url="http://localhost:11434/v1")
    assert provider.base_url == "http://localhost:11434"
    assert provider.lacks_vision("llama3.1") is True
    turn = provider.chat(
        [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "stay brief"},
        ],
        images=[{"mime": "image/png", "b64": "aaaa"}],
        model="llama3.1",
    )
    assert calls["chat"] == 2
    assert turn.text == "Ready"
    assert lacks_vision(["vision", "tools"]) is False
    assert lacks_vision(None) is False
    assert lacks_vision([]) is False


def test_system_first_helper_collapses_leading_systems():
    rows = system_first_messages([
        {"role": "system", "content": "one"},
        {"role": "system", "content": "two"},
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "later"},
    ])
    assert rows[0] == {"role": "system", "content": "one\n\ntwo"}
    assert rows[-1]["role"] == "user"
    assert rows[-1]["content"].startswith("[System instruction]")


def test_ollama_keeps_images_when_the_model_can_see():
    def handler(method, url, body, headers):
        if url.endswith("/api/show"):
            return FakeResponse(200, {"capabilities": ["vision", "completion"]})
        assert body["messages"][0].get("images") == ["aaaa"]
        return FakeResponse(200, {"message": {"content": "I see it"}})

    provider = OllamaProvider(FakeSession(handler))
    turn = provider.chat(
        [{"role": "user", "content": "look"}],
        images=[{"mime": "image/png", "b64": "aaaa"}],
        model="llava",
    )
    assert turn.text == "I see it"


# --- cold load, streaming, and tool calls written as text -----------------------------------------


class _Stream:
    """A streamed /api/chat reply: one JSON object per line."""

    def __init__(self, parts, status=200):
        import json as _json

        self.status_code = status
        self.text = ""
        self._lines = [_json.dumps(p) for p in parts]
        self.closed = False

    def iter_lines(self, decode_unicode=False):
        yield from self._lines

    def close(self):
        self.closed = True


def _tools(*names):
    return [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {
        "prompt": {"type": "string"}, "kind": {"type": "string"}, "seconds": {"type": "integer"}}}}} for n in names]


def _chat_with(content, tools, native_calls=None):
    def handler(method, url, body, headers):
        if url.endswith("/api/show"):
            return FakeResponse(200, {"capabilities": ["completion", "tools"]})
        if url.endswith("/api/generate"):
            return FakeResponse(200, {"done": True})
        parts = [{"message": {"content": content[:10]}}, {"message": {"content": content[10:], "tool_calls": native_calls or []}, "done": True}]
        return _Stream(parts)

    provider = OllamaProvider(FakeSession(handler), base_url="http://localhost:11434")
    return provider.chat([{"role": "user", "content": "draw"}], tools=tools, model="m")


XML_CALL = (
    "Sure, here it comes.\n<tool_call>\n<function=make_media>\n<parameter=prompt>\na red bicycle at dawn\n</parameter>\n"
    "<parameter=kind>\nimage\n</parameter>\n</function>\n</tool_call>"
)
JSON_CALL = 'On it.<tool_call>{"name": "make_media", "arguments": {"prompt": "a red bicycle", "kind": "image"}}</tool_call>'


def test_xml_tool_call_text_runs_the_tool_and_is_stripped():
    turn = _chat_with(XML_CALL, _tools("make_media"))
    assert [c.name for c in turn.tool_calls] == ["make_media"]
    assert turn.tool_calls[0].arguments == {"prompt": "a red bicycle at dawn", "kind": "image"}
    assert turn.text == "Sure, here it comes."
    assert "<" not in turn.text


def test_json_tool_call_text_runs_the_tool_and_is_stripped():
    turn = _chat_with(JSON_CALL, _tools("make_media"))
    assert turn.tool_calls[0].name == "make_media" and turn.tool_calls[0].arguments["kind"] == "image"
    assert turn.text == "On it."


def test_text_tool_calls_for_a_tool_the_agent_lacks_are_stripped_not_run():
    for content in (XML_CALL, JSON_CALL):
        assert _chat_with(content, _tools("other_tool")).tool_calls == []
        turn = _chat_with(content, None)  # a tool-less agent
        assert turn.tool_calls == [] and "tool_call" not in turn.text and "function=" not in turn.text


def test_a_cut_off_tool_call_is_never_shown_or_run():
    turn = _chat_with("Working.<tool_call><function=make_media><parameter=prompt>a bi", _tools("make_media"))
    assert turn.tool_calls == [] and turn.text == "Working."


def test_real_tool_calls_win_over_text_and_types_follow_the_schema():
    native = [{"function": {"name": "make_media", "arguments": {"prompt": "native"}}}]
    turn = _chat_with(XML_CALL, _tools("make_media"), native_calls=native)
    assert turn.tool_calls[0].arguments == {"prompt": "native"} and "<tool_call>" not in turn.text
    xml = "<tool_call><function=make_media><parameter=prompt>x</parameter><parameter=seconds>6</parameter></function></tool_call>"
    assert _chat_with(xml, _tools("make_media")).tool_calls[0].arguments["seconds"] == 6


def test_cold_load_is_its_own_long_step_then_the_answer_streams(monkeypatch):
    from waerhouse.providers import ollama as mod

    seen = []

    def handler(method, url, body, headers):
        seen.append(url.rsplit("/", 1)[-1])
        if url.endswith("/api/generate"):
            assert body["prompt"] == "" and body["keep_alive"] and body["model"] == "big"
            return FakeResponse(200, {"done": True})
        return _Stream([{"message": {"content": "he"}}, {"message": {"content": "llo"}, "done": True}])

    class Sess(FakeSession):
        def post(self, url, json=None, headers=None, timeout=None, **kw):
            seen.append((url.rsplit("/", 1)[-1], timeout, kw.get("stream")))
            return self.handler("POST", url, json, headers)

    seen.clear()
    turn = OllamaProvider(Sess(handler), base_url="http://localhost:11434").chat(
        [{"role": "user", "content": "hi"}], model="big")
    assert turn.text == "hello"
    gen = next(item for item in seen if isinstance(item, tuple) and item[0] == "generate")
    chat = next(item for item in seen if isinstance(item, tuple) and item[0] == "chat")
    assert gen[1][1] == mod.LOAD_TIMEOUT_S >= 240          # long load timeout
    assert chat[1][1] == mod.STREAM_IDLE_S and chat[2] is True  # the answer streams with an idle timeout


def test_every_streamed_token_resets_the_run_limit():
    from waerhouse import gpu_scheduler as gs

    sched = gs.GpuScheduler()
    sched.run_timeout = 0.6
    try:
        def slow_but_alive():
            for _ in range(5):
                time.sleep(0.25)
                sched.touch()
            return "done"

        assert sched.run("ollama:m", slow_but_alive, label="chat") == "done"  # 1.25 s total > 0.6 s limit

        def silent():
            time.sleep(1.5)
            return "late"

        with pytest.raises(gs.SchedulerTimeout):
            sched.run("ollama:m", silent, label="chat")
    finally:
        sched.close()


def test_load_timeout_gets_its_own_plain_message():
    from waerhouse.providers.base import ProviderError
    from waerhouse.rooms import short_reason

    assert short_reason(ProviderError("timed out loading the model")) == "the model took too long to load"
