"""A reply must never be silent: tool history for Ollama, visible errors, queue timeouts and cancel."""

from __future__ import annotations

import json

from waerhouse.providers.ollama import OllamaProvider, native_message
from tests.fakes import FakeResponse, FakeSession


def test_ollama_tool_call_arguments_are_objects():
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "make_media", "arguments": json.dumps({"prompt": "a dog", "kind": "image"})},
    }
    row = native_message({"role": "assistant", "content": "", "tool_calls": [call]})
    args = row["tool_calls"][0]["function"]["arguments"]
    assert args == {"prompt": "a dog", "kind": "image"}
    # the original OpenAI-style history is not changed
    assert isinstance(call["function"]["arguments"], str)
    bad = native_message({"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "x", "arguments": "{oops"}},
        {"function": {"name": "y", "arguments": ""}},
        {"function": {"name": "z", "arguments": {"a": 1}}},
    ]})
    assert [c["function"]["arguments"] for c in bad["tool_calls"]] == [{}, {}, {"a": 1}]


def test_follow_up_chat_after_tool_call_sends_object_arguments():
    seen = {}

    def handler(method, url, body, headers):
        if url.endswith("/api/show"):
            return FakeResponse(200, {"capabilities": ["completion", "tools"]})
        seen["body"] = body
        return FakeResponse(200, {"message": {"content": "ok"}})

    provider = OllamaProvider(FakeSession(handler))
    provider.chat(
        [
            {"role": "user", "content": "draw"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "make_media", "arguments": '{"prompt":"a dog"}'}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "made"},
        ],
        model="m",
    )
    sent = seen["body"]["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert sent == {"prompt": "a dog"}


# --- visible errors ---------------------------------------------------------------------

import threading
import time

import pytest

from waerhouse.providers.base import ProviderError, Turn
from waerhouse.rooms import RoomEngine, Run, short_reason
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store
from tests.test_rooms import _agent, _profile, _room


class Scripted:
    """chat() pops scripted items. An exception instance is raised."""

    media_source = "unit-scripted"

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0

    def chat(self, messages=None, **kwargs):
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _engine(tmp_path, providers):
    store = Store(tmp_path)
    events = []
    engine = RoomEngine(
        store,
        Secrets(),
        provider_factory=lambda profile, key, session: providers[profile.get("id") or "xai"],
        confirm=lambda _c: False,
        checker=AllowChecker(),
        session=FakeSession(lambda *a: FakeResponse(200, {})),
        publish=events.append,
    )
    return store, engine, events


def _rows(store, kind):
    return [r for r in store.list_messages("lab", limit=50) if r.get("kind") == kind]


def test_provider_error_posts_a_visible_message_and_other_agents_still_reply(tmp_path):
    _profile(tmp_path)
    ada = _agent("ada", "Ada", reply="always")
    bob = _agent("bob", "Bob", reply="always")
    store, engine, events = _engine(tmp_path, {"xai": Scripted([
        ProviderError("HTTP 400: Value looks like object", status=400),
        Turn(text="Bob here"),
    ])})
    room = _room(store, [ada, bob], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "hello")
    errors = _rows(store, "error")
    assert len(errors) == 1
    assert errors[0]["text"].startswith("Couldn't reply: ")
    assert errors[0]["speaker_name"] == "Ada" and errors[0]["role"] == "system"
    assert [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent"] == ["Bob here"]
    assert any(e["type"] == "run_done" for e in events)


def test_empty_reply_is_not_silent(tmp_path):
    _profile(tmp_path)
    ada = _agent("ada", "Ada", reply="always")
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([Turn(text="")])})
    room = _room(store, [ada], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "hello")
    assert "empty reply" in _rows(store, "error")[0]["text"]


def test_cancelled_run_posts_no_error(tmp_path):
    _profile(tmp_path)
    ada = _agent("ada", "Ada", reply="always")
    run = Run(id="r", room_id="lab")

    class Cancelling(Scripted):
        def chat(self, *a, **k):
            run.cancel.set()
            raise ProviderError("boom", status=500)

    store, engine, _events = _engine(tmp_path, {"xai": Cancelling([])})
    room = _room(store, [ada], max_hops=1)
    engine.run(room, run, "hello")
    assert _rows(store, "error") == []


def test_error_rows_are_not_fed_back_to_models(tmp_path):
    _profile(tmp_path)
    ada = _agent("ada", "Ada", reply="always")
    provider = Scripted([ProviderError("nope", status=500), Turn(text="fine")])
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    room = _room(store, [ada], max_hops=1)
    engine.run(room, Run(id="r1", room_id="lab"), "first")
    seen = []
    orig = provider.chat
    provider.chat = lambda messages=None, **k: (seen.append(messages), orig(messages, **k))[1]
    store.append_message({"id": "u2", "room_id": "lab", "role": "user", "speaker_id": "user",
                          "speaker_name": "You", "text": "second", "kind": "chat"})
    engine.run(room, Run(id="r2", room_id="lab"), "second")
    blob = json.dumps(seen)
    assert "Couldn't reply" not in blob
    assert "second" in blob


def test_media_agent_tool_failure_then_follow_up_error_is_visible(tmp_path):
    """The bug on the PC: make_media ran, the follow-up chat returned HTTP 400, the room stayed silent."""
    _profile(tmp_path)
    from waerhouse.providers.base import ToolCall

    cora = _agent("cora", "Cora", kind="media", reply="always")
    provider = Scripted([
        Turn(text="", tool_calls=[ToolCall(id="c1", name="make_media", arguments={"prompt": "a red bicycle", "kind": "image"})]),
        ProviderError("HTTP 400: Value looks like object, but can't find closing '}' symbol", status=400),
    ])
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    room = _room(store, [cora], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    errors = _rows(store, "error")
    assert any(r["text"].startswith("Couldn't reply: ") for r in errors)
    assert any(r["text"].startswith("Failed: ") for r in errors)


@pytest.mark.parametrize(
    "exc,expected",
    [
        (ProviderError("x", status=401), "API key"),
        (ProviderError("x", status=429), "rate"),
        (ProviderError("x", status=503), "HTTP 503"),
        (ConnectionError("refused"), "can't reach"),
        (TimeoutError("timed out"), "too long"),
        (RuntimeError("weird"), "RuntimeError"),
    ],
)
def test_short_reason_is_plain_and_safe(exc, expected):
    assert expected in short_reason(exc)
    assert "sk-" not in short_reason(ProviderError("Bearer sk-SECRET failed", status=400))


# --- queue limits, cancel, remote bypass ----------------------------------------------------

from waerhouse.gpu_scheduler import SchedulerTimeout as _ST, get_scheduler
from tests.test_scheduler import _wait_until


def _hold(sched, key, release, started=None, timeout=10):
    def fn():
        if started is not None:
            started.set()
        release.wait(timeout)
        return "held"

    out = {}

    def target():
        try:
            out["r"] = sched.run(key, fn, step="chat", agent="A")
        except Exception as exc:
            out["e"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, out


def test_queued_job_times_out_instead_of_waiting_forever():
    sched = get_scheduler()
    sched.queue_timeout = 0.3
    release, started = threading.Event(), threading.Event()
    thread, _out = _hold(sched, "ollama:a", release, started)
    assert started.wait(2)
    t0 = time.time()
    with pytest.raises(_ST) as err:
        sched.run("ollama:b", lambda: "never", step="chat")
    assert "queue-timeout" in str(err.value)
    assert time.time() - t0 < 3
    assert sched.snapshot()["waiting"] == []
    release.set()
    thread.join(3)


def test_running_job_timeout_frees_the_queue_and_new_worker_takes_over():
    sched = get_scheduler()
    sched.run_timeout = 0.3
    sched.on_unload = lambda key: None
    sched.on_verify = lambda key: True
    release, started = threading.Event(), threading.Event()
    thread, out = _hold(sched, "ollama:a", release, started)
    assert started.wait(2)
    _wait_until(lambda: "e" in out, timeout=3)
    assert "run-timeout" in str(out["e"])
    # the stuck job's thread is still blocked, but the next job runs
    assert sched.run("ollama:b", lambda: "ran", step="chat") == "ran"
    assert sched.snapshot()["running"] is None
    release.set()
    thread.join(3)
    assert sched.run("ollama:b", lambda: "again", step="chat") == "again"


def test_explicit_timeout_argument_is_honoured():
    sched = get_scheduler()
    release, started = threading.Event(), threading.Event()
    thread, _out = _hold(sched, "ollama:a", release, started)
    assert started.wait(2)
    with pytest.raises(_ST) as err:
        sched.run("ollama:b", lambda: 1, step="chat", timeout=0.2)
    assert "timeout" in str(err.value)
    release.set()
    thread.join(3)


def test_cancel_queued_job():
    sched = get_scheduler()
    release, started = threading.Event(), threading.Event()
    thread, _out = _hold(sched, "ollama:a", release, started)
    assert started.wait(2)
    result = {}

    def waiter():
        try:
            sched.run("ollama:b", lambda: "never", step="chat", agent="B")
        except Exception as exc:
            result["e"] = exc

    t2 = threading.Thread(target=waiter, daemon=True)
    t2.start()
    waiting = _wait_until(lambda: sched.snapshot()["waiting"])
    assert waiting[0]["agent"] == "B"
    assert sched.cancel(waiting[0]["id"]) is True
    t2.join(3)
    assert "cancelled" in str(result["e"])
    assert sched.snapshot()["waiting"] == []
    assert sched.cancel("nope") is False
    release.set()
    thread.join(3)


def test_cancel_running_job_returns_to_caller_and_queue_moves_on():
    sched = get_scheduler()
    sched.on_unload = lambda key: None
    sched.on_verify = lambda key: True
    release, started = threading.Event(), threading.Event()
    thread, out = _hold(sched, "ollama:a", release, started)
    assert started.wait(2)
    running = sched.snapshot()["running"]
    assert sched.cancel(running["id"]) is True
    _wait_until(lambda: "e" in out)
    assert "cancelled" in str(out["e"])
    assert sched.run("ollama:b", lambda: "ok", step="chat") == "ok"
    release.set()
    thread.join(3)


def test_remote_provider_chat_never_waits_on_the_gpu_queue(tmp_path):
    """A room with a remote (xAI) agent keeps answering while a local model job is stuck."""
    _profile(tmp_path)
    sched = get_scheduler()
    release, started = threading.Event(), threading.Event()
    thread, _out = _hold(sched, "ollama:big", release, started)
    assert started.wait(2)
    ada = _agent("ada", "Ada", reply="always")
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([Turn(text="remote answer")])})
    room = _room(store, [ada], max_hops=1)
    t0 = time.time()
    engine.run(room, Run(id="r", room_id="lab"), "hi")
    assert time.time() - t0 < 2
    assert [r["text"] for r in store.list_messages("lab", limit=10) if r["role"] == "agent"] == ["remote answer"]
    release.set()
    thread.join(3)


def test_real_remote_providers_do_not_import_the_scheduler():
    import inspect

    from waerhouse.providers import openai_compat, xai

    for module in (xai, openai_compat):
        assert "gpu_scheduler" not in inspect.getsource(module)


def test_local_queue_timeout_becomes_a_visible_room_message(tmp_path):
    _profile(tmp_path)
    ada = _agent("ada", "Ada", reply="always")
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([_ST("queue-timeout")])})
    room = _room(store, [ada], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "hi")
    assert "queue was too busy" in _rows(store, "error")[0]["text"]


def test_queue_cancel_over_the_api_and_in_the_panel(qtbot, tmp_path):
    from PySide6.QtWidgets import QPushButton

    from waerhouse.client import HostClient
    from waerhouse.host import Host
    from waerhouse.ui.main_window import MainWindow

    _profile(tmp_path)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda *_a: Scripted([]))
    host.start()
    release, started = threading.Event(), threading.Event()
    sched = get_scheduler()
    thread, out = _hold(sched, "ollama:a", release, started)
    window = None
    try:
        client = HostClient(host.base_url(), host.token)
        assert started.wait(2)
        snap = client.queue()
        assert snap["running"]["id"]
        window = MainWindow(client)
        qtbot.addWidget(window)
        window._show_queue(snap)
        buttons = window.findChildren(QPushButton, "queueCancel")
        assert len(buttons) == 1 and buttons[0].text().startswith("Cancel A")
        assert client.cancel_queue_job("missing") == {"cancelled": False}
        buttons[0].click()
        _wait_until(lambda: "e" in out, timeout=3)
        assert "cancelled" in str(out["e"])
        window._show_queue(client.queue())
        assert not window.findChildren(QPushButton, "queueCancel")
    finally:
        release.set()
        thread.join(3)
        host.stop()
        if window is not None:
            window.close()


# --- availability is visible, safety stays neutral ---------------------------------------------


def test_missing_local_weights_show_not_available_in_the_room(tmp_path):
    """Local backend selected, SDXL not downloaded, no xAI key: say so, instantly, in the chat."""
    from waerhouse.providers.base import ToolCall

    _profile(tmp_path)
    cora = _agent("cora", "Cora", kind="media", reply="always")
    cora["media_backends"] = [{"id": "local", "enabled": True}, {"id": "imagine", "enabled": True}]
    provider = Scripted([
        Turn(text="", tool_calls=[ToolCall(id="c1", name="make_media", arguments={"prompt": "a red bicycle", "kind": "image"})]),
        Turn(text=""),
    ])
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    room = _room(store, [cora], max_hops=1)
    t0 = time.time()
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    assert time.time() - t0 < 5
    notes = [r["text"] for r in _rows(store, "error")]
    assert any(t.startswith("Failed:") and "isn't downloaded" in t for t in notes), notes
    assert any("xAI key" in t for t in notes), notes
    assert not [r for r in store.list_messages("lab", limit=50) if r.get("kind") == "media"]
    # the Failed line already explains it: no second "empty reply" line
    assert not any("empty reply" in t for t in notes), notes


def test_missing_check_model_is_an_immediate_visible_not_available():
    from datetime import date

    from waerhouse.profile import Profile
    from waerhouse.safety.output_check import error, register_checker
    from waerhouse.tools.builtin import tool_make_media

    class Chk:
        name = "x"

        def check_image(self, data, mime):
            return error("missing")

    register_checker("unit-chk", lambda: Chk())

    class Prov:
        media_source = "unit-chk"

        def generate_image(self, prompt, aspect=""):
            import io

            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", (8, 8)).save(buf, format="PNG")
            return buf.getvalue(), "image/png"

    prov = Prov()
    context = {
        "profile": Profile("Ada", date(1990, 1, 1)), "allow_media": True, "adult": True,
        "user_text": "draw a bicycle", "checker": AllowChecker(), "media_provider": prov,
        "media_candidates": lambda kind: [("local", prov)], "save_media": lambda d, m: "m1",
    }
    t0 = time.time()
    result = tool_make_media(context, {"prompt": "a bicycle", "kind": "image"})
    assert time.time() - t0 < 2
    assert result.declined and not result.ran
    assert "llama.cpp" in result.notice or "qwen3-vl:4b-instruct" in result.notice


def test_safety_outcomes_stay_neutral():
    from waerhouse.media_backends import availability_notice
    from waerhouse.safety.prompts import SafetyRefusal

    # a checker that could not run is an availability problem and is said plainly
    assert "safety check couldn't run" in availability_notice(SafetyRefusal("child-check-error"))
    for category in ("age-vision-minor", "minor-profile", "audit", "child-check-yes", "blocked", "output"):
        assert availability_notice(SafetyRefusal(category)) == ""


def test_tool_crash_is_visible_too():
    from waerhouse.tools.registry import Tool, execute, register

    def boom(context, arguments):
        raise RuntimeError("secret detail sk-123")

    register(Tool(name="boomtool", description="x", handler=boom))
    result = execute("boomtool", {}, {})
    assert "RuntimeError" in result.notice and "sk-123" not in result.notice
