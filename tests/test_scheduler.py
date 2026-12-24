"""GPU scheduler: FIFO, unload, chains, and remote bypass. No real Ollama or torch."""

from __future__ import annotations

import threading
import time

import pytest

from waerhouse.gpu_scheduler import SchedulerTimeout, get_scheduler
from waerhouse.providers.base import Turn
from waerhouse.providers.xai import XaiProvider
from waerhouse.safety.checker import AllowChecker
from waerhouse.safety.generate import generate_media
from waerhouse.safety.prompts import SafetyRefusal

from tests.fakes import FakeResponse, FakeSession


def _wait_until(predicate, timeout=2.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(0.02)
    raise AssertionError(last)


def test_fifo_order():
    sched = get_scheduler()
    order = []
    started = threading.Event()
    release = threading.Event()

    def first():
        order.append("a")
        started.set()
        assert release.wait(3)
        order.append("a-done")

    def later(name):
        def fn():
            order.append(name)
        return fn

    threads = []

    def launch(fn, key):
        def target():
            sched.run(key, fn, step="chat", agent=key)
        thread = threading.Thread(target=target)
        thread.start()
        threads.append(thread)

    launch(first, "ollama:a")
    assert started.wait(3)
    launch(later("b"), "ollama:b")
    _wait_until(lambda: len(sched.snapshot()["waiting"]) >= 1)
    launch(later("c"), "ollama:c")
    _wait_until(lambda: len(sched.snapshot()["waiting"]) >= 2)
    release.set()
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()
    assert order == ["a", "a-done", "b", "c"]


def test_unload_before_load_and_same_model_reuses():
    sched = get_scheduler()
    log = []
    sched.on_unload = lambda key: log.append(("unload", key))
    sched.on_verify = lambda key: log.append(("verify", key)) or True
    sched.run("diffusers:image:alpha", lambda: log.append(("run", "alpha")), agent="Ada", step="generate", label="image")
    sched.run("diffusers:image:alpha", lambda: log.append(("run", "alpha-again")), step="generate")
    sched.run("ollama:qwen", lambda: log.append(("run", "qwen")), step="check")
    assert ("unload", "diffusers:image:alpha") not in log[:2]
    assert log[0] == ("run", "alpha")
    assert log[1] == ("run", "alpha-again")
    assert log[2] == ("unload", "diffusers:image:alpha")
    assert log[3] == ("verify", "diffusers:image:alpha")
    assert log[4] == ("run", "qwen")


def test_unload_timeout_is_a_clean_failure():
    sched = get_scheduler()
    sched.unload_timeout = 0.2
    state = {"free": 20 * (1 << 30)}

    def free():
        return state["free"]

    sched.vram_free = free
    sched.on_unload = lambda key: state.__setitem__("free", 1 << 20)
    assert sched.run("diffusers:image:one", lambda: "ok") == "ok"
    with pytest.raises(SchedulerTimeout):
        sched.run("diffusers:image:two", lambda: "no")
    assert sched.snapshot()["running"] is None


def test_chain_steps_run_ahead_of_a_newer_job():
    sched = get_scheduler()
    sched.followup_timeout = 3
    order = []
    started = threading.Event()
    release = threading.Event()

    def prompt():
        order.append("prompt")
        started.set()
        assert release.wait(3)

    def generate():
        order.append("generate")

    def other():
        order.append("other")

    def chain_work():
        with sched.chain(agent="Cora", label="media"):
            sched.run("ollama:chat", prompt, step="prompt")
            sched.run("diffusers:image:repo", generate, step="generate")

    first = threading.Thread(target=chain_work)
    first.start()
    assert started.wait(3)
    second = threading.Thread(target=lambda: sched.run("ollama:other", other, step="chat", agent="Other"))
    second.start()
    _wait_until(lambda: any(item.get("model") == "ollama:other" for item in sched.snapshot()["waiting"]))
    release.set()
    first.join(4)
    second.join(4)
    assert order == ["prompt", "generate", "other"]


def test_snapshot_and_queue_event():
    sched = get_scheduler()
    events = []
    sched.set_publisher(lambda event: events.append(event))
    started = threading.Event()
    release = threading.Event()

    def work():
        started.set()
        assert release.wait(3)
        return "done"

    thread = threading.Thread(target=lambda: sched.run(
        "ollama:qwen3-vl:4b-instruct", work, label="check", agent="Ada", step="check",
    ))
    thread.start()
    assert started.wait(3)
    snap = sched.snapshot()
    assert snap["running"]["agent"] == "Ada"
    assert snap["running"]["model"] == "ollama:qwen3-vl:4b-instruct"
    assert snap["running"]["step"] == "check"
    assert snap["running"]["label"] == "check"
    assert "id" in snap["running"]
    release.set()
    thread.join(3)
    assert sched.snapshot()["running"] is None
    assert sched.snapshot()["resident_model"].startswith("ollama:")
    assert events
    assert all(item.get("type") == "queue" for item in events)
    assert any(item["queue"]["running"] for item in events)


def test_remote_xai_bypasses_the_queue():
    sched = get_scheduler()
    events = []
    sched.set_publisher(lambda event: events.append(event))

    def boom(*_args, **_kwargs):
        raise AssertionError("remote call entered the queue")

    sched.run = boom

    def handler(method, url, body, headers):
        del method, body, headers
        assert url.endswith("/chat/completions")
        return FakeResponse(200, {"choices": [{"message": {"content": "hello"}}]})

    provider = XaiProvider(FakeSession(handler), "sk-test", base_url="https://api.x.ai/v1")
    turn = provider.chat([{"role": "user", "content": "hi"}], model="grok-4")
    assert turn.text == "hello"
    assert events == []
    fresh = get_scheduler()
    # The patched run is on this same object. Snapshot still has no resident work.
    assert fresh.snapshot()["running"] is None
    assert fresh.snapshot()["waiting"] == []
    assert fresh.snapshot()["resident_model"] == ""


def test_stray_ollama_model_is_unloaded_before_the_first_job():
    sched = get_scheduler()
    log = []
    sched.ps_models = lambda: ["other:latest"]
    sched.on_unload = lambda key: log.append(key)
    sched.on_verify = lambda key: True
    sched.run("ollama:qwen", lambda: log.append("ran"))
    assert log[0] == "ollama:other"
    assert log[-1] == "ran"


def test_idle_unload_runs_only_when_the_queue_is_empty():
    sched = get_scheduler()
    started = threading.Event()
    release = threading.Event()

    def busy():
        started.set()
        assert release.wait(3)

    thread = threading.Thread(target=lambda: sched.run("ollama:m", busy, step="chat"))
    thread.start()
    assert started.wait(3)
    assert sched.request_idle_unload("ollama:m", lambda: None) is False
    release.set()
    thread.join(3)
    flag = []
    assert sched.request_idle_unload("ollama:m", lambda: flag.append("gone")) is True
    _wait_until(lambda: flag == ["gone"])
    assert sched.snapshot()["resident_model"] == ""
    assert sched.snapshot()["running"] is None


def test_checker_timeout_blocks_media(tmp_path):
    from datetime import date

    from waerhouse.localgen.engine import LocalMediaEngine
    from waerhouse.profile import Profile
    from waerhouse.providers.localgen import LocalMediaProvider

    calls = []

    class Image:
        def save(self, buf, format="PNG"):
            del format
            buf.write(b"\x89PNG\r\n\x1a\nfake")

    class Pipe:
        def __call__(self, *args, **kwargs):
            del args, kwargs
            calls.append("gen")
            return type("Out", (), {"images": [Image()]})()

    engine = LocalMediaEngine.instance()
    engine.ready = True
    engine.image_factory = lambda preset, device, dtype: Pipe()
    sched = get_scheduler()
    sched.on_verify = lambda key: False
    provider = LocalMediaProvider(session=FakeSession(lambda *args: FakeResponse(200, {})), engine=engine)
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(
            provider,
            "a red boat",
            adult=True,
            user_text="draw a red boat",
            model_prompt="a red boat",
            checker=AllowChecker(),
            profile=Profile("Ada", date(1990, 1, 1)),
            settings={},
            ollama_url="http://127.0.0.1:11434",
        )
    assert calls == ["gen"]
    assert caught.value.category.endswith("-error")
    del tmp_path
