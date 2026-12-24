"""Ollama-style lifecycle for the llama-server Waerhouse starts: nothing loaded at startup, loaded by the first request
that needs it, unloaded after keep_alive seconds of no activity (never mid-request or mid-stream), -1 keeps it, 0
unloads when the request ends, concurrent first requests share one start, and a model switch unloads the old one
first. Popen, HTTP and the clock are fakes: nothing real is started, contacted or waited for."""

from __future__ import annotations

import threading
import time

import pytest
import requests

from tests.test_llamacpp_server import LOG, _Session, _say, _setup, _World, fresh  # noqa: F401 (fixture)
from waerhouse.providers import llamacpp_server as ls

QWEN = "Qwen3-32B-Q4_K_M"
INK = "atomic-inkling-2-mini"


class _Clock:
    """A fake time.monotonic for the server module: tests move it by hand."""

    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr(ls.time, "monotonic", lambda: self.now)

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _srv() -> ls.ManagedServer:
    return ls.get_manager().server("lc")


# --- keep_alive values ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (None, 300), ("", 300), (300, 300), (0, 0), (-1, -1), (-5, -1), ("-1", -1), ("5m", 300), ("1h", 3600),
    ("30s", 30), ("90", 90), (2.6, 3), ("junk", 300), (True, 300), (10 ** 9, ls.MAX_KEEP_ALIVE_S),
])
def test_keep_alive_values_read_like_ollama(value, expected):
    assert ls.normalize_keep_alive(value) == expected


def test_settings_default_and_clamp_the_keep_alive():
    from waerhouse.runtime.config import apply_runtime_settings

    assert apply_runtime_settings({})["llamacpp_keep_alive_s"] == 300
    assert apply_runtime_settings({"llamacpp_keep_alive_s": -7})["llamacpp_keep_alive_s"] == -1
    assert apply_runtime_settings({"llamacpp_keep_alive_s": "0"})["llamacpp_keep_alive_s"] == 0
    assert ls.keep_alive_from_settings({"llamacpp_keep_alive_s": 900}) == 900


def test_store_keeps_the_keep_alive_setting(tmp_path):
    from waerhouse.store import Store

    store = Store(tmp_path)
    assert store.settings()["llamacpp_keep_alive_s"] == 300
    store.save_settings({"llamacpp_keep_alive_s": -1})
    assert store.settings()["llamacpp_keep_alive_s"] == -1
    store.save_settings({"llamacpp_keep_alive_s": 0})
    assert store.settings()["llamacpp_keep_alive_s"] == 0


def test_provider_keep_alive_comes_from_the_app_setting(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    monkeypatch.setattr(provider, "_runtime_settings", lambda: {"llamacpp_keep_alive_s": 120})
    assert provider._keep_alive() == 120
    monkeypatch.setattr(provider, "_runtime_settings", lambda: None)
    assert provider._keep_alive() == 300  # unreadable settings: Ollama's 5 minutes
    explicit, *_ = _setup(tmp_path / "x", monkeypatch, world, keep_alive_s=-1)
    assert explicit._keep_alive() == -1


def test_rooms_pass_the_setting_to_llamacpp_agents(tmp_path):
    from waerhouse.rooms import RoomEngine
    from waerhouse.store import Store

    store = Store(tmp_path)
    store.save_settings({"llamacpp_keep_alive_s": 45})
    seen = {}

    class _Agent:
        provider_id = "lc"
        bridge_bot = ""
        id = "a1"

    store.upsert_provider({"id": "lc", "kind": "llamacpp", "base_url": "http://127.0.0.1:8081/v1"})
    engine = RoomEngine.__new__(RoomEngine)
    engine.store = store
    engine.session = None

    class _Secrets:
        def get_key(self, _pid):
            return ""

    engine.secrets = _Secrets()

    def factory(profile, key, session):
        seen.update(profile)

        class _P:
            home = tmp_path

        return _P()

    engine.provider_factory = factory
    engine._provider(_Agent())
    assert seen["keep_alive_s"] == 45 and "idle_min" not in seen


# --- lazy start -------------------------------------------------------------------------------------------------------

def test_nothing_is_loaded_until_a_request_needs_it(tmp_path, monkeypatch):
    from tests.test_host import _host

    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    host = _host(tmp_path / "h")  # app start: host, runtime gateway on 127.0.0.1
    try:
        assert world.procs == [] and ls.get_manager().running() == []
        provider.list_models()  # filling the model list loads nothing either
        assert world.procs == []
        assert _say(provider) == f"hi from {INK}"  # the first chat loads it
        assert len(world.procs) == 1 and _srv().serves(INK)
        assert _say(provider) == f"hi from {INK}" and len(world.procs) == 1  # then it is reused
    finally:
        host.stop()
    assert world.procs[0].terminated  # app exit stops ours


def test_runtime_api_loads_on_first_request_and_counts_the_stream(tmp_path, monkeypatch):
    """The 8090 gateway (and Eche's 'use Waerhouse runtime' slot behind it) loads the model on the first request and
    holds it busy until the last streamed chunk has gone out."""
    from waerhouse.runtime.gateway import Gateway

    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    seen_busy = []

    class _Entry:
        alias, mmproj, size = INK, "", 1

    class _Up:
        def post(self, url, json=None, headers=None, stream=False, timeout=None):
            srv = _srv()

            class _R:
                status_code = 200

                def iter_lines(self, decode_unicode=False):
                    yield b'data: {"choices":[{"delta":{"content":"a"}}]}'
                    clock.advance(3600)  # a very long stream
                    seen_busy.append((srv.inflight, ls.get_manager().check_idle()))
                    yield b'data: {"choices":[{"delta":{"content":"b"}}]}'
                    yield b"data: [DONE]"

                def close(self):
                    pass

            return _R()

    class _Client:
        def models(self):
            return [_Entry()]

        def gpu_key(self, alias):
            return f"llamacpp:{alias}"

        def ensure(self, alias):
            return provider._ensure_server(alias)

        def http(self):
            return _Up()

    gateway = Gateway("127.0.0.1", 0, _Client())
    assert gateway.start()
    try:
        assert world.procs == []
        base = f"http://127.0.0.1:{gateway.port}"
        reply = requests.post(base + "/v1/chat/completions", timeout=5,
                              json={"model": INK, "messages": [{"role": "user", "content": "hi"}], "stream": True})
        assert reply.status_code == 200 and "b" in reply.text
        assert len(world.procs) == 1
        assert seen_busy == [(1, 0)]  # mid-stream: in use, and the idle check stops nothing
        srv = _srv()
        assert srv.running() and srv.inflight == 0
        ps = requests.get(base + "/api/ps", timeout=5).json()
        assert ps["models"][0]["name"] == INK and ps["models"][0]["expires_at"].endswith("Z")
        clock.advance(299)
        assert ls.get_manager().check_idle() == 0  # the timer started when the stream ended
        clock.advance(1)
        assert ls.get_manager().check_idle() == 1 and not srv.running()
        assert requests.get(base + "/api/ps", timeout=5).json() == {"models": []}
    finally:
        gateway.stop()


def test_runtime_client_passes_the_keep_alive_setting(monkeypatch):
    from waerhouse.runtime.api import RuntimeClient

    captured = {}

    class _Fake:
        def __init__(self, session, **kw):
            captured.update(kw)

        def _ensure_server(self, alias):
            return "srv"

    monkeypatch.setattr("waerhouse.providers.llamacpp.LlamaCppProvider", _Fake)
    monkeypatch.setattr("waerhouse.store.Store.list_providers", lambda self: [])
    client = RuntimeClient(settings={"llamacpp_keep_alive_s": 42, "runtime_port": 8090})
    assert client.ensure(INK) == "srv" and captured["keep_alive_s"] == 42


# --- idle unload ------------------------------------------------------------------------------------------------------

def test_idle_unload_after_keep_alive_with_a_fake_clock(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    _say(provider)
    srv = _srv()
    assert srv.keep_alive_s == 300 and srv.unloads_in() == 300
    clock.advance(299)
    assert ls.get_manager().check_idle() == 0 and srv.running()
    clock.advance(1)
    assert ls.get_manager().check_idle() == 1 and not srv.running() and world.procs[0].terminated
    assert "reason=idle 5 min" in "\n".join(LOG)
    assert _say(provider) == f"hi from {INK}" and len(world.procs) == 2  # the next request loads it again


def test_activity_restarts_the_timer(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    _say(provider)
    clock.advance(200)
    _say(provider)  # a second request 200 s later
    clock.advance(200)
    assert ls.get_manager().check_idle() == 0  # 400 s after load, 200 s after the last request
    clock.advance(100)
    assert ls.get_manager().check_idle() == 1


def test_never_unloaded_during_an_active_request(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    _say(provider)
    srv = _srv()
    with srv.use():
        clock.advance(10 * 3600)
        assert ls.get_manager().check_idle() == 0 and srv.running()
        assert srv.unloads_in() is None
    # the request just ended: a full keep_alive from now
    clock.advance(299)
    assert ls.get_manager().check_idle() == 0
    clock.advance(1)
    assert ls.get_manager().check_idle() == 1


def test_a_reply_in_progress_holds_the_server(tmp_path, monkeypatch):
    """provider.chat holds the server for the whole streamed reply."""
    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=60)
    seen = []
    real_stream = provider._chat_stream

    def stream(body, **kw):
        clock.advance(3600)
        seen.append((_srv().inflight, ls.get_manager().check_idle()))
        return real_stream(body, **kw)

    monkeypatch.setattr(provider, "_chat_stream", stream)
    assert _say(provider) == f"hi from {INK}"
    assert seen == [(1, 0)] and _srv().running()


def test_keep_alive_minus_one_keeps_it_loaded(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=-1)
    _say(provider)
    clock.advance(30 * 24 * 3600)
    assert ls.get_manager().check_idle() == 0 and _srv().running() and _srv().unloads_in() is None


def test_keep_alive_zero_unloads_when_the_request_ends(tmp_path, monkeypatch):
    _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=0)
    assert _say(provider) == f"hi from {INK}"  # the reply came back first
    assert not _srv().running() and world.procs[0].terminated
    assert "reason=keep_alive 0" in "\n".join(LOG)
    assert _say(provider) == f"hi from {INK}" and len(world.procs) == 2


def test_keep_alive_zero_waits_for_the_last_of_two_requests(tmp_path, monkeypatch):
    _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=0)
    srv = provider._ensure_server(INK)
    with srv.use():
        with srv.use():
            pass
        assert srv.running()  # the other request is still running
    assert not srv.running()


def test_a_changed_setting_applies_to_the_loaded_model(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    _say(provider)
    provider.keep_alive_s = -1  # the user picked Keep loaded
    _say(provider)
    clock.advance(3600)
    assert ls.get_manager().check_idle() == 0 and len(world.procs) == 1


def test_the_idle_check_waits_while_a_gpu_job_runs(tmp_path, monkeypatch, fresh):  # noqa: F811
    clock = _Clock(monkeypatch)
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=60)
    _say(provider)
    clock.advance(600)
    monkeypatch.setattr(fresh, "is_busy", lambda: True, raising=False)
    assert ls.get_manager().check_idle() == 0
    monkeypatch.setattr(fresh, "is_busy", lambda: False, raising=False)
    assert ls.get_manager().check_idle() == 1


# --- concurrency ------------------------------------------------------------------------------------------------------

def test_concurrent_first_requests_share_one_start(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    gate = threading.Event()
    real_get = _Session.get

    def slow_get(self, url, headers=None, timeout=None, **kw):
        if url.endswith("/health"):
            gate.wait(2)  # the model takes a while to load
        return real_get(self, url, headers=headers, timeout=timeout, **kw)

    monkeypatch.setattr(_Session, "get", slow_get)
    replies, errors = [], []

    def ask():
        try:
            replies.append(_say(provider))
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(5)
    assert errors == []
    assert replies == [f"hi from {INK}"] * 4  # every request went through after the load
    assert len(world.procs) == 1  # one start for all of them


def test_two_providers_never_start_two_servers_at_once(tmp_path, monkeypatch):
    """A room agent and the runtime API (different provider ids, same port) load one after the other."""
    world = _World()
    one, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    two, *_ = _setup(tmp_path / "b", monkeypatch, world, keep_alive_s=300, id="api")
    active = {"n": 0, "max": 0}
    lock = threading.Lock()
    real = ls.ManagedServer._wait_ready

    def wait_ready(self, *a, **kw):
        with lock:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
        time.sleep(0.1)
        try:
            return real(self, *a, **kw)
        finally:
            with lock:
                active["n"] -= 1

    monkeypatch.setattr(ls.ManagedServer, "_wait_ready", wait_ready)
    threads = [threading.Thread(target=_say, args=(p,)) for p in (one, two)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert active["max"] == 1
    assert len(ls.get_manager().running()) == 1  # the second start stopped the first: one model on the card


# --- model switch -----------------------------------------------------------------------------------------------------

def test_switching_models_unloads_the_old_one_first(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    assert _say(provider, INK) == f"hi from {INK}"
    order = []
    real_popen = world.popen

    def popen(args, **kw):
        order.append(("start", args[args.index("--alias") + 1], world.procs[0].terminated))
        return real_popen(args, **kw)

    monkeypatch.setattr(ls.subprocess, "Popen", popen)
    assert _say(provider, QWEN) == f"hi from {QWEN}"
    assert order == [("start", QWEN, True)]  # Inkling was stopped before Qwen started
    assert "reason=switching to Qwen3-32B-Q4_K_M" in "\n".join(LOG)
    assert len(ls.get_manager().running()) == 1 and _srv().serves(QWEN)


def test_a_switch_waits_for_the_running_request(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    _say(provider, INK)
    srv = _srv()
    release = threading.Event()
    holding = threading.Event()

    def busy():
        with srv.use():
            holding.set()
            release.wait(5)

    holder = threading.Thread(target=busy)
    holder.start()
    holding.wait(2)
    switched = []
    switcher = threading.Thread(target=lambda: switched.append(_say(provider, QWEN)))
    switcher.start()
    time.sleep(0.3)
    assert switched == [] and not world.procs[0].terminated  # Inkling is still answering
    release.set()
    holder.join(5)
    switcher.join(5)
    assert switched == [f"hi from {QWEN}"] and world.procs[0].terminated


# --- ownership and status ---------------------------------------------------------------------------------------------

def test_an_external_server_is_never_stopped(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    world = _World(external=INK)  # someone else's llama-server on 8081
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=0)
    assert _say(provider) == f"hi from {INK}"
    clock.advance(3600)
    assert world.procs == [] and ls.get_manager().check_idle() == 0 and ls.stop_all("test") == 0
    assert world.loaded == INK


def test_started_servers_go_in_a_kill_on_close_job(tmp_path, monkeypatch):
    world = _World()
    assigned = []

    class _Job:
        def assign(self, proc):
            assigned.append(proc)
            return True

    monkeypatch.setattr(ls, "_MANAGER", ls.ServerManager(job_factory=_Job))
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    _say(provider)
    assert assigned == world.procs


def test_status_line_says_loaded_or_not(tmp_path, monkeypatch):
    from waerhouse import status_probe

    clock = _Clock(monkeypatch)
    line, _tip = status_probe.summary({"runtime": {"port": 8090, "model": ""}, "llama": []})
    assert "runtime :8090 (no model loaded)" in line
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, keep_alive_s=300)
    _say(provider)
    rows = status_probe._managed()
    assert rows[0]["model"] == INK and rows[0]["port"] == 8081 and rows[0]["unloads_in_s"] == 300
    line, tip = status_probe.summary({"runtime": {"port": 8090, "model": INK}, "llama": rows})
    assert f"llama-server {INK} :8081 (unloads in 5m)" in line and "loaded on port 8081" in tip
    clock.advance(270)
    line, _ = status_probe.summary({"llama": status_probe._managed()})
    assert "(unloads in 30s)" in line
    with _srv().use():
        line, _ = status_probe.summary({"llama": status_probe._managed()})
        assert "(busy)" in line
    _srv().set_keep_alive(-1)
    line, _ = status_probe.summary({"llama": status_probe._managed()})
    assert "(kept loaded)" in line


def test_runtime_page_saves_the_keep_alive(qtbot):
    from waerhouse.ui.runtime_page import RuntimePage

    class _C:
        def get_settings(self):
            return {"llamacpp_keep_alive_s": -1}

    page = RuntimePage(_C())
    qtbot.addWidget(page)
    assert page.fields()["llamacpp_keep_alive_s"] == 300  # default before the settings arrive
    page._apply({"settings": {"llamacpp_keep_alive_s": -1}, "rows": []})
    assert page.fields()["llamacpp_keep_alive_s"] == -1 and page.keep_alive.currentText() == "Keep loaded"
    page._apply({"settings": {"llamacpp_keep_alive_s": 0}, "rows": []})
    assert page.fields()["llamacpp_keep_alive_s"] == 0
    page._apply({"settings": {"llamacpp_keep_alive_s": 120}, "rows": []})
    assert page.fields()["llamacpp_keep_alive_s"] == 120 and page.keep_alive.currentText() == "2 minutes"
