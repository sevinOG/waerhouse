"""Managed llama-server: started on the first chat with the agent's model (like Ollama loading it), switched when
another model is asked for, stopped after the idle minutes, before media/Ollama jobs and on exit; an external server
is never touched. Popen and HTTP are mocked: nothing real is started or contacted."""

from __future__ import annotations

import json
import os
import time

import pytest
import requests

from tests.fakes import FakeResponse
from tests.test_llamacpp import INKLING_CMD, _chunk, _disk
from waerhouse.providers import llamacpp_server as ls
from waerhouse.providers.base import build_provider
from waerhouse.providers.llamacpp import LlamaCppProvider, LlamaCppWrongModel

EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


class _World:
    """One port 8081: a fake llama-server process (ours) or an external one."""

    def __init__(self, external=""):
        self.loaded = external  # alias served; "" = nothing listening
        self.key = ""
        self.procs = []
        self.posts = []
        self.fail_start = False

    def popen(self, args, **kw):
        proc = _Proc(self, args, kw)
        self.procs.append(proc)
        if not self.fail_start:
            self.loaded = args[args.index("--alias") + 1]
            self.key = args[args.index("--api-key") + 1]
        else:
            proc.code = 1
        return proc


class _Proc:
    _pid = 4000

    def __init__(self, world, args, kw):
        _Proc._pid += 1
        self.pid, self.world, self.args, self.kw, self.code, self.terminated = _Proc._pid, world, args, kw, None, False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated, self.code = True, 0
        self.world.loaded = ""

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.terminate()


class _Session:
    def __init__(self, world):
        self.world = world

    def get(self, url, headers=None, timeout=None, **kw):
        if not self.world.loaded:
            raise requests.ConnectTimeout("connect timed out")
        if self.world.key and (headers or {}).get("Authorization") != f"Bearer {self.world.key}":
            return FakeResponse(401, {"error": "unauthorized"})
        if url.endswith("/health"):
            return FakeResponse(200, {"status": "ok"})
        return FakeResponse(200, {"data": [{"id": self.world.loaded}]})

    def post(self, url, json=None, headers=None, timeout=None, stream=False, **kw):
        if not self.world.loaded:
            raise requests.ConnectionError("refused [WinError 10061]")
        self.world.posts.append({"model": self.world.loaded, "headers": dict(headers or {})})

        class _S:
            status_code, text = 200, ""

            def iter_lines(self, decode_unicode=True):
                yield _chunk(content="hi from " + self_loaded)
                yield "data: [DONE]"

            def close(self):
                pass

        self_loaded = self.world.loaded
        return _S()


class _Sched:
    def __init__(self):
        self.phases, self.vacated = [], 0

    def run(self, key, fn, **kw):
        return fn()

    def touch(self):
        pass

    def set_phase(self, text):
        self.phases.append(text)

    def restore_phase(self):
        self.phases.append("<restored>")

    def in_worker(self):
        return True

    def vacate_ollama(self):
        self.vacated += 1

    def is_busy(self):
        return False

    def __getattr__(self, name):
        return lambda *a, **k: None


LOG: list[str] = []


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(ls, "_MANAGER", None)
    LOG.clear()
    monkeypatch.setattr("waerhouse.worker_log.log",
                        lambda event, text="", **f: LOG.append(event + " " + " ".join(f"{k}={v}" for k, v in f.items())))
    monkeypatch.setattr(ls, "IDLE_CHECK_S", 0.05)
    fake = _Sched()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: fake)
    yield fake
    if ls._MANAGER is not None:
        ls._MANAGER._closed = True


def _setup(tmp_path, monkeypatch, world, **profile):
    models, launch = _disk(tmp_path)
    build = launch / "b12628-vulkan"
    build.mkdir()
    (build / EXE).write_bytes(b"exe")
    monkeypatch.setattr(ls.subprocess, "Popen", world.popen)
    prof = {"id": "lc", "kind": "llamacpp", "base_url": "http://127.0.0.1:8081/v1", "models_dir": str(models),
            "launch_dir": str(launch), **profile}
    return build_provider(prof, "", _Session(world)), models, launch


def _say(provider, model="atomic-inkling-2-mini"):
    return provider.chat([{"role": "user", "content": "hi"}], model=model).text


def test_newest_vulkan_server_and_model_launch_args(tmp_path):
    models, launch = _disk(tmp_path)
    for name in ("b9000-vulkan", "b12628-vulkan", "b13000"):
        (launch / name).mkdir()
        (launch / name / EXE).write_bytes(b"x")
    assert ls.find_server_exe(launch).endswith(os.path.join("b12628-vulkan", EXE))
    ink = ls.resolve_model("atomic-inkling-2-mini", models, launch)
    assert ink.gguf.endswith("Inkling-2-Mini-Instruct-AD-Q4_K.gguf")
    assert ink.mmproj.endswith("mmproj-Inkling-2-Mini-Instruct-F16.gguf") and ink.alias == "atomic-inkling-2-mini"
    big = ls.resolve_model("Qwen3-32B-Q4_K_M", models, launch)
    assert big.gguf.endswith("Qwen3-32B-Q4_K_M-00001-of-00002.gguf") and big.mmproj == "" and big.alias == "Qwen3-32B-Q4_K_M"
    assert ls.resolve_model("nope", models, launch) is None
    assert ls.find_server_exe(tmp_path / "missing") == ""


def test_first_chat_starts_the_server_with_its_model_and_a_private_key(tmp_path, monkeypatch, fresh):
    world = _World()
    provider, models, _launch = _setup(tmp_path, monkeypatch, world)
    assert _say(provider) == "hi from atomic-inkling-2-mini"
    [proc] = world.procs
    args = proc.args
    assert args[0].endswith(EXE)
    assert args[args.index("-m") + 1].endswith("Inkling-2-Mini-Instruct-AD-Q4_K.gguf")
    assert args[args.index("--mmproj") + 1].endswith("mmproj-Inkling-2-Mini-Instruct-F16.gguf")
    for flag, value in (("--alias", "atomic-inkling-2-mini"), ("--host", "127.0.0.1"), ("--port", "8081"),
                        ("-c", "16384"), ("-ngl", "99"), ("--parallel", "1")):  # -c is the Models tab's Context
        assert args[args.index(flag) + 1] == value
    key = args[args.index("--api-key") + 1]
    assert len(key) >= 24 and world.posts[0]["headers"]["Authorization"] == f"Bearer {key}"
    assert proc.kw["stdin"] is not None and proc.kw["stderr"] is not None
    assert "Loading model atomic-inkling-2-mini" in fresh.phases and fresh.vacated == 1
    log = "\n".join(LOG)
    assert "llama-server-start" in log and "llama-server-ready" in log and key not in log
    assert (tmp_path / "logs" / "llama-server.log").exists()
    # the second chat reuses it
    assert _say(provider) == "hi from atomic-inkling-2-mini" and len(world.procs) == 1


def test_a_copied_ollama_tag_reuses_the_server_already_running_the_alias(tmp_path, monkeypatch, fresh):
    world = _World()
    provider, models, _launch = _setup(tmp_path, monkeypatch, world)
    alias = "ollama-Qwen3.8-27B-Instruct-latest"
    tag = "orcarouter/Qwen3.8-27B-Instruct:latest"
    (models / f"{alias}.gguf").write_bytes(b"gguf")
    assert _say(provider, alias) == f"hi from {alias}"
    assert _say(provider, tag) == f"hi from {alias}"
    assert len(world.procs) == 1
    assert world.posts[-1]["model"] == alias


def test_another_model_restarts_only_our_server(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    _say(provider)
    assert _say(provider, "Qwen3-32B-Q4_K_M") == "hi from Qwen3-32B-Q4_K_M"
    first, second = world.procs
    assert first.terminated and not second.terminated
    log = "\n".join(LOG)
    assert "llama-server-stop" in log and "switching to Qwen3-32B-Q4_K_M" in log


def test_external_server_is_never_started_over_or_killed(tmp_path, monkeypatch):
    world = _World(external="some-other-model")
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    with pytest.raises(LlamaCppWrongModel) as info:
        _say(provider)
    assert "has some-other-model loaded, agent wants atomic-inkling-2-mini" in str(info.value)
    assert world.procs == [] and world.loaded == "some-other-model"
    assert ls.stop_all("test") == 0
    same = _World(external="atomic-inkling-2-mini")
    provider2, *_ = _setup(tmp_path / "b", monkeypatch, same)
    assert _say(provider2) == "hi from atomic-inkling-2-mini" and same.procs == []


def test_auto_start_off_or_remote_url_keeps_the_not_running_line(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, auto_start=False)
    with pytest.raises(Exception) as info:
        _say(provider)
    assert "isn't running" in str(info.value) and world.procs == []
    remote, *_ = _setup(tmp_path / "r", monkeypatch, world, base_url="http://10.0.0.5:8081/v1")
    with pytest.raises(Exception):
        _say(remote)
    assert world.procs == []


def test_a_server_that_dies_while_loading_is_a_clear_line(tmp_path, monkeypatch):
    world = _World()
    world.fail_start = True
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    with pytest.raises(ls.LlamaCppStartError) as info:
        _say(provider)
    assert str(info.value) == ("llama-server failed to start: it exited while loading atomic-inkling-2-mini (code 1), "
                               "see logs\\llama-server.log")
    from waerhouse.rooms import short_reason

    assert short_reason(info.value) == str(info.value)
    assert ls.get_manager().running() == []


def test_not_ready_in_time_stops_it(tmp_path, monkeypatch):
    world = _World()
    _setup(tmp_path, monkeypatch, world)
    srv = ls.ManagedServer("x")
    launch = ls.LaunchModel(gguf="m.gguf", mmproj="", alias="m")

    class Never:
        def get(self, *a, **k):
            raise requests.ConnectTimeout("no")

    with pytest.raises(ls.LlamaCppStartError, match="failed to start: m did not load within 0 s"):
        srv.start(launch, exe=str(tmp_path / EXE), base_url="http://127.0.0.1:8081/v1", session=Never(), timeout=0)
    assert world.procs[0].terminated and not srv.running()


def test_idle_minutes_stop_it_but_never_mid_request(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, idle_min=5)
    _say(provider)
    srv = ls.get_manager().server("lc")
    assert srv.idle_min == 5
    soon = time.monotonic() + 4 * 60
    assert ls.get_manager().check_idle(soon) == 0 and srv.running()
    with srv.use():
        assert ls.get_manager().check_idle(time.monotonic() + 3600) == 0
    assert ls.get_manager().check_idle(time.monotonic() + 5 * 60 + 1) == 1
    assert not srv.running() and world.procs[0].terminated
    log = "\n".join(LOG)
    assert "reason=idle 5 min" in log
    # the next prompt starts it again
    assert _say(provider) == "hi from atomic-inkling-2-mini" and len(world.procs) == 2


def test_idle_watcher_thread_stops_it(tmp_path, monkeypatch):
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world, idle_min=0.001)
    _say(provider)
    deadline = time.time() + 3
    while ls.get_manager().running() and time.time() < deadline:
        time.sleep(0.05)
    assert ls.get_manager().running() == [] and world.procs[0].terminated


def test_media_or_ollama_jobs_stop_our_server_first(tmp_path, monkeypatch):
    from waerhouse.gpu_scheduler import GpuScheduler

    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    _say(provider)
    sched = GpuScheduler()
    try:
        monkeypatch.setattr(sched, "_ps_detail", lambda: [])
        monkeypatch.setattr(sched, "_diffusers_loaded", lambda: False)
        monkeypatch.setattr(sched, "_free_vram", lambda: None)
        monkeypatch.setattr(sched, "_wait_vacated", lambda: None)
        sched._prepare("llamacpp:atomic-inkling-2-mini")
        assert ls.get_manager().running()  # a chat on it does not stop it
        sched._prepare("diffusers:image:sdxl")
        assert ls.get_manager().running() == [] and world.procs[0].terminated
        log = "\n".join(LOG)
        assert "reason=VRAM needed for" in log
        _say(provider)
        sched._prepare("ollama:qwen3:8b")
        assert ls.get_manager().running() == []
    finally:
        sched.close()


def test_app_exit_stops_only_ours(tmp_path, monkeypatch):
    from tests.test_host import _host

    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    _say(provider)
    host = _host(tmp_path / "h")
    host.stop()
    assert world.procs[0].terminated and ls.get_manager().running() == []


def test_host_saves_the_server_settings(tmp_path):
    from tests.test_host import _host
    from waerhouse.client import ClientError, HostClient

    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        row = next(p for p in client.list_providers() if p["kind"] == "llamacpp")
        assert {k: row[k] for k in ("server_path", "auto_start", "idle_min", "ctx", "parallel")} == {
            "server_path": "", "auto_start": True, "idle_min": 5, "ctx": 32768, "parallel": 1}
        row = client.update_provider(row["id"], idle_min=10, parallel=2, auto_start=False,
                                     server_path="C:\\llama\\llama-server.exe")
        assert (row["idle_min"], row["parallel"], row["auto_start"]) == (10, 2, False)
        assert row["models_dir"] == "" and row["ctx"] == 32768
        with pytest.raises(ClientError, match="parallel must be between 1 and 16"):
            client.update_provider(row["id"], parallel=0)
        prof = host.store.get_provider(row["id"])
        p = build_provider(prof, "", None)
        assert (p.idle_min, p.parallel, p.auto_start, p.server_path, p.ngl) == (10, 2, False,
                                                                                  "C:\\llama\\llama-server.exe", 99)
    finally:
        host.stop()


def test_providers_dialog_has_the_server_settings(qtbot):
    from tests.test_provider_new import _Client, _settle
    from waerhouse.ui.dialogs import ProvidersDialog

    client = _Client()
    client.rows.append({"id": "lc", "name": "llama.cpp", "kind": "llamacpp", "base_url": "http://127.0.0.1:8081/v1",
                        "default_model": "", "key_status": "not set", "models_dir": "", "server_path": "",
                        "auto_start": True, "idle_min": 5, "ctx": 32768, "parallel": 1})
    dialog = ProvidersDialog(client)
    qtbot.addWidget(dialog)
    _settle(qtbot, dialog)
    dialog.list.setCurrentRow(2)
    assert dialog.idle_min.value() == 5 and dialog.auto_start.isChecked() and dialog.parallel.value() == 1
    assert not dialog.idle_min.isHidden()
    dialog.idle_min.setValue(7)
    dialog.parallel.setValue(2)
    dialog._save()
    _settle(qtbot, dialog)
    pid, fields = client.updated[0]
    assert pid == "lc" and fields["idle_min"] == 7 and fields["parallel"] == 2 and fields["auto_start"] is True
    assert fields["ctx"] == 32768 and fields["server_path"] == ""
    dialog.list.setCurrentRow(0)
    assert dialog.idle_min.isHidden()
    dialog._touched = False
