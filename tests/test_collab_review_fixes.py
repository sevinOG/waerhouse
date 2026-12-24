"""Review fixes on top of the collaborative / concurrency build. Mocks only: no GPU, no real media, no network."""

from __future__ import annotations

import threading
import time

from waerhouse.gpu_scheduler import get_scheduler
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import RoomEngine, Run
from waerhouse.secrets import Secrets
from waerhouse.store import Store
from waerhouse.tools.approval import always_ask
from waerhouse.tools.registry import ToolResult
from waerhouse.safety.checker import AllowChecker

from tests.fakes import FakeResponse, FakeSession
from tests.test_resilience import _hold
from tests.test_rooms import Script, _agent, _engine, _names, _room
from tests.test_scheduler import _wait_until


def test_auto_approve_runs_scripts_and_programs_but_keeps_the_always_ask_list():
    # the user's call: with auto-approve on, scripts, programs, builds and tests run without a prompt
    for runs in ("dir", "echo hi", "git status", "python minesweeper.py", "pytest -q", "python -m pytest -q",
                 "python -m py_compile minesweeper.py", "python -c \"print(1)\"", "py -3 x.py",
                 "powershell -NoProfile -Command Get-Date", "pwsh -File build.ps1", ".\\x.ps1", "cmd /c dir",
                 "bash -c 'ls'", "node x.js", "npm test", "make", "cargo test", "copy a b",
                 "python x.py 2>&1 | findstr ok", "python x.py > nul", "start notepad"):
        assert always_ask("shell", {"command": runs}) == "", runs
    # deleting / overwriting, network, installs and model downloads still ask, also from inside inline code
    for asks, why in (
            ("del a.txt", "delete"), ("Remove-Item -Recurse swarm", "delete"), ("rm -rf build", "delete"),
            ("mv a b", "delete"), ("echo x > notes.txt", "delete"),
            ("python -c \"import shutil; shutil.rmtree('x')\"", "delete"),
            ("python -c \"import os; os.remove('a')\"", "delete"),
            ("powershell -Command \"Remove-Item x\"", "delete"), ("robocopy a b /MIR", "delete"),
            ("curl https://example.com", "network"), ("git push origin main", "network"), ("git pull", "network"),
            ("python -c \"import urllib.request\"", "network"), ("python -c \"import requests\"", "network"),
            ("python -m http.server", "network"), ("copy a \\\\server\\share\\", "network"),
            ("powershell -Command \"(New-Object Net.WebClient).DownloadFile('x','y')\"", "network"),
            ("pip install requests", "install"), ("python -m pip install x", "install"), ("npx something", "install"),
            ("ollama pull llama3", "install"), ("ollama push me/x", "install"), ("winget install x", "install"),
            ("powershell -enc AAAA", "encoded"), ("runas /user:admin x", "administrator"),
            ("schtasks /create /tn x", "system")):
        reason = always_ask("shell", {"command": asks})
        assert reason, asks
        word = {"delete": "delete", "network": "network", "install": "install", "encoded": "encoded",
                "administrator": "administrator", "system": "system"}[why]
        assert word in reason, (asks, reason)


def test_gpu_job_from_a_concurrent_tool_round_keeps_its_run_id(tmp_path, monkeypatch):
    """Tools of a round run on pool threads; their GPU jobs must still belong to the run (Stop, local queue)."""
    sched = get_scheduler()
    release, started = threading.Event(), threading.Event()
    holder, _out = _hold(sched, "diffusers:image:chroma", release, started)
    assert started.wait(2)

    def fake_execute(name, arguments, context):
        if name == "web_search":
            return ToolResult(text="hits", ran=True, status="ok")
        return sched.run("diffusers:image:chroma", lambda: ToolResult(text="mid", ran=True, status="ok"),
                         step="generate", agent="Ada")

    monkeypatch.setattr("waerhouse.rooms.execute", fake_execute)
    monkeypatch.setattr(RoomEngine, "_media_status", lambda self, agent, provider: {"image": {"provider": "local"}})
    from tests.test_rooms import _profile

    _profile(tmp_path)
    ada = _agent("ada", "Ada", kind="media", tool_media=True, tool_search=True, reply="always", toolsets_v=1)
    store, engine, _log = _engine(tmp_path, [
        Turn(text="", tool_calls=[ToolCall("1", "web_search", {"query": "q"}),
                                  ToolCall("2", "make_media", {"prompt": "a red bicycle", "kind": "image"})]),
        Turn(text="done"),
    ])
    room = _room(store, [ada], max_hops=1)
    run = Run(id="ctx-run", room_id="lab")
    t = threading.Thread(target=lambda: engine.run(room, run, "draw"), daemon=True)
    t.start()
    waiting = _wait_until(lambda: sched.snapshot()["waiting"])
    try:
        assert waiting and waiting[0].get("run_id") == "ctx-run"
        assert sched.cancel_run("ctx-run") >= 1  # so Stop can reach it
    finally:
        release.set()
        t.join(5)
        holder.join(5)


def test_collab_guard_lives_on_the_run_not_the_engine(tmp_path):
    ada = _agent("ada", "Ada", reply="always")
    store, engine, _log = _engine(tmp_path, [Turn(text="one"), Turn(text="two")])
    collab_room = _room(store, [ada], max_hops=2, default_reply="collab")
    run = Run(id="c", room_id="lab")
    engine.run(collab_room, run, "hi")
    assert run.collab is not None
    plain = Run(id="p", room_id="lab")
    engine.run(dict(collab_room, default_reply="first"), plain, "hi")
    assert plain.collab is None
    assert not hasattr(engine, "_collab")  # an overlapping run of another room can never see this guard


def test_a_cloud_agent_failing_early_does_not_hold_the_next_one(tmp_path):
    log = []
    script = Script([Turn(text="from bram")], log)

    def factory(profile, key, sess):
        if (profile or {}).get("id") == "bad":
            raise RuntimeError("no provider")
        return script

    store = Store(tmp_path)
    store.upsert_provider({"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1"})
    store.upsert_provider({"id": "bad", "kind": "xai", "base_url": "https://api.x.ai/v1"})
    engine = RoomEngine(store, Secrets(), provider_factory=factory, confirm=lambda _c: False,
                        checker=AllowChecker(), session=FakeSession(lambda *a: FakeResponse(200, {})),
                        publish=lambda _e: None)
    ada = _agent("ada", "Ada", reply="always", provider_id="bad")
    bram = _agent("bram", "Bram", reply="always")
    room = _room(store, [ada, bram], max_hops=1, default_reply="all")
    t0 = time.monotonic()
    engine.run(room, Run(id="r", room_id="lab"), "hi all")
    assert time.monotonic() - t0 < 5
    assert "Bram" in _names(store)


def test_patching_an_agent_keeps_its_auto_approve(tmp_path):
    from tests.test_host import _host
    from waerhouse.client import HostClient

    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Ada", auto_approve_tools=True)
        again = client.update_agent(agent["id"], name="Ada 2")
        assert again["auto_approve_tools"] is True
        off = client.update_agent(agent["id"], auto_approve_tools=False)
        assert off["auto_approve_tools"] is False
    finally:
        host.stop()
