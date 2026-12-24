"""Taking turns on the GPU with Eche (waerhouse.gpu_share). Popen, HTTP, the clock and Eche are fakes: nothing real is
started, contacted or waited for, and no real GPU is read."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.test_llamacpp_server import LOG, _say, _setup, _World, fresh  # noqa: F401 (fixture)
from waerhouse import gpu_share
from waerhouse.providers import llamacpp_server as ls
from waerhouse.providers.base import ProviderError

GIB = 1024 ** 3
ECHE_PID = 515151
INK = "atomic-inkling-2-mini"


@pytest.fixture
def eche(monkeypatch):
    """A fake live Eche process, a fake sleep that moves a fake clock, and hooks to change Eche's state per poll."""
    state = {"alive": {ECHE_PID, os.getpid()}, "now": time.time(), "on_sleep": None, "sleeps": 0}

    def sleep(seconds):
        state["sleeps"] += 1
        state["now"] += max(float(seconds), 0.01)
        if state["on_sleep"] is not None:
            state["on_sleep"](state["sleeps"])

    gpu_share.install_test_hooks(clock=lambda: state["now"], pid_alive=lambda pid: int(pid) in state["alive"],
                                 sleep=sleep)
    return state


def _dir() -> Path:
    folder = gpu_share.share_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _eche_holds(models, *, busy=0, pid=ECHE_PID) -> Path:
    path = _dir() / f"gpu.resident.eche-{pid}.json"
    path.write_text(json.dumps({"app": "eche", "pid": pid, "updated": 1.0, "busy": busy, "last_active": 1.0,
                                "models": [{"alias": a, "bytes": int(b), "since": 1.0} for a, b in models]},
                               sort_keys=True), encoding="utf-8")
    return path


def _eche_asks(now: float, *, age=0.0, pid=ECHE_PID) -> Path:
    path = _dir() / f"gpu.yield.waerhouse.eche-{pid}.json"
    path.write_text(json.dumps({"v": 1, "target": "waerhouse", "from": "eche", "pid": pid, "model": "Inkling",
                                "need_bytes": 20 * GIB, "requested": now - age, "expires": now + 20, "id": "t"}),
                    encoding="utf-8")
    return path


def _servers(world) -> list:
    """llama-server starts only (the --help flag probe also goes through the fake Popen)."""
    return [proc for proc in world.procs if "--help" not in proc.args]


def _our_request() -> Path:
    return _dir() / f"gpu.yield.eche.waerhouse-{os.getpid()}.json"


# ---- the files -----------------------------------------------------------------------------------------------------

def test_holders_see_eche_and_skip_the_dead_ourselves_and_junk(eche):
    _eche_holds([("Inkling-2-Mini", 19.6 * GIB)], busy=1)
    (_dir() / "gpu.resident.waerhouse.json").write_text(json.dumps(
        {"app": "waerhouse", "pid": os.getpid(), "models": [{"alias": "x", "bytes": GIB}], "updated": 1.0}))
    (_dir() / "gpu.resident.eche-1.json.123.tmp").write_text("{")
    holders = gpu_share.read_holders()
    assert not holders.unknown
    assert [(r.app, r.busy, r.models) for r in holders.rows] == [("eche", 1, ("Inkling-2-Mini",))]
    gpu_share.install_test_hooks(same_process=lambda pid, started: started is None)
    stale = _eche_holds([("old", 19 * GIB)], pid=ECHE_PID)
    body = json.loads(stale.read_text())
    body["started"] = 1.0  # a crashed Eche whose pid now belongs to someone else
    stale.write_text(json.dumps(body))
    assert gpu_share.read_holders().rows == []
    eche["alive"].discard(ECHE_PID)
    assert gpu_share.read_holders().rows == []
    (_dir() / "gpu.resident.eche-2.json").write_text("{broken")
    assert gpu_share.read_holders().unknown is True


def test_requests_round_trip_and_void_ones_go(eche):
    path = gpu_share.post_request("eche", need_bytes=18 * GIB, model="Qwen")
    body = json.loads(path.read_text())
    assert (body["target"], body["from"], body["pid"]) == ("eche", "waerhouse", os.getpid())
    assert gpu_share.pending_requests() == []  # addressed to Eche, not to us
    gpu_share.withdraw_all()
    assert not path.exists()
    stale = _eche_asks(eche["now"] - 100)
    assert gpu_share.pending_requests() == [] and not stale.exists()
    dead = _eche_asks(eche["now"])
    eche["alive"].discard(ECHE_PID)
    assert gpu_share.pending_requests() == [] and not dead.exists()


def test_should_yield_rules(eche):
    _eche_asks(eche["now"])
    req = gpu_share.pending_requests()
    gpu_share.note_loaded()
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is None  # minimum residency
    eche["now"] += gpu_share.min_residency_s() + 1
    gpu_share.note_activity()
    req[0].requested = eche["now"]
    assert gpu_share.should_yield(inflight=2, resident=True, requests=req) is None  # never mid-request
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is None  # grace
    eche["now"] += gpu_share.grace_s() + 1
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is req[0]
    gpu_share.note_activity()
    req[0].requested = eche["now"] - gpu_share.fair_wait_s() - 1  # Eche has waited its turn
    assert gpu_share.should_yield(inflight=0, resident=True, requests=req) is req[0]


# ---- Waerhouse asks Eche, waits, then loads ------------------------------------------------------------------------

def test_a_load_asks_eche_to_unload_and_waits_until_it_did(tmp_path, monkeypatch, fresh, eche):  # noqa: F811
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    holder = _eche_holds([("Inkling-2-Mini", 23 * GIB)], busy=1)
    seen = {"asked": False}

    def eche_finishes(count):
        if _our_request().exists():
            seen["asked"] = True
        if count == 2:
            holder.write_text(json.dumps({"app": "eche", "pid": ECHE_PID, "updated": 2.0, "models": []}))
            assert _servers(world) == []  # nothing was started while Eche still held the room

    eche["on_sleep"] = eche_finishes
    assert _say(provider) == f"hi from {INK}"
    assert seen["asked"] is True
    assert len(_servers(world)) == 1
    assert not _our_request().exists()  # withdrawn once our server was in our resident file
    assert any("Eche" in phase for phase in fresh.phases)
    assert "gpu-share-ask" in "\n".join(LOG)


def test_eche_staying_busy_fails_clearly_and_starts_nothing(tmp_path, monkeypatch, fresh, eche):  # noqa: F811
    monkeypatch.setenv("WAERHOUSE_GPU_SHARE_WAIT_S", "3")
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    _eche_holds([("Inkling-2-Mini", 23 * GIB)], busy=1)
    with pytest.raises(ProviderError) as caught:
        _say(provider)
    assert "Eche is still using the GPU" in str(caught.value)
    assert _servers(world) == []
    assert not _our_request().exists()
    assert any("Waiting for Eche to finish" in phase for phase in fresh.phases)


@pytest.mark.parametrize("case", ["no-file", "corrupt", "off", "fits"])
def test_no_information_or_room_loads_as_before(tmp_path, monkeypatch, fresh, eche, case):  # noqa: F811
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    if case == "corrupt":
        (_dir() / "gpu.resident.eche-9.json").write_text("{not json")
    if case == "off":
        monkeypatch.setenv("WAERHOUSE_GPU_SHARE", "off")
        _eche_holds([("Inkling-2-Mini", 23 * GIB)])
    if case == "fits":
        _eche_holds([("small", 1 * GIB)])
    assert _say(provider) == f"hi from {INK}"
    assert len(_servers(world)) == 1 and eche["sleeps"] == 0
    assert not _our_request().exists()


def test_between_requests_waerhouse_yields_and_lets_eche_load_first(tmp_path, monkeypatch, fresh, eche):  # noqa: F811
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    assert _say(provider) == f"hi from {INK}"
    assert len(_servers(world)) == 1
    eche["now"] += 3600  # long loaded, long idle
    request = _eche_asks(eche["now"], age=60)

    def eche_loads_then_is_done(count):
        if count == 2:
            request.unlink()  # Eche loaded, answered, and dropped its request; its model is gone again

    eche["on_sleep"] = eche_loads_then_is_done
    assert _say(provider) == f"hi from {INK}"
    assert "reason=yield to eche" in "\n".join(LOG)
    assert _servers(world)[0].terminated and len(_servers(world)) == 2  # unloaded, waited for the hand-off, loaded again
    assert eche["sleeps"] >= 2
    assert any("Letting Eche load" in phase for phase in fresh.phases)


def test_a_fresh_request_does_not_interrupt_back_to_back_requests(tmp_path, monkeypatch, fresh, eche):  # noqa: F811
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    _say(provider)
    eche["now"] += 3600
    gpu_share.note_activity()  # the previous reply just ended
    _eche_asks(eche["now"], age=0)
    _say(provider)
    assert len(_servers(world)) == 1 and "yield to eche" not in "\n".join(LOG)


# ---- the watcher: yields only idle servers we started --------------------------------------------------------------

def test_watcher_yields_only_when_idle(tmp_path, monkeypatch, fresh, eche):  # noqa: F811
    world = _World()
    provider, *_ = _setup(tmp_path, monkeypatch, world)
    _say(provider)
    manager = ls.get_manager()
    srv = manager.server("lc")
    eche["now"] += 3600
    _eche_asks(eche["now"], age=0)
    kwargs = dict(release=manager.yield_idle, inflight=manager.share_inflight, resident=manager.share_resident,
                  publish=ls._sync_resident_file)
    with srv.use():
        gpu_share.watch_once(**kwargs)
        assert srv.running()  # a request is streaming
    eche["now"] += 3600
    held = threading.Event()
    done = threading.Event()

    def loading():
        with manager.start_lock:
            held.set()
            done.wait(5)

    thread = threading.Thread(target=loading)
    thread.start()
    held.wait(5)
    try:
        gpu_share.watch_once(**kwargs)
        assert srv.running()  # a model is loading
    finally:
        done.set()
        thread.join(5)
    _eche_asks(eche["now"], age=0)
    gpu_share.watch_once(**kwargs)
    assert not srv.running() and _servers(world)[0].terminated
    assert gpu_share.handoff_pending() == "eche"
    ours = json.loads((_dir() / "gpu.resident.waerhouse.json").read_text())
    assert ours["models"] == [] and ours["busy"] == 0


# ---- what the user sees --------------------------------------------------------------------------------------------

def test_status_bar_and_eche_tab_say_who_holds_the_gpu(eche):
    from waerhouse import status_probe

    _eche_holds([("Inkling-2-Mini", 19.6 * GIB)], busy=1)
    assert gpu_share.others_line() == "Eche · Inkling-2-Mini 19.6 GB (busy)"
    assert gpu_share.holder_line(own_rows=[]) == "GPU: Eche · Inkling-2-Mini 19.6 GB (busy)"
    line, tip = status_probe.summary({"gpu_share": {"others": gpu_share.others_line(),
                                                    "waiting": "Waiting for Eche to finish so it can free the GPU…"}})
    assert "GPU also: Eche · Inkling-2-Mini 19.6 GB (busy)" in line
    assert "Waiting for Eche to finish" in line
    eche["alive"].discard(ECHE_PID)
    assert gpu_share.holder_line(own_rows=[{"alias": "llamacpp:Qwen3.8-27B", "bytes": 18 * GIB}]) == \
        "GPU: Waerhouse · Qwen3.8-27B 18.0 GB"
    assert gpu_share.holder_line(own_rows=[]) == "GPU: free"
    assert status_probe.summary({})[0].startswith("Idle")


def test_eche_tab_shows_the_gpu_holder(qtbot=None):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from waerhouse.ui.eche_panel import EchePanel

    app = QApplication.instance() or QApplication([])
    _eche_holds([("Inkling-2-Mini", 19.6 * GIB)])
    gpu_share.install_test_hooks(pid_alive=lambda pid: True)
    panel = EchePanel()
    try:
        panel._refresh_gpu_holder()
        assert panel.gpu_holder_label.text() == "GPU: Eche · Inkling-2-Mini 19.6 GB"
    finally:
        panel.deleteLater()
        app.processEvents()


# ---- Eche's own copy reads our files (ECHE_SOURCE=<eche_source>) -----------------------------------------------------

def test_eches_copy_reads_our_request_and_we_read_its(eche, tmp_path):
    root = (os.environ.get("ECHE_SOURCE") or "").strip()
    if not root or not (Path(root) / "core" / "gpu_share.py").is_file():
        pytest.skip("ECHE_SOURCE not set to an eche_source folder with core/gpu_share.py")
    gpu_share.install_test_hooks(clock=time.time)
    gpu_share.post_request("eche", need_bytes=18 * GIB, model="Qwen3.8-27B")
    script = (
        "import json, os, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from core import gpu_share\n"
        "gpu_share.install_test_hooks(pid_alive=lambda pid: True)\n"
        "reqs = gpu_share.pending_requests('eche')\n"
        "print(json.dumps([[r.sender, r.pid, r.model, r.need_bytes] for r in reqs]))\n"
        "gpu_share.post_request('waerhouse', need_bytes=5, model='Inkling')\n"
    )
    env = dict(os.environ, ECHE_GPU_LOCK=str(gpu_share.share_dir() / "gpu.lock"))
    out = subprocess.run([sys.executable, "-c", script, root], capture_output=True, text=True, timeout=60, env=env,
                         cwd=root)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [["waerhouse", os.getpid(), "Qwen3.8-27B", 18 * GIB]]
    gpu_share.install_test_hooks(pid_alive=lambda pid: True)
    theirs = [r for r in gpu_share.pending_requests() if r.sender == "eche"]
    assert theirs and theirs[0].model == "Inkling"
