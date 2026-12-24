"""The generation worker: no console window, always exits, and the next job waits for it.

Subprocess is mocked or runs a tiny stand-in script. No GPU, no real generation.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from waerhouse import winproc
from waerhouse.gpu_errors import GpuFailure
from waerhouse.localgen import engine as eng
from waerhouse.localgen import worker


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(eng, "SETTLE_S", 0.0)
    monkeypatch.setattr(eng, "_settings", lambda: {})
    monkeypatch.delenv("WAERHOUSE_LOCAL_INPROC", raising=False)
    monkeypatch.setattr(eng, "IN_WORKER", False)  # worker.run() sets it for the rest of the session
    monkeypatch.setattr(eng.LocalMediaEngine, "_worker", None)


def _engine():
    e = eng.LocalMediaEngine()
    e.ready = True
    return e


RESULT = "print('WAERHOUSE-RESULT ' + json.dumps({'ok': True, 'mode': 'gpu', 'label': 'on the GPU', 'reason': 'x'}), flush=True)\n"
HEAD = "import sys, json, time, subprocess\nreq = json.loads(sys.stdin.read())\nopen(req['out'], 'wb').write(b'PNGDATA')\n"


class Spy:
    """Replaces Popen: runs `code` instead of the worker and records how it was launched."""

    def __init__(self, monkeypatch, code):
        self.calls, self.procs, self.events = [], [], []
        orig = subprocess.Popen

        def popen(cmd, **kw):
            if "waerhouse.localgen.worker" not in " ".join(map(str, cmd)):
                return orig(cmd, **kw)  # taskkill, powershell ...: the real thing
            self.calls.append(dict(kw))
            self.events.append("popen")
            clean = {k: v for k, v in kw.items() if k not in {"creationflags", "startupinfo"}}
            proc = orig([sys.executable, "-c", code], **clean)
            self.procs.append(proc)
            return proc

        monkeypatch.setattr(subprocess, "Popen", popen)


# --- no console window -----------------------------------------------------------------------------


def test_hidden_kwargs_hide_the_console_on_windows(monkeypatch):
    class Info:
        dwFlags = 0
        wShowWindow = 5

    monkeypatch.setattr(subprocess, "STARTUPINFO", Info, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(subprocess, "STARTF_USESHOWWINDOW", 1, raising=False)
    monkeypatch.setattr(subprocess, "SW_HIDE", 0, raising=False)
    kw = winproc.hidden_kwargs(nt=True)
    assert kw["creationflags"] & 0x08000000
    assert kw["startupinfo"].dwFlags & 1 and kw["startupinfo"].wShowWindow == 0
    assert winproc.hidden_kwargs(nt=False) == {}


def test_the_worker_is_launched_hidden_with_piped_output_and_no_sampler(monkeypatch):
    marker = {"creationflags": 0x08000000, "startupinfo": "hidden"}
    monkeypatch.setattr(eng, "hidden_kwargs", lambda: dict(marker))
    spy = Spy(monkeypatch, HEAD + RESULT)
    assert _engine().generate_image("x") == b"PNGDATA"
    kw = spy.calls[0]
    assert kw["creationflags"] == 0x08000000 and kw["startupinfo"] == "hidden"
    assert kw["stdout"] == subprocess.PIPE and kw["stdin"] == subprocess.PIPE and kw["stderr"] is not None
    assert kw["env"]["WAERHOUSE_NO_GPU_SAMPLER"] == "1"  # no long-lived typeperf child to outlive the worker


@pytest.mark.parametrize("module,attr", [
    ("waerhouse.gpu_health", "recent_tdr"), ("waerhouse.localgen.hardware", "_run"),
    ("waerhouse.safety.frames", "_run"), ("waerhouse.localgen.install", "_stream"),
])
def test_other_console_programs_are_started_hidden_too(module, attr):
    import importlib
    import inspect

    assert "hidden_kwargs" in inspect.getsource(importlib.import_module(module))


# --- the worker always exits -------------------------------------------------------------------------------


def test_worker_exits_hard_after_its_result_is_written(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr("os._exit", lambda code: seen.append(code))
    print("WAERHOUSE-RESULT {}", end="")
    worker.hard_exit(3)
    assert seen == [3]


def test_the_real_worker_process_exits_with_its_code_and_a_result_line():
    # bad request only: nothing is generated
    proc = subprocess.run([sys.executable, "-m", "waerhouse.localgen.worker"], input="not json", capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 2 and "WAERHOUSE-RESULT " in proc.stdout


def test_a_worker_that_hangs_after_its_result_is_killed_and_the_result_kept(monkeypatch):
    monkeypatch.setattr(eng, "EXIT_GRACE_S", 0.6)
    spy = Spy(monkeypatch, HEAD + RESULT + "time.sleep(120)\n")
    t0 = time.time()
    assert _engine().generate_image("x") == b"PNGDATA"
    assert time.time() - t0 < 15
    assert spy.procs[0].poll() is not None  # dead, not left running
    assert eng.LocalMediaEngine._worker is None


def test_a_closed_worker_whose_pipe_is_held_open_does_not_hang_the_job(monkeypatch):
    monkeypatch.setattr(eng, "EOF_GRACE_S", 0.6)
    held = (
        HEAD
        + "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(6)'])\n"  # inherits our stdout
        + RESULT
    )
    spy = Spy(monkeypatch, held)
    t0 = time.time()
    assert _engine().generate_image("x") == b"PNGDATA"
    assert time.time() - t0 < 5.5
    assert spy.procs[0].poll() is not None


def test_stop_worker_kills_the_tree_closes_pipes_and_retries_once():
    class Pipe:
        closed = False

        def close(self):
            self.closed = True

    class Proc:
        pid = 1

        def __init__(self, dies_after):
            self.stdin, self.stdout = Pipe(), Pipe()
            self.kills, self.waits, self.dies_after = 0, 0, dies_after

        def poll(self):
            return 0 if self.kills >= self.dies_after else None

        def wait(self, timeout=None):
            self.waits += 1
            if self.kills < self.dies_after:
                raise subprocess.TimeoutExpired("x", timeout)

        def kill(self):
            self.kills += 1

    proc = Proc(dies_after=2)
    orig = eng._kill_tree
    try:
        eng._kill_tree = lambda p: p.kill()
        assert eng._stop_worker(proc) is True
        assert proc.kills == 2 and proc.stdin.closed and proc.stdout.closed
        stubborn = Proc(dies_after=99)
        assert eng._stop_worker(stubborn) is False
    finally:
        eng._kill_tree = orig


# --- the next job waits ------------------------------------------------------------------------------------------


class Leftover:
    pid = 77

    def __init__(self, stays):
        self.stays, self.killed, self.stdin, self.stdout = stays, 0, None, None

    def poll(self):
        return None if (self.stays or not self.killed) and not (self.killed and not self.stays) else 0

    def wait(self, timeout=None):
        if self.stays:
            raise subprocess.TimeoutExpired("x", timeout)

    def kill(self):
        self.killed += 1


def test_a_leftover_worker_is_stopped_before_the_next_job_starts(monkeypatch):
    spy = Spy(monkeypatch, HEAD + RESULT)
    old = Leftover(stays=False)
    monkeypatch.setattr(eng.LocalMediaEngine, "_worker", old)
    monkeypatch.setattr(eng, "_kill_tree", lambda p: (spy.events.append("kill-old"), p.kill()))
    assert _engine().generate_image("x") == b"PNGDATA"
    assert spy.events[:2] == ["kill-old", "popen"]


def test_a_worker_that_will_not_die_blocks_the_next_job(monkeypatch):
    spy = Spy(monkeypatch, HEAD + RESULT)
    monkeypatch.setattr(eng.LocalMediaEngine, "_worker", Leftover(stays=True))
    monkeypatch.setattr(eng, "_kill_tree", lambda p: p.kill())
    monkeypatch.setattr(eng, "KILL_WAIT_S", 0.05)
    with pytest.raises(GpuFailure):
        _engine().generate_image("x")
    assert not spy.calls  # nothing new was started next to it


def test_the_gpu_must_be_free_again_after_the_worker_exits(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_NO_VRAM_WAIT", raising=False)
    monkeypatch.setattr(eng, "_vram_gb", lambda: 0.0)  # the pre-start gate is tested in test_worker_diagnostics
    readings = iter([2.0, 9.0, 9.0, 2.4])
    monkeypatch.setattr(eng, "_dedicated_gb", lambda: next(readings))
    spy = Spy(monkeypatch, HEAD + RESULT)
    monkeypatch.setattr(eng, "log_vram", lambda text, **kw: spy.events.append(text))
    waits = []
    monkeypatch.setattr(eng, "_phase", lambda text: waits.append(text))
    monkeypatch.setattr(eng.time, "sleep", lambda s: None)
    assert _engine().generate_image("x") == b"PNGDATA"
    assert "Waiting for the GPU to be free" in waits  # held until the memory came back
    assert spy.events.index("worker exited") > spy.events.index("popen")


def test_gpu_free_wait_gives_up_after_its_limit(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_NO_VRAM_WAIT", raising=False)
    monkeypatch.setattr(eng, "_dedicated_gb", lambda: 20.0)
    monkeypatch.setattr(eng, "GPU_FREE_WAIT_S", 0.2)
    monkeypatch.setattr(eng, "_phase", lambda text: None)
    assert _engine()._confirm_gpu_free(2.0) is False
    assert _engine()._confirm_gpu_free(None) is True  # no reading, no wait
