"""Why a generation failed is logged and said; the GPU gate reads real free memory.

Mocks and stand-in child scripts only: no GPU, no real generation.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys

import pytest

from tests.test_media_backends import ADULT, Backend, _audit_rows, _setup
from tests.test_worker_lifecycle import HEAD, RESULT, Spy, _engine
from waerhouse import media_backends as mb
from waerhouse import worker_log
from waerhouse.gpu_errors import GpuFailure
from waerhouse.localgen import engine as eng
from waerhouse.localgen import worker
from waerhouse.safety.checker import AllowChecker

pytest_plugins = ["tests.test_worker_lifecycle"]  # its autouse fixture: fast settle, not in-worker


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def wlog(monkeypatch):
    handler = Capture()
    monkeypatch.setattr(worker_log, "_READY", True)
    monkeypatch.setattr(worker_log._LOG, "handlers", [handler])
    worker_log._LOG.setLevel(logging.INFO)
    return handler


def test_worker_log_redacts_and_truncates_and_never_raises(wlog):
    from waerhouse.safety.audit import _live_secrets

    _live_secrets.add("sk-live-secret")
    try:
        worker_log.log("worker-error", "boom sk-live-secret " + "x" * 9000, kind="video")
    finally:
        _live_secrets.discard("sk-live-secret")
    text = wlog.lines[0]
    assert "sk-live-secret" not in text and "kind=video" in text and len(text) < 4200
    worker_log.log("x", object())  # anything goes; nothing raises


def test_worker_result_carries_the_traceback(monkeypatch, tmp_path):
    class Boom(eng.LocalMediaEngine):
        def generate_video(self, *a, **k):
            raise RuntimeError("tensor size mismatch in the VAE")

    monkeypatch.setattr(eng, "LocalMediaEngine", Boom)
    result = worker.run({"kind": "video", "prompt": "p", "out": str(tmp_path / "o")})
    assert not result["ok"] and "Traceback" in result["trace"] and "tensor size mismatch" in result["trace"]
    json.dumps(result)


def test_a_worker_error_reaches_worker_log_with_its_traceback(monkeypatch, wlog):
    failing = (
        HEAD
        + "print('WAERHOUSE-RESULT ' + json.dumps({'ok': False, 'error_type': 'RuntimeError', "
        + "'error': 'tensor size mismatch', 'trace': 'Traceback (most recent call last):\\n  File x\\nRuntimeError: tensor size mismatch'}))\n"
    )
    Spy(monkeypatch, failing)
    with pytest.raises(RuntimeError, match="tensor size mismatch"):
        _engine().generate_video("x")
    joined = "\n".join(wlog.lines)
    assert "worker-error" in joined and "kind=video" in joined and "Traceback" in joined and "tensor size mismatch" in joined


def test_a_worker_that_dies_without_a_result_logs_its_stderr(monkeypatch, wlog):
    Spy(monkeypatch, "import sys\nsys.stdin.read()\nsys.stderr.write('HIP error: device lost\\n')\nsys.exit(3)\n")
    with pytest.raises(GpuFailure):
        _engine().generate_image("x")
    joined = "\n".join(wlog.lines)
    assert "worker-died" in joined and "HIP error: device lost" in joined and "exit=3" in joined


def test_the_audit_row_and_the_notice_say_what_failed_without_the_prompt():
    _setup()
    failure = RuntimeError("RuntimeError: Wan failed: tensor size mismatch for input: a red bicycle on a hill")
    local, imagine = Backend("unit-a", fail=failure), Backend("unit-b", fail=RuntimeError("HTTP 500 upstream"))
    info = {}
    with pytest.raises(Exception) as caught:
        mb.generate_with_fallback(
            [("local", local), ("imagine", imagine)], "a red bicycle on a hill", kind="video", adult=True,
            user_text="draw a red bicycle on a hill", checker=AllowChecker(), profile=ADULT, info=info,
        )
    rows = [r for r in _audit_rows() if r.get("event") == "media" and r.get("outcome") == "error"]
    local_row = next(r for r in rows if "tensor size mismatch" in r["error"])
    assert "RuntimeError" in local_row["error"] and "[prompt]" in local_row["error"]
    assert "red bicycle" not in json.dumps(rows[-2:])  # the prompt never goes into the audit line
    notice = mb.availability_notice(caught.value)
    assert "tensor size mismatch" in notice and "HTTP 500" in notice and "isn't available" not in notice
    fb = [r for r in _audit_rows() if r.get("event") == "media backend fallback" and r.get("backend") == "local"]
    assert "tensor size mismatch" in fb[-1]["detail"]


def test_a_fallback_line_in_chat_gives_the_real_reason():
    note = mb.fallback_note({
        "skipped": [("local", "error")], "backend": "imagine",
        "details": {"local": "RuntimeError: out of memory while loading the video model"},
    })
    assert "out of memory while loading the video model" in note and "Used Imagine (xAI) instead" in note
    assert "unknown reason" in mb._reason_text("error")  # no detail: still honest, points at the log


# --- real free VRAM -------------------------------------------------------------------------------------------


def test_a_stray_worker_is_killed_before_a_new_one_starts(monkeypatch):
    spy = Spy(monkeypatch, HEAD + RESULT)
    monkeypatch.setattr(eng, "find_stray_worker_pids", lambda: [4242])
    real_run = subprocess.run

    def run(cmd, *a, **k):
        if cmd and cmd[0] == "taskkill":
            spy.events.append("taskkill " + " ".join(cmd[1:]))
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "run", run)
    assert _engine().generate_image("x") == b"PNGDATA"
    assert spy.events[:2] == ["taskkill /F /T /PID 4242", "popen"]


def test_the_gate_waits_on_the_windows_counter_not_torch(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_NO_VRAM_WAIT", raising=False)
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    monkeypatch.setattr(eng, "VRAM_WAIT_S", 30.0)
    readings = iter([20.0, 20.0, 3.0])  # a hung worker holds 20 GB, then lets go
    monkeypatch.setattr(eng, "_dedicated_gb", lambda: next(readings))
    phases = []
    monkeypatch.setattr(eng, "_phase", lambda t: phases.append(t))
    monkeypatch.setattr(eng.time, "sleep", lambda s: None)
    free = _engine()._wait_real_free_vram({"vram_gb": 10})
    assert free == 21.0 and phases.count("Waiting for the GPU to be free") == 2


def test_the_gate_gives_up_with_a_log_line_not_a_crash(monkeypatch, wlog):
    monkeypatch.delenv("WAERHOUSE_NO_VRAM_WAIT", raising=False)
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    monkeypatch.setattr(eng, "VRAM_WAIT_S", 0.2)
    monkeypatch.setattr(eng, "_dedicated_gb", lambda: 20.0)
    monkeypatch.setattr(eng, "_phase", lambda t: None)
    assert _engine()._wait_real_free_vram({"vram_gb": 10}) == 4.0
    assert any("low-vram" in line and "20.0 GB" in line for line in wlog.lines)
    monkeypatch.setattr(eng, "_dedicated_gb", lambda: None)
    assert _engine()._wait_real_free_vram({"vram_gb": 10}) is None  # no counter: no gate


def test_the_real_reading_goes_to_the_worker_and_caps_torch(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_NO_VRAM_WAIT", raising=False)
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    monkeypatch.setattr(eng, "_dedicated_gb", lambda: 6.0)
    echo = "import sys, json\nreq = json.loads(sys.stdin.read())\nopen(req['out'], 'wb').write(json.dumps(req).encode())\n" + RESULT
    Spy(monkeypatch, echo)
    sent = json.loads(_engine().generate_image("x"))
    assert sent["real_free_gb"] == 18.0

    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def mem_get_info():
            return 23 * 1024 ** 3, 24 * 1024 ** 3  # torch says nearly everything is free

    class Torch:
        cuda = Cuda

    monkeypatch.setitem(sys.modules, "torch", Torch)
    monkeypatch.setattr(eng, "REAL_FREE_HINT", None)
    assert eng.free_vram_gb() == 23.0
    monkeypatch.setattr(eng, "REAL_FREE_HINT", 4.0)
    assert eng.free_vram_gb() == 4.0  # another process holds the rest


def test_the_worker_adopts_the_parents_reading(monkeypatch, tmp_path):
    class Fake(eng.LocalMediaEngine):
        def generate_image(self, *a, **k):
            return b"IMG"

    monkeypatch.setattr(eng, "LocalMediaEngine", Fake)
    monkeypatch.setattr(eng, "REAL_FREE_HINT", None)
    worker.run({"kind": "image", "prompt": "p", "out": str(tmp_path / "o"), "real_free_gb": 5.5})
    assert eng.REAL_FREE_HINT == 5.5
