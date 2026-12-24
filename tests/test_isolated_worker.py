"""Generation runs in a child process that exits; its death never takes Waerhouse down."""

from __future__ import annotations

import json
import sys

import pytest

from waerhouse.gpu_errors import GpuFailure
from waerhouse.localgen import engine as eng
from waerhouse.localgen import worker


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(eng, "SETTLE_S", 0.0)
    monkeypatch.setattr(eng, "_settings", lambda: {})
    monkeypatch.delenv("WAERHOUSE_LOCAL_INPROC", raising=False)
    monkeypatch.setattr(eng, "IN_WORKER", False)  # worker.run() sets it for the rest of the session


def _engine():
    e = eng.LocalMediaEngine()
    e.ready = True
    return e


def _fake_child(monkeypatch, code: str):
    """Run `code` instead of the real worker module."""
    import subprocess

    orig = getattr(subprocess, "_orig_popen", subprocess.Popen)
    monkeypatch.setattr(subprocess, "_orig_popen", orig, raising=False)

    def popen(cmd, **kw):
        if "waerhouse.localgen.worker" not in " ".join(map(str, cmd)):
            return orig(cmd, **kw)  # taskkill and friends run for real
        return orig([sys.executable, "-c", code], **kw)

    monkeypatch.setattr(subprocess, "Popen", popen)


OK_CHILD = (
    "import sys, json\n"
    "req = json.loads(sys.stdin.read())\n"
    "open(req['out'], 'wb').write(b'PNGDATA')\n"
    "print('noise')\n"
    "print('WAERHOUSE-RESULT ' + json.dumps({'ok': True, 'mode': 'gpu', 'label': 'on the GPU', 'reason': 'x'}))\n"
)


def test_real_runs_use_a_child_process_and_return_its_bytes(monkeypatch):
    _fake_child(monkeypatch, OK_CHILD)
    e = _engine()
    assert e._isolated()
    assert e.generate_image("a flower") == b"PNGDATA"
    assert e.last_mode == "gpu"
    assert e._pipe is None  # nothing, and no torch, stays in this process


def test_injected_pipelines_and_the_worker_itself_stay_in_process(monkeypatch):
    e = _engine()
    e.image_factory = lambda *a, **k: None
    assert not e._isolated()
    e2 = _engine()
    monkeypatch.setattr(eng, "IN_WORKER", True)
    assert not e2._isolated()
    monkeypatch.setattr(eng, "IN_WORKER", False)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_isolate": False})
    assert not _engine()._isolated()


def test_a_child_that_dies_is_a_gpu_failure_not_a_crash(monkeypatch):
    _fake_child(monkeypatch, "import sys; sys.stdin.read(); sys.exit(3)")
    with pytest.raises(GpuFailure):
        _engine().generate_image("x")


def test_child_errors_come_back_as_the_right_exception(monkeypatch):
    missing = ("import sys, json; sys.stdin.read(); print('WAERHOUSE-RESULT ' + json.dumps("
               "{'ok': False, 'error_type': 'ModelMissing', 'repo': 'a/b', 'size_gb': 7}))")
    _fake_child(monkeypatch, missing)
    with pytest.raises(eng.ModelMissing):
        _engine().generate_image("x")
    oom = ("import sys, json; sys.stdin.read(); print('WAERHOUSE-RESULT ' + json.dumps("
           "{'ok': False, 'error_type': 'OutOfMemoryError', 'error': 'out of memory', 'oom': True}))")
    _fake_child(monkeypatch, oom)
    with pytest.raises(RuntimeError) as info:
        _engine().generate_image("x")
    assert eng.is_oom(info.value)


def test_cancel_kills_the_child(monkeypatch):
    from waerhouse.gpu_scheduler import SchedulerTimeout

    _fake_child(monkeypatch, "import sys, time; sys.stdin.read(); time.sleep(60)")

    class Sched:
        def is_cancelled(self):
            return True

        def set_phase(self, text):
            pass

    import waerhouse.gpu_scheduler as gs

    monkeypatch.setattr(gs, "get_scheduler", lambda: Sched())
    with pytest.raises(SchedulerTimeout):
        _engine().generate_image("x")


def test_worker_runs_the_engine_and_reports(monkeypatch, tmp_path):
    out = tmp_path / "o.bin"

    class Fake(eng.LocalMediaEngine):
        def generate_image(self, prompt, aspect="", *, allow_download=False, progress_cb=None):
            self.last_mode, self.last_mode_label, self.mode_reason = "offload", "with CPU offload", "r"
            return b"IMG"

    monkeypatch.setattr(eng, "LocalMediaEngine", Fake)
    result = worker.run({"kind": "image", "prompt": "p", "out": str(out)})
    assert result["ok"] and result["mode"] == "offload" and out.read_bytes() == b"IMG"

    class Boom(Fake):
        def generate_image(self, *a, **k):
            raise RuntimeError("HIP error: unspecified launch failure")

    monkeypatch.setattr(eng, "LocalMediaEngine", Boom)
    bad = worker.run({"kind": "image", "prompt": "p", "out": str(out)})
    assert not bad["ok"] and bad["gpu"] is True
    json.dumps(bad)


def test_gpu_log_readings_are_real_not_a_constant(monkeypatch):
    import logging

    from waerhouse.localgen import vram

    out = '"(PDH-CSV 4.0)","\\\\PC\\GPU Adapter Memory(luid_0x0_phys_0)\\Dedicated Usage","\\\\PC\\GPU Adapter Memory(luid_0x1_phys_0)\\Dedicated Usage"\n' \
          '"11/19/2026 14:22:01.123","3221225472","1073741824"\n'
    assert vram.parse_typeperf(out) == pytest.approx(3.0)
    assert vram.parse_typeperf("garbage") is None

    class Resp:
        def json(self):
            return {"models": [{"name": "qwen3-vl:4b", "size_vram": 3 * 1024 ** 3}, {"name": "x", "size_vram": 1024 ** 3}]}

    class Sess:
        def get(self, url, timeout=0):
            assert url.endswith("/api/ps")
            return Resp()

    vram.set_ollama(Sess(), "http://localhost:11434")
    total, parts = vram.ollama_vram()
    assert total == pytest.approx(4.0) and "qwen3-vl:4b=3.0" in parts
    monkeypatch.setattr(vram, "windows_dedicated_gb", lambda: 5.5)
    lines = []

    class H(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler = H()
    vram._setup()
    vram._LOG.addHandler(handler)
    vram._LOG.setLevel(logging.INFO)
    try:
        vram.log_vram("probe")
    finally:
        vram._LOG.removeHandler(handler)
    assert any("ollama_size_vram=4.0GB" in line and "gpu_dedicated_used=5.5GB" in line for line in lines)
    vram._OLLAMA.update({"session": None, "base": ""})


def test_two_second_settle_after_the_generation_process_exits():
    from pathlib import Path

    assert "SETTLE_S = 2.0" in Path(eng.__file__).read_text(encoding="utf-8")


def test_gpu_log_flags_a_model_that_is_partly_on_the_cpu():
    from waerhouse.localgen import vram

    class Resp:
        def json(self):
            return {"models": [
                {"name": "full", "size": 10 * 1024 ** 3, "size_vram": 10 * 1024 ** 3},
                {"name": "split", "size": 20 * 1024 ** 3, "size_vram": 15 * 1024 ** 3},
            ]}

    class Sess:
        def get(self, url, timeout=0):
            return Resp()

    vram.set_ollama(Sess(), "http://localhost:11434")
    total, parts = vram.ollama_vram()
    assert "full=10.0/10.0" in parts and "split=15.0/20.0 PARTLY-ON-CPU" in parts
    vram._OLLAMA.update({"session": None, "base": ""})
