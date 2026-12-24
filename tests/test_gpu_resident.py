"""gpu.resident.waerhouse.json: Waerhouse tells Eche what it holds on the GPU.

The contract is Eche's (sevinOG/eche a966ce4, core/runtime/residency.py and core/gpu_lock.py): one file per app beside
gpu.lock, {"app", "pid", "models": [{"alias", "bytes", "since"}], "updated"}, sort_keys JSON, atomic replace. A missing
file is known empty, a corrupt one is unknown, a dead pid is ignored. Nothing real is started; no GPU is used.

Set ECHE_SOURCE to an eche_source folder to also parse the written file with Eche's own reader."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

import pytest

from waerhouse import gpu_resident as gr
from waerhouse.providers import llamacpp_server as ls

GIB = 1024 ** 3


def _file(lock_env=None) -> Path:
    path = gr.resident_path()
    assert path is not None
    return path


def _read() -> dict:
    return json.loads(_file().read_text(encoding="utf-8"))


# ---- a tiny GGUF v3 header -----------------------------------------------------------------------------------------

def _gguf(path: Path, *, arch="llama", blocks=32, kv_heads=8, embd=4096, heads=32, pad=0) -> Path:
    def s(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    rows = [(f"general.architecture", 8, s(arch)),
            (f"{arch}.block_count", 4, struct.pack("<I", blocks)),
            (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", kv_heads)),
            (f"{arch}.embedding_length", 4, struct.pack("<I", embd)),
            (f"{arch}.attention.head_count", 4, struct.pack("<I", heads))]
    blob = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(rows))
    for key, kind, value in rows:
        blob += s(key) + struct.pack("<I", kind) + value
    path.write_bytes(blob + b"\0" * pad)
    return path


# ---- fake llama-server process -------------------------------------------------------------------------------------

class _Proc:
    def __init__(self):
        self.pid, self.code = 4242, None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 0

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.code = -9


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(ls, "_MANAGER", None)
    yield ls.get_manager()
    if ls._MANAGER is not None:
        ls._MANAGER._closed = True


def _spawn(srv: ls.ManagedServer, gguf: Path, body_extra=()) -> _Proc:
    proc = _Proc()
    launch = ls.LaunchModel(gguf=str(gguf), mmproj="", alias="atomic-inkling")
    body = ["-m", str(gguf), "--alias", "atomic-inkling", "-c", "8192", "-ngl", "99", *body_extra]
    srv._spawn(launch, "llama-server", body, "http://127.0.0.1:8081/v1", 5.0, lambda *a, **k: proc)
    return proc


# ---- format and lifecycle ------------------------------------------------------------------------------------------

def test_path_is_beside_the_eche_lock_with_the_app_name():
    lock = Path(os.environ["ECHE_GPU_LOCK"])
    assert gr.lock_file_path() == lock
    assert gr.resident_path() == lock.parent / "gpu.resident.waerhouse.json"


def test_empty_sync_writes_eches_exact_shape():
    assert gr.sync(force=True)
    text = _file().read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["app"] == "waerhouse" and data["pid"] == os.getpid() and data["models"] == []
    # Eche's four keys, plus the advisory gpu_share status (busy, last_active, share) Eche's reader ignores.
    assert sorted(set(data) - {"started"}) == ["app", "busy", "last_active", "models", "pid", "share", "updated"]
    assert data["busy"] == 0 and data["share"] == 1
    assert text == json.dumps(data, sort_keys=True)
    assert abs(data["updated"] - time.time()) < 60
    assert not [p for p in _file().parent.iterdir() if p.name.endswith(".tmp")]


def test_llama_server_start_lists_it_and_stop_clears_it(tmp_path, manager):
    gguf = _gguf(tmp_path / "m.gguf", pad=3 * 1024 * 1024)
    srv = manager.server("lc")
    proc = _spawn(srv, gguf, ("-ctk", "q8_0"))
    rows = _read()["models"]  # written at spawn, while it is still loading
    assert [r["alias"] for r in rows] == ["llamacpp:atomic-inkling"]
    assert rows[0]["bytes"] == srv.vram_bytes > os.path.getsize(gguf)
    assert rows[0]["since"] > 0 and _read()["pid"] == os.getpid()
    assert srv.stop("test")
    assert proc.code == 0 and _read()["models"] == []


def test_a_server_that_dies_on_its_own_drops_out_on_the_next_sync(tmp_path, manager):
    srv = manager.server("lc")
    proc = _spawn(srv, _gguf(tmp_path / "m.gguf"))
    assert _read()["models"]
    proc.code = 1  # crashed
    gr.sync()
    assert _read()["models"] == []


def test_a_media_job_on_the_queue_counts_as_the_whole_card():
    from waerhouse.gpu_scheduler import get_scheduler

    sched = get_scheduler()
    seen = {}

    def body():
        seen["rows"] = _read()["models"]
        return "ok"

    assert sched.run("diffusers:music:acestep", body, label="music", step="music", timeout=20) == "ok"
    assert [r["alias"] for r in seen["rows"]] == ["diffusers:music:acestep"]
    assert seen["rows"][0]["bytes"] == sched.budget.total
    deadline = time.time() + 5
    while _read()["models"] and time.time() < deadline:
        time.sleep(0.02)
    assert _read()["models"] == []


def test_an_ollama_job_is_not_listed_eche_counts_it_from_api_ps():
    from waerhouse.gpu_scheduler import get_scheduler

    seen = {}

    def body():
        seen["rows"] = _read()["models"]

    get_scheduler().run("ollama:qwen3:27b", body, label="chat", step="chat", timeout=20)
    assert seen["rows"] == []


def test_engine_pipeline_is_listed_until_unloaded_and_cpu_mode_is_not(monkeypatch):
    from waerhouse.localgen.engine import LocalMediaEngine

    eng = LocalMediaEngine.instance()
    eng._pipe, eng._pipe_key, eng._pipe_bytes, eng._pipe_mode, eng._pipe_since = object(), "diffusers:image:sdxl", 9 * GIB, "gpu", 5.0
    gr.sync()
    assert _read()["models"] == [{"alias": "diffusers:image:sdxl", "bytes": 9 * GIB, "since": 5.0}]
    eng._pipe_mode = "cpu"
    gr.sync()
    assert _read()["models"] == []
    eng._pipe_mode = "gpu"
    gr.sync()
    eng.unload()
    assert _read()["models"] == []


def test_offload_pipeline_without_a_size_is_the_whole_card_never_zero(monkeypatch):
    from waerhouse.localgen.engine import LocalMediaEngine

    monkeypatch.setattr(gr, "_torch_reserved", lambda: 0)
    eng = LocalMediaEngine.instance()
    eng._pipe, eng._pipe_key, eng._pipe_bytes, eng._pipe_mode = object(), "diffusers:video:wan", 0, "offload"
    gr.sync()
    assert _read()["models"][0]["bytes"] == gr._card_bytes() > 0
    eng.unload()


def test_clear_removes_only_a_file_naming_this_pid():
    gr.sync(force=True)
    assert gr.clear() and not _file().exists()
    _file().write_text(json.dumps({"app": "waerhouse", "pid": os.getpid() + 1, "models": [], "updated": 1.0}))
    assert not gr.clear() and _file().exists()


def test_lock_under_a_waerhouse_home_is_refused_and_nothing_is_written(monkeypatch, tmp_path):
    monkeypatch.setenv("ECHE_GPU_LOCK", str(tmp_path / "gpu.lock"))  # tmp_path is WAERHOUSE_HOME
    assert gr.lock_file_path() is None and gr.resident_path() is None
    assert gr.sync(force=True) is False
    assert not (tmp_path / "gpu.resident.waerhouse.json").exists()


def test_relative_override_falls_back_to_eches_default(monkeypatch, tmp_path):
    fake_home = tmp_path.parent / (tmp_path.name + "-home")
    monkeypatch.setenv("ECHE_GPU_LOCK", "gpu.lock")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("LOCALAPPDATA", str(fake_home / "AppData" / "Local"))
    want = (fake_home / "AppData" / "Local" / "EcheGpu" / "gpu.lock") if os.name == "nt" else (
        fake_home / ".local" / "share" / "eche-gpu" / "gpu.lock")
    assert gr.lock_file_path() == want


def test_a_write_failure_never_raises(monkeypatch):
    monkeypatch.setattr(gr, "_atomic_write_text", lambda *a: (_ for _ in ()).throw(PermissionError("denied")))
    assert gr.sync(force=True) is False


def test_disabled_writes_nothing(monkeypatch):
    monkeypatch.setenv("WAERHOUSE_NO_GPU_RESIDENT", "1")
    assert gr.sync(force=True) is False and not _file().exists()


def test_identical_state_is_not_rewritten():
    assert gr.sync(force=True)
    assert gr.sync() is False
    _file().unlink()
    assert gr.sync() is True  # the file went away: it is put back


def test_concurrent_syncs_leave_one_valid_file_and_no_temp(tmp_path, manager):
    _spawn(manager.server("lc"), _gguf(tmp_path / "m.gguf"))
    threads = [threading.Thread(target=gr.sync, kwargs={"force": True}) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [r["alias"] for r in _read()["models"]] == ["llamacpp:atomic-inkling"]
    assert not [p for p in _file().parent.iterdir() if p.name.endswith(".tmp")]


# ---- sizes ---------------------------------------------------------------------------------------------------------

def test_llama_bytes_counts_weights_kv_and_compute(tmp_path):
    gguf = _gguf(tmp_path / "m.gguf", blocks=32, kv_heads=8, embd=4096, heads=32)
    size = os.path.getsize(gguf)
    kv_f16 = int(2.0 * 32 * 8 * 128 * 8192 * 2.0)
    assert gr.llama_bytes(str(gguf), "", ["-c", "8192"]) == size + kv_f16 + gr.COMPUTE_ALLOWANCE
    kv_q8 = int(2.0 * 32 * 8 * 128 * 8192 * 34 / 32)
    assert gr.llama_bytes(str(gguf), "", ["-c", "8192", "-ctk", "q8_0"]) == size + kv_q8 + gr.COMPUTE_ALLOWANCE


def test_llama_bytes_unknown_file_is_the_whole_card(tmp_path):
    assert gr.llama_bytes(str(tmp_path / "missing.gguf"), "", ["-c", "8192"]) == gr._card_bytes()
    gguf = _gguf(tmp_path / "m.gguf")
    assert gr.llama_bytes(str(gguf), str(tmp_path / "missing-mmproj.gguf"), []) == gr._card_bytes()


def test_llama_bytes_header_without_counts_keeps_the_overhead(tmp_path):
    from waerhouse.gpu_budget import KV_OVERHEAD

    blob = tmp_path / "raw.gguf"
    blob.write_bytes(b"\0" * (1 << 20))
    assert gr.llama_bytes(str(blob), "", ["-c", "32768"]) == int((1 << 20) * KV_OVERHEAD) + gr.COMPUTE_ALLOWANCE


def test_llama_bytes_sums_every_split_part(tmp_path):
    first = _gguf(tmp_path / "Qwen-00001-of-00002.gguf")
    second = tmp_path / "Qwen-00002-of-00002.gguf"
    second.write_bytes(b"\0" * 4096)
    total = gr.llama_bytes(str(first), "", [])
    assert total >= os.path.getsize(first) + 4096 + gr.COMPUTE_ALLOWANCE
    second.unlink()
    assert gr.llama_bytes(str(first), "", []) == gr._card_bytes()


def test_log_lines_hold_no_api_key(tmp_path, manager, monkeypatch):
    lines = []
    monkeypatch.setattr("waerhouse.worker_log.log", lambda event, text="", **f: lines.append((event, text, f)))
    srv = manager.server("lc")
    _spawn(srv, _gguf(tmp_path / "m.gguf"))
    assert srv.api_key
    assert any(event == "gpu-resident" for event, _t, _f in lines)
    assert srv.api_key not in repr(lines)
    assert srv.api_key not in _file().read_text(encoding="utf-8")


# ---- Eche's own reader ---------------------------------------------------------------------------------------------

def _eche_residency():
    root = (os.environ.get("ECHE_SOURCE") or "").strip()
    path = Path(root) / "core" / "runtime" / "residency.py" if root else None
    if path is None or not path.is_file():
        pytest.skip("ECHE_SOURCE not set to an eche_source folder")
    if root not in sys.path:
        sys.path.append(root)  # Eche's residency imports core.gpu_lock lazily (per-process file names)
    spec = importlib.util.spec_from_file_location("_eche_residency_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_eches_reader_parses_the_file(tmp_path, manager):
    res = _eche_residency()
    gguf = _gguf(tmp_path / "m.gguf")
    srv = manager.server("lc")
    _spawn(srv, gguf)
    path = _file()
    view = res.read_resident_file(str(path), pid_alive=lambda pid: pid == os.getpid())
    assert not view.unknown
    assert [(m.alias, m.nbytes, m.started_here) for m in view.models] == [("llamacpp:atomic-inkling", srv.vram_bytes, False)]
    union = res.read_all_resident_files([str(path)], pid_alive=lambda pid: True)
    assert not union.unknown and res.resident_bytes(union) == [srv.vram_bytes]
    dead = res.read_all_resident_files([str(path)], pid_alive=lambda pid: False)
    assert not dead.unknown and dead.models == ()  # a dead Waerhouse pid holds nothing
    excluded = res.read_all_resident_files([str(path)], pid_alive=lambda pid: True, exclude_app="waerhouse")
    assert excluded.models == ()  # the app field is what Eche keys on
    srv.stop("test")
    empty = res.read_all_resident_files([str(path)], pid_alive=lambda pid: True)
    assert not empty.unknown and empty.models == ()
    gr.clear()
    missing = res.read_all_resident_files([str(path)], pid_alive=lambda pid: True)
    assert not missing.unknown and missing.models == ()  # a missing file is known empty in the union


def test_eches_writer_and_ours_produce_the_same_bytes(tmp_path):
    res = _eche_residency()

    class Row:
        def __init__(self, alias, nbytes, since):
            self.alias, self.nbytes, self.since = alias, nbytes, since

    theirs = tmp_path.parent / (tmp_path.name + "-theirs.json")
    res.write_resident_file(theirs, app="waerhouse", pid=1234, models=[Row("llamacpp:m", 5 * GIB, 7.5)], updated=9.0)
    ours = json.dumps(gr.payload([{"alias": "llamacpp:m", "bytes": 5 * GIB, "since": 7.5}], pid=1234, updated=9.0),
                      sort_keys=True)
    assert theirs.read_text(encoding="utf-8") == ours


def test_at_exit_removes_the_file_and_later_stops_do_not_put_it_back(tmp_path, manager):
    srv = manager.server("lc")
    _spawn(srv, _gguf(tmp_path / "m.gguf"))
    assert _file().exists()
    gr._at_exit()
    assert not _file().exists()
    srv.stop("app exit")  # the manager's own atexit runs after ours
    assert not _file().exists()
