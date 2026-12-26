"""The always-visible status bar: Waerhouse's llama-server, Ollama's loaded model, GPU queue, bridge requests waiting,
and outside processes (another llama-server, a wh_*.py debug script). Processes and HTTP are faked."""

from __future__ import annotations

from tests.fakes import FakeResponse, FakeSession
from waerhouse import bridge, status_probe

OWN = 2000
ROWS = [
    {"pid": 1000, "ppid": 1, "name": "pythonw.exe", "cmdline": r'"C:\W\.venv\Scripts\pythonw.exe" -m waerhouse'},
    {"pid": OWN, "ppid": 1000, "name": "pythonw.exe", "cmdline": r'"C:\W\.venv\Scripts\pythonw.exe" -m waerhouse'},
    {"pid": 2100, "ppid": OWN, "name": "llama-server.exe",
     "cmdline": r'C:\llama\llama-server.exe -m C:\models\Inkling.gguf --port 8081'},
    {"pid": 2200, "ppid": OWN, "name": "python.exe", "cmdline": "python -m waerhouse.localgen.worker"},
    {"pid": 3000, "ppid": 900, "name": "llama-server.exe",
     "cmdline": r'C:\Users\a\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe --model C:\x\blobs\sha --port 5555'},
    {"pid": 4000, "ppid": 901, "name": "llama-server.exe",
     "cmdline": r'"C:\llama\llama-server.exe" --model "D:\m\Qwen 3.gguf" --port 8090'},
    {"pid": 5428, "ppid": 22964, "name": "python.exe",
     "cmdline": r'C:\W\.venv\Scripts\python.exe -u C:\Temp\wh_audio_dbg.py 900'},
    {"pid": 6000, "ppid": 1, "name": "python.exe", "cmdline": r'python C:\other\train.py'},
    {"pid": 6100, "ppid": 1, "name": "python.exe", "cmdline": r'python -m waerhouse.bridge reply abc --stdin'},
    {"pid": 7000, "ppid": 1, "name": "explorer.exe", "cmdline": ""},
]


def test_classify_finds_outside_llama_servers_and_debug_scripts():
    out = status_probe.classify(ROWS, own_pid=OWN, managed_pids={2100})
    by_pid = {e["pid"]: e for e in out}
    assert set(by_pid) == {3000, 4000, 5428}  # not ours, not the launcher, not a plain python, not a bridge CLI call
    assert by_pid[3000]["owner"] == "Ollama"
    assert by_pid[4000]["owner"] == "outside" and by_pid[4000]["model"] == "Qwen 3.gguf" and by_pid[4000]["port"] == "8090"
    assert by_pid[5428]["label"] == "wh_audio_dbg.py (pid 5428)"


def test_a_child_llama_server_not_in_the_manager_still_counts_as_ours():
    out = status_probe.classify(ROWS, own_pid=OWN, managed_pids=set())
    row = next(e for e in out if e["pid"] == 2100)
    assert row["owner"] == "Waerhouse" and "Inkling.gguf :8081" in row["label"]


def test_snapshot_and_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(status_probe, "_managed", lambda: [{"model": "atomic-inkling-2-mini", "port": 8081, "pid": 2100}])
    monkeypatch.setattr(status_probe, "_gpu_used", lambda: 22.9)
    root = bridge.bridge_dir(tmp_path)
    bridge.write_atomic(root / "inbox" / "aaa111.json", {"id": "aaa111"})
    bridge.write_atomic(root / "inbox" / "bbb222.json", {"id": "bbb222"})
    bridge.write_atomic(root / "outbox" / "bbb222.json", {"content": "x"})  # replied: not waiting
    gib = 1024 ** 3
    session = FakeSession(lambda m, url, *a: FakeResponse(200, {"models": [
        {"name": "qwen3:8b", "size_vram": int(16.3 * gib), "size": int(16.3 * gib)}]}))
    snap = status_probe.snapshot(home=tmp_path, session=session, processes=ROWS, own_pid=OWN, use_cache=False)
    assert snap["llama"][0]["model"] == "atomic-inkling-2-mini"
    assert snap["ollama"] == [{"name": "qwen3:8b", "vram_gb": 16.3}]
    assert snap["bridge_waiting"] == 1 and snap["gpu_used_gb"] == 22.9
    assert session.calls[0][1].endswith("/api/ps")
    line, tip = status_probe.summary(snap)
    assert "llama-server atomic-inkling-2-mini :8081" in line and "Ollama qwen3:8b 16.3 GB" in line
    assert "bridge 1 waiting" in line and "wh_audio_dbg.py" in line and "VRAM" not in line  # VRAM moved to the Resources tab
    assert "(Ollama)" not in line and "Ollama" in tip  # Ollama's own runner is in the tooltip, not the line
    idle, _ = status_probe.summary({"gpu_used_gb": 2.4})
    assert idle.startswith("Idle") and "VRAM" not in idle


def test_summary_shows_gpu_jobs():
    line, tip = status_probe.summary({"queue": {"running": {"label": "video", "agent": "Qwen", "phase": "denoise"},
                                                "waiting": 2}})
    assert "GPU video +2 waiting" in line and "Qwen" in tip


def test_ollama_unreachable_is_just_empty(tmp_path):
    def boom(*a):
        raise OSError("refused")

    snap = status_probe.snapshot(home=tmp_path, session=FakeSession(boom), processes=[], own_pid=1, use_cache=False)
    assert snap["ollama"] == [] and snap["external"] == []


def test_real_process_list_does_not_raise():
    rows = status_probe.list_processes()
    assert isinstance(rows, list)


def test_status_endpoint_and_window_label(qtbot, tmp_path, monkeypatch):
    from tests.test_ui import _host, _window

    monkeypatch.setattr(status_probe, "list_processes", lambda: ROWS)
    monkeypatch.setattr(status_probe, "_gpu_used", lambda: None)
    status_probe._CACHE.update(at=0.0, value=None)
    host = _host(tmp_path)
    try:
        client, window = _window(qtbot, host)
        snap = client.status()
        assert {"llama", "ollama", "queue", "bridge_waiting", "external"} <= set(snap)
        label = window.status_label
        assert window._status_timer.isActive() and window._status_timer.interval() <= 5000
        # redesign: the process line is no longer shown as text; it is kept in the label's tooltip
        qtbot.waitUntil(lambda: "outside" in label.toolTip() or "Idle" in label.toolTip(), timeout=5000)
        assert label.text() == ""
        assert not label.isHidden()
        window.close()
    finally:
        host.stop()
        status_probe._CACHE.update(at=0.0, value=None)
