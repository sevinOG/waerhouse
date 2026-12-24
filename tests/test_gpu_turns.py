"""GPU turn-taking, load modes, and queue phases. Mocks only: no GPU, Ollama, or weights."""

from __future__ import annotations

import pytest

import waerhouse.localgen.engine as eng
from waerhouse.gpu_scheduler import GpuScheduler, friendly_model


class _Pipe:
    def __init__(self):
        self.calls = []
        self.safety_checker = None
        self.requires_safety_checker = False

        class Vae:
            def enable_slicing(s):
                self.calls.append("vae-slicing")

            def enable_tiling(s):
                self.calls.append("vae-tiling")

        self.vae = Vae()

    def to(self, device):
        self.calls.append(f"to:{device}")

    def enable_model_cpu_offload(self):
        self.calls.append("offload")

    def enable_attention_slicing(self):
        self.calls.append("attn-slicing")

    def __call__(self, **kwargs):
        raise RuntimeError("stub")


@pytest.fixture
def settings(monkeypatch):
    # pinned off so the tests do not depend on whether torch here is a ROCm build
    box = {"local_gpu_safe_mode": False, "local_video_preset": "wan-1.3b"}
    monkeypatch.setattr(eng, "_settings", lambda: dict(box))
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    return box


def test_default_is_fully_on_the_gpu_when_it_fits(settings):
    settings["local_gpu_safe_mode"] = False
    preset = {"vram_gb": 20.0, "kind": "video"}
    assert eng.choose_mode(preset, 24.0)[0] == "gpu"
    pipe = _Pipe()
    eng._apply_memory(pipe, {"kind": "image"}, "gpu")
    assert pipe.calls == ["to:cuda"]


def test_offload_only_when_it_does_not_fit_or_is_forced_or_always(settings):
    preset = {"vram_gb": 20.0, "kind": "video"}
    mode, why = eng.choose_mode(preset, 11.5)
    assert mode == "offload" and "11.5 GB" in why and "20 GB" in why and "kept for the desktop" in why
    assert eng.choose_mode(preset, 24.0, force_offload=True)[0] == "offload"
    settings["local_cpu_offload"] = True
    assert eng.choose_mode(preset, 24.0)[0] == "offload"
    settings["local_cpu_offload"] = False
    assert eng.choose_mode({"vram_gb": 60, "always_offload": True}, 80.0)[0] == "offload"
    assert eng.choose_mode(preset, None)[0] == "cpu"


def test_offload_adds_slicing_and_wan_tiling(settings):
    pipe = _Pipe()
    eng._apply_memory(pipe, {"kind": "video"}, "offload")
    assert pipe.calls == ["offload", "attn-slicing", "vae-slicing", "vae-tiling"]
    # an image model sitting on the GPU in normal mode gets no slicing or tiling at all
    settings["local_gpu_safe_mode"] = False
    pipe = _Pipe()
    eng._apply_memory(pipe, {"kind": "image"}, "gpu")
    assert pipe.calls == ["to:cuda"]
    # Wan always gets VAE slicing and tiling, even fully on the GPU
    pipe = _Pipe()
    eng._apply_memory(pipe, {"kind": "video"}, "gpu")
    assert pipe.calls == ["to:cuda", "vae-slicing", "vae-tiling"]


def test_engine_loads_on_gpu_then_retries_with_offload_on_oom(settings, monkeypatch):
    phases, pipes = [], []

    class OOM(RuntimeError):
        pass

    OOM.__name__ = "OutOfMemoryError"

    class Out:
        images = None
        frames = [[b"x"]]

    def make(preset, device, dtype):
        pipe = _Pipe()
        pipes.append(pipe)

        def run(**kwargs):
            if "to:cuda" in pipe.calls:
                raise OOM("HIP out of memory")
            return b"MP4DATA"

        pipe.__class__ = type("P", (_Pipe,), {"__call__": lambda self, **k: run(**k)})
        return pipe

    monkeypatch.setattr(eng, "free_vram_gb", lambda: 23.0)
    monkeypatch.setattr(eng, "_phase", lambda text: phases.append(text))
    engine = eng.LocalMediaEngine()
    engine.ready = True
    engine.video_factory = make
    data = engine.generate_video("a boat", seconds=2)
    assert data == b"MP4DATA"
    assert len(pipes) == 2
    assert "to:cuda" in pipes[0].calls and "offload" not in pipes[0].calls
    assert "offload" in pipes[1].calls and "to:cuda" not in pipes[1].calls
    joined = " | ".join(phases)
    assert "Loading Wan fully on the GPU" in joined
    assert "retry" in joined.lower() or "CPU offload" in joined
    assert "with CPU offload" in joined
    assert engine.last_mode == "offload"


def test_non_oom_errors_are_not_retried(settings, monkeypatch):
    calls = []
    monkeypatch.setattr(eng, "free_vram_gb", lambda: 23.0)
    monkeypatch.setattr(eng, "_phase", lambda text: None)

    def make(preset, device, dtype):
        calls.append(1)
        return _Pipe()

    engine = eng.LocalMediaEngine()
    engine.ready = True
    engine.image_factory = make
    with pytest.raises(RuntimeError):
        engine.generate_image("a flower")
    assert len(calls) == 1


def test_not_enough_free_vram_loads_with_offload_and_says_so(settings, monkeypatch):
    phases = []
    monkeypatch.setattr(eng, "free_vram_gb", lambda: 6.0)
    monkeypatch.setattr(eng, "_phase", lambda text: phases.append(text))
    engine = eng.LocalMediaEngine()
    engine.ready = True
    pipes = []
    engine.image_factory = lambda p, d, t: pipes.append(_Pipe()) or pipes[-1]
    with pytest.raises(RuntimeError):
        engine.generate_image("a flower")
    assert "offload" in pipes[0].calls and "to:cuda" not in pipes[0].calls
    assert any("Loading SDXL with CPU offload" in p for p in phases)
    assert "6.0 GB VRAM free" in engine.mode_reason


# --- scheduler ---------------------------------------------------------------------------------


def _scheduler(loaded):
    sched = GpuScheduler()
    log = []
    sched.ps_models = lambda: list(loaded)
    sched.on_unload = lambda key: (log.append(("unload", key)), loaded.clear() if key.startswith("ollama:") else None)
    sched.on_verify = lambda key: not loaded
    sched.vram_free = lambda: 20 << 30
    return sched, log


def test_diffusers_waits_for_every_loaded_ollama_model_to_leave_and_shows_each_step():
    loaded = ["qwen3.5:27b", "qwen3-vl:4b-instruct"]
    sched, log = _scheduler(loaded)
    unloads = []
    sched.on_unload = lambda key: (unloads.append(key), loaded.remove(key.split(":", 1)[1]))
    sched.on_verify = lambda key: key.split(":", 1)[1] not in loaded
    seen = []
    try:
        def work():
            seen.append((list(loaded), sched.snapshot()["running"]["phase"]))
            return "pic"

        assert sched.run("diffusers:video:Wan-AI/Wan2.1-T2V-1.3B-Diffusers", work, step="generate", label="video") == "pic"
        assert unloads == ["ollama:qwen3.5:27b", "ollama:qwen3-vl:4b-instruct"]
        assert seen[0][0] == []  # nothing else was resident when diffusers ran
        assert seen[0][1] == "Generating video"
    finally:
        sched.close()


def test_phases_are_published_in_order():
    loaded = ["qwen3.5:27b"]
    sched, _log = _scheduler(loaded)
    sched.on_unload = lambda key: loaded.clear()
    phases = []
    sched.set_publisher(lambda ev: (ev.get("queue") or {}).get("running") and phases.append(ev["queue"]["running"].get("phase")))
    try:
        sched.run("diffusers:video:Wan-AI/Wan2.1-T2V-1.3B-Diffusers", lambda: 1, step="generate", label="video")
    finally:
        sched.close()
    ordered = [p for p in phases if p]
    assert ordered.index("Unloading qwen3.5 27b") < ordered.index("Loading Wan") < ordered.index("Generating video")


def test_check_runs_after_the_pipeline_is_unloaded_and_agent_reloads_later():
    loaded = []
    sched = GpuScheduler()
    events = []
    sched.ps_models = lambda: list(loaded)

    def unload(key):
        events.append(("unload", key))
        if key.startswith("ollama:"):
            name = key.split(":", 1)[1]
            if name in loaded:
                loaded.remove(name)

    sched.on_unload = unload
    sched.on_verify = lambda key: True
    sched.vram_free = lambda: 20 << 30

    def ollama(name, tag):
        def fn():
            loaded.append(name)
            events.append(("ran", tag))
        return fn

    try:
        sched.run("ollama:qwen3.5:27b", ollama("qwen3.5:27b", "agent-1"), step="chat", label="chat")
        sched.run("ollama:qwen3-vl:4b-instruct", ollama("qwen3-vl:4b-instruct", "prompt-check"), step="check", label="prompt check")
        sched.run("diffusers:image:x", lambda: events.append(("ran", "generate")), step="generate", label="image")
        sched.run("ollama:qwen3-vl:4b-instruct", ollama("qwen3-vl:4b-instruct", "output-check"), step="check", label="check")
        sched.run("ollama:qwen3.5:27b", ollama("qwen3.5:27b", "agent-2"), step="chat", label="chat")
    finally:
        sched.close()
    names = [e for e in events]
    order = [e[1] for e in names]
    assert order.index("ollama:qwen3.5:27b") < order.index("prompt-check")  # agent left before the check loaded
    assert order.index("generate") > order.index("prompt-check")
    # the diffusers pipeline was unloaded before the output check ran
    assert order.index("diffusers:image:x") < order.index("output-check")
    assert order.index("output-check") < order.index("agent-2")


def test_friendly_names():
    assert friendly_model("ollama:qwen3.5:27b") == "qwen3.5 27b"
    assert friendly_model("diffusers:video:Wan-AI/Wan2.1-T2V-1.3B-Diffusers") == "Wan"
    assert friendly_model("diffusers:image:stabilityai/stable-diffusion-xl-base-1.0") == "SDXL"


def test_queue_line_shows_the_phase():
    from waerhouse.ui.main_window import _queue_line

    line = _queue_line("Running", {"agent": "Ada", "model": "diffusers:video:x", "step": "generate", "phase": "Loading Wan"})
    assert line.endswith("— Loading Wan")
    assert "—" not in _queue_line("Waiting", {"agent": "Ada", "model": "m", "step": "chat"})


def test_settings_checkbox_is_always_offload_and_default_off(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QCheckBox, QMessageBox

    from tests.test_downloads import _host
    from waerhouse.client import HostClient
    from waerhouse.ui.dialogs import SettingsDialog

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    host, _ = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        dialog = SettingsDialog(HostClient(host.base_url(), host.token))
        qtbot.addWidget(dialog)
        box = dialog.findChild(QCheckBox, "cpuOffload")
        assert box.text() == "Always offload to CPU" and not box.isChecked()
        cpu_check = dialog.findChild(QCheckBox, "checkOnCpu")
        assert "temporary" in cpu_check.text().lower()
        for thread in list(dialog._threads):
            thread.wait(3000)
        qtbot.wait(50)
    finally:
        host.stop()


# --- strict serialization -----------------------------------------------------------------------

import threading
import time


def test_a_cancelled_running_pipeline_must_stop_before_anything_else_starts():
    sched = GpuScheduler()
    sched.unload_timeout = 0.2
    sched.fault_cooldown = 0
    started, release, order = threading.Event(), threading.Event(), []
    box = {}

    def video():
        started.set()
        order.append("video-start")
        while not (release.is_set() or sched.is_cancelled()):
            time.sleep(0.01)
        # a real engine stops between diffusion steps when it sees the cancel
        time.sleep(0.2)
        order.append("video-end")

    def runner():
        try:
            sched.run("diffusers:video:Wan-AI/x", video, step="generate", label="video")
        except Exception as exc:
            box["err"] = exc

    t = threading.Thread(target=runner)
    t.start()
    assert started.wait(2)
    job_id = sched.snapshot()["running"]["id"]
    assert sched.cancel(job_id)
    t.join(3)
    assert "cancelled" in str(box.get("err"))
    # an Ollama job queued right after the cancel must wait until the pipeline thread has ended
    sched.on_unload = lambda key: None
    sched.on_verify = lambda key: True
    sched.run("ollama:qwen", lambda: order.append("ollama"), step="chat", label="chat")
    sched.close()
    assert order == ["video-start", "video-end", "ollama"], order


def test_ollama_never_runs_while_a_pipeline_is_loaded_even_if_residency_was_forgotten(monkeypatch):
    import waerhouse.localgen.engine as engine_mod

    engine = engine_mod.LocalMediaEngine.instance()
    engine._pipe = object()
    engine._pipe_key = "diffusers:image:x"
    sched = GpuScheduler()
    sched.fault_cooldown = 0
    seen = []
    sched.on_unload = lambda key: (seen.append(("unload", key)), engine.unload())
    sched.on_verify = lambda key: True
    try:
        sched.run("ollama:qwen", lambda: seen.append(("ran", engine._pipe is None)), step="chat", label="chat")
    finally:
        sched.close()
        engine_mod.reset_engine()
    assert seen[0][0] == "unload" and seen[-1] == ("ran", True)


def test_a_gpu_failure_is_flagged_and_unloads_the_pipeline():
    from waerhouse.gpu_errors import GpuFailure, is_gpu_failure

    assert is_gpu_failure(RuntimeError("HIP error: unspecified launch failure"))
    assert is_gpu_failure("llama-server process has terminated: exit status 0xc0000409")
    assert is_gpu_failure(GpuFailure())
    assert not is_gpu_failure(RuntimeError("HIP out of memory"))
    assert not is_gpu_failure(RuntimeError("model missing"))
    sched = GpuScheduler()
    sched.fault_cooldown = 0
    unloaded = []
    sched.on_unload = lambda key: unloaded.append(key)
    sched.on_verify = lambda key: True

    def boom():
        raise RuntimeError("HIP error: unspecified launch failure")

    try:
        with pytest.raises(RuntimeError):
            sched.run("diffusers:video:Wan-AI/x", boom, step="generate", label="video")
        assert sched.snapshot()["resident_model"] == ""
    finally:
        sched.close()


# --- GPU safe mode, headroom, failures --------------------------------------------------------


def test_safe_mode_reserves_three_gb_slices_always_and_caps_frames(settings):
    settings["local_gpu_safe_mode"] = True
    wan = {"vram_gb": 20.0, "kind": "video", "frames": 81}
    # 22 GB free would have fit 20 GB, but 3 GB stays free for the desktop and the stream encoder
    mode, why = eng.choose_mode(wan, 22.0)
    assert mode == "offload" and "3 GB kept" in why
    assert eng.choose_mode(wan, 23.5)[0] == "gpu"
    assert eng._frames(wan) == 49
    assert eng._frames({"frames": 33}) == 33
    pipe = _Pipe()
    eng._apply_memory(pipe, {"kind": "image"}, "gpu")
    assert pipe.calls == ["to:cuda", "attn-slicing", "vae-slicing", "vae-tiling"]
    settings["local_gpu_safe_mode"] = False
    assert eng._frames(wan) == 81
    assert "2 GB kept" in eng.choose_mode({"vram_gb": 20.0}, 22.0)[1]


def test_safe_mode_defaults_on_for_rocm_and_off_otherwise(settings, monkeypatch):
    settings.pop("local_gpu_safe_mode")  # unset: automatic
    monkeypatch.setattr(eng, "is_rocm", lambda: True)
    assert eng.gpu_safe_mode() is True
    monkeypatch.setattr(eng, "is_rocm", lambda: False)
    assert eng.gpu_safe_mode() is False
    settings["local_gpu_safe_mode"] = False
    monkeypatch.setattr(eng, "is_rocm", lambda: True)
    assert eng.gpu_safe_mode() is False  # the user's choice wins


def test_a_device_lost_error_becomes_a_plain_gpu_failure_and_unloads(settings, monkeypatch):
    from waerhouse.gpu_errors import GpuFailure

    monkeypatch.setattr(eng, "free_vram_gb", lambda: 40.0)
    monkeypatch.setattr(eng, "_phase", lambda text: None)

    class Dead(_Pipe):
        def __call__(self, **kwargs):
            raise RuntimeError("HIP error: unspecified launch failure")

    engine = eng.LocalMediaEngine()
    engine.ready = True
    engine.video_factory = lambda p, d, t: Dead()
    with pytest.raises(GpuFailure):
        engine.generate_video("a boat")
    assert engine._pipe is None  # nothing stays on a broken device


def test_gpu_failures_read_plainly_in_the_chat_and_in_not_available_lines():
    from waerhouse.gpu_errors import GPU_RESET_TEXT, GpuFailure
    from waerhouse.media_backends import _reason_text, classify_failure
    from waerhouse.providers.base import ProviderError
    from waerhouse.rooms import short_reason

    assert short_reason(GpuFailure()) == GPU_RESET_TEXT == "the GPU driver reset or crashed during generation"
    ollama = ProviderError("HTTP 500: llama-server process has terminated: exit status 0xc0000409", status=500)
    assert short_reason(ollama) == GPU_RESET_TEXT  # not "the provider had an error (HTTP 500)"
    assert short_reason(ProviderError("HTTP 500: boom", status=500)).startswith("the provider had an error")
    exc = ProviderError("gpu-reset")
    assert classify_failure(exc) == "gpu-reset"
    wrapped = ProviderError("x")
    wrapped.__cause__ = GpuFailure()
    assert classify_failure(wrapped) == "gpu-reset"
    assert "GPU driver reset" in _reason_text("gpu-reset")
    assert classify_failure(RuntimeError("HIP out of memory")) == "oom"


def test_the_local_provider_reports_a_gpu_failure_not_busy():
    from waerhouse.gpu_errors import GpuFailure
    from waerhouse.providers.base import ProviderError
    from waerhouse.providers.localgen import LocalMediaProvider
    from waerhouse.gpu_scheduler import reset_scheduler

    class Engine:
        def generate_image(self, *a, **k):
            raise GpuFailure("HIPError")

    reset_scheduler()
    from waerhouse.gpu_scheduler import get_scheduler

    get_scheduler().fault_cooldown = 0
    try:
        with pytest.raises(ProviderError) as err:
            LocalMediaProvider(engine=Engine()).generate_image("a flower")
        assert str(err.value) == "gpu-reset"
    finally:
        reset_scheduler()


def test_both_check_calls_use_a_small_context_and_unload_right_away(monkeypatch):
    from tests.check_runtime_fakes import install_llama_check_fakes
    from waerhouse.safety.checker import LocalChecker
    from waerhouse.safety.output_check import CheckContext, SmallVLChecker

    install_llama_check_fakes(monkeypatch, cpu=True)
    sent = []

    class S:
        def post(self, url, json=None, headers=None, timeout=None):
            sent.append((url, json))
            body = {"choices": [{"message": {"content": "NO\nno people"}}]}
            return type("R", (), {"status_code": 200, "json": lambda s: body, "text": ""})()

    SmallVLChecker(CheckContext(session=S(), ollama_url="http://localhost:11434"))._check_image(b"\x89PNG", "image/png")
    LocalChecker(S(), model="qwen3-vl:4b-instruct")._chat([{"role": "user", "content": "x"}])
    chats = [body for url, body in sent if url.endswith("/chat/completions")]
    assert len(chats) == 2
    for body in chats:
        assert body["temperature"] == 0
        assert body["max_tokens"] == 32
        assert body["stream"] is False


def test_agent_chat_context_is_capped_in_safe_mode(monkeypatch, tmp_path):
    from waerhouse.providers import ollama as ol
    from waerhouse.store import Store

    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    Store(tmp_path).save_settings({"local_gpu_safe_mode": True})
    assert ol.chat_num_ctx() == 16384
    Store(tmp_path).save_settings({"local_gpu_safe_mode": False})
    assert ol.chat_num_ctx() == 0
    Store(tmp_path).save_settings({"ollama_num_ctx": 8192})
    assert ol.chat_num_ctx() == 8192


def test_the_pipeline_stops_between_steps_when_cancelled(monkeypatch):
    sched_calls = []

    class Fake:
        def is_cancelled(self):
            sched_calls.append(1)
            return len(sched_calls) >= 2

    import waerhouse.gpu_scheduler as gs

    monkeypatch.setattr(gs, "get_scheduler", lambda: Fake())
    assert eng._cancel_callback(None, 0, 0, {"k": 1}) == {"k": 1}
    with pytest.raises(eng.GenerationCancelled):
        eng._cancel_callback(None, 1, 0, {})


def test_a_pipeline_without_callback_support_never_falls_back_to_its_own_defaults(settings):
    class Real(_Pipe):
        _callback_tensor_inputs = ["latents"]

        def __call__(self, **kwargs):
            raise TypeError("unexpected argument")

    engine = eng.LocalMediaEngine()
    with pytest.raises(TypeError):
        engine._invoke(Real(), "video", {"kind": "video"}, "a boat", "")


def test_a_run_that_died_mid_generation_is_reported_in_that_chat(tmp_path):
    from datetime import date

    from waerhouse import gpu_marker
    from waerhouse.host import Host
    from waerhouse.profile import Profile, save_profile
    from waerhouse.safety.checker import AllowChecker

    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))
    host = Host(tmp_path, checker=AllowChecker())
    room = host.store.list_rooms()[0] if host.store.list_rooms() else host.store.upsert_room({"id": "room1", "name": "Room", "member_ids": []})
    host.stop()
    room_id = room["id"]
    import json as _json

    (tmp_path / gpu_marker.NAME).write_text(_json.dumps({"pid": 1, "room_id": room_id, "agent": "Ada", "kind": "video"}))
    host2 = Host(tmp_path, checker=AllowChecker())
    try:
        texts = [m.get("text") or "" for m in host2.store.list_messages(room_id, limit=20)]
        assert any("GPU driver reset" in t and "video" in t for t in texts), texts
        assert not (tmp_path / gpu_marker.NAME).exists()
    finally:
        host2.stop()


def test_marker_is_cleared_on_clean_exit_and_not_mistaken_for_ours(tmp_path):
    from waerhouse import gpu_marker

    with gpu_marker.active(tmp_path, room_id="r", kind="image"):
        assert (tmp_path / gpu_marker.NAME).exists()
        assert gpu_marker.take_stale(tmp_path) == {}  # our own pid is not a crash
        gpu_marker.begin(tmp_path, room_id="r", kind="image")
    assert not (tmp_path / gpu_marker.NAME).exists()


def test_settings_has_a_gpu_safe_mode_checkbox_that_follows_the_detected_gpu(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QCheckBox, QMessageBox

    from tests.test_downloads import _host
    from waerhouse.client import HostClient
    from waerhouse.ui.dialogs import SettingsDialog

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    host, _ = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        dialog = SettingsDialog(HostClient(host.base_url(), host.token))
        qtbot.addWidget(dialog)
        for thread in list(dialog._threads):
            thread.wait(3000)
        qtbot.wait(50)
        box = dialog.findChild(QCheckBox, "gpuSafeMode")
        dialog._apply_local_status({"installed": True, "gpu": {"vendor": "amd", "name": "RX 7900 XTX", "vram_gb": 24},
                                    "gpu_safe_mode": True})
        assert box.isChecked()
        assert dialog._local_fields()["local_gpu_safe_mode"] is True
        dialog._apply_local_status({"installed": True, "gpu": {}, "gpu_safe_mode": False})
        assert dialog._local_fields()["local_gpu_safe_mode"] is False
    finally:
        host.stop()


def test_vram_is_logged_before_and_after_each_phase(tmp_path, monkeypatch):
    import logging
    import sys
    import types

    import waerhouse.localgen.vram as vram

    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    monkeypatch.setattr(vram, "_READY", False)
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(
        is_available=lambda: True, mem_get_info=lambda: (10 << 30, 24 << 30)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    logger = logging.getLogger("waerhouse.gpu")
    sched = GpuScheduler()
    sched.fault_cooldown = 0
    sched.ps_models = lambda: []
    sched.vram_free = lambda: 20 << 30
    try:
        sched.run("diffusers:image:stabilityai/stable-diffusion-xl-base-1.0", lambda: 1, step="generate", label="image")
    finally:
        sched.close()
        for h in list(logger.handlers):
            h.flush()
            logger.removeHandler(h)
            h.close()
    text = (tmp_path / "logs" / "gpu.log").read_text()
    assert "before Generating image vram torch_free=10.0GB torch_total=24.0GB" in text
    assert "after Generating image vram torch_free=10.0GB torch_total=24.0GB" in text


# --- Wan 1.3B alone fits on a 24 GB card; CPU offload stays the emergency path -----------------


def test_wan_1_3b_runs_fully_on_a_24gb_card_even_in_safe_mode(settings):
    from waerhouse.localgen import models

    wan = models.VIDEO_PRESETS["wan-1.3b"]
    settings["local_gpu_safe_mode"] = True
    assert eng.choose_mode(wan, 23.8)[0] == "gpu"
    settings["local_gpu_safe_mode"] = False
    assert eng.choose_mode(wan, 23.8)[0] == "gpu"


def test_wait_for_vram_polls_until_the_previous_model_is_gone(monkeypatch):
    readings = iter([3.0, 3.0, 9.0, 23.0])
    monkeypatch.setattr(eng, "free_vram_gb", lambda: next(readings))
    monkeypatch.setattr(eng.time, "sleep", lambda s: None)
    assert eng.wait_for_vram(20.0, timeout=30.0) == 23.0


def test_wait_for_vram_gives_up_and_offload_is_the_emergency_path(monkeypatch, settings):
    settings["local_gpu_safe_mode"] = False
    monkeypatch.setattr(eng, "free_vram_gb", lambda: 6.0)
    monkeypatch.setattr(eng.time, "sleep", lambda s: None)
    clock = iter(x * 0.5 for x in range(1000))
    monkeypatch.setattr(eng.time, "monotonic", lambda: next(clock))
    free = eng.wait_for_vram(22.0, timeout=2.0)
    assert free == 6.0
    mode, why = eng.choose_mode({"vram_gb": 17.0, "kind": "video"}, free)
    assert mode == "offload" and "6.0 GB" in why
    # still offloads when the user forces it, or after an OOM, even with the whole card free
    settings["local_cpu_offload"] = True
    assert eng.choose_mode({"vram_gb": 17.0}, 23.8)[0] == "offload"
    settings["local_cpu_offload"] = False
    assert eng.choose_mode({"vram_gb": 17.0}, 23.8, force_offload=True)[0] == "offload"


def test_ollama_unload_is_asked_again_until_api_ps_is_empty(monkeypatch):
    from waerhouse import gpu_scheduler as gs

    sched = gs.GpuScheduler() if hasattr(gs, "GpuScheduler") else None
    assert sched is not None
    sched.unload_timeout = 60.0
    calls = {"unload": 0}
    state = iter([True, True, True, False])
    monkeypatch.setattr(sched, "_ollama_resident", lambda name: next(state, False))
    monkeypatch.setattr(sched, "_unload_ollama", lambda name: calls.__setitem__("unload", calls["unload"] + 1))
    clock = {"t": 0.0}
    monkeypatch.setattr(gs.time, "monotonic", lambda: clock.__setitem__("t", clock["t"] + 1.5) or clock["t"])
    monkeypatch.setattr(gs.time, "sleep", lambda s: None)
    assert sched._verify_ollama("m") is True
    assert calls["unload"] >= 1
    sched.close()


def test_make_media_holds_one_gpu_chain_for_the_whole_pipeline(monkeypatch):
    """Other agents' chats can't load a model between the prompt check, the generation and the output check."""
    from waerhouse import gpu_scheduler as gs
    from waerhouse.tools import builtin
    from tests.test_media_backends import ADULT, AllowChecker, Backend, _setup

    _setup()
    inside = {}

    def fake(candidates, prompt, **kw):
        inside["chain"] = gs._CHAIN.get()
        return b"x", "image/png", "d"

    monkeypatch.setattr("waerhouse.media_backends.generate_with_fallback", fake)
    local = Backend("unit-a")
    context = {
        "profile": ADULT, "allow_media": True, "adult": True, "user_text": "draw a flower", "checker": AllowChecker(),
        "media_provider": local, "media_candidates": lambda kind: [("local", local)],
        "save_media": lambda data, mime: "m1", "agent_name": "Ada",
    }
    builtin.tool_make_media(context, {"prompt": "a flower", "kind": "image"})
    assert inside["chain"] and gs._CHAIN.get() == ""
    # an enclosing chain (a media agent's turn) is reused, not nested
    with gs.get_scheduler().chain(agent="Ada", label="media") as outer:
        builtin.tool_make_media(context, {"prompt": "a flower", "kind": "image"})
        assert inside["chain"] == outer
