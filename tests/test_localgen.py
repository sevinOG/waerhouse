"""Local media: hardware, install plan, models, engine, and the safety path."""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import date

import pytest

from waerhouse.gpu_scheduler import get_scheduler
from waerhouse.localgen.engine import BUSY_WAIT_S, LocalMediaEngine, ModelMissing
from waerhouse.localgen.hardware import _from_cim_csv, amd_lookup, detect_gpu
from waerhouse.localgen.install import ROCM_TORCH, install_plan, run_install
from waerhouse.localgen.models import (
    ALLOW_PATTERNS,
    IMAGE_PRESETS,
    VIDEO_PRESETS,
    download,
    image_preset,
    is_downloaded,
    pick_video_model,
    video_preset,
)
from waerhouse.profile import Profile
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.providers.localgen import LocalMediaProvider
from waerhouse.rooms import RoomEngine, Run, select_media_provider
from waerhouse.safety.checker import AllowChecker
from waerhouse.safety.generate import generate_media
from waerhouse.safety.output_check import GrokOutputChecker, SmallVLChecker, checker_for
from waerhouse.safety.prompts import SafetyRefusal
from waerhouse.secrets import Secrets
from waerhouse.store import Store

from tests.check_runtime_fakes import install_llama_check_fakes
from tests.fakes import FakeResponse, FakeSession


class _Image:
    def save(self, buf, format="PNG"):
        del format
        buf.write(b"\x89PNG\r\n\x1a\nfake")


def test_import_does_not_import_torch():
    # A fresh interpreter: other tests (or a PC that has torch installed) may already have imported it.
    import subprocess

    code = (
        "import sys\n"
        "import waerhouse.gpu_scheduler, waerhouse.localgen.engine, waerhouse.localgen.hardware, "
        "waerhouse.providers.localgen\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'diffusers' not in sys.modules\n"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_amd_names_and_windows_adapter_ram_cap():
    assert amd_lookup("AMD Radeon RX 7900 XTX") == ("gfx1100", 24.0)
    assert amd_lookup("AMD Radeon RX 7900 XT") == ("gfx1100", 20.0)
    assert amd_lookup("Radeon RX 7900 GRE")[0] == "gfx1100"
    assert amd_lookup("RX 7800 XT")[0] == "gfx1101"
    assert amd_lookup("RX 7700 XT")[0] == "gfx1101"
    assert amd_lookup("RX 7600") == ("gfx1102", 8.0)
    assert amd_lookup("RX 9060 XT") == ("gfx1200", 16.0)
    assert amd_lookup("RX 9070 XT") == ("gfx1201", 16.0)
    row = _from_cim_csv('Name,AdapterRAM\n"AMD Radeon RX 7900 XTX","4293918720"\n')
    assert row["vendor"] == "amd"
    assert row["gfx"] == "gfx1100"
    assert row["vram_gb"] == 24
    shorter = _from_cim_csv('Name,AdapterRAM\n"AMD Radeon RX 7900 XT","4293918720"\n')
    assert shorter["vram_gb"] == 20


def test_detect_gpu_never_raises_and_prefers_torch(monkeypatch):
    import waerhouse.localgen.hardware as hardware

    def boom(cmd, timeout=3):
        del cmd, timeout
        raise RuntimeError("nope")

    monkeypatch.setattr(hardware, "_run", boom)
    monkeypatch.setattr(hardware, "_torch_probe", boom)
    assert detect_gpu()["vendor"] == "none"

    def smi(cmd, timeout=3):
        del timeout
        if cmd[0] == "nvidia-smi":
            return "NVIDIA GeForce RTX 4090, 24576 MiB"
        return ""

    monkeypatch.setattr(hardware, "_run", smi)
    monkeypatch.setattr(hardware, "_torch_probe", lambda: None)
    info = detect_gpu()
    assert info["vendor"] == "nvidia"
    assert info["torch_ok"] is False
    assert info["device"] == "cuda"
    assert info["vram_gb"] == 24

    monkeypatch.setattr(hardware, "_probe_commands", lambda: {})
    monkeypatch.setattr(hardware, "_torch_probe", lambda: {
        "torch_ok": True,
        "device": "cuda",
        "name": "AMD Radeon RX 7800 XT",
        "vram_gb": 16,
    })
    info = detect_gpu()
    assert info["torch_ok"] is True
    assert info["vendor"] == "amd"
    assert info["gfx"] == "gfx1101"
    assert info["device"] == "cuda"
    assert info["vram_gb"] == 16


def test_windows_cim_when_nvidia_smi_is_missing(monkeypatch):
    import waerhouse.localgen.hardware as hardware

    monkeypatch.setattr(hardware, "_on_windows", lambda: True)
    monkeypatch.setattr(hardware, "_torch_probe", lambda: None)

    def run(cmd, timeout=3):
        del timeout
        if cmd[0] == "nvidia-smi":
            return ""
        return 'Name,AdapterRAM\n"AMD Radeon RX 7600","100"\n'

    monkeypatch.setattr(hardware, "_run", run)
    info = detect_gpu()
    assert info["vendor"] == "amd"
    assert info["gfx"] == "gfx1102"
    assert info["vram_gb"] == 8


def test_install_plan_nvidia_amd_and_cpu(monkeypatch):
    import waerhouse.localgen.install as install

    nvidia = install_plan({"vendor": "nvidia", "gfx": ""})
    joined = " ".join(nvidia[0])
    assert "https://download.pytorch.org/whl/cu128" in joined
    assert nvidia[0][0]
    assert "diffusers>=0.35" in nvidia[1]
    assert "huggingface_hub" in nvidia[1]
    monkeypatch.setattr(install, "_on_windows", lambda: True)
    amd = install_plan({"vendor": "amd", "gfx": "gfx1100"})
    amd_line = " ".join(amd[0])
    assert "https://stable.repo.amd.com/rocm/whl-next/" in amd_line
    assert f"torch[device-gfx1100]=={ROCM_TORCH}" in amd_line
    monkeypatch.setattr(install, "_on_windows", lambda: False)
    cpu = install_plan({"vendor": "amd", "gfx": "gfx1100"})
    assert "--index-url" not in cpu[0]
    assert cpu[0][-1] == "torch"


def test_run_install_warns_on_cpu_and_asks_for_a_restart(monkeypatch):
    import waerhouse.localgen.hardware as hardware
    import waerhouse.localgen.install as install

    monkeypatch.setattr(hardware, "detect_gpu", lambda: {"vendor": "none", "gfx": ""})
    monkeypatch.setattr(install, "_stream", lambda cmd, cb: 0)
    lines = []
    ok, summary = run_install(lines.append)
    assert ok
    assert any("very slow" in line for line in lines)
    assert "Restart" in summary


def test_model_catalog_cache_and_disk_refusal(tmp_path, monkeypatch):
    assert pick_video_model(24)["id"] == "wan-1.3b"
    assert pick_video_model(24)["allow_14b"] is True
    assert pick_video_model(6)["sequential_offload"] is True
    assert pick_video_model(10)["cpu_offload"] is True
    assert pick_video_model(16)["allow_14b"] is False
    assert VIDEO_PRESETS["wan-14b"]["min_vram"] == 20
    assert IMAGE_PRESETS["sdxl-base"]["size_gb"] == 7
    assert any("fp16" in pattern for pattern in ALLOW_PATTERNS)
    repo = "stabilityai/stable-diffusion-xl-base-1.0"
    snap = tmp_path / "models--stabilityai--stable-diffusion-xl-base-1.0" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.fp16.safetensors").write_bytes(b"x")
    assert is_downloaded(repo, tmp_path)
    assert not is_downloaded("missing/repo", tmp_path)
    monkeypatch.setattr("waerhouse.localgen.models._free_bytes", lambda path: 1024)

    def boom(*_args, **_kwargs):
        raise AssertionError("download touched the network")

    monkeypatch.setattr("waerhouse.localgen.models.snapshot_download", boom, raising=False)
    assert download(repo, estimate_gb_value=10) == "disk"
    fourteen = video_preset({"local_video_preset": "wan-14b"}, 24)
    assert fourteen["always_offload"] is True
    assert video_preset({"local_video_preset": "wan-14b"}, 8)["id"] == "wan-1.3b"
    assert image_preset({"local_image_repo": "org/custom"})["repo"] == "org/custom"


def test_engine_disables_stock_checker_and_refuses_a_missing_model():
    engine = LocalMediaEngine.instance()
    seen = {}

    class Pipe:
        def __init__(self):
            self.safety_checker = "stock"
            self.requires_safety_checker = True
            self.offload = []

        def enable_model_cpu_offload(self):
            self.offload.append("cpu")

        def __call__(self, *args, **kwargs):
            del args
            seen["checker"] = self.safety_checker
            seen["requires"] = self.requires_safety_checker
            seen["steps"] = kwargs.get("num_inference_steps")
            return type("Out", (), {"images": [_Image()]})()

    engine.ready = True
    engine.image_factory = lambda preset, device, dtype: Pipe()
    data = engine.generate_image("a red boat")
    assert data.startswith(b"\x89PNG")
    assert seen["checker"] is None
    assert seen["requires"] is False
    engine.ready = False
    engine.image_factory = lambda *_args: (_ for _ in ()).throw(AssertionError("loaded"))
    with pytest.raises(ModelMissing) as caught:
        engine.generate_image("a red boat")
    assert caught.value.repo
    assert caught.value.size_gb >= 7


def test_engine_is_busy_when_the_lock_is_held(monkeypatch):
    import waerhouse.localgen.engine as engine_mod

    engine = LocalMediaEngine.instance()
    engine.ready = True
    engine.image_factory = lambda preset, device, dtype: type("Pipe", (), {
        "__call__": lambda self, *a, **k: type("Out", (), {"images": [_Image()]})(),
    })()
    monkeypatch.setattr(engine_mod, "BUSY_WAIT_S", 0.15)
    assert engine._lock.acquire(timeout=1)
    try:
        with pytest.raises(engine_mod.Busy):
            engine.generate_image("a red boat")
    finally:
        engine._lock.release()


def test_local_diffusers_routes_to_the_local_checker_and_unknown_fails_closed():
    local = checker_for("local-diffusers")
    assert isinstance(local, SmallVLChecker)
    assert not isinstance(local, GrokOutputChecker)
    unknown = checker_for("not-a-real-source")
    assert isinstance(unknown, SmallVLChecker)
    verdict = unknown.check_image(b"\x89PNG\r\n", "image/png")
    assert verdict.kind == "error"
    assert verdict.blocks


def test_minor_and_blocked_prompt_never_call_the_engine():
    calls = []
    engine = LocalMediaEngine.instance()
    engine.ready = True
    engine.image_factory = lambda *_a, **_k: calls.append("x")
    provider = LocalMediaProvider(engine=engine)
    with pytest.raises(SafetyRefusal) as minor:
        generate_media(
            provider,
            "a cat",
            checker=AllowChecker(),
            profile=Profile("Kid", date(2015, 1, 1)),
            user_text="draw a cat",
        )
    assert minor.value.category == "minor-profile"
    with pytest.raises(SafetyRefusal):
        generate_media(
            provider,
            "loli",
            adult=True,
            user_text="draw loli",
            model_prompt="loli",
            checker=AllowChecker(),
            profile=Profile("Ada", date(1990, 1, 1)),
        )
    assert calls == []


def test_checker_error_blocks_without_a_second_generation(monkeypatch):
    calls = []

    class Pipe:
        safety_checker = "stock"

        def __call__(self, *args, **kwargs):
            del args, kwargs
            calls.append("gen")
            return type("Out", (), {"images": [_Image()]})()

    engine = LocalMediaEngine.instance()
    engine.ready = True
    engine.image_factory = lambda *_a, **_k: Pipe()

    def handler(method, url, body, headers):
        del method, body, headers
        if url.endswith("/api/show"):
            return FakeResponse(200, {"capabilities": ["vision"]})
        return FakeResponse(500, {"error": "down"})

    provider = LocalMediaProvider(session=FakeSession(handler), engine=engine)
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(
            provider,
            "a red boat",
            adult=True,
            user_text="draw a red boat",
            model_prompt="a red boat",
            checker=AllowChecker(),
            profile=Profile("Ada", date(1990, 1, 1)),
        )
    assert calls == ["gen"]
    assert caught.value.category.endswith("-error")
    del monkeypatch


def test_video_is_checked_as_three_frames(monkeypatch):
    from tests.check_runtime_fakes import install_llama_check_fakes
    from waerhouse.safety.frames import Frames

    install_llama_check_fakes(monkeypatch)
    chats = {"n": 0}

    def handler(method, url, body, headers):
        del method, body, headers
        if url.endswith("/chat/completions"):
            chats["n"] += 1
            return FakeResponse(200, {"choices": [{"message": {"content": "NO"}}]})
        return FakeResponse(200, {"choices": [{"message": {"content": "NO"}}]})

    class Pipe:
        def __call__(self, *args, **kwargs):
            del args, kwargs
            return b"\x00\x00\x00\x18ftypisom"

    monkeypatch.setattr("waerhouse.localgen.engine._vram_gb", lambda: 12.0)  # not this machine's card (no 5B staging)
    engine = LocalMediaEngine.instance()
    engine.ready = True
    engine.video_factory = lambda *_a, **_k: Pipe()
    monkeypatch.setattr(
        "waerhouse.safety.generate.extract_review_frames",
        lambda data: Frames(frames=[b"\x89PNG\r\n\x1a\na", b"\x89PNG\r\n\x1a\nb", b"\x89PNG\r\n\x1a\nc"]),
    )
    provider = LocalMediaProvider(session=FakeSession(handler), engine=engine)
    data, mime, _digest = generate_media(
        provider,
        "a red boat",
        kind="video",
        adult=True,
        user_text="draw a red boat",
        model_prompt="a red boat",
        checker=AllowChecker(),
        profile=Profile("Ada", date(1990, 1, 1)),
        seconds=6,
    )
    assert mime == "video/mp4"
    assert data
    assert chats["n"] == 3


def test_media_backend_selection(tmp_path):
    store = Store(tmp_path)
    secrets = Secrets()
    store.upsert_provider({
        "id": "xai",
        "name": "xAI",
        "kind": "xai",
        "base_url": "https://api.x.ai/v1",
    })

    class Unit:
        media_source = "unit-room"

        def generate_image(self, prompt, aspect=""):
            del prompt, aspect
            return b"png", "image/png"

    class Agent:
        def __init__(self, backend, provider_id="xai"):
            self.media_backend = backend
            self.provider_id = provider_id

    unit = Unit()
    # A chat provider with its own media source comes first, then the priority list.
    assert select_media_provider(Agent("auto"), unit, store=store, secrets=secrets, session=None) is unit
    from waerhouse.rooms import media_candidates

    ids = [name for name, _p in media_candidates(Agent("local"), unit, "image", store=store, secrets=secrets, session=None)]
    assert ids == ["provider", "local"]
    local = select_media_provider(Agent("local"), Agent("x"), store=store, secrets=secrets, session=None)
    assert isinstance(local, LocalMediaProvider)
    secrets.set_key("xai", "sk-test")
    # An xAI key no longer makes Imagine the default: local SDXL / Wan comes first.
    default_pick = select_media_provider(Agent("auto", "ollama"), Agent("x"), store=store, secrets=secrets, session=None)
    assert isinstance(default_pick, LocalMediaProvider)
    imagine = select_media_provider(Agent("imagine", "ollama"), Agent("x"), store=store, secrets=secrets, session=None)
    assert getattr(imagine, "media_source", "") == "xai-imagine"
    assert imagine.api_key == "sk-test"

    class OllamaChat:
        media_source = "ollama"

    picked = select_media_provider(Agent("auto", "ollama"), OllamaChat(), store=store, secrets=secrets, session=None)
    # A key exists, but the default is still local; Imagine only when chosen.
    assert isinstance(picked, LocalMediaProvider)
    store.upsert_provider({"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1", "name": "xAI"})
    secrets2 = Secrets()
    other = Store(tmp_path / "nokey")
    other.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://127.0.0.1:11434", "name": "Ollama"})
    local_auto = select_media_provider(Agent("auto", "ollama"), OllamaChat(), store=other, secrets=secrets2, session=None)
    assert isinstance(local_auto, LocalMediaProvider)


def test_no_tool_fallback_asks_for_one_prompt(tmp_path):
    from tests.test_rooms import _agent, _profile, _room

    class Plain:
        media_source = "unit-plain"

        def __init__(self):
            self.images = []
            self.n = 0

        def lacks_tools(self, model):
            del model
            return True

        def chat(self, messages=None, **kwargs):
            del messages, kwargs
            self.n += 1
            if self.n == 1:
                return Turn(text="I will describe it")
            if self.n == 2:
                return Turn(text="a red bicycle on a hill")
            return Turn(text="done")

        def generate_image(self, prompt, aspect=""):
            del aspect
            self.images.append(prompt)
            return b"\x89PNG\r\n\x1a\nfake", "image/png"

    _profile(tmp_path, adult=True)
    plain = Plain()
    store = Store(tmp_path)
    engine = RoomEngine(
        store,
        Secrets(),
        provider_factory=lambda *_args: plain,
        confirm=lambda _command: False,
        checker=AllowChecker(),
        session=FakeSession(lambda *args: FakeResponse(200, {})),
        publish=lambda event: None,
    )
    room = _room(store, [_agent("cora", "Cora", kind="media")], max_hops=1)
    from waerhouse.safety.output_check import ok, register_checker

    class Bridge:
        name = "bridge"

        def check_image(self, data, mime):
            del data, mime
            return ok()

    register_checker("unit-plain", lambda: Bridge())
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    assert plain.images
    assert "bicycle" in plain.images[0]
    assert plain.n >= 2


def test_provider_video_does_not_download(monkeypatch):
    calls = []

    class Engine:
        def generate_video(self, prompt, seconds=6, aspect="", allow_download=False):
            calls.append(allow_download)
            assert "boat" in prompt
            assert seconds == 4
            return b"\x00\x00\x00\x18ftypisom"

        def generate_image(self, *args, **kwargs):
            raise AssertionError("image")

    monkeypatch.setattr(
        "waerhouse.localgen.engine._vram_gb",
        lambda: 8,
    )
    provider = LocalMediaProvider(engine=Engine())
    assert provider.media_source == "local-diffusers"
    data, mime = provider.generate_video("a boat", seconds=4)
    assert mime == "video/mp4"
    assert data.startswith(b"\x00\x00\x00\x18")
    assert calls == [False]
    assert get_scheduler().snapshot()["resident_model"].startswith("diffusers:video:")
