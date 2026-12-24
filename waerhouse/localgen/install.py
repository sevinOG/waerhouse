"""Install torch and diffusers into this app's own venv. Torch is not a core dependency."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

ROCM_TORCH = "2.15.0+rocm10.2.0"
AMD_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
EXTRA = [
    "diffusers>=0.35",
    "transformers",
    "accelerate",
    "safetensors",
    "sentencepiece",
    "ftfy",
    "protobuf",
    "huggingface_hub",
    "einops",
]


def _on_windows() -> bool:
    return os.name == "nt"


def _cpu_torch(gpu: dict) -> bool:
    vendor = (gpu or {}).get("vendor") or "none"
    gfx = (gpu or {}).get("gfx") or ""
    if vendor == "nvidia":
        return False
    if vendor == "amd" and gfx and _on_windows():
        return False
    return True


def install_plan(gpu: dict) -> list[list[str]]:
    """Pip command lists for sys.executable. NVIDIA, known AMD gfx on Windows, or CPU torch."""
    exe = sys.executable
    pip = [exe, "-m", "pip", "install", "--no-cache-dir"]
    vendor = (gpu or {}).get("vendor") or "none"
    gfx = (gpu or {}).get("gfx") or ""
    if vendor == "nvidia":
        torch_cmd = pip + ["torch", "--index-url", CUDA_INDEX]
    elif vendor == "amd" and gfx and _on_windows():
        torch_cmd = pip + ["--index-url", AMD_INDEX, f"torch[device-{gfx}]=={ROCM_TORCH}"]
    else:
        torch_cmd = pip + ["torch"]
    extra = pip + list(EXTRA)
    return [torch_cmd, extra]


from waerhouse.winproc import hidden_kwargs


def _stream(cmd: list[str], progress_cb) -> int:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        **hidden_kwargs(),
    )
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                progress_cb(line.rstrip("\n"))
        return int(proc.wait(timeout=3600))
    except Exception as exc:
        try:
            proc.kill()
        except Exception:
            pass
        progress_cb(type(exc).__name__)
        return 1


def run_install(progress_cb) -> tuple[bool, str]:
    """Run the plan. Lines go to progress_cb. (ok, summary)."""
    cb = progress_cb or (lambda _line: None)
    try:
        from waerhouse.localgen.hardware import detect_gpu

        gpu = detect_gpu()
    except Exception:
        gpu = {"vendor": "none", "gfx": ""}
    if _cpu_torch(gpu):
        cb("CPU torch is very slow.")
    try:
        plan = install_plan(gpu)
    except Exception as exc:
        return False, type(exc).__name__
    for cmd in plan:
        cb(" ".join(cmd))
        try:
            code = _stream(cmd, cb)
        except Exception as exc:
            return False, type(exc).__name__
        if code != 0:
            return False, "Install failed."
    return True, "Installed. Restart the app to use local image support."


def local_media_status() -> dict:
    """Installed flag uses find_spec and does not import torch."""
    from waerhouse.localgen.hardware import detect_gpu
    from waerhouse.localgen.models import free_disk_gb, models_dir

    torch_spec = importlib.util.find_spec("torch")
    diffusers_spec = importlib.util.find_spec("diffusers")
    root = models_dir()
    try:
        gpu = detect_gpu()
    except Exception:
        gpu = {"vendor": "none", "name": "", "vram_gb": 0, "gfx": "", "torch_ok": False, "device": "cpu"}
    plans = {}
    safe = gpu.get("vendor") == "amd"
    try:
        from waerhouse.localgen.models import image_preset, plan_download, video_preset
        from waerhouse.store import Store

        settings = Store().settings()
        if settings.get("local_gpu_safe_mode") is not None:
            safe = bool(settings.get("local_gpu_safe_mode"))
        vram = float(gpu.get("vram_gb") or 0)
        plans = {
            "image": plan_download(image_preset(settings), root),
            "video": plan_download(video_preset(settings, vram), root),
        }
        from waerhouse.features import video_to_audio_enabled
        from waerhouse.localgen.models import AUDIO_PRESETS

        if video_to_audio_enabled(settings) and AUDIO_PRESETS:
            plans["audio"] = plan_download(dict(next(iter(AUDIO_PRESETS.values()))), root)
        from waerhouse.localgen.models import LISTEN_PRESETS, MUSIC_PRESETS

        plans["music"] = plan_download(dict(MUSIC_PRESETS["acestep"]), root)
        plans["listen"] = plan_download(dict(LISTEN_PRESETS["whisper-small"]), root)
        from waerhouse.localgen.models import VOICE_PRESETS

        plans["voice"] = plan_download(dict(VOICE_PRESETS["kokoro"]), root)
        from waerhouse.localgen.models import LIPSYNC_PRESETS

        plans["lipsync"] = plan_download(dict(LIPSYNC_PRESETS["latentsync"]), root)
        from waerhouse.localgen.models import MASK_PRESETS

        plans["mask"] = plan_download(dict(MASK_PRESETS["clipseg"]), root)
    except Exception:
        plans = {}
    from waerhouse.localgen.models import drive_label

    present: dict = {"image": {}, "video": {}, "audio": {}, "music": {}, "listen": {}, "voice": {}, "lipsync": {}, "mask": {}}
    try:
        from waerhouse.localgen.models import AUDIO_PRESETS, IMAGE_PRESETS, VIDEO_PRESETS, preset_ready

        for pid, row in IMAGE_PRESETS.items():
            present["image"][pid] = preset_ready(dict(row), root)
        for pid, row in VIDEO_PRESETS.items():
            present["video"][pid] = preset_ready(dict(row), root)
        for pid, row in AUDIO_PRESETS.items():
            present["audio"][pid] = preset_ready(dict(row), root)
        from waerhouse.localgen.models import LISTEN_PRESETS, MUSIC_PRESETS

        for pid, row in MUSIC_PRESETS.items():
            present["music"][pid] = preset_ready(dict(row), root)
        for pid, row in LISTEN_PRESETS.items():
            present["listen"][pid] = preset_ready(dict(row), root)
        from waerhouse.localgen.models import VOICE_PRESETS

        for pid, row in VOICE_PRESETS.items():
            present["voice"][pid] = preset_ready(dict(row), root)
        from waerhouse.localgen.models import LIPSYNC_PRESETS

        for pid, row in LIPSYNC_PRESETS.items():
            present["lipsync"][pid] = preset_ready(dict(row), root)
        from waerhouse.localgen.models import MASK_PRESETS

        for pid, row in MASK_PRESETS.items():
            present["mask"][pid] = preset_ready(dict(row), root)
    except Exception:
        present = {"image": {}, "video": {}, "audio": {}, "music": {}, "listen": {}, "voice": {}, "lipsync": {}, "mask": {}}
    return {
        "present": present,
        "installed": bool(torch_spec and diffusers_spec),
        "gpu": gpu,
        "models_dir": str(root),
        "models_drive": drive_label(root),
        "free_disk_gb": round(float(free_disk_gb(root)), 2),
        "vram_gb": float(gpu.get("vram_gb") or 0),
        "plans": plans,
        "gpu_safe_mode": safe,
        "audio_packages_missing": _audio_missing(),
    }


def _audio_missing() -> list:
    try:
        from waerhouse.localgen.audio import missing_packages

        return missing_packages()
    except Exception:
        return []


def main(argv: list[str] | None = None) -> int:
    del argv
    from waerhouse.localgen.hardware import detect_gpu

    gpu = detect_gpu()
    print(
        f"Detected GPU: vendor={gpu.get('vendor')} name={gpu.get('name') or 'none'} "
        f"vram_gb={gpu.get('vram_gb')} gfx={gpu.get('gfx') or '-'} device={gpu.get('device')}"
    )
    for cmd in install_plan(gpu):
        print(" ".join(cmd))
    ok, summary = run_install(lambda line: print(line, flush=True))
    print(summary)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
