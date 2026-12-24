"""Model presets and the local Hugging Face cache. No network unless download() is called."""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DISK_MARGIN_GB = 2.0

IMAGE_PRESETS = {
    "sdxl-base": {
        "id": "sdxl-base",
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "steps": 30,
        "guidance": 6.5,
        "size": 1024,
        "variant": "fp16",
        "size_gb": 7.0,
        "vram_gb": 9.0,
        "kind": "image",
    },
    "sdxl-turbo": {
        "id": "sdxl-turbo",
        "repo": "stabilityai/sdxl-turbo",
        "steps": 2,
        "guidance": 0.0,
        "size": 512,
        "variant": "fp16",
        "size_gb": 7.0,
        "vram_gb": 8.0,
        "kind": "image",
    },
    "sdxl-lightning": {
        "id": "sdxl-lightning",
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "unet_repo": "ByteDance/SDXL-Lightning",
        "unet_file": "sdxl_lightning_4step_unet.safetensors",
        "steps": 4,
        "guidance": 0.0,
        "size": 1024,
        "variant": "fp16",
        "size_gb": 11.5,
        "vram_gb": 9.0,
        "kind": "image",
    },
}

# Chroma1-HD (lodestones/Chroma1-HD, the current recommended release; diffusers ChromaPipeline, 8.9B, Apache 2.0).
# Disk: the repo also holds a 17.8 GB single-file copy, which is NOT downloaded: transformer 17.8 GB + T5-XXL text
# encoder 9.5 GB + VAE 0.17 GB = 27.5 GB. VRAM: all of it on the GPU needs ~29 GB, so a 24 GB card uses CPU offload
# (whole components move in as they work: peak ~20 GB, the 17.8 GB transformer is the biggest piece).
# Recommended by the model card: 40 steps, guidance 3.0, a negative prompt, 1024x1024.
IMAGE_PRESETS["chroma1-hd"] = {
    "id": "chroma1-hd",
    "family": "chroma",
    "repo": "lodestones/Chroma1-HD",
    "steps": 40,
    "guidance": 3.0,
    "size": 1024,
    "multiple": 16,
    "dtype": "bf16",
    "size_gb": 27.5,
    "vram_gb": 30.0,
    "offload_peak_gb": 20.0,
    "params_b": 8.9,
    "kind": "image",
}
# Z-Image-Turbo (Tongyi-MAI/Z-Image-Turbo, diffusers ZImagePipeline, 6B, 8 DiT forwards, no CFG).
# Disk: transformer 24.6 GB (stored fp32) + text encoder 8.05 GB + VAE 0.17 GB = 32.9 GB. VRAM in bf16: transformer
# 12.3 GB + text encoder 8 GB + VAE: ~22 GB all on the GPU; with CPU offload the peak is ~14 GB.
# Recommended by the model card: 9 steps (8 forwards), guidance 0.0 (it must be 0), 1024x1024.
IMAGE_PRESETS["z-image-turbo"] = {
    "id": "z-image-turbo",
    "family": "zimage",
    "repo": "Tongyi-MAI/Z-Image-Turbo",
    "steps": 9,
    "guidance": 0.0,
    "size": 1024,
    "multiple": 16,
    "dtype": "bf16",
    "size_gb": 32.9,
    "vram_gb": 23.0,
    "offload_peak_gb": 14.0,
    "params_b": 6.0,
    "kind": "image",
}

VIDEO_PRESETS = {
    "wan-1.3b": {
        "id": "wan-1.3b",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "width": 480,
        "height": 832,
        "frames": 33,
        "fps": 16,
        "guidance": 5.0,
        "steps": 30,
        "size_gb": 28.0,
        # bf16 weights: transformer 2.8 + UMT5 text encoder 11.4 + VAE 0.5 = 14.7 GB, plus about
        # 2 GB of activations with the VAE tiled. Alone on a 24 GB card it fits on the GPU.
        "vram_gb": 17.0,
        "kind": "video",
    },
    # Wan 2.2 TI2V-5B (text- and image-to-video, one model): 1280x704, 24 fps, up to 121 frames, 50 steps.
    # Disk: transformer ~19.7 GB (stored fp32) + UMT5 text encoder ~11.4 GB + VAE ~2.8 GB = 34.2 GB.
    # VRAM: loaded in bf16 the transformer is ~10 GB, the text encoder ~11.4 GB, the VAE (float32) ~2.8 GB; all three
    # together (24 GB) do not leave room to work on a 24 GB card, so the text encoder runs first and is then moved
    # off the GPU ("staged"): ~13 GB while encoding, then ~13 GB of weights + activations (VAE tiled) ~ 17 GB.
    "wan-2.2-ti2v-5b": {
        "id": "wan-2.2-ti2v-5b",
        "family": "wan22",
        "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "width": 704,
        "height": 1280,
        "frames": 121,
        "fps": 24,
        "guidance": 5.0,
        "steps": 50,
        "flow_shift": 5.0,
        "size_gb": 34.2,
        "vram_gb": 17.0,
        "kind": "video",
        "min_vram": 20,
        "i2v": True,
        "expand_timesteps": True,
        "stage_text_encoder": True,
    },
    "wan-14b": {
        "id": "wan-14b",
        "repo": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "width": 480,
        "height": 832,
        "frames": 33,
        "fps": 16,
        "guidance": 5.0,
        "steps": 30,
        "size_gb": 80.0,
        "vram_gb": 60.0,
        "kind": "video",
        "min_vram": 20,
        "always_offload": True,
    },
}

# fp16 safetensors plus configs and tokenizer files. Plain safetensors covers
# repos that ship one weight file without "fp16" in the name.
# Hub patterns are fnmatch: "*" already crosses folders, and "**/x" would miss files in the repo root.
ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.model",
    "*fp16*.safetensors",
    "*.safetensors",
]


# --- Wan quality preset (official Wan2.1 guidance; diffusers WanPipeline docs) -------------------------------
# 480P: UniPC flow scheduler with flow_shift 3.0 (5.0 is for 720P); guidance 5.0 (5-6); 832x480 or 480x832;
# frame counts of the form 4k+1 (33, 49, 81) at 16 fps; the text encoder in bf16 and the VAE in float32.
WAN_FLOW_SHIFT_480P = 3.0
WAN_FRAME_CHOICES = (33, 49, 81)
WAN22_FRAME_CHOICES = (49, 81, 121)
WAN22_FLOW_SHIFT = 5.0   # 720P-class sizes use 5.0 (diffusers WanPipeline docs)
WAN22_FLOW_SHIFT_480P = 3.0  # 832x480 runs showed shape flicker at 5.0; 480p uses the 480P value, 720p keeps 5.0
WAN22_FLOW_SHIFT_544P = 4.0  # between the two
WAN22_FLOW_SHIFTS = {"480p": WAN22_FLOW_SHIFT_480P, "544p": WAN22_FLOW_SHIFT_544P, "720p": WAN22_FLOW_SHIFT}
WAN22_SIZE = (1280, 704)  # landscape; portrait is 704x1280
# Wan 2.2 5B sizes (portrait is the same pair swapped). Transformer tokens grow with the picture area, and the
# attention matrix with the square of the tokens, so 480p is far lighter than 720p at the same length.
WAN22_RESOLUTIONS = {"480p": (832, 480), "544p": (960, 544), "720p": (1280, 704)}
WAN22_DEFAULT_RESOLUTION = "480p"
# GPU safe mode keeps one run under this many transformer tokens (49 frames of 1280x704 = 11,440; 121 frames of
# 832x480 = 12,090), so a run's longest kernel and its attention memory stay the size already known to be fine.
WAN22_SAFE_TOKENS = 12200
STEPS_RANGE = (20, 50)
GUIDANCE_RANGE = (3.0, 8.0)
SHIFT_RANGE = (1.0, 8.0)

# The negative prompt shipped with Wan2.1 (Chinese original), its English translation from the diffusers docs,
# and the failure modes we see from the 1.3B model (dreamy, morphing, melting shapes). It also keeps
# anything child-like out of the picture: a diffusion model reads words, it does not follow rules.
WAN_NEGATIVE_ZH = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
WAN_NEGATIVE_EN = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
    "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, "
    "messy background, three legs, many people in the background, walking backwards, blurry, distorted, morphing, "
    "melting, extra limbs, jpeg artifacts, child, children, minor, childlike, young-looking, "
    "flickering, flicker, jitter, shaky, warping, warped shapes, wobbling, shape shifting, deformed, "
    "inconsistent body shape, changing clothing, temporal inconsistency, "
    "distorted face, deformed face, morphing face, melting face, warped face, asymmetrical face, blurry face, "
    "changing face, two faces, extra faces, extra limbs, extra arms, extra legs, bad anatomy, mutated hands"
)
WAN_NEGATIVE_PROMPT = WAN_NEGATIVE_ZH + "，" + WAN_NEGATIVE_EN


# --- video-to-audio ----------------------------------------------------------------------------------------------
# Video-to-audio presets live in waerhouse.localgen.v2a.preset (private build only).
AUDIO_NONE = "none"
try:
    from waerhouse.localgen.v2a.preset import AUDIO_PRESETS, DEFAULT_AUDIO
except ImportError:
    AUDIO_PRESETS: dict[str, dict] = {}
    DEFAULT_AUDIO = AUDIO_NONE

# Music: ACE-Step 1.5 turbo (MIT licence, about 4.8 GB of DiT + 0.3 GB VAE + 1.2 GB text encoder; about 5 GB of VRAM in bf16).
# One repo; only the turbo DiT, the VAE and the text encoder are read (the repo also holds a language model, a larger
# DiT and training files that are not used).
MUSIC_PRESETS = {
    "acestep": {
        "id": "acestep",
        "label": "ACE-Step 1.5 (makes music)",
        "family": "acestep",
        "repo": "ACE-Step/Ace-Step1.5",
        "patterns": {
            "ACE-Step/Ace-Step1.5": [
                "acestep-v15-turbo/config.json",
                "acestep-v15-turbo/model.safetensors",
                "acestep-v15-turbo/silence_latent.pt",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "Qwen3-Embedding-0.6B/config.json",
                "Qwen3-Embedding-0.6B/model.safetensors",
                "Qwen3-Embedding-0.6B/tokenizer.json",
                "Qwen3-Embedding-0.6B/tokenizer_config.json",
                "Qwen3-Embedding-0.6B/vocab.json",
                "Qwen3-Embedding-0.6B/merges.txt",
                "Qwen3-Embedding-0.6B/added_tokens.json",
                "Qwen3-Embedding-0.6B/special_tokens_map.json",
            ],
        },
        "size_gb": 6.4,
        "vram_gb": 5.5,
        "steps": 8,
        "min_seconds": 10,
        "max_seconds": 120,
    },
}
MUSIC_NONE = "none"
DEFAULT_MUSIC = "acestep"

# Voice: Kokoro-82M (Apache-2.0 licence, 82M parameters), the ONNX export. About 0.33 GB for the model and 0.03 GB for its
# voice files; it runs on the CPU (onnxruntime), so it needs no VRAM and no torch. Preset voices only: no voice cloning.
VOICE_PRESETS = {
    "kokoro": {
        "id": "kokoro",
        "label": "Kokoro 82M (speaks lines, 54 preset voices)",
        "family": "kokoro",
        "repo": "onnx-community/Kokoro-82M-v1.0-ONNX",
        "patterns": {
            "onnx-community/Kokoro-82M-v1.0-ONNX": [
                "config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model.onnx", "voices/*.bin",
            ],
        },
        "size_gb": 0.4,
        "vram_gb": 0.3,  # none really (CPU); a small number so the queue doesn't wait for a model-sized hole
    },
}
VOICE_NONE = "none"
DEFAULT_VOICE_MODEL = "kokoro"
DEFAULT_VOICE_NAME = "af_heart"

# Lip sync: LatentSync 1.6 (ByteDance; code Apache-2.0, weights under the CreativeML OpenRAIL++-M licence on the model
# card). It redraws the mouth of a face in a clip to match a voice. Only what inference reads is downloaded: the UNet
# (5.07 GB) and Whisper tiny (0.08 GB) from its repo (not the 2 GB VideoMAE, SyncNet, VGG, KonIQ or I3D training and
# evaluation files), the SD VAE (0.33 GB, MIT) and InsightFace's face detector and 106-point landmark model (0.02 GB,
# buffalo_l, released for non-commercial research use). About 18 GB of VRAM at 512 px in half precision (the
# authors' minimum for 1.6); the face finding runs on the CPU.
LIPSYNC_PRESETS = {
    "latentsync": {
        "id": "latentsync",
        "label": "LatentSync 1.6 (matches the lips to a voice)",
        "family": "latentsync",
        "repo": "ByteDance/LatentSync-1.6",
        "extra_repos": ["stabilityai/sd-vae-ft-mse", "public-data/insightface"],
        "patterns": {
            "ByteDance/LatentSync-1.6": ["latentsync_unet.pt", "whisper/tiny.pt"],
            "stabilityai/sd-vae-ft-mse": ["config.json", "diffusion_pytorch_model.safetensors"],
            "public-data/insightface": ["models/buffalo_l/det_10g.onnx", "models/buffalo_l/2d106det.onnx"],
        },
        "repo_gb": {
            "ByteDance/LatentSync-1.6": 5.15,
            "stabilityai/sd-vae-ft-mse": 0.33,
            "public-data/insightface": 0.02,
        },
        "size_gb": 5.5,
        "vram_gb": 18.0,
        "licence": "Apache-2.0 code; OpenRAIL++-M weights; InsightFace face models: non-commercial research",
        "max_seconds": 30,
    },
}
LIPSYNC_NONE = "none"
DEFAULT_LIPSYNC = "latentsync"

# Listening: Whisper small (MIT licence, about 1 GB) turns a clip's sound track into timestamped text for "watching" a
# video. Optional: used only when it is downloaded (its Download button), never fetched on its own.
LISTEN_PRESETS = {
    "whisper-small": {
        "id": "whisper-small",
        "label": "Whisper small (listens to a video's sound)",
        "family": "whisper",
        "repo": "openai/whisper-small",
        "patterns": {
            "openai/whisper-small": [
                "config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
                "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
                "added_tokens.json", "special_tokens_map.json",
            ],
        },
        "size_gb": 1.1,
        "vram_gb": 1.5,
    },
}
DEFAULT_LISTEN = "whisper-small"

# Inpainting masks: CLIPSeg (CIDAS/clipseg-rd64-refined, Apache-2.0, about 0.6 GB) finds the region a request names
# ("her shirt", "the sky") so only that part of a picture is changed. It runs on the CPU (no VRAM, nothing beyond
# transformers). Optional: used only when it is downloaded (its Download button), never fetched on its own; without it
# an edit changes the whole picture lightly.
MASK_PRESETS = {
    "clipseg": {
        "id": "clipseg",
        "label": "CLIPSeg (finds the part of a picture to change, for inpainting)",
        "family": "clipseg",
        "repo": "CIDAS/clipseg-rd64-refined",
        "patterns": {
            "CIDAS/clipseg-rd64-refined": [
                "config.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json",
                "vocab.json", "merges.txt", "model.safetensors",
            ],
        },
        "size_gb": 0.6,
        "vram_gb": 0.0,
        "licence": "Apache-2.0",
    },
}
DEFAULT_MASK = "clipseg"


def music_preset(settings: dict | None) -> dict | None:
    """The music model the settings pick (an agent's `local_music_model`), or None for "none"."""
    key = str((settings or {}).get("local_music_model") or MUSIC_NONE).strip().lower()
    row = MUSIC_PRESETS.get(key)
    return dict(row) if row else None


def voice_preset(settings: dict | None) -> dict | None:
    """The voice model the settings pick (an agent's `local_voice_model`), or None for "none"."""
    key = str((settings or {}).get("local_voice_model") or VOICE_NONE).strip().lower()
    row = VOICE_PRESETS.get(key)
    return dict(row) if row else None


def lipsync_preset(settings: dict | None) -> dict | None:
    """The lip-sync model the settings pick (an agent's `local_lipsync_model`), or None for "none"."""
    key = str((settings or {}).get("local_lipsync_model") or LIPSYNC_NONE).strip().lower()
    row = LIPSYNC_PRESETS.get(key)
    return dict(row) if row else None


def audio_preset(settings: dict | None) -> dict | None:
    """The audio model the settings pick (an agent's `local_audio_model`), or None for "none"."""
    from waerhouse.features import video_to_audio_enabled

    if not video_to_audio_enabled(settings):
        return None
    key = str((settings or {}).get("local_audio_model") or AUDIO_NONE).strip().lower()
    row = AUDIO_PRESETS.get(key)
    return dict(row) if row else None


def _clamp_num(value, low, high, default, cast=float):
    try:
        number = cast(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))


def snap_frames(value, family: str = "wan21") -> int:
    """Wan needs 4k+1 frames, at most 81 (Wan 2.1) or 121 (Wan 2.2); a 4k+1 value in between is kept."""
    top = 121 if family == "wan22" else 81
    try:
        number = int(value)
    except (TypeError, ValueError):
        return (WAN22_FRAME_CHOICES if family == "wan22" else WAN_FRAME_CHOICES)[-1 if family == "wan22" else 0]
    number = max(5, min(number, top))
    if (number - 1) % 4:
        number = ((number - 1) // 4) * 4 + 1
    return number


def wan22_flow_shift(value, resolution) -> float:
    """The 5B's flow shift: 3.0 at 832x480, 4.0 at 960x544, 5.0 at 1280x704. A stored 5.0 below 720p is the old default
    (nobody chose it), so it follows the picture size; any other value the user set is kept."""
    res = str(resolution or "").strip().lower()
    res = res if res in WAN22_RESOLUTIONS else WAN22_DEFAULT_RESOLUTION
    auto = WAN22_FLOW_SHIFTS[res]
    if value is None or str(value).strip() == "":
        return auto
    number = round(_clamp_num(value, *SHIFT_RANGE, auto), 2)
    if res != "720p" and number == WAN22_FLOW_SHIFT:
        return auto
    return number


def normalize_video_quality(settings: dict | None) -> dict:
    """The Wan quality settings, clamped to sane ranges, with their defaults."""
    settings = settings or {}
    quality = settings.get("local_wan_quality")
    expand = settings.get("local_video_expand")
    return {
        "local_wan_quality": True if quality is None else bool(quality),
        "local_video_steps": int(_clamp_num(settings.get("local_video_steps"), *STEPS_RANGE, 30, int)),
        "local_video_guidance": round(_clamp_num(settings.get("local_video_guidance"), *GUIDANCE_RANGE, 5.0), 2),
        "local_video_flow_shift": round(_clamp_num(settings.get("local_video_flow_shift"), *SHIFT_RANGE,
                                                  WAN_FLOW_SHIFT_480P), 2),
        "local_video_frames": snap_frames(settings.get("local_video_frames") or WAN_FRAME_CHOICES[0]),
        "local_video_expand": True if expand is None else bool(expand),
        # Wan 2.2 5B has its own quality settings (more steps, 24 fps frames, 720P flow shift)
        "local_wan22_steps": int(_clamp_num(settings.get("local_wan22_steps"), *STEPS_RANGE, 50, int)),
        "local_wan22_guidance": round(_clamp_num(settings.get("local_wan22_guidance"), *GUIDANCE_RANGE, 5.0), 2),
        "local_wan22_flow_shift": wan22_flow_shift(settings.get("local_wan22_flow_shift"),
                                                   settings.get("local_wan22_resolution")),
        "local_wan22_frames": snap_frames(settings.get("local_wan22_frames") or WAN22_FRAME_CHOICES[-1], "wan22"),
        "local_wan22_resolution": (str(settings.get("local_wan22_resolution") or "").strip().lower()
                                   if str(settings.get("local_wan22_resolution") or "").strip().lower() in WAN22_RESOLUTIONS
                                   else WAN22_DEFAULT_RESOLUTION),
    }


WAN22_PARAMS = 5.0e9
WAN22_DIM, WAN22_LAYERS = 3072, 30
GPU_TFLOPS = 35.0e12  # sustained bf16 on a 24 GB consumer card (AMD RDNA3 class); an RTX 4090 is about 2x
WAN22_TFLOPS = 50.0e12  # effective rate for the 5B on this card, fitted to the measured 6.6-7.5 s/step at 832x480 x 121 frames


def wan22_tokens(preset: dict | None) -> int:
    """Transformer tokens: the VAE shrinks 4x in time and 16x in each side, the transformer patchifies 2x2."""
    preset = preset or {}
    frames = int(preset.get("frames") or 121)
    width = int(preset.get("width") or 704)
    height = int(preset.get("height") or 1280)
    return ((frames - 1) // 4 + 1) * max(1, height // 32) * max(1, width // 32)


def safe_cap_frames(preset: dict | None) -> int:
    """The most frames one run makes in GPU safe mode. Wan 2.1: 49. Wan 2.2 5B: as many as keep the run under
    WAN22_SAFE_TOKENS transformer tokens (49 at 1280x704, 121 at 832x480)."""
    preset = preset or {}
    if not (preset.get("family") == "wan22" or preset.get("id") == "wan-2.2-ti2v-5b"):
        return 49
    width = int(preset.get("width") or 704)
    height = int(preset.get("height") or 1280)
    per_latent_frame = max(1, height // 32) * max(1, width // 32)
    latent = max(2, WAN22_SAFE_TOKENS // per_latent_frame)
    return max(5, min(121, 4 * (latent - 1) + 1))


def estimate_video_seconds(preset: dict | None, *, card_gb: float = 24.0) -> int:
    """Rough wall-clock for one clip on a 24 GB card with the model fully on the GPU. A guide, not a promise:
    the first 33-frame, 30-step 480x832 Wan 1.3B run took about 3.5 minutes (loading included).
    Wan 2.2 5B is counted from FLOPs: 2 x params x tokens for the linear layers plus 4 x tokens^2 x dim x layers
    for attention, per pass, two passes (guidance) per step, at the effective rate fitted to real runs; plus loading
    and the VAE. Measured: 832x480, 121 frames, 50 steps = about 10 min (load 1 min, staging 20 s, denoise 5.5 min,
    decode 2.7 min)."""
    preset = preset or {}
    if preset.get("family") == "wan22" or preset.get("id") == "wan-2.2-ti2v-5b":
        steps = int(preset.get("steps") or 50)
        tokens = float(wan22_tokens(preset))
        per_pass = 2 * WAN22_PARAMS * tokens + 4 * tokens * tokens * WAN22_DIM * WAN22_LAYERS
        denoise = steps * 2 * per_pass / WAN22_TFLOPS
        decode = 40.0 + 1.0 * int(preset.get("frames") or 121)  # tiled float32 VAE decode: measured 2m45s for 121 frames
        return int(90.0 + denoise + decode)  # 90 s: load 34 GB of weights, encode, stage
    frames = int(preset.get("frames") or 33)
    steps = int(preset.get("steps") or 30)
    pixels = float(int(preset.get("width") or 480) * int(preset.get("height") or 832)) / float(480 * 832)
    seconds = 40.0 + 150.0 * (frames / 33.0) ** 1.25 * (steps / 30.0) * pixels  # load + denoise + decode
    if preset.get("id") == "wan-14b":
        seconds *= 8.0 if float(card_gb) >= 40 else 20.0  # 14B: about 10x the compute, and it must stream from RAM
    return int(seconds)


def estimate_video_vram_gb(preset: dict | None) -> float:
    """Peak VRAM of the model alone. 1.3B (bf16 weights 14.7 GB) fits on 24 GB; 81 frames add a little.
    Wan 2.2 5B: the text encoder (11.4 GB) runs alone, then leaves the GPU; the transformer (10 GB, bf16) and the
    float32 VAE (2.8 GB) work with activations that grow with the token count (VAE tiled)."""
    preset = preset or {}
    if preset.get("id") == "wan-14b" or "14b" in str(preset.get("repo") or "").lower():
        return 60.0  # bf16 weights alone are ~28 GB (transformer) + 11.4 GB (text encoder): never fully on a 24 GB card
    if preset.get("family") == "wan22" or preset.get("id") == "wan-2.2-ti2v-5b":
        tokens = float(wan22_tokens(preset))
        return round(10.0 + 2.8 + 1.0 + tokens / 27000.0 * 2.5 + 0.5, 1)  # ~17 GB at 121 frames of 1280x704
    frames = int(preset.get("frames") or 33)
    return round(17.0 + max(0, frames - 33) * 0.03, 1)


DEFAULT_IMAGE = "sdxl-base"
DEFAULT_VIDEO = "wan-2.2-ti2v-5b"  # the default local video model; a machine that can't run it uses SMALL_VIDEO
SMALL_VIDEO = "wan-1.3b"
UNKNOWN_IMAGE_GB = 10.0
UNKNOWN_VIDEO_GB = 40.0


def models_dir() -> Path:
    """settings models_dir, or data_dir()/models."""
    from waerhouse.paths import data_dir

    custom = ""
    try:
        from waerhouse.store import Store

        custom = str(Store().settings().get("models_dir") or "").strip()
    except Exception:
        custom = ""
    path = Path(custom).expanduser() if custom else data_dir() / "models"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # a missing drive is reported by the download preflight, not here
    return path


def free_disk_gb(path: Path | None = None) -> float:
    root = Path(path) if path else models_dir()
    try:
        root.mkdir(parents=True, exist_ok=True)
        return float(shutil.disk_usage(root).free) / float(1024 ** 3)
    except Exception:
        return 0.0


def _free_bytes(path: Path) -> int:
    try:
        return int(shutil.disk_usage(path).free)
    except Exception:
        return 0


def cache_folder(repo: str, root: Path | None = None) -> Path:
    safe = "models--" + str(repo or "").replace("/", "--")
    base = Path(root) if root else models_dir()
    direct = base / safe
    hub = base / "hub" / safe
    if hub.is_dir() and not direct.is_dir():
        return hub
    return direct


COMPLETE_MARK = ".waerhouse-complete"


def local_dir_for(repo: str, root: Path | None = None) -> Path:
    """Where a repo's files live: plain files, no symlinks and no HF cache layout."""
    base = Path(root) if root else models_dir()
    return base / "repos" / str(repo or "").strip().replace("/", "--")


def _legacy_downloaded(repo: str, root: Path | None = None) -> bool:
    folder = cache_folder(repo, root)
    snaps = folder / "snapshots"
    if not snaps.is_dir():
        return False
    try:
        for snap in snaps.iterdir():
            if not snap.is_dir():
                continue
            for _path in snap.rglob("*.safetensors"):
                return True
    except OSError:
        return False
    return False


def is_downloaded(repo: str, root: Path | None = None) -> bool:
    """True when the repo finished downloading (new folder layout) or sits in the old HF cache."""
    if not str(repo or "").strip():
        return False
    if (local_dir_for(repo, root) / COMPLETE_MARK).is_file():
        return True
    return _legacy_downloaded(repo, root)


def model_source(repo: str, root: Path | None = None) -> tuple[str, dict]:
    """(what to pass to from_pretrained, extra kwargs). Offline always."""
    base = Path(root) if root else models_dir()
    folder = local_dir_for(repo, base)
    if (folder / COMPLETE_MARK).is_file():
        return str(folder), {"local_files_only": True}
    return str(repo), {"cache_dir": str(base), "local_files_only": True}


def pick_video_model(vram_gb: float) -> dict:
    """Default stays Wan 1.3B. 14B is allowed at >= 20 GB. < 8 GB uses sequential offload."""
    vram = float(vram_gb or 0)
    row = dict(VIDEO_PRESETS["wan-1.3b"])
    row["allow_14b"] = vram >= 20
    row["allow_5b"] = vram >= 20
    row["sequential_offload"] = vram < 8
    row["cpu_offload"] = vram < 12
    return row


IMAGE_SIZES = (768, 1024, 1280)
IMAGE_STEPS_RANGE = {"chroma": (20, 50), "zimage": (4, 15)}
IMAGE_GUIDANCE_RANGE = {"chroma": (1.0, 7.0), "zimage": (0.0, 0.0)}  # Z-Image-Turbo is made for guidance 0
CHROMA_NEGATIVE = (
    "low quality, ugly, unfinished, out of focus, deformed, disfigure, blurry, smudged, restricted palette, "
    "flat colors, child, children, minor, childlike, young-looking"
)
_IMAGE_KEYS = {"chroma": "local_chroma", "zimage": "local_zimage"}


def normalize_image_quality(settings: dict | None) -> dict:
    """Each image model's own steps, guidance and size (the model card's recommendations are the defaults)."""
    settings = settings or {}
    out = {}
    for family, prefix in _IMAGE_KEYS.items():
        base = IMAGE_PRESETS["chroma1-hd" if family == "chroma" else "z-image-turbo"]
        out[f"{prefix}_steps"] = int(_clamp_num(settings.get(f"{prefix}_steps"), *IMAGE_STEPS_RANGE[family],
                                               base["steps"], int))
        out[f"{prefix}_guidance"] = round(_clamp_num(settings.get(f"{prefix}_guidance"), *IMAGE_GUIDANCE_RANGE[family],
                                                    base["guidance"]), 2)
        size = int(_clamp_num(settings.get(f"{prefix}_size"), IMAGE_SIZES[0], IMAGE_SIZES[-1], base["size"], int))
        out[f"{prefix}_size"] = min(IMAGE_SIZES, key=lambda choice: abs(choice - size))
    return out


def estimate_image_seconds(preset: dict | None, *, card_gb: float = 24.0) -> int:
    """Rough wall-clock for one picture on a 24 GB card, counted from FLOPs like the Wan 2.2 estimate:
    2 x params x tokens (linear layers) + 4 x tokens^2 x dim x layers (attention) per pass, a second pass per step
    when there is guidance, at ~35 TFLOPS; plus loading the weights (and moving them when CPU offload is used)."""
    preset = preset or {}
    family = preset.get("family")
    if family not in ("chroma", "zimage"):
        steps = int(preset.get("steps") or 30)
        return int(25 + steps * (1.2 if int(preset.get("size") or 1024) >= 1024 else 0.4))
    size = int(preset.get("size") or 1024)
    tokens = float((size // 16) ** 2 + 512)  # VAE 8x, patch 2x2; plus the text tokens
    params = float(preset.get("params_b") or 8.9) * 1e9
    dim, layers = (3072, 57) if family == "chroma" else (3840, 30)
    per_pass = 2 * params * tokens + 4 * tokens * tokens * dim * layers
    passes = 2 if float(preset.get("guidance") or 0) > 1.0 else 1
    steps = int(preset.get("steps") or 30)
    offload = float(preset.get("vram_gb") or 0) > float(card_gb) - 2
    load = float(preset.get("size_gb") or 20) * (3.0 if offload else 1.5)  # about 3 s per GB streamed in
    return int(load + steps * passes * per_pass / GPU_TFLOPS + 10)


def estimate_image_vram_gb(preset: dict | None, *, card_gb: float = 24.0) -> float:
    """Peak VRAM: everything on the GPU on a big card, else the CPU-offload peak (the biggest component plus work)."""
    preset = preset or {}
    full = float(preset.get("vram_gb") or 9.0)
    peak = float(preset.get("offload_peak_gb") or full)
    return round(full if full <= float(card_gb) - 4 else peak, 1)


def image_preset(settings: dict | None) -> dict:
    settings = settings or {}
    custom = str(settings.get("local_image_repo") or "").strip()
    if custom:
        row = dict(IMAGE_PRESETS[DEFAULT_IMAGE])
        row["id"] = "custom"
        row["repo"] = custom
        row["size_gb"] = UNKNOWN_IMAGE_GB
        row["vram_gb"] = 10.0
        row.pop("unet_repo", None)
        return row
    key = str(settings.get("local_image_preset") or DEFAULT_IMAGE).strip() or DEFAULT_IMAGE
    row = dict(IMAGE_PRESETS.get(key) or IMAGE_PRESETS[DEFAULT_IMAGE])
    family = row.get("family")
    if family in _IMAGE_KEYS:
        q = normalize_image_quality(settings)
        prefix = _IMAGE_KEYS[family]
        row["steps"] = q[f"{prefix}_steps"]
        row["guidance"] = q[f"{prefix}_guidance"]
        row["size"] = q[f"{prefix}_size"]
        if family == "chroma":
            row["negative_prompt"] = CHROMA_NEGATIVE
    return row


def video_preset(settings: dict | None, vram_gb: float = 0) -> dict:
    row = _video_row(settings, vram_gb)
    return _with_quality(row, settings)


def _with_quality(row: dict, settings: dict | None) -> dict:
    """Steps, guidance, frames and the Wan quality extras (scheduler shift, negative prompt) from settings."""
    q = normalize_video_quality(settings)
    prefix = "local_wan22" if row.get("family") == "wan22" else "local_video"
    if row.get("family") == "wan22":
        wide, short = WAN22_RESOLUTIONS[q["local_wan22_resolution"]]
        row["width"], row["height"] = short, wide  # stored portrait, like the 1.3B's 480x832
        row["resolution"] = q["local_wan22_resolution"]
    row["steps"] = q[f"{prefix}_steps"]
    row["guidance"] = q[f"{prefix}_guidance"]
    row["frames"] = q[f"{prefix}_frames"]
    row["quality"] = bool(q["local_wan_quality"])
    row["expand_prompt"] = bool(q["local_video_expand"])
    if row["quality"]:
        row["flow_shift"] = q[f"{prefix}_flow_shift"]
        row["negative_prompt"] = WAN_NEGATIVE_PROMPT
    else:
        row.pop("flow_shift", None)
        row.pop("negative_prompt", None)
    return row


def _video_row(settings: dict | None, vram_gb: float = 0) -> dict:
    settings = settings or {}
    picked = pick_video_model(vram_gb)
    custom = str(settings.get("local_video_repo") or "").strip()
    if custom:
        row = dict(VIDEO_PRESETS[SMALL_VIDEO])
        row["id"] = "custom"
        row["repo"] = custom
        row["size_gb"] = UNKNOWN_VIDEO_GB
        row["vram_gb"] = 24.0
        if "14b" in custom.lower():
            row["vram_gb"] = 60.0
            row["always_offload"] = True
            row["size_gb"] = float(VIDEO_PRESETS["wan-14b"]["size_gb"])
        row["sequential_offload"] = bool(picked.get("sequential_offload")) and not row.get("always_offload")
        row["cpu_offload"] = bool(picked.get("cpu_offload"))
        return row
    key = str(settings.get("local_video_preset") or DEFAULT_VIDEO).strip() or DEFAULT_VIDEO
    if key == "wan-14b" and not picked.get("allow_14b"):
        key = SMALL_VIDEO
    if key == "wan-2.2-ti2v-5b" and not picked.get("allow_5b"):
        key = SMALL_VIDEO
    row = dict(VIDEO_PRESETS.get(key) or VIDEO_PRESETS[SMALL_VIDEO])
    if row.get("id") == "wan-14b":
        # 28 GB of bf16 transformer cannot sit on a 24 GB card, so whole-model offload (which needs the
        # whole transformer on the GPU) would run out of memory: stream it layer by layer instead.
        row["always_offload"] = True
        row["sequential_offload"] = float(vram_gb or 0) < 40
    else:
        row["sequential_offload"] = bool(picked.get("sequential_offload"))
    row["cpu_offload"] = bool(picked.get("cpu_offload")) or bool(row.get("always_offload"))
    row["allow_14b"] = bool(picked.get("allow_14b"))
    row["allow_5b"] = bool(picked.get("allow_5b"))
    return row


def estimate_gb(preset: dict | None) -> float:
    return float((preset or {}).get("size_gb") or 0)


def preset_repos(preset: dict) -> list[str]:
    repos = []
    repo = str((preset or {}).get("repo") or "").strip()
    if repo:
        repos.append(repo)
    extra = str((preset or {}).get("unet_repo") or "").strip()
    if extra and extra not in repos:
        repos.append(extra)
    for more in (preset or {}).get("extra_repos") or []:
        more = str(more or "").strip()
        if more and more not in repos:
            repos.append(more)
    return repos


def preset_ready(preset: dict, root: Path | None = None) -> bool:
    repos = preset_repos(preset)
    return bool(repos) and all(is_downloaded(repo, root) for repo in repos)


_SDXL_FP16 = [
    "*.json",
    "*.txt",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/model.fp16.safetensors",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]
_SDXL_REPOS = {"stabilityai/stable-diffusion-xl-base-1.0", "stabilityai/sdxl-turbo"}


# Repos that also hold a single-file copy of the model: only the diffusers folders are downloaded.
_SPLIT_REPOS = {
    "lodestones/Chroma1-HD": [
        "*.json", "*.txt", "*.model",
        "text_encoder/*.safetensors", "transformer/*.safetensors", "vae/*.safetensors",
    ],
}


def patterns_for(repo: str, preset: dict | None = None) -> list[str]:
    """Only the files we load: fp16 SDXL parts (about 6.5 GB, not the 40 GB of every copy)."""
    preset = preset or {}
    own = (preset.get("patterns") or {}).get(repo)
    if own:
        return list(own)
    if repo and repo == str(preset.get("unet_repo") or "") and preset.get("unet_file"):
        return [str(preset["unet_file"])]
    if repo in _SDXL_REPOS:
        return list(_SDXL_FP16)
    if repo in _SPLIT_REPOS:
        return list(_SPLIT_REPOS[repo])
    return list(ALLOW_PATTERNS)


def folder_bytes(path: Path) -> int:
    total = 0
    try:
        for item in Path(path).rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    except OSError:
        pass
    return total


def drive_label(path: Path) -> str:
    path = Path(path)
    return path.drive or path.anchor or str(path)


def _gb(n: float) -> str:
    return f"{n:.1f} GB"


def plan_download(preset: dict, root: Path | None = None) -> dict:
    """Exact numbers before anything starts. Counts bytes already on disk (resume)."""
    root = Path(root) if root else models_dir()
    need_total = estimate_gb(preset)
    have = 0.0
    for repo in preset_repos(preset):
        have += folder_bytes(local_dir_for(repo, root)) / float(1024 ** 3)
    remaining = max(0.0, need_total - have)
    required = remaining + DISK_MARGIN_GB if remaining > 0 else 0.0
    free = _free_bytes(root) / float(1024 ** 3)
    where = drive_label(root)
    ok = free >= required
    message = ""
    if not ok:
        message = (
            f"Not enough disk space on {where} for the {preset.get('id') or 'model'} download: "
            f"needs about {_gb(required)} ({_gb(remaining)} to download + {_gb(DISK_MARGIN_GB)} spare), "
            f"{_gb(free)} free. Free up space or pick a Models folder on another drive "
            f"(Settings > Local media > Models folder > Browse)."
        )
    return {
        "ok": ok,
        "required_gb": round(required, 2),
        "free_gb": round(free, 2),
        "download_gb": round(remaining, 2),
        "drive": where,
        "folder": str(root),
        "message": message,
    }


def explain_download_error(exc: BaseException, root: Path | None = None) -> str:
    """Plain words for the common Windows download failures. No tokens, no URLs."""
    text = " ".join(str(exc).split())
    low = text.lower()
    code = getattr(exc, "errno", None)
    winerr = getattr(exc, "winerror", None)
    where = drive_label(Path(root) if root else models_dir())
    if code == 28 or winerr == 112 or "no space left" in low or "not enough space" in low:
        return f"The disk filled up on {where} while downloading. Free up space or choose another Models folder."
    if winerr in (3, 206) or "path too long" in low or "filename or extension is too long" in low:
        return "A file path was too long for Windows. Choose a shorter Models folder, like D:\\models."
    if winerr in (5, 1314) or code == 13 or "access is denied" in low or "permission" in low:
        return "Windows would not let Waerhouse write there. Choose a Models folder you own."
    if winerr == 21 or "device is not ready" in low or "cannot find the path" in low:
        return "The Models folder's drive is not available."
    name = type(exc).__name__
    if "cancel" in name.lower():
        return "Download cancelled. Press Download again to resume where it stopped."
    if name in {"ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout", "ChunkedEncodingError"} or "connection" in low:
        return "Could not reach huggingface.co. Check the connection and press Download again to resume."
    if "404" in low or "repository not found" in low:
        return "That model id was not found on Hugging Face."
    if "401" in low or "403" in low or "gated" in low:
        return "Hugging Face refused access to that model (it may need a login or be gated)."
    return f"{name}: {text[:160]}" if text else name


class DownloadCancelled(Exception):
    pass


class _Progress:
    """Progress of one snapshot_download, from the bytes actually on disk.

    The hub's byte bars are only used to learn the total and to notice a cancel: they can
    count a file twice (retries, resumes). The repo folder, `.incomplete` files included,
    is the truth. The total is the larger of the expected size, the bars' total, and what
    is on disk, and the percentage stays under 100 until the download finishes.
    """

    def __init__(self, cb, cancel: threading.Event | None = None, *, folder: Path | None = None, expected_bytes: int = 0):
        self.cb = cb
        self.cancel = cancel
        self.folder = Path(folder) if folder else None
        self.expected = int(expected_bytes or 0)
        self.lock = threading.Lock()
        self.bars: dict[int, list] = {}
        self.files = [0, 0]
        self.last = 0.0
        self.last_text = ""

    def register(self, bar_id, unit, total):
        with self.lock:
            if unit == "B":
                self.bars[bar_id] = [0, int(total or 0)]
            else:
                self.files = [0, int(total or 0)]

    def disk_bytes(self) -> int:
        return folder_bytes(self.folder) if self.folder is not None else 0

    def text(self) -> str:
        with self.lock:
            bars_done = sum(r[0] for r in self.bars.values())
            bars_total = sum(r[1] for r in self.bars.values())
        done = self.disk_bytes() if self.folder is not None else bars_done
        total = max(self.expected, bars_total, done)
        gb = float(1024 ** 3)
        if not total:
            return f"Downloading {done / gb:.2f} GB"
        pct = min(99, int(100 * done / total))
        return f"Downloading {done / gb:.2f} / {total / gb:.2f} GB ({pct}%)"

    def add(self, bar_id, unit, n):
        if self.cancel is not None and self.cancel.is_set():
            raise DownloadCancelled("cancelled")
        with self.lock:
            if unit == "B":
                row = self.bars.get(bar_id)
                if row is not None:
                    row[0] += int(n or 0)
            else:
                self.files[0] += int(n or 0)
            now = time.monotonic()
            if not self.cb or now - self.last < 0.5:
                return
            self.last = now
        text = self.text()
        if text != self.last_text:
            self.last_text = text
            self.cb(text)


def _shim_factory(progress: _Progress):
    """A silent tqdm subclass (the hub calls many tqdm methods) that feeds `progress`."""
    from huggingface_hub.utils import tqdm as hub_tqdm

    class Shim(hub_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            self._wh_unit = str(kwargs.get("unit") or "")
            super().__init__(*args, **kwargs)
            self._wh_id = id(self)
            progress.register(self._wh_id, self._wh_unit, kwargs.get("total") or 0)
            initial = int(kwargs.get("initial") or 0)
            if initial:
                progress.add(self._wh_id, self._wh_unit, initial)

        def update(self, n=1):
            try:
                step = int(n or 0)
            except (TypeError, ValueError):
                step = 1
            progress.add(self._wh_id, self._wh_unit, step)
            return True

    return Shim


def download(
    repo: str,
    progress_cb=None,
    *,
    estimate_gb_value: float | None = None,
    preset: dict | None = None,
    cancel: threading.Event | None = None,
    detail: list | None = None,
) -> str:
    """'' on success. 'disk' when free space is short (message in `detail`), 'cancelled', or 'error'.

    Files go to models/repos/<repo> as plain files (no symlinks, no HF cache), so it works on
    Windows without Developer Mode. Interrupted downloads resume where they stopped.
    """
    repo = str(repo or "").strip()
    if not repo:
        return "error"
    root = models_dir()
    if is_downloaded(repo, root):
        if progress_cb:
            progress_cb("already downloaded")
        return ""
    sub = dict(preset or {})
    if estimate_gb_value is not None:
        sub = {"id": sub.get("id") or repo, "size_gb": float(estimate_gb_value), "repo": repo}
    elif not sub:
        sub = {"id": repo, "size_gb": UNKNOWN_IMAGE_GB, "repo": repo}
    plan = plan_download({**sub, "repo": repo, "unet_repo": ""}, root)
    if not plan["ok"]:
        if detail is not None:
            detail.append(plan["message"])
        return "disk"
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        if detail is not None:
            detail.append("The Hugging Face downloader is not installed. Run Install local image support first.")
        return "missing-hub"
    folder = local_dir_for(repo, root)
    progress = _Progress(
        progress_cb,
        cancel,
        folder=folder,
        expected_bytes=int(float(sub.get("size_gb") or 0) * (1024 ** 3)),
    )
    try:
        folder.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo,
            local_dir=str(folder),
            allow_patterns=patterns_for(repo, preset),
            tqdm_class=_shim_factory(progress),
            local_files_only=False,
        )
        (folder / COMPLETE_MARK).write_text("ok", encoding="utf-8")
    except Exception as exc:  # DownloadCancelled is an Exception
        cancelled = isinstance(exc, DownloadCancelled) or (cancel is not None and cancel.is_set())
        message = explain_download_error(DownloadCancelled("cancelled") if cancelled else exc, root)
        if detail is not None:
            detail.append(message)
        if progress_cb:
            progress_cb(message)
        return "cancelled" if cancelled else "error"
    return ""


def download_preset(
    preset: dict,
    progress_cb=None,
    *,
    cancel: threading.Event | None = None,
    detail: list | None = None,
) -> str:
    """Download every repo in a preset. Returns '' or an error code ('disk' included)."""
    root = models_dir()
    plan = plan_download(preset, root)
    if not plan["ok"]:
        if detail is not None:
            detail.append(plan["message"])
        return "disk"
    repos = preset_repos(preset)
    if not repos:
        return "error"
    default_share = estimate_gb(preset) / max(1, len(repos))
    for repo in repos:
        share = float((preset.get("repo_gb") or {}).get(repo) or default_share)
        if is_downloaded(repo, root):
            if progress_cb:
                progress_cb(f"{repo} already downloaded")
            continue
        if progress_cb:
            progress_cb(f"Starting {repo}")
        err = download(repo, progress_cb, estimate_gb_value=share, preset=preset, cancel=cancel, detail=detail)
        if err:
            return err
    return ""
