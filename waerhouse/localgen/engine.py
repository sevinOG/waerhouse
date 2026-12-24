"""Local SDXL and Wan pipelines. Torch and Diffusers import only inside functions.

Weights are never downloaded unless the caller passes allow_download=True.
The stock Diffusers safety checker is turned off; Waerhouse's own output
checker (safety/output_check.py local VL) replaces it.
"""

from __future__ import annotations

import gc
import io
import logging
import os
from dataclasses import dataclass
import sys
import threading
import time
from pathlib import Path

from waerhouse.localgen.vram import log_vram
from waerhouse.winproc import KillOnCloseJob, hidden_kwargs

STATIC_MOTION = 0.5  # mean frame-to-frame change below which a continued part counts as frozen
_LOG = logging.getLogger("waerhouse.localgen")
BUSY_WAIT_S = 30
IN_WORKER = False  # True inside the one-shot generation process
WORKDIR = ""  # the parent's private temp folder for this job; the parent burns it afterwards
SETTLE_S = 2.0  # after the generation process exits, before any other GPU model loads
EXIT_GRACE_S = 20.0   # after its result line the worker must exit on its own within this, or it is killed
EOF_GRACE_S = 3.0     # the worker is gone but its pipe is still open (a grandchild holds it)
KILL_WAIT_S = 20.0    # wait for a killed process tree to really be gone
GPU_FREE_WAIT_S = 20.0  # after the worker exits, wait for the GPU memory it held to come back
GPU_FREE_SLACK_GB = 1.5
_VRAM_CACHE = {"t": 0.0, "v": None}


class ModelMissing(RuntimeError):
    """The repo is not in the local models folder."""

    def __init__(self, repo: str, size_gb: float = 0):
        self.repo = str(repo or "")
        self.size_gb = float(size_gb or 0)
        super().__init__(f"model missing: {self.repo}")


class Busy(RuntimeError):
    """Another local generation still holds the engine lock."""


def _vram_gb() -> float:
    now = time.time()
    cached = _VRAM_CACHE.get("v")
    if cached is not None and now - float(_VRAM_CACHE.get("t") or 0) < 30:
        return float(cached)
    value = 0.0
    try:
        from waerhouse.localgen.hardware import detect_gpu

        value = float(detect_gpu().get("vram_gb") or 0)
    except Exception:
        value = 0.0
    _VRAM_CACHE["v"] = value
    _VRAM_CACHE["t"] = now
    return value


def _settings() -> dict:
    """The app-wide settings with the generating agent's own generation settings laid over them."""
    try:
        from waerhouse.store import Store

        base = Store().settings()
    except Exception:
        base = {}
    from waerhouse.localgen.gen_settings import current_gen

    return {**base, **current_gen()}


def _round8(value: int) -> int:
    value = max(64, int(value or 0))
    return max(64, (value // 8) * 8)


class GenerationCancelled(RuntimeError):
    pass


SLICE_THRESHOLD_BYTES = 1 << 30   # an attention score matrix bigger than this is computed in pieces
SLICE_CHUNK_BYTES = 512 << 20     # ... of about this size


def install_sliced_attention(threshold: int | None = None, chunk_bytes: int | None = None) -> bool:
    """Make torch's scaled_dot_product_attention work on the queries in slices when its score matrix would be big.

    Where the GPU has no memory-efficient attention kernel, torch builds the whole (queries x keys) score matrix
    per head: for Wan 2.2 5B at 11,000 tokens that is 6 GB and more (twice with the softmax), which is what pushed
    the card past its 24 GB and into slow system memory. Slicing the queries gives exactly the same result (the
    softmax is over the keys of each query) with a flat, small footprint. Returns True when it was installed."""
    try:
        import math

        import torch
        import torch.nn.functional as F
    except Exception:
        return False
    threshold = int(SLICE_THRESHOLD_BYTES if threshold is None else threshold)
    chunk_bytes = int(SLICE_CHUNK_BYTES if chunk_bytes is None else chunk_bytes)
    original = F.scaled_dot_product_attention
    if getattr(original, "_waerhouse_sliced", False):
        return False

    def sliced(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        extra = {"enable_gqa": True} if enable_gqa else {}
        try:
            q_len, k_len = int(query.shape[-2]), int(key.shape[-2])
            lead = int(math.prod(query.shape[:-2]))
            size = lead * q_len * k_len * int(query.element_size())
            big = query.dim() >= 3 and not is_causal and not dropout_p and size > threshold
        except Exception:
            big = False
        if not big:
            return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                            scale=scale, **extra)
        step = max(128, int(chunk_bytes // max(1, lead * k_len * int(query.element_size()))))
        pieces = []
        for start in range(0, q_len, step):
            mask = attn_mask
            if mask is not None and mask.dim() >= 2 and mask.shape[-2] == q_len and q_len > 1:
                mask = mask[..., start:start + step, :]
            pieces.append(original(query[..., start:start + step, :], key, value, attn_mask=mask, dropout_p=0.0,
                                   is_causal=False, scale=scale, **extra))
        return torch.cat(pieces, dim=-2)

    sliced._waerhouse_sliced = True
    sliced._waerhouse_original = original
    F.scaled_dot_product_attention = sliced
    return True


def sdpa_is_sliced() -> bool:
    """True when torch's attention function is the sliced one installed by install_sliced_attention."""
    try:
        import torch.nn.functional as F

        return bool(getattr(F.scaled_dot_product_attention, "_waerhouse_sliced", False))
    except Exception:
        return False


_COMPONENTS = ("transformer", "unet", "text_encoder", "vae")


def component_report(pipe) -> dict:
    """{name: {'dtype', 'device', 'gb'}} for each big part of a pipeline: the dtype that holds most of its bytes,
    where it sits, and how big it is. Parts that are not torch modules are skipped."""
    report = {}
    for name in _COMPONENTS:
        part = getattr(pipe, name, None)
        if part is None or not hasattr(part, "parameters"):
            continue
        try:
            by_dtype: dict = {}
            device = ""
            for param in part.parameters():
                by_dtype[str(param.dtype).replace("torch.", "")] = by_dtype.get(
                    str(param.dtype).replace("torch.", ""), 0) + param.numel() * param.element_size()
                device = device or str(param.device)
            if not by_dtype:
                continue
            main = max(by_dtype, key=by_dtype.get)
            report[name] = {"dtype": main, "device": device, "gb": round(sum(by_dtype.values()) / float(1 << 30), 1)}
        except Exception:
            continue
    return report


def enforce_dtypes(pipe, dtype, preset: dict) -> list[str]:
    """Make the transformer and the text encoder hold `dtype` (bf16/fp16) and the Wan VAE float32, whatever the
    loader did. Parameters a model keeps in float32 on purpose (_keep_in_fp32_modules: norms, timestep embedders)
    are left alone. Returns what it changed, for the log."""
    import torch

    changed = []
    wanted = {"transformer": dtype, "unet": dtype, "text_encoder": dtype}
    if "wan" in str(preset.get("repo") or "").lower():
        wanted["vae"] = torch.float32
    for name, target in wanted.items():
        part = getattr(pipe, name, None)
        if part is None or not hasattr(part, "named_parameters") or target is None or target == torch.float32 and name != "vae":
            continue
        keep = list(getattr(part, "_keep_in_fp32_modules", None) or [])
        count = 0
        for pname, param in part.named_parameters():
            if not param.is_floating_point() or param.dtype == target:
                continue
            if target != torch.float32 and param.dtype != torch.float32:
                continue  # only a float32 copy of a 16-bit model is wrong; leave other dtypes
            if target != torch.float32 and any(k in pname for k in keep):
                continue
            param.data = param.data.to(target)
            count += 1
        if count:
            changed.append(f"{name}: {count} tensors to {str(target).replace('torch.', '')}")
    return changed


class EditUnsupported(RuntimeError):
    """The image model in use can't edit an existing picture (no image-to-image pipeline for it)."""


EDIT_STRENGTH = 0.5  # how far an edit may depart from the source picture (1.0 = ignore it); an agent's Edit strength


def edit_options(edit: dict | None) -> dict:
    """The preset keys of an edit: mode (edit | inpaint), strength, the plain-edit strength, region. Missing values come
    from the generating agent's Edit strength."""
    from waerhouse.edit_intent import INPAINT, clamp_strength

    edit = dict(edit or {})
    base = clamp_strength(edit.get("base_strength") or _settings().get("local_edit_strength"), EDIT_STRENGTH)
    mode = "inpaint" if str(edit.get("mode") or "") == INPAINT and str(edit.get("region") or "").strip() else "edit"
    try:
        strength = float(edit.get("strength") or base)
    except (TypeError, ValueError):
        strength = base
    return {"edit_mode": mode, "edit_strength": round(max(0.1, min(0.95, strength)), 2), "edit_base_strength": base,
            "edit_region": str(edit.get("region") or "").strip()[:120] if mode == "inpaint" else ""}


def _edit_wh(size: tuple[int, int], preset: dict) -> tuple[int, int]:
    """The edit's size: the source's own shape, its long side the model's size (at most 1024), on the model's grid."""
    width, height = max(1, int(size[0])), max(1, int(size[1]))
    top = min(int(preset.get("size") or 1024), 1024)
    multiple = max(8, int(preset.get("multiple") or 8))
    scale = top / float(max(width, height))

    def snap(value: float) -> int:
        return max(multiple, int(round(value / multiple)) * multiple)

    return snap(width * scale), snap(height * scale)


def _named_variant(pipe, suffix: str):
    """ChromaPipeline -> ChromaImg2ImgPipeline / ChromaInpaintPipeline, sharing the loaded weights, or None. The
    diffusers Auto pipelines don't list Chroma, so its own classes are looked up by name."""
    try:
        import diffusers

        name = type(pipe).__name__
        if not name.endswith("Pipeline"):
            return None
        cls = getattr(diffusers, name[: -len("Pipeline")] + suffix + "Pipeline", None)
        return _from_pipe_same_dtype(cls, pipe) if cls is not None else None
    except Exception as exc:
        _LOG.warning("%s pipeline unavailable: %s", suffix, type(exc).__name__)
        return None


def _pipe_dtype(pipe):
    """The floating dtype the loaded pipeline's main model runs in (bfloat16 for Chroma), or None."""
    for name in ("transformer", "unet"):
        module = getattr(pipe, name, None)
        dtype = getattr(module, "dtype", None)
        if dtype is not None and getattr(dtype, "is_floating_point", False):
            return dtype
    dtype = getattr(pipe, "dtype", None)
    return dtype if getattr(dtype, "is_floating_point", False) else None


def _dtypes_of(pipe) -> dict:
    """{component name: floating dtype} of a pipeline's torch modules."""
    out = {}
    for name, module in (getattr(pipe, "components", None) or {}).items():
        dtype = getattr(module, "dtype", None)
        if dtype is not None and getattr(dtype, "is_floating_point", False) and callable(getattr(module, "to", None)):
            out[name] = dtype
    return out


def _from_pipe_same_dtype(cls, pipe):
    """`cls.from_pipe(pipe)` that leaves the shared weights in the dtypes they were loaded in.

    diffusers' `DiffusionPipeline.from_pipe` ends with `new_pipeline.to(dtype=dtype)`, dtype defaulting to float32
    when none is passed. The modules are SHARED with the loaded pipeline, so a bare `from_pipe` upcast Chroma's bf16
    transformer (16.6 GB) to float32 (33.2 GB) and its text encoder to 17.8 GB, in place: on a 24 GB card the edit
    spilled out of VRAM into shared memory (peak 33.9 GB, 150-280 s per step) with CPU offload on and working. The
    main model's dtype is passed (`dtype`, or `torch_dtype` on older diffusers), and every module is then put back to
    the dtype it had before (`_restore_dtypes`; e.g. a VAE kept in float32 stays float32)."""
    before = _dtypes_of(pipe)
    dtype = _pipe_dtype(pipe)
    runner = None
    if dtype is not None:
        for key in ("dtype", "torch_dtype"):
            try:
                runner = cls.from_pipe(pipe, **{key: dtype})
                break
            except TypeError:
                continue  # this diffusers doesn't take that keyword (it reached the pipeline's __init__)
    if runner is None:
        runner = cls.from_pipe(pipe)
    _restore_dtypes(runner, before)
    return runner


def _restore_dtypes(runner, before: dict) -> list[str]:
    """Cast each of `runner`'s modules back to the dtype it had in the loaded pipeline (`before`). They are the same
    module objects, so this also repairs the loaded pipeline. Returns what had to be fixed."""
    fixed = []
    for name, module in (getattr(runner, "components", None) or {}).items():
        want = before.get(name)
        current = getattr(module, "dtype", None)
        if want is None or current is None or current == want:
            continue
        try:
            module.to(dtype=want)
            fixed.append(f"{name} {current}->{want}")
        except Exception as exc:
            _LOG.warning("couldn't cast %s back to %s: %s", name, want, type(exc).__name__)
    if fixed:
        _LOG.warning("edit pipeline changed the weights' dtype; cast back: %s", ", ".join(fixed))
    return fixed


def _make_i2i(pipe):
    """The image-to-image form of a loaded text-to-image pipeline (it shares the loaded weights), or None."""
    try:
        from diffusers import AutoPipelineForImage2Image

        before = _dtypes_of(pipe)
        runner = AutoPipelineForImage2Image.from_pipe(pipe)
        _restore_dtypes(runner, before)
        return runner
    except Exception as exc:
        _LOG.info("auto image-to-image unavailable (%s); trying the model's own", type(exc).__name__)
    runner = _named_variant(pipe, "Img2Img")
    if runner is None:
        _LOG.warning("image-to-image unavailable for %s", type(pipe).__name__)
    return runner


def _make_inpaint(pipe):
    """The inpainting form of a loaded text-to-image pipeline (shares the weights), or None (then a masked
    image-to-image is used: the whole picture is redrawn and only the masked part is kept)."""
    try:
        from diffusers import AutoPipelineForInpainting

        before = _dtypes_of(pipe)
        runner = AutoPipelineForInpainting.from_pipe(pipe)
        _restore_dtypes(runner, before)
        return runner
    except Exception as exc:
        _LOG.info("auto inpainting unavailable (%s); trying the model's own", type(exc).__name__)
    return _named_variant(pipe, "Inpaint")


class WeightsDontFit(RuntimeError):
    """After loading, the model's weights alone leave no room on the card to work."""


def gpu_memory_gb() -> tuple[float, float] | None:
    """(allocated by torch, total) in GB on the first GPU, or None without one."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        total = float(torch.cuda.get_device_properties(0).total_memory) / float(1 << 30)
        return float(torch.cuda.memory_allocated()) / float(1 << 30), total
    except Exception:
        return None


WORK_ROOM_GB = 1.5  # the least a run needs besides its weights (activations, sliced attention, the VAE tile)


def check_weights_fit(stage: str, name: str = "video model") -> tuple[float, float] | None:
    """Log the memory torch holds after loading/staging and stop the run, before it starts, when the weights alone
    are over the card: past that point the driver pushes them into system memory and every step takes minutes."""
    reading = gpu_memory_gb()
    if reading is None:
        return None
    allocated, total = reading
    try:
        log_vram(f"{stage} memory", allocated=f"{allocated:.1f}GB", card=f"{total:.1f}GB")
    except Exception:
        pass
    if allocated + WORK_ROOM_GB > total:
        raise WeightsDontFit(
            f"The {name} holds {allocated:.1f} GB on the GPU after loading; the card has {total:.1f} GB, so it would "
            "spill into system memory and crawl."
        )
    return reading


def _alloc_gb() -> str:
    reading = gpu_memory_gb()
    return f"{reading[0]:.1f}GB" if reading else "n/a"


_STEP = {"t": 0.0, "n": 0, "kind": ""}


def _peak_gb() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"{torch.cuda.max_memory_allocated() / float(1 << 30):.1f}GB"
    except Exception:
        pass
    return ""


def _log_step(pipe, step) -> None:
    """One line in gpu.log every few steps with the time per step and the memory the card is using, so a slow or
    spilling run shows up while it runs instead of only as a long wait."""
    import time

    now = time.time()
    if step == 0 or now - _STEP["t"] > 600:
        _STEP["t"], _STEP["n"] = now, 0
        started = now
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()  # the peak below is this run's, not the whole process's
        except Exception:
            pass
    else:
        started = _STEP["t"]
    done = int(step) + 1
    total = int(getattr(pipe, "_num_timesteps", 0) or 0)
    if done in (1, 2, 3) or done % 5 == 0 or (total and done == total):
        per = (now - started) / max(1, done - 1) if done > 1 else 0.0
        peak = _peak_gb()
        try:
            log_vram(f"step {done}/{total or '?'} {per:.1f}s per step" if per else f"step {done}/{total or '?'}",
                     peak_allocated=peak, run=_STEP.get("kind", ""))
        except Exception:
            pass


def _cancel_callback(pipe, step, timestep, callback_kwargs):
    """Runs between diffusion steps: stop at once when the job was cancelled or timed out."""
    try:
        _log_step(pipe, step)
    except Exception:
        pass
    try:
        from waerhouse.gpu_scheduler import get_scheduler

        if get_scheduler().is_cancelled():
            raise GenerationCancelled("cancelled")
    except GenerationCancelled:
        raise
    except Exception:
        pass
    return callback_kwargs


def _frames(preset: dict) -> int:
    """Default 33 frames at 480p. Safe mode never goes past 49 (long kernels trip the driver watchdog)."""
    from waerhouse.localgen.models import safe_cap_frames

    frames = int(preset.get("frames") or 33)
    return min(frames, safe_cap_frames(preset)) if gpu_safe_mode() else frames


def _image_wh(preset: dict, aspect: str) -> tuple[int, int]:
    base = int(preset.get("size") or 1024)
    multiple = int(preset.get("multiple") or 8)
    ratios = {
        "": (1, 1),
        "1:1": (1, 1),
        "16:9": (16, 9),
        "9:16": (9, 16),
        "4:3": (4, 3),
        "3:4": (3, 4),
    }
    wide, tall = ratios.get((aspect or "").strip(), (1, 1))
    if wide >= tall:
        width, height = base, int(base * tall / wide)
    else:
        height, width = base, int(base * wide / tall)
    if multiple > 8:
        def snap(value: int) -> int:
            return max(multiple, int(round(value / multiple)) * multiple)

        return snap(width), snap(height)
    return _round8(width), _round8(height)


def _video_wh(preset: dict, aspect: str) -> tuple[int, int]:
    width = int(preset.get("width") or 480)
    height = int(preset.get("height") or 832)
    kind = (aspect or "").strip()
    if preset.get("quality"):
        # Wan's native sizes: 832x480 landscape (the default), 480x832 when portrait is asked for
        long_side, short_side = max(width, height), min(width, height)
        if kind in {"9:16", "3:4", "2:3", "portrait"}:
            return _round8(short_side), _round8(long_side)
        if kind == "1:1":
            return _round8(short_side), _round8(short_side)
        return _round8(long_side), _round8(short_side)
    if kind in {"16:9", "4:3"} and height > width:
        width, height = height, width
    elif kind in {"1:1"}:
        side = _round8(min(width, height))
        return side, side
    return _round8(width), _round8(height)


REAL_FREE_HINT: float | None = None  # set in the worker: the parent's Windows GPU-memory reading


def free_vram_gb() -> float | None:
    """Free GPU memory in GB right now (torch.cuda.mem_get_info), or None without a GPU.

    torch can report a card as free while another process holds its memory, so in the worker the
    parent's system-wide reading caps it."""
    free = None
    try:
        import torch

        if torch.cuda.is_available():
            fr, _total = torch.cuda.mem_get_info()
            free = float(fr) / (1024 ** 3)
    except Exception:
        pass
    if free is not None and REAL_FREE_HINT is not None:
        free = min(free, REAL_FREE_HINT)
    return free


RESERVE_GB = 2.0
RESERVE_GB_SAFE = 3.0
VRAM_WAIT_S = 0.0 if os.environ.get("WAERHOUSE_NO_VRAM_WAIT") else 30.0  # the env var is for tests
SAFE_MAX_FRAMES = 49


def is_rocm() -> bool:
    """True on an AMD (HIP) build of torch."""
    try:
        import torch

        return bool(getattr(getattr(torch, "version", None), "hip", None))
    except Exception:
        return False


def gpu_safe_mode() -> bool:
    """The conservative choices. The setting wins; unset means on for AMD/ROCm, off otherwise."""
    raw = _settings().get("local_gpu_safe_mode", None)
    if raw is None:
        return is_rocm()
    return bool(raw)


def reserve_gb() -> float:
    """VRAM kept free for the desktop, the stream encoder and the display driver."""
    return RESERVE_GB_SAFE if gpu_safe_mode() else RESERVE_GB


def wait_for_vram(need_gb: float, *, timeout: float | None = None, poll: float = 0.5) -> float | None:
    """Wait (poll mem_get_info) until `need_gb` is free, then return the free GB.

    Models take turns: the previous one is gone, so this normally returns at once. After the
    timeout the last reading is returned and the caller decides (CPU offload is the last resort).
    """
    limit = VRAM_WAIT_S if timeout is None else float(timeout)
    deadline = time.monotonic() + max(0.0, limit)
    free = free_vram_gb()
    while free is not None and free < need_gb and time.monotonic() < deadline:
        time.sleep(max(0.01, poll))
        gc.collect()
        free = free_vram_gb()
    return free


def vram_estimate_gb(preset: dict) -> float:
    """About how much VRAM the pipeline needs when it sits fully on the GPU."""
    value = (preset or {}).get("vram_gb")
    if value:
        return float(value)
    size = float((preset or {}).get("size_gb") or 0)
    return max(8.0, size * 0.7) if size else 10.0


def choose_mode(preset: dict, free_gb: float | None, *, force_offload: bool = False) -> tuple[str, str]:
    """('gpu' | 'offload' | 'sequential' | 'cpu', reason).

    The default is fully on the GPU. CPU offload is used only when the user turned on
    "Always offload to CPU", the model is too big for any card, there is not enough free
    VRAM for the estimate, or a GPU run just ran out of memory.
    """
    settings = _settings()
    always_setting = bool(settings.get("local_cpu_offload"))
    low_vram = float(_vram_gb() or 0) < 8
    sequential_ok = bool(preset.get("sequential_offload")) and low_vram
    if free_gb is None:
        return "cpu", "no GPU found"
    offload = "sequential" if sequential_ok else "offload"
    if preset.get("always_offload"):
        return offload, "this model is too large to sit on the GPU"
    if always_setting:
        return offload, "Always offload to CPU is on"
    if force_offload:
        return offload, "the GPU ran out of memory"
    need = vram_estimate_gb(preset)
    keep = reserve_gb()
    note = f"{free_gb:.1f} GB VRAM free, about {need:.0f} GB needed + {keep:.0f} GB kept for the desktop"
    if free_gb < need + keep:
        return offload, note
    if preset.get("stage_text_encoder"):
        return "staged", note  # the text encoder runs first and leaves the GPU before the transformer works
    return "gpu", note


def mode_label(mode: str) -> str:
    return {
        "gpu": "fully on the GPU",
        "staged": "on the GPU (text encoder moved off after encoding)",
        "offload": "with CPU offload",
        "sequential": "with sequential CPU offload",
        "cpu": "on the CPU",
    }.get(mode, mode)


def is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "outofmemory" in text or "out of memory" in text


def _vae_of(pipe):
    return getattr(pipe, "vae", None)


def _try(fn) -> bool:
    try:
        fn()
        return True
    except Exception:
        return False


WAN_TILE_MIN = 256      # the VAE decodes the picture in tiles this big (pixels) ...
WAN_TILE_STRIDE = 160   # ... moved this far each time: 96 px overlap (the default 64 px left visible tile borders)


def _enable_wan_tiling(vae) -> None:
    """Tiled decode keeps the VAE's memory spike small, but each tile is decoded on its own and the overlap is
    blended: with the default 64 px overlap the tile borders show as faint, flickering warps. A wider overlap blends
    over more of the tile (about 1.2x the decode time, the same memory per tile)."""
    try:
        stride = int(_settings().get("local_vae_tile_stride") or WAN_TILE_STRIDE)
    except (TypeError, ValueError):
        stride = WAN_TILE_STRIDE
    stride = max(64, min(stride, WAN_TILE_MIN))
    if hasattr(vae, "tile_sample_stride_height") and stride != WAN_TILE_MIN:
        if _try(lambda: vae.enable_tiling(tile_sample_min_height=WAN_TILE_MIN, tile_sample_min_width=WAN_TILE_MIN,
                                          tile_sample_stride_height=stride, tile_sample_stride_width=stride)):
            return
    _try(vae.enable_tiling)


def _time_vae_decode(vae) -> None:
    """Log when the VAE decode starts and ends (and how long it took) in gpu.log: the decode is the slowest step
    after denoising, and a slow one used to be invisible."""
    if getattr(vae, "_wh_timed", False) or not callable(getattr(vae, "decode", None)):
        return
    original = vae.decode

    def timed(*args, **kwargs):
        started = time.monotonic()
        try:
            log_vram("vae decode start", tiling=bool(getattr(vae, "use_tiling", False)))
        except Exception:
            pass
        try:
            return original(*args, **kwargs)
        finally:
            try:
                log_vram("vae decode end", seconds=round(time.monotonic() - started, 1), peak_allocated=_peak_gb())
            except Exception:
                pass

    try:
        vae.decode = timed
        vae._wh_timed = True
    except Exception:
        pass


def _apply_memory(pipe, preset: dict, mode: str) -> None:
    """Put the pipeline where `mode` says. A GPU out-of-memory here is raised to the caller.

    Wan always gets VAE slicing and tiling (the VAE decode is the biggest memory spike and
    the longest kernel). Safe mode adds slicing for every model.
    """
    kind = preset.get("kind") or "image"
    if mode == "gpu":
        if hasattr(pipe, "to"):
            pipe.to("cuda")
    elif mode == "staged":
        pass  # everything stays in RAM; _invoke moves the text encoder, then the transformer and VAE, to the GPU
    elif mode == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()
    elif mode in ("offload", "sequential") and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    safe = gpu_safe_mode()
    tight = mode in ("offload", "sequential")
    if (bool(_settings().get("local_attention_slicing")) or tight or safe) and hasattr(pipe, "enable_attention_slicing"):
        _try(pipe.enable_attention_slicing)
    vae = _vae_of(pipe)
    if vae is not None:
        if (tight or safe or kind == "video") and hasattr(vae, "enable_slicing"):
            _try(vae.enable_slicing)
        if kind == "video" and hasattr(vae, "enable_tiling"):
            _enable_wan_tiling(vae)
        elif (tight or safe) and hasattr(vae, "enable_tiling"):
            _try(vae.enable_tiling)
        if kind == "video":
            _time_vae_decode(vae)


def _phase(text: str) -> None:
    try:
        from waerhouse.gpu_scheduler import get_scheduler

        get_scheduler().set_phase(text)
    except Exception:
        pass


def _silence_stock_checker(pipe) -> None:
    # Waerhouse's own output checker (safety/output_check.py local VL) replaces it.
    try:
        pipe.safety_checker = None
    except Exception:
        pass
    try:
        pipe.requires_safety_checker = False
    except Exception:
        pass


def _torch_dtype(kind: str):
    import torch

    if not torch.cuda.is_available():
        return "cpu", torch.float32
    if kind == "video":
        supported = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(supported) and supported():
            return "cuda", torch.bfloat16
    return "cuda", torch.float16


def _default_image_factory(preset: dict, device: str, dtype):
    del device
    from waerhouse.localgen.models import model_source

    cache = str(_models_dir())
    source, source_kwargs = model_source(preset["repo"], _models_dir())
    family = preset.get("family")
    if family in ("chroma", "zimage"):
        # bf16 diffusers repos with no fp16 variant; the stock checker does not exist for them
        kwargs = {"torch_dtype": dtype, "use_safetensors": True, **source_kwargs}
        if family == "chroma":
            from diffusers import ChromaPipeline

            return ChromaPipeline.from_pretrained(source, **kwargs)
        from diffusers import ZImagePipeline

        return ZImagePipeline.from_pretrained(source, **kwargs)
    kwargs = {
        "torch_dtype": dtype,
        "variant": preset.get("variant") or "fp16",
        "use_safetensors": True,
        **source_kwargs,
        # Waerhouse's own output checker (safety/output_check.py local VL) replaces it.
        "safety_checker": None,
        "requires_safety_checker": False,
    }
    repo = preset["repo"]
    turbo = preset.get("id") == "sdxl-turbo" or "turbo" in str(repo)
    if turbo:
        from diffusers import AutoPipelineForText2Image

        pipe = AutoPipelineForText2Image.from_pretrained(source, **kwargs)
    else:
        from diffusers import StableDiffusionXLPipeline

        pipe = StableDiffusionXLPipeline.from_pretrained(source, **kwargs)
    _maybe_lightning(pipe, preset, cache)
    return pipe


def _maybe_lightning(pipe, preset: dict, cache: str) -> None:
    unet_repo = str(preset.get("unet_repo") or "").strip()
    unet_file = str(preset.get("unet_file") or "").strip()
    if not unet_repo or not unet_file:
        return
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return
    try:
        from waerhouse.localgen.models import COMPLETE_MARK, local_dir_for

        folder = local_dir_for(unet_repo, _models_dir())
        if (folder / COMPLETE_MARK).is_file() and (folder / unet_file).is_file():
            path = str(folder / unet_file)
        else:
            path = hf_hub_download(unet_repo, unet_file, cache_dir=cache, local_files_only=True)
    except Exception:
        return
    try:
        pipe.unet.load_state_dict  # present on a real unet
        from safetensors.torch import load_file

        pipe.unet.load_state_dict(load_file(path))
    except Exception:
        return


def _unipc_class():
    from diffusers import UniPCMultistepScheduler

    return UniPCMultistepScheduler


def _apply_wan_scheduler(pipe, preset: dict) -> bool:
    """Wan quality preset: UniPC flow scheduler with the 480P flow_shift (diffusers WanPipeline docs).
    False when the preset is off, the pipeline has no scheduler, or diffusers is missing."""
    shift = preset.get("flow_shift")
    if not preset.get("quality") or shift is None:
        return False
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None or not hasattr(scheduler, "config"):
        return False
    try:
        cls = _unipc_class()
        pipe.scheduler = cls.from_config(scheduler.config, flow_shift=float(shift))
    except Exception as exc:
        _LOG.warning("Wan scheduler not applied: %s", type(exc).__name__)
        return False
    return True


@dataclass
class Segment:
    """One run of a chained clip: its own frame count, and the last frame of the part before it (PNG)."""

    frames: int = 0
    init_frame: bytes = b""
    strength: float = 0.75


@dataclass
class Chain:
    """A whole clip made in one go: frames per part, the picture part 1 starts from (an edit), the V2V strength."""

    frames: list = None  # type: ignore[assignment]
    first_frame: bytes = b""
    strength: float = 0.88

    def __post_init__(self) -> None:
        self.frames = [int(f) for f in (self.frames or [])]


PART_PREFIX = "WAERHOUSE-PART "
PART_HOOK = None  # inside the worker: called with (done, total) after each part, to tell the parent


def _empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def freeze_weights(pipe) -> None:
    """Inference only: no weight needs a gradient. A weight with requires_grad makes every forward pass outside
    torch.no_grad keep its activations AND the weights it used (on the GPU, even after the module is moved off)."""
    for name in ("transformer", "transformer_2", "text_encoder", "vae", "unet"):
        part = getattr(pipe, name, None)
        for call in ("requires_grad_", "eval"):
            fn = getattr(part, call, None)
            if callable(fn):
                try:
                    fn(False) if call == "requires_grad_" else fn()
                except Exception:
                    pass


def _stage_text_encoder(pipe, kwargs: dict):
    """Wan 2.2 5B on a 24 GB card: the 11.4 GB text encoder cannot sit next to the 10 GB transformer and the VAE
    with room left to work. Everything starts in RAM; the encoder goes to the GPU alone, encodes the prompts, and
    goes back; then only the transformer and the VAE go to the GPU. Returns a function that undoes the move."""
    import torch

    encoder = pipe.text_encoder
    guided = float(kwargs.get("guidance_scale") or 0) > 1.0
    encoder.to("cuda")
    try:
        # encode_prompt is not wrapped in no_grad like the pipeline's __call__ is. With gradients on, the embeddings
        # keep the whole autograd graph, and that graph keeps the encoder's weights alive ON THE GPU after
        # encoder.to("cpu"): that is what made the 5B hold 28 GB (transformer + VAE + a second 10.6 GB encoder).
        with torch.no_grad():
            positive, negative = pipe.encode_prompt(
                prompt=kwargs["prompt"],
                negative_prompt=kwargs.get("negative_prompt"),
                do_classifier_free_guidance=guided,
                max_sequence_length=512,
                device="cuda",
            )
        positive = positive.detach() if hasattr(positive, "detach") else positive
        negative = negative.detach() if hasattr(negative, "detach") else negative
    finally:
        encoder.to("cpu")
        _empty_cache()
    try:
        log_vram("text encoder staged off", allocated=_alloc_gb())
    except Exception:
        pass
    kwargs.pop("prompt", None)
    kwargs.pop("negative_prompt", None)
    kwargs["prompt_embeds"] = positive
    if negative is not None:
        kwargs["negative_prompt_embeds"] = negative
    pipe.text_encoder = None  # so the pipeline's device is the transformer's, not the encoder's (CPU)
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")

    def restore() -> None:
        pipe.text_encoder = encoder
        try:
            pipe.transformer.to("cpu")
            pipe.vae.to("cpu")
            _empty_cache()
        except Exception:
            pass

    return restore


def _make_i2v(pipe, preset: dict):
    """Wan 2.2 5B image-to-video on the loaded model's own parts (it is one model for text and image input)."""
    try:
        import inspect

        from diffusers import WanImageToVideoPipeline

        wanted = inspect.signature(WanImageToVideoPipeline.__init__).parameters
        parts = {k: v for k, v in dict(getattr(pipe, "components", {}) or {}).items() if k in wanted}
        if "expand_timesteps" in wanted and preset.get("expand_timesteps"):
            parts["expand_timesteps"] = True
        return WanImageToVideoPipeline(**parts)
    except Exception as exc:
        _LOG.warning("image-to-video continuation unavailable: %s", type(exc).__name__)
        return None


def _make_v2v(pipe):
    """A video-to-video Wan pipeline on the loaded model's own parts (no second copy), or None."""
    try:
        import inspect

        from diffusers import WanVideoToVideoPipeline

        wanted = inspect.signature(WanVideoToVideoPipeline.__init__).parameters
        parts = {k: v for k, v in dict(getattr(pipe, "components", {}) or {}).items() if k in wanted}
        return WanVideoToVideoPipeline(**parts)
    except Exception as exc:
        _LOG.warning("video-to-video continuation unavailable: %s", type(exc).__name__)
        return None


def _seed_video(png: bytes, width: int, height: int, frames: int, push: float = 0.06) -> list:
    """The starting point the new part is re-noised from: the last frame of the previous part with a slow
    push-in (1.0 -> 1+push). A frozen seed makes a frozen part (measured: the video-to-video model kept every
    frame the same), so the seed carries a little motion and the first frame is still exactly the last one."""
    from PIL import Image

    image = Image.open(io.BytesIO(png)).convert("RGB").resize((width, height))
    count = max(5, int(frames))
    out = []
    for i in range(count):
        zoom = 1.0 + float(push) * i / max(1, count - 1)
        if zoom <= 1.0001:
            out.append(image.copy())
            continue
        w, h = width / zoom, height / zoom
        left, top = (width - w) / 2, (height - h) / 2
        out.append(image.resize((width, height), Image.BICUBIC, box=(left, top, left + w, top + h)))
    return out


def motion_level(frames) -> float:
    """Mean frame-to-frame change (0-255) of a list of frames (PIL or arrays); -1 when it can't be measured."""
    try:
        import numpy as np

        picked = list(frames)
        if len(picked) < 3:
            return -1.0
        step = max(1, len(picked) // 40)
        picked = picked[::step]
        arrs = [np.asarray(f, dtype=np.int16)[::4, ::4] for f in picked]
        diffs = [float(np.abs(arrs[i + 1] - arrs[i]).mean()) for i in range(len(arrs) - 1)]
        return sum(diffs) / len(diffs) / step if diffs else -1.0
    except Exception:
        return -1.0


def _default_video_factory(preset: dict, device: str, dtype):
    del device
    import torch
    from diffusers import AutoencoderKLWan, WanPipeline

    from waerhouse.localgen.models import model_source

    source, source_kwargs = model_source(preset["repo"], _models_dir())
    vae = AutoencoderKLWan.from_pretrained(
        source,
        subfolder="vae",
        torch_dtype=torch.float32,
        **source_kwargs,
    )
    extra = {}
    try:
        # The UMT5 text encoder is the biggest part (about 11 GB in 16-bit, 22 GB in fp32).
        from transformers import UMT5EncoderModel

        extra["text_encoder"] = UMT5EncoderModel.from_pretrained(
            source,
            subfolder="text_encoder",
            torch_dtype=dtype,
            **source_kwargs,
        )
    except Exception:
        extra = {}
    return WanPipeline.from_pretrained(
        source,
        vae=vae,
        torch_dtype=dtype,
        **extra,
        **source_kwargs,
    )


def _models_dir() -> Path:
    from waerhouse.localgen.models import models_dir

    return models_dir()


def _to_uint8(arr):
    """A numpy image/frame array (float 0-1, float 0-255 or integer) as uint8."""
    import numpy as np

    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype.kind == "f":
        arr = arr * 255.0 if arr.size and float(np.nanmax(arr)) <= 1.0 else arr
    return np.clip(np.nan_to_num(arr), 0, 255).astype(np.uint8)


def _as_array(item):
    """A tensor or ndarray as numpy, or None when `item` is something else (a PIL image, bytes)."""
    if hasattr(item, "detach") and hasattr(item, "cpu"):
        item = item.detach().cpu().float().numpy()
    try:
        import numpy as np
    except ImportError:
        return None
    return item if isinstance(item, np.ndarray) else None


def _frame_list(frames) -> list:
    """What a pipeline returned as `.frames` -> a plain list of frames (PIL images or uint8 HxWxC
    arrays). Wan returns a numpy array [batch, frames, H, W, C] (float 0-1); other pipelines return a
    list of PIL images or a nested batch. Never tests an array for truth: that raises ValueError."""
    if frames is None:
        return []
    arr = _as_array(frames)
    if arr is not None:
        if arr.size == 0:
            return []
        while arr.ndim > 4:  # a batch: the first video
            arr = arr[0]
        if arr.ndim == 3:
            arr = arr[None]
        arr = _to_uint8(arr)
        return [arr[i] for i in range(arr.shape[0])]
    if isinstance(frames, (list, tuple)):
        if len(frames) == 0:
            return []
        first = frames[0]
        if isinstance(first, (list, tuple)):
            return _frame_list(first)
        first_arr = _as_array(first)
        if first_arr is not None and first_arr.ndim >= 4:  # a list holding the batched array
            return _frame_list(first_arr)
        out = []
        for item in frames:
            item_arr = _as_array(item)
            out.append(_to_uint8(item_arr) if item_arr is not None else item)
        return out
    try:
        return list(frames)
    except TypeError:
        return []


def _png_bytes(image) -> bytes:
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    arr = _as_array(image)
    if arr is not None:
        from PIL import Image

        image = Image.fromarray(_to_uint8(arr))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _mp4_bytes(frames, fps: int) -> bytes:
    import tempfile

    folder = Path(tempfile.mkdtemp(prefix="waerhouse-vid-", dir=WORKDIR or None))
    path = folder / "clip.mp4"
    try:
        return _mp4_in(frames, fps, folder, path)
    finally:
        from waerhouse.safety.burn import secure_delete_tree

        secure_delete_tree(folder)  # the clip and every frame PNG: overwritten, then removed


def _mp4_in(frames, fps: int, folder: Path, path: Path) -> bytes:
    try:
        from diffusers.utils import export_to_video

        export_to_video(frames, str(path), fps=int(fps or 16))
        if path.is_file() and path.stat().st_size:
            return path.read_bytes()
    except Exception as exc:
        from waerhouse import worker_log

        worker_log.log("export_to_video-failed", f"{type(exc).__name__}: {exc}"[:400])  # then plain ffmpeg
    return _ffmpeg_mp4(frames, path, int(fps or 16))


def _ffmpeg_mp4(frames, path: Path, fps: int) -> bytes:
    from waerhouse.safety.frames import find_ffmpeg

    exe = find_ffmpeg()
    if not exe:
        raise RuntimeError("ffmpeg missing")
    import subprocess

    folder = path.parent / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames or []):
        (folder / f"{index:04d}.png").write_bytes(_png_bytes(frame))
    proc = subprocess.run(
        [
            exe, "-y", "-framerate", str(fps), "-i", str(folder / "%04d.png"),
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 yuv420p needs even sides
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ],
        capture_output=True,
        timeout=120,
        check=False,
        **hidden_kwargs(),
    )
    if proc.returncode != 0 or not path.is_file():
        raise RuntimeError("ffmpeg failed")
    return path.read_bytes()


def _dedicated_gb():
    try:
        from waerhouse.localgen.vram import windows_dedicated_gb

        return windows_dedicated_gb()
    except Exception:
        return None


def find_stray_worker_pids() -> list[int]:
    """Generation workers still running from an earlier job or an earlier run of the app (Windows)."""
    if os.name != "nt" or os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):  # the env var is for tests
        return []
    import subprocess

    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*waerhouse.localgen.worker*' "
        "-and $_.Name -like '*python*' -and $_.ProcessId -ne $PID } | ForEach-Object { $_.ProcessId }"
    )
    try:
        proc = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                              capture_output=True, text=True, timeout=20, check=False, **hidden_kwargs())
    except Exception:
        return []
    return [int(x) for x in (proc.stdout or "").split() if x.strip().isdigit() and int(x) != os.getpid()]


def _kill_stray_workers() -> list[int]:
    """Kill any other generation worker (and its children) before a new one starts: it would hold
    GPU memory, and two workers on one GPU is how the driver gets hurt."""
    killed = []
    for pid in find_stray_worker_pids():
        _LOG.warning("a stray generation worker (pid %s) is still running; killing it", pid)
        try:
            import subprocess

            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=15, **hidden_kwargs())
            killed.append(pid)
        except Exception:
            pass
    if killed:
        from waerhouse import worker_log

        worker_log.log("killed-stray-worker", pids=",".join(map(str, killed)))
        time.sleep(max(0.0, SETTLE_S))
    return killed


def _stop_worker(proc, reader=None, job=None) -> bool:
    """Make sure the worker and everything it started is gone and its pipes are closed.
    True when the process has exited.

    `reader` is the thread blocked reading the worker's stdout. Closing a pipe under a blocked
    reader would hang on its lock, so the stdout pipe is closed only once that thread has ended;
    otherwise the (daemon) thread is left to finish when whatever holds the pipe lets go."""
    if proc.poll() is None:
        _kill_tree(proc)
    streams = [getattr(proc, "stdin", None)]
    if reader is None or not reader.is_alive():
        streams.append(getattr(proc, "stdout", None))
    for stream in streams:
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass
    try:
        proc.wait(timeout=KILL_WAIT_S)
    except Exception:
        _kill_tree(proc)  # once more, the whole tree
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    exited = proc.poll() is not None
    if job is not None:
        job.close()  # whatever is still alive in the worker's job (after a failure too) dies now
    try:
        from waerhouse.proc_children import forget_child

        forget_child(getattr(proc, "pid", 0))
    except Exception:
        pass
    return exited


def _kill_tree(proc) -> None:
    try:
        if os.name == "nt":
            import subprocess

            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15,
                           **hidden_kwargs())
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _raise_worker_error(result: dict) -> None:
    from waerhouse.gpu_errors import GpuFailure

    kind = str(result.get("error_type") or "")
    text = str(result.get("error") or "")
    if kind == "ModelMissing":
        raise ModelMissing(str(result.get("repo") or ""), float(result.get("size_gb") or 0))
    if kind == "WeightsDontFit":
        raise WeightsDontFit(text)
    if kind == "EditUnsupported":
        raise EditUnsupported(text)
    if kind == "Busy":
        raise Busy("busy")
    if kind in {"GenerationCancelled", "SchedulerTimeout"}:
        from waerhouse.gpu_scheduler import SchedulerTimeout

        raise SchedulerTimeout("cancelled")
    if kind == "GpuFailure" or result.get("gpu"):
        raise GpuFailure(text[:120])
    raise RuntimeError(("out of memory: " if result.get("oom") else "") + f"{kind}: {text}")


class LocalMediaEngine:
    """One pipeline at a time. A second caller waits, then gets Busy."""

    _instance: "LocalMediaEngine | None" = None
    _inst_lock = threading.Lock()

    def __init__(self):
        self._lock = threading.Lock()
        self._pipe = None
        self._pipe_key = ""
        self._pipe_bytes = 0  # estimated VRAM of the loaded pipeline (gpu mode), for gpu.resident.waerhouse.json
        self._pipe_since = 0.0
        self._pipe_mode = ""
        self._closed = False
        self._idle_timer: threading.Timer | None = None
        self._idle_gen = 0
        self.image_factory = None
        self.video_factory = None
        self.listen_factory = None  # tests: callable(video_bytes, preset) -> list of {start, end, text}
        self.music_factory = None  # tests: callable(prompt, lyrics, seconds, video_bytes_or_None, preset) -> mp4 bytes
        self.voice_factory = None  # tests: callable(text, voice, speed, start, video_bytes_or_None, preset) -> mp4 bytes
        self.lipsync_factory = None  # tests: callable(video_bytes, driver_bytes_or_None, start, preset) -> mp4 bytes
        self.audio_factory = None  # tests: callable(video_bytes, prompt, preset) -> mp4 bytes, in place of the worker
        self.ready = None
        self.last_pipe = None
        self.last_mode = ""
        self.last_mode_label = ""
        self.mode_reason = ""

    @classmethod
    def instance(cls) -> "LocalMediaEngine":
        with cls._inst_lock:
            if cls._instance is None or cls._instance._closed:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        with cls._inst_lock:
            eng = cls._instance
            cls._instance = None
        if eng is not None:
            eng.shutdown()

    def shutdown(self) -> None:
        self._closed = True
        self._cancel_idle()
        self.unload()

    def unload(self) -> None:
        """Drop the pipeline and return VRAM. Safe to call when nothing is loaded."""
        pipe = self._pipe
        self._pipe = None
        self._pipe_key = ""
        self._pipe_bytes = 0
        self._pipe_since = 0.0
        self._pipe_mode = ""
        self.last_pipe = None
        if pipe is not None:
            try:
                del pipe
            except Exception:
                pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        log_vram("pipeline unloaded")
        _sync_resident_file()

    def generate_image(self, prompt: str, aspect: str = "", *, allow_download: bool = False, progress_cb=None,
                       source: bytes | None = None, edit: dict | None = None) -> bytes:
        from waerhouse.localgen.models import image_preset

        preset = image_preset(_settings())
        preset["kind"] = "image"
        preset = self._fallback_image(preset)
        if source:
            preset["source"] = bytes(source)  # an edit: image-to-image from this picture
            preset.update(edit_options(edit))
        return self._generate("image", preset, prompt, aspect=aspect, allow_download=allow_download, progress_cb=progress_cb)

    def generate_video(
        self,
        prompt: str,
        seconds: int = 6,
        aspect: str = "",
        *,
        allow_download: bool = False,
        progress_cb=None,
        segment: "Segment | None" = None,
        chain: "Chain | None" = None,
    ) -> bytes:
        from waerhouse.localgen.models import video_preset

        preset = video_preset(_settings(), _vram_gb())
        preset["kind"] = "video"
        preset["seconds"] = int(seconds or 6)
        preset = self._fallback_video(preset)
        if segment is not None and segment.frames:
            top = 121 if preset.get("family") == "wan22" else 81
            preset["frames"] = min(int(segment.frames), top)  # a part of a longer clip (the safe-mode cap still applies)
            if segment.init_frame:
                preset["init_frame"] = bytes(segment.init_frame)
                preset["chain_strength"] = float(segment.strength or 0.75)
        if chain is not None and chain.frames:
            top = 121 if preset.get("family") == "wan22" else 81
            chain = Chain(frames=[min(int(f), top) for f in chain.frames], first_frame=bytes(chain.first_frame or b""),
                          strength=float(chain.strength or 0.88))
            preset["chain"] = chain
            preset["chain_strength"] = chain.strength
            preset["frames"] = chain.frames[0]
        return self._generate("video", preset, prompt, aspect=aspect, allow_download=allow_download, progress_cb=progress_cb)

    def add_audio(self, video: bytes, prompt: str = "", *, allow_download: bool = False, progress_cb=None) -> bytes:
        """A new mp4: this clip's picture with the sound the audio model makes for it. The audio model is the
        generating agent's own (`local_audio_model`); it runs in the worker process like an image or a video."""
        from waerhouse.localgen.models import audio_preset

        preset = audio_preset(_settings())
        if preset is None:
            raise ModelMissing("", 0)
        preset["kind"] = "audio"
        preset["source_video"] = bytes(video)
        if not self._lock.acquire(timeout=max(0.05, float(BUSY_WAIT_S))):
            raise Busy("busy")
        try:
            if self._closed:
                raise Busy("busy")
            self._cancel_idle()
            self._ensure_weights(preset, allow_download=allow_download, progress_cb=progress_cb)
            if self.audio_factory is not None:
                return bytes(self.audio_factory(bytes(video), prompt, preset))
            return self._generate_isolated("audio", preset, prompt, aspect="")
        finally:
            self._lock.release()
            self._arm_idle()

    def transcribe(self, video: bytes, *, allow_download: bool = False, progress_cb=None) -> list[dict]:
        """What is said in a clip, as [{start, end, text}]: Whisper in the worker process, like any other job."""
        import json

        from waerhouse.localgen.models import DEFAULT_LISTEN, LISTEN_PRESETS

        preset = dict(LISTEN_PRESETS[DEFAULT_LISTEN])
        preset["kind"] = "listen"
        preset["source_video"] = bytes(video)
        if not self._lock.acquire(timeout=max(0.05, float(BUSY_WAIT_S))):
            raise Busy("busy")
        try:
            if self._closed:
                raise Busy("busy")
            self._cancel_idle()
            self._ensure_weights(preset, allow_download=allow_download, progress_cb=progress_cb)
            if self.listen_factory is not None:
                return list(self.listen_factory(bytes(video), preset))
            raw = self._generate_isolated("listen", preset, "", aspect="")
            return json.loads(bytes(raw).decode("utf-8") or "[]")
        finally:
            self._lock.release()
            self._arm_idle()

    def make_music(self, prompt: str, lyrics: str = "", seconds: float = 30, video: bytes | None = None, *,
                   allow_download: bool = False, progress_cb=None) -> bytes:
        """A new mp4: a track the music model makes from the prompt (and lyrics), as a plain card that plays like a clip,
        or muxed onto `video` when one is given. The music model is the generating agent's own (`local_music_model`);
        it runs in the worker process like an image or a video."""
        from waerhouse.localgen.models import music_preset

        preset = music_preset(_settings())
        if preset is None:
            raise ModelMissing("", 0)
        preset["kind"] = "music"
        preset["lyrics"] = str(lyrics or "")
        preset["music_seconds"] = float(seconds or 30)
        if video:
            preset["source_video"] = bytes(video)
        if not self._lock.acquire(timeout=max(0.05, float(BUSY_WAIT_S))):
            raise Busy("busy")
        try:
            if self._closed:
                raise Busy("busy")
            self._cancel_idle()
            self._ensure_weights(preset, allow_download=allow_download, progress_cb=progress_cb)
            if self.music_factory is not None:
                return bytes(self.music_factory(prompt, str(lyrics or ""), float(seconds or 30),
                                                bytes(video) if video else None, preset))
            return self._generate_isolated("music", preset, prompt, aspect="")
        finally:
            self._lock.release()
            self._arm_idle()

    def add_voice(self, text: str, voice: str = "", speed: float = 1.0, start: float = 0.0, video: bytes | None = None, *,
                  allow_download: bool = False, progress_cb=None) -> bytes:
        """A new mp4: the words spoken by the agent's own voice model (`local_voice_model`, its `local_voice`), as a plain
        card that plays like a clip, or laid onto `video` at `start` seconds over its own sound (turned down while the
        voice speaks). It runs in the worker process like any other job."""
        from waerhouse.localgen.models import voice_preset

        preset = voice_preset(_settings())
        if preset is None:
            raise ModelMissing("", 0)
        preset["kind"] = "voice"
        preset["voice"] = str(voice or _settings().get("local_voice") or "")
        preset["speed"] = float(speed or 1.0)
        preset["start"] = float(start or 0.0)
        if video:
            preset["source_video"] = bytes(video)
        if not self._lock.acquire(timeout=max(0.05, float(BUSY_WAIT_S))):
            raise Busy("busy")
        try:
            if self._closed:
                raise Busy("busy")
            self._cancel_idle()
            self._ensure_weights(preset, allow_download=allow_download, progress_cb=progress_cb)
            if self.voice_factory is not None:
                return bytes(self.voice_factory(text, preset["voice"], preset["speed"], preset["start"],
                                                bytes(video) if video else None, preset))
            return self._generate_isolated("voice", preset, text, aspect="")
        finally:
            self._lock.release()
            self._arm_idle()

    def lip_sync(self, video: bytes, driver: bytes | None = None, start: float = 0.0, *, allow_download: bool = False,
                 progress_cb=None) -> bytes:
        """A new mp4: the clip with the mouth of its face redrawn to match a voice (the agent's `local_lipsync_model`,
        LatentSync). With no `driver` the clip's own sound is matched and kept; with one (a voice line), the voice is
        matched from `start` seconds and laid over the clip's own sound (turned down while it speaks). A GPU job in the
        worker process like any other."""
        from waerhouse.localgen.models import lipsync_preset

        preset = lipsync_preset(_settings())
        if preset is None:
            raise ModelMissing("", 0)
        preset["kind"] = "lipsync"
        preset["source_video"] = bytes(video)
        preset["start"] = max(0.0, float(start or 0.0))
        if driver:
            preset["driver"] = bytes(driver)
        if not self._lock.acquire(timeout=max(0.05, float(BUSY_WAIT_S))):
            raise Busy("busy")
        try:
            if self._closed:
                raise Busy("busy")
            self._cancel_idle()
            self._ensure_weights(preset, allow_download=allow_download, progress_cb=progress_cb)
            if self.lipsync_factory is not None:
                return bytes(self.lipsync_factory(bytes(video), bytes(driver) if driver else None, preset["start"], preset))
            return self._generate_isolated("lipsync", preset, "", aspect="")
        finally:
            self._lock.release()
            self._arm_idle()

    last_note = ""  # a line for the chat about something the engine changed (e.g. the 1.3B stood in for the 14B)
    supports_chain = True  # a clip in several parts can be made in one run with the model kept loaded
    part_cb = None  # called with (done, total) after each part of a chained clip (the tool's progress line)

    def planned_video_preset(self) -> dict:
        """The video preset a run would use right now (after the missing-model fallback): fps, frame cap, family.
        The make_media tool plans a long clip with it."""
        from waerhouse.localgen.models import video_preset

        preset = video_preset(_settings(), _vram_gb())
        preset["kind"] = "video"
        return self._fallback_video(preset)

    _VIDEO_NAMES = {"wan-1.3b": "Wan 1.3B", "wan-2.2-ti2v-5b": "Wan 2.2 5B", "wan-14b": "Wan 14B"}
    _IMAGE_NAMES = {"sdxl-base": "SDXL", "chroma1-hd": "Chroma", "z-image-turbo": "Z-Image Turbo",
                    "sdxl-turbo": "SDXL Turbo", "sdxl-lightning": "SDXL Lightning"}
    _VIDEO_ORDER = ("wan-2.2-ti2v-5b", "wan-1.3b", "wan-14b")  # which installed model stands in first

    def _fallback_to_small_model(self, preset: dict) -> dict:
        """Kept for callers of the old name: see _fallback_video."""
        return self._fallback_video(preset)

    def _fallback_video(self, preset: dict) -> dict:
        """The selected video model is not downloaded: use whichever other Wan model is installed (the 5B, the
        1.3B or the 14B, in that order) and say so in the chat. Nothing installed: the usual "download it" error."""
        from waerhouse.localgen.models import VIDEO_PRESETS, _with_quality, pick_video_model

        self.last_note = ""
        selected = str(preset.get("id") or "")
        if selected not in self._VIDEO_NAMES and "14b" in str(preset.get("repo") or "").lower():
            selected = "wan-14b"
        if selected not in self._VIDEO_NAMES:
            return preset  # a custom repo: no stand-in
        try:
            if self._ready(preset):
                return preset
            picked = pick_video_model(_vram_gb())
            for key in self._VIDEO_ORDER:
                if key == selected:
                    continue
                if key == "wan-14b" and not picked.get("allow_14b"):
                    continue
                if key == "wan-2.2-ti2v-5b" and not picked.get("allow_5b"):
                    continue
                other = dict(VIDEO_PRESETS[key])
                if not self._ready(other):
                    continue
                other["kind"] = "video"
                other["seconds"] = preset.get("seconds")
                other["sequential_offload"] = False
                other["cpu_offload"] = False
                other = _with_quality(other, _settings())
                self.last_note = (f"{self._VIDEO_NAMES[selected]} isn't downloaded yet (Settings > Local media > "
                                  f"Download), so I used the installed {self._VIDEO_NAMES[key]} instead.")
                _LOG.warning("%s not downloaded; using %s", self._VIDEO_NAMES[selected], self._VIDEO_NAMES[key])
                return other
        except Exception:
            return preset
        return preset

    def _fallback_image(self, preset: dict) -> dict:
        """Same for pictures: the selected image model is not downloaded, another installed one stands in."""
        from waerhouse.localgen.models import IMAGE_PRESETS, image_preset

        self.last_note = ""
        selected = str(preset.get("id") or "")
        if selected not in self._IMAGE_NAMES:
            return preset  # a custom repo
        try:
            if self._ready(preset):
                return preset
            for key in ("sdxl-base", "chroma1-hd", "z-image-turbo", "sdxl-turbo", "sdxl-lightning"):
                if key == selected or key not in IMAGE_PRESETS:
                    continue
                if not self._ready(IMAGE_PRESETS[key]):
                    continue
                other = image_preset({**_settings(), "local_image_preset": key, "local_image_repo": ""})
                other["kind"] = "image"
                self.last_note = (f"{self._IMAGE_NAMES[selected]} isn't downloaded yet (Settings > Local media > "
                                  f"Download), so I used the installed {self._IMAGE_NAMES[key]} instead.")
                _LOG.warning("%s not downloaded; using %s", self._IMAGE_NAMES[selected], self._IMAGE_NAMES[key])
                return other
        except Exception:
            return preset
        return preset

    def _generate(self, kind: str, preset: dict, prompt: str, *, aspect: str, allow_download: bool, progress_cb) -> bytes:
        if not self._lock.acquire(timeout=max(0.05, float(BUSY_WAIT_S))):
            raise Busy("busy")
        try:
            if self._closed:
                raise Busy("busy")
            self._cancel_idle()
            self._ensure_weights(preset, allow_download=allow_download, progress_cb=progress_cb)
            if self._isolated():
                return self._generate_isolated(kind, preset, prompt, aspect=aspect)
            force = False
            while True:
                try:
                    pipe = self._ensure_pipe(kind, preset, force_offload=force)
                    _phase(f"Generating {kind} ({self.last_mode_label})")
                    if kind == "video" and preset.get("chain") is not None:
                        data = self._invoke_chain(pipe, preset, prompt, aspect)
                    else:
                        data = self._invoke(pipe, kind, preset, prompt, aspect)
                    log_vram(f"{kind} generated", mode=self.last_mode, peak_allocated=_peak_gb(),
                             model=preset.get("id") or "")
                    return data
                except GenerationCancelled:
                    self.unload()
                    from waerhouse.gpu_scheduler import SchedulerTimeout

                    raise SchedulerTimeout("cancelled")
                except WeightsDontFit as exc:
                    self.unload()  # nothing was generated; free the card first
                    if force or kind != "video":
                        raise  # offload was already tried (or is not for this model): say why
                    # The weights are half precision already, so the only way left is to keep them in RAM and move
                    # each part to the card as it works: automatic, no setting to toggle.
                    _LOG.warning("%s; reloading with CPU offload", exc)
                    force = True
                    self.last_note = ("The video model didn't fit on the GPU next to its helpers, so I ran it with "
                                      "CPU offload (slower).")
                    _phase("Weights too big for the card, reloading with CPU offload")
                except Exception as exc:
                    from waerhouse.gpu_errors import GpuFailure, is_gpu_failure

                    if is_gpu_failure(exc) and not isinstance(exc, GpuFailure):
                        _LOG.error("GPU failure during %s generation: %s", kind, type(exc).__name__)
                        try:
                            self.unload()
                        except Exception:
                            pass
                        raise GpuFailure(type(exc).__name__) from exc
                    # A GPU run that ran out of memory is retried once with CPU offload.
                    if force or not is_oom(exc) or self.last_mode not in ("gpu", "staged"):
                        raise
                    _LOG.warning("GPU out of memory; retrying with CPU offload")
                    self.unload()
                    force = True
                    _phase("Out of GPU memory, reloading with CPU offload")
        finally:
            self._lock.release()
            self._arm_idle()

    def _isolated(self) -> bool:
        """Real runs generate in a child process that exits, so torch's GPU context is destroyed
        before the check model loads. Tests that inject pipelines stay in-process."""
        if IN_WORKER or self.image_factory is not None or self.video_factory is not None:
            return False
        if os.environ.get("WAERHOUSE_LOCAL_INPROC"):
            return False
        return _settings().get("local_isolate") is not False

    def _generate_isolated(self, kind: str, preset: dict, prompt: str, *, aspect: str) -> bytes:
        import json
        import subprocess
        import tempfile

        from waerhouse.gpu_errors import GpuFailure
        from waerhouse.gpu_scheduler import SchedulerTimeout, get_scheduler
        from waerhouse.localgen.worker import RESULT_PREFIX

        self._reap_leftover_worker()  # the next job starts only when the previous worker is gone
        _kill_stray_workers()        # ... including one left by an earlier run of the app
        real_free = self._wait_real_free_vram(preset)
        jobdir = tempfile.mkdtemp(prefix="waerhouse-gen-")  # every temp file of this job lives here and is burned
        out = Path(jobdir) / "out.bin"
        out.write_bytes(b"")
        err_file = tempfile.NamedTemporaryFile(prefix="waerhouse-gen-", suffix=".err", delete=False)
        request = {"kind": kind, "prompt": prompt, "aspect": aspect, "seconds": int(preset.get("seconds") or 6), "out": str(out), "workdir": jobdir}
        if kind == "audio":
            clip = Path(jobdir) / "source.mp4"  # burned with the rest of the job folder
            clip.write_bytes(bytes(preset["source_video"]))
            request.update({"source": str(clip), "steps": int(preset.get("steps") or 25),
                            "cfg": float(preset.get("cfg") or 4.5), "max_window": float(preset.get("max_window_s") or 8.0)})
        if kind == "listen":
            clip = Path(jobdir) / "source.mp4"  # burned with the rest of the job folder
            clip.write_bytes(bytes(preset["source_video"]))
            request["source"] = str(clip)
        if kind == "music":
            request.update({"lyrics": str(preset.get("lyrics") or ""), "seconds": float(preset.get("music_seconds") or 30),
                            "steps": int(preset.get("steps") or 8)})
            if preset.get("source_video"):
                clip = Path(jobdir) / "source.mp4"  # burned with the rest of the job folder
                clip.write_bytes(bytes(preset["source_video"]))
                request["source"] = str(clip)
        if kind == "voice":
            request.update({"voice": str(preset.get("voice") or ""), "speed": float(preset.get("speed") or 1.0),
                            "start": float(preset.get("start") or 0.0)})
            if preset.get("source_video"):
                clip = Path(jobdir) / "source.mp4"  # burned with the rest of the job folder
                clip.write_bytes(bytes(preset["source_video"]))
                request["source"] = str(clip)
        if kind == "lipsync":
            clip = Path(jobdir) / "source.mp4"  # burned with the rest of the job folder
            clip.write_bytes(bytes(preset["source_video"]))
            request.update({"source": str(clip), "start": float(preset.get("start") or 0.0)})
            if preset.get("driver"):
                voice = Path(jobdir) / "driver.mp4"  # the voice line to match, burned with the job folder
                voice.write_bytes(bytes(preset["driver"]))
                request["driver"] = str(voice)
        if kind == "video" and preset.get("frames"):
            request["frames"] = int(preset["frames"])
        if kind == "image" and preset.get("source"):
            src = Path(jobdir) / "source.bin"  # burned with the rest of the job folder
            src.write_bytes(bytes(preset["source"]))
            request["source"] = str(src)
            request["edit"] = {"mode": preset.get("edit_mode") or "edit", "strength": preset.get("edit_strength"),
                               "base_strength": preset.get("edit_base_strength"), "region": preset.get("edit_region") or ""}
        chain = preset.get("chain") if kind == "video" else None
        if chain is not None:
            request["chain"] = {"frames": list(chain.frames), "strength": float(chain.strength or 0.88)}
            request["frames"] = int(chain.frames[0])
            if chain.first_frame:
                first = Path(jobdir) / "first.png"  # burned with the rest of the job folder
                first.write_bytes(bytes(chain.first_frame))
                request["chain"]["first_frame"] = str(first)
        if kind == "video" and preset.get("init_frame"):
            init = Path(jobdir) / "init.png"  # burned with the rest of the job folder
            init.write_bytes(bytes(preset["init_frame"]))
            request["init_frame"] = str(init)
            request["chain_strength"] = float(preset.get("chain_strength") or 0.75)
        if real_free is not None:
            request["real_free_gb"] = round(real_free, 2)
        from waerhouse.localgen.gen_settings import current_gen

        request["gen"] = current_gen()  # the generating agent's settings: the worker has no agent of its own
        _phase(f"Generating {kind} (separate process)")
        log_vram("worker starting")
        root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONIOENCODING"] = "utf-8"
        # the worker starts no long-lived helper (the GPU-memory sampler) that could outlive it
        env["WAERHOUSE_NO_GPU_SAMPLER"] = "1"
        baseline = _dedicated_gb()
        proc = subprocess.Popen(
            [sys.executable, "-m", "waerhouse.localgen.worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_file, text=True,
            encoding="utf-8", cwd=root, env=env, **hidden_kwargs(),
        )
        try:
            from waerhouse.proc_children import note_child

            note_child(getattr(proc, "pid", 0), "worker")
        except Exception:
            pass
        job = KillOnCloseJob()
        job.assign(proc)  # closing the job kills the worker and anything it started, console windows included
        LocalMediaEngine._worker = proc
        stuck = False
        reader = None
        try:
            try:
                proc.stdin.write(json.dumps(request))
                proc.stdin.close()
            except Exception:
                pass
            cancelled = False
            chunks: list[str] = []
            import queue as _queue

            lines: "_queue.Queue[str | None]" = _queue.Queue()

            def pump():
                try:
                    for line in proc.stdout:
                        lines.put(line)
                except Exception:
                    pass  # the pipe was closed under us while stopping the worker
                finally:
                    lines.put(None)

            reader = threading.Thread(target=pump, daemon=True)
            reader.start()
            done = False
            result_at = exited_at = None
            while not done:
                try:
                    line = lines.get(timeout=0.25)
                except _queue.Empty:
                    try:
                        if get_scheduler().is_cancelled():
                            cancelled = True
                            break
                    except Exception:
                        pass
                    now = time.monotonic()
                    if result_at is not None and now - result_at > EXIT_GRACE_S:
                        _LOG.warning("generation worker did not exit %.0f s after its result; killing it", EXIT_GRACE_S)
                        break
                    if proc.poll() is not None:
                        exited_at = exited_at or now
                        if now - exited_at > EOF_GRACE_S:
                            break  # exited, but something still holds the pipe open
                    continue
                if line is None:
                    done = True
                elif line.startswith(PART_PREFIX):
                    self._tell_part(line[len(PART_PREFIX):])
                else:
                    chunks.append(line)
                    if line.startswith(RESULT_PREFIX):
                        result_at = time.monotonic()
        finally:
            stuck = not _stop_worker(proc, reader, job)
            if not stuck:
                LocalMediaEngine._worker = None
            time.sleep(max(0.0, SETTLE_S))
            log_vram("worker exited")
        try:
            err_file.close()
            tail = Path(err_file.name).read_text(errors="replace")[-400:]
        except Exception:
            tail = ""
        from waerhouse import worker_log

        if tail.strip():
            _LOG.info("generation worker stderr: %s", tail.strip()[-300:])
            worker_log.log("worker-stderr", tail.strip()[-1500:], kind=kind, exit=proc.returncode)
        if stuck:
            _LOG.error("generation worker would not exit even when killed (pid %s)", proc.pid)
            raise GpuFailure("generation process would not exit")
        self._confirm_gpu_free(baseline)
        try:
            if cancelled:
                raise SchedulerTimeout("cancelled")
            result = None
            for line in chunks:
                if line.startswith(RESULT_PREFIX):
                    try:
                        result = json.loads(line[len(RESULT_PREFIX):])
                    except Exception:
                        result = None
            if result is None:
                # The process died without answering: the driver took it down, not Waerhouse.
                _LOG.error("generation process died (exit %s): %s", proc.returncode, tail.strip()[-200:])
                worker_log.log("worker-died", tail.strip()[-1500:], kind=kind, exit=proc.returncode)
                raise GpuFailure(f"generation process exited with code {proc.returncode}")
            if not result.get("ok"):
                worker_log.log(
                    "worker-error", str(result.get("trace") or result.get("error") or ""),
                    kind=kind, error_type=result.get("error_type"), oom=result.get("oom"), gpu=result.get("gpu"),
                )
                _raise_worker_error(result)
            self.last_mode = str(result.get("mode") or "")
            self.last_mode_label = str(result.get("label") or "")
            self.mode_reason = str(result.get("reason") or "")
            if result.get("note"):
                self.last_note = str(result["note"])  # e.g. the worker had to fall back to CPU offload
            return out.read_bytes()
        finally:
            from waerhouse.safety.burn import secure_delete_tree

            secure_delete_tree(jobdir)  # output, frames, clip: overwritten, then removed, even after a crash
            try:
                os.unlink(err_file.name)
            except OSError:
                pass

    _worker = None  # the generation process that may still be alive (class-wide: one GPU)

    def _reap_leftover_worker(self) -> None:
        """No job starts while the previous worker is alive: kill what is left, or refuse."""
        from waerhouse.gpu_errors import GpuFailure

        proc = LocalMediaEngine._worker
        if proc is None:
            return
        if proc.poll() is None:
            _LOG.warning("a previous generation worker is still running (pid %s); stopping it", proc.pid)
            if not _stop_worker(proc):
                raise GpuFailure("previous generation process would not exit")
        LocalMediaEngine._worker = None

    def _wait_real_free_vram(self, preset: dict) -> float | None:
        """Free VRAM by the Windows counter (total - dedicated in use, every process), not torch's
        own number. Waits a while for what this job needs; returns the last reading."""
        if os.environ.get("WAERHOUSE_NO_VRAM_WAIT"):
            return None
        total = _vram_gb()
        if not total:
            return None
        # what choose_mode will ask for: the estimate AND the desktop's reserve. Waiting only for the estimate let a chat
        # model that was still draining (5 GB held) pass, and the 5B then loaded with CPU offload for nothing.
        need = vram_estimate_gb(preset) + reserve_gb()
        deadline = time.monotonic() + max(0.0, VRAM_WAIT_S)
        while True:
            used = _dedicated_gb()
            if used is None:
                return None
            free = max(0.0, float(total) - used)
            if free >= need or time.monotonic() >= deadline:
                if free < need:
                    from waerhouse import worker_log

                    worker_log.log("low-vram", f"{free:.1f} GB free of {total:.0f} GB (in use by other processes: {used:.1f} GB), about {need:.0f} GB needed")
                return free
            _phase("Waiting for the GPU to be free")
            time.sleep(0.5)

    def _confirm_gpu_free(self, baseline) -> bool:
        """After the worker exits: wait until the GPU memory it held is back, so the next model
        (the check model, or another generation) never loads next to a half-released GPU."""
        if baseline is None or os.environ.get("WAERHOUSE_NO_VRAM_WAIT"):
            return True
        deadline = time.monotonic() + max(0.0, GPU_FREE_WAIT_S)
        while True:
            now_gb = _dedicated_gb()
            if now_gb is None or now_gb <= baseline + GPU_FREE_SLACK_GB:
                return True
            if time.monotonic() >= deadline:
                _LOG.warning("GPU memory still %.1f GB above where it was before generation", now_gb - baseline)
                return False
            _phase("Waiting for the GPU to be free")
            time.sleep(0.5)

    def _ready(self, preset: dict) -> bool:
        if self.ready is True:
            return True
        if callable(self.ready):
            try:
                return bool(self.ready(preset))
            except Exception:
                return False
        from waerhouse.localgen.models import preset_ready

        return preset_ready(preset)

    def _ensure_weights(self, preset: dict, *, allow_download: bool, progress_cb) -> None:
        if self._ready(preset):
            return
        repo = str(preset.get("repo") or "")
        size = float(preset.get("size_gb") or 0)
        if not allow_download:
            raise ModelMissing(repo, size)
        from waerhouse.localgen.models import download_preset

        err = download_preset(preset, progress_cb)
        if err or not self._ready(preset):
            raise ModelMissing(repo, size)

    sliced_attention = False
    last_components: dict = {}

    def _prepare_attention(self) -> None:
        """Wan runs attention in slices (see install_sliced_attention)."""
        install_sliced_attention()
        self.sliced_attention = sdpa_is_sliced()

    def _ensure_pipe(self, kind: str, preset: dict, *, force_offload: bool = False):
        key = f"diffusers:{kind}:{preset.get('repo')}"
        if self._pipe is not None and self._pipe_key == key and not force_offload:
            return self._pipe
        self.unload()
        name = {"chroma": "Chroma", "zimage": "Z-Image"}.get(str(preset.get("family") or ""))
        if name is None:
            name = "Wan" if "wan" in str(preset.get("repo") or "").lower() else "SDXL"
        _phase("Waiting for the GPU to be free")
        free = wait_for_vram(vram_estimate_gb(preset) + reserve_gb()) if not force_offload else free_vram_gb()
        mode, reason = choose_mode(preset, free, force_offload=force_offload)
        self.last_mode = mode
        self.last_mode_label = mode_label(mode)
        _phase(f"Loading {name} {self.last_mode_label}")
        _LOG.info("Loading %s %s (%s)", preset.get("repo"), self.last_mode_label, reason)
        factory = self.image_factory if kind == "image" else self.video_factory
        if factory is not None:
            pipe = factory(preset, "cpu", None)
        else:
            device, dtype = _torch_dtype("video" if preset.get("dtype") == "bf16" else kind)
            if kind == "video":
                pipe = _default_video_factory(preset, device, dtype)
            else:
                pipe = _default_image_factory(preset, device, dtype)
        _silence_stock_checker(pipe)
        fixed: list[str] = []
        if factory is None:
            freeze_weights(pipe)
        if factory is None and kind == "video":
            self._prepare_attention()
            fixed = enforce_dtypes(pipe, dtype, preset)
        try:
            _apply_memory(pipe, preset, mode)
        except Exception:
            self._pipe = None
            del pipe
            gc.collect()
            raise
        parts = {
            f"{n}": f"{row['dtype']}@{row['device']} {row['gb']}GB" for n, row in component_report(pipe).items()
        }
        try:
            log_vram("pipeline loaded", kind=kind, model=preset.get("id") or "", mode=mode,
                     sliced_attention=sdpa_is_sliced(),
                     fixed_dtypes="; ".join(fixed) or "none needed", **parts)
        except Exception:
            pass
        self.last_components = parts
        if mode == "gpu" and factory is None and kind == "video":
            try:
                check_weights_fit("loaded", f"{name} model")
            except WeightsDontFit:
                self._pipe = None
                del pipe
                gc.collect()
                _empty_cache()
                raise
        self._pipe = pipe
        self._pipe_key = key
        self._pipe_bytes = int(vram_estimate_gb(preset) * (1 << 30)) if mode == "gpu" else 0
        self._pipe_since = time.time()
        self._pipe_mode = mode
        self.last_pipe = pipe
        self.mode_reason = reason
        _sync_resident_file()
        return pipe

    def _invoke(self, pipe, kind: str, preset: dict, prompt: str, aspect: str) -> bytes:
        if kind == "video":
            width, height = _video_wh(preset, aspect)
            kwargs = {
                "prompt": prompt,
                "num_inference_steps": int(preset.get("steps") or 30),
                "guidance_scale": float(preset.get("guidance") if preset.get("guidance") is not None else 5.0),
                "width": width,
                "height": height,
                "num_frames": _frames(preset),
            }
            if preset.get("negative_prompt"):
                kwargs["negative_prompt"] = str(preset["negative_prompt"])
            _apply_wan_scheduler(pipe, preset)
        else:
            width, height = _image_wh(preset, aspect)
            kwargs = {
                "prompt": prompt,
                "num_inference_steps": int(preset.get("steps") or 30),
                "guidance_scale": float(preset.get("guidance") if preset.get("guidance") is not None else 6.5),
                "width": width,
                "height": height,
            }
            if preset.get("negative_prompt"):
                kwargs["negative_prompt"] = str(preset["negative_prompt"])
            if preset.get("source"):
                pipe, kwargs = self._edit_call(pipe, preset, kwargs)
        restore = None
        if kind == "video" and self.last_mode == "staged":
            restore = _stage_text_encoder(pipe, kwargs)
            try:
                if not self.video_factory:
                    check_weights_fit("staged", "video model")
            except WeightsDontFit:
                restore()
                raise
        base = getattr(self, "_pipe", None)
        try:
            return self._run_pipe(pipe, kind, preset, prompt, kwargs)
        finally:
            if restore is not None:
                restore()
            again = getattr(self, "_replace_memory", "")
            if again:
                # the edit pipeline took over the shared weights' offload hooks: hand them back to the loaded one
                self._replace_memory = ""
                if base is not None and base is not pipe:
                    try:
                        _apply_memory(base, preset, again)
                    except Exception as exc:
                        _LOG.warning("couldn't restore the offload of the loaded pipeline: %s", type(exc).__name__)

    def _tell_part(self, text: str) -> None:
        """The worker reported 'done/total' parts: pass it to the progress line."""
        try:
            done, total = (int(x) for x in text.strip().split("/", 1))
        except (TypeError, ValueError):
            return
        cb = self.part_cb
        if callable(cb):
            try:
                cb(done, total)
            except Exception:
                pass

    def _notify_part(self, done: int, total: int) -> None:
        if PART_HOOK is not None:
            try:
                PART_HOOK(done, total)
            except Exception:
                pass
            return
        self._tell_part(f"{done}/{total}")

    def _invoke_chain(self, pipe, preset: dict, prompt: str, aspect: str) -> bytes:
        """A whole clip in one run: every part on the already loaded model.

        Part 1 comes from the prompt (or from the picture being edited). Each part after it starts from the real
        last frame of the part before, decoded at full size (not read back from an encoded clip), with the same
        prompt led by a 'continuing the same shot' line and the same noise seed for the whole clip. At each seam the
        new part is colour-matched to the old one and a few frames are cross-faded, so the join is not a cut.
        A part after the first that can't be made ends the clip there, with a note for the chat."""
        import random

        from waerhouse.localgen.longvideo import OVERLAP_FRAMES, blend_parts, continuing_prompt

        chain = preset["chain"]
        total = len(chain.frames)
        seed = int(preset.get("seed") if preset.get("seed") is not None else random.randrange(1, 2**31 - 1))
        _LOG.info("clip of %d part(s), noise seed %d", total, seed)
        log_vram("clip started", parts=total, seed=seed)
        parts: list[list] = []
        started = time.monotonic()
        for index, count in enumerate(chain.frames):
            part = {k: v for k, v in preset.items() if k != "chain"}
            part.update(frames=int(count), seed=seed)
            part.pop("init_frame", None)
            collected: list = []
            part["_collect"] = collected
            text = prompt
            if index:
                part["init_frame"] = _png_bytes(parts[-1][-1])
                text = continuing_prompt(prompt)
            elif chain.first_frame:
                part["init_frame"] = bytes(chain.first_frame)
            part["chain_strength"] = float(chain.strength or 0.88)
            mark = time.monotonic()
            try:
                self._invoke(pipe, "video", part, text, aspect)
            except GenerationCancelled:
                raise
            except Exception as exc:
                from waerhouse.gpu_errors import is_gpu_failure

                if not index or is_gpu_failure(exc):
                    raise
                _LOG.warning("part %d of %d could not be made (%s); the clip ends after part %d",
                             index + 1, total, type(exc).__name__, index)
                self.last_note = (f"Part {index + 1} of {total} couldn't be made ({type(exc).__name__}), so the "
                                  f"video ends after part {index}.")
                break
            if not collected:
                raise RuntimeError("no frames")
            parts.append(collected)
            log_vram("clip part done", part=f"{index + 1}/{total}", seconds=round(time.monotonic() - mark, 1))
            self._notify_part(index + 1, total)
        frames = blend_parts(parts, OVERLAP_FRAMES)
        mark = time.monotonic()
        data = _mp4_bytes(frames, int(preset.get("fps") or 16))
        log_vram("clip encoded", frames=len(frames), seconds=round(time.monotonic() - mark, 1),
                 total_seconds=round(time.monotonic() - started, 1))
        return data

    def _place_variant(self, runner, pipe, preset: dict) -> None:
        """Give an edit pipeline (img2img / inpaint, made with `from_pipe`) the same memory placement as the loaded one.

        `from_pipe` shares the weights but not the CPU-offload setup: the new pipeline's components were moved to the
        GPU whole (text encoder + transformer + VAE, about 34 GB on a 24 GB card), so the edit spilled into shared
        system memory and ran at 150-280 s per step instead of about 1 s. The offload is set up again on the new
        pipeline (and on the loaded one after the run, see `_invoke`)."""
        if runner is pipe:
            return
        mode = str(getattr(self, "last_mode", "") or "")
        if mode in ("offload", "sequential"):
            _apply_memory(runner, preset, mode)
            self._replace_memory = mode

    def _edit_call(self, pipe, preset: dict, kwargs: dict):
        """(pipeline, its arguments) for an edit of an earlier picture; EditUnsupported when this model has none.

        mode "edit": image-to-image over the whole picture at the edit strength (kept close to the source).
        mode "inpaint": only the named region changes. The mask model finds it; the model's inpainting pipeline (or a
        masked image-to-image when it has none) redraws it, and everything outside the feathered mask is copied back
        from the original afterwards (`_composite`). No mask model, or a region it can't find: a plain edit, with a
        note for the chat."""
        import inspect

        from PIL import Image

        image = Image.open(io.BytesIO(bytes(preset["source"]))).convert("RGB")
        width, height = _edit_wh(image.size, preset)
        sized = image.resize((width, height))
        steps = int(kwargs.get("num_inference_steps") or 30)
        floor = min(0.95, 1.05 / max(1, steps))  # a few-step model needs enough strength to run a step at all
        mode = str(preset.get("edit_mode") or "edit")
        base = float(preset.get("edit_base_strength") or preset.get("edit_strength") or EDIT_STRENGTH)
        strength = float(preset.get("edit_strength") or EDIT_STRENGTH)
        mask = None
        if mode == "inpaint":
            region = str(preset.get("edit_region") or "")
            from waerhouse.localgen import masking

            if not masking.mask_ready():
                self.last_note = ("The inpaint mask model isn't downloaded, so I edited the whole picture lightly "
                                  "instead of only that part (Settings > Local media > Media models > Inpaint mask).")
            else:
                mask = masking.region_mask(sized, region)
                if mask is None:
                    self.last_note = (f"I couldn't find {region or 'that part'} on its own in the picture, so I edited "
                                      f"the whole picture lightly.")
            if mask is None:
                mode, strength = "edit", base
        runner = None
        call = dict(kwargs, image=sized, width=width, height=height)
        if mask is not None:
            runner = _make_inpaint(pipe)
            if runner is not None:
                call["mask_image"] = mask
            preset["_composite"] = (sized, mask)  # the untouched area comes back from the original
            _LOG.info("inpainting %r (%.0f%% of the picture) at strength %.2f%s", preset.get("edit_region"),
                      masking.mask_area(mask) * 100, strength, "" if runner is not None else " (masked image-to-image)")
        if runner is None:
            runner = _make_i2i(pipe)
        if runner is None:
            raise EditUnsupported("this image model can't edit an existing picture")
        self._place_variant(runner, pipe, preset)
        call["strength"] = round(min(0.95, max(strength, floor)), 2)
        try:
            from waerhouse import worker_log

            worker_log.log("edit", f"mode={mode} strength={call['strength']:.2f} size={width}x{height} "
                           f"memory={getattr(self, 'last_mode', '') or '?'} "
                           + " ".join(f"{n}={row['dtype']}@{row['device']}" for n, row in component_report(runner).items()),
                           inpaint_pipe=bool(call.get("mask_image")))
        except Exception:
            pass
        try:
            accepted = set(inspect.signature(runner.__call__).parameters)
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(runner.__call__).parameters.values()):
                call = {k: v for k, v in call.items() if k in accepted}
        except (TypeError, ValueError):
            pass
        return runner, call

    def _run_pipe(self, pipe, kind: str, preset: dict, prompt: str, kwargs: dict) -> bytes:
        _STEP["kind"] = f"{kind}:{preset.get('id') or ''}"
        real = hasattr(pipe, "_callback_tensor_inputs")
        if real:
            kwargs["callback_on_step_end"] = _cancel_callback
            if kind == "video" and preset.get("seed") is not None:
                # one noise seed for the whole clip: every part starts from the same noise, which keeps textures and
                # small shapes from changing character at the joins (a new generator each call, so each part gets the
                # same sequence, not the continuation of the one before)
                import torch

                kwargs["generator"] = torch.Generator("cpu").manual_seed(int(preset["seed"]))
        result = None
        if kind == "video" and preset.get("init_frame"):
            result = self._continue_from_frame(pipe, preset, kwargs, real)
        try:
            if result is None:
                result = pipe(**kwargs)
        except TypeError:
            if real:
                # never fall back to the pipeline's own defaults (81 frames of Wan can hang the GPU)
                raise
            result = pipe(prompt)
        if isinstance(result, (bytes, bytearray)):
            return bytes(result)
        if isinstance(result, tuple) and result and isinstance(result[0], (bytes, bytearray)):
            return bytes(result[0])
        if kind == "video":
            frames = _frame_list(getattr(result, "frames", None))
            if len(frames) == 0:
                raise RuntimeError("no frames")
            collect = preset.get("_collect")
            if isinstance(collect, list):  # a part of a chained clip: the frames stay in memory for the next part
                collect.extend(frames)
                return b""
            return _mp4_bytes(frames, int(preset.get("fps") or 16))
        images = _frame_list(getattr(result, "images", None))
        if len(images) == 0:
            raise RuntimeError("no image")
        keep = preset.pop("_composite", None)
        if keep:
            from waerhouse.localgen.masking import composite

            return _png_bytes(composite(keep[0], images[0], keep[1]))  # only the masked part changed
        return _png_bytes(images[0])

    def _continue_from_frame(self, pipe, preset: dict, kwargs: dict, real: bool):
        """Part 2+ of a chained clip: video-to-video from the previous part's last frame. None when that is not
        possible (the caller then makes the part from the prompt alone, as a new shot)."""
        i2v = bool(preset.get("i2v"))  # Wan 2.2 5B: true first-frame conditioning; Wan 2.1 1.3B: video-to-video
        runner = _make_i2v(pipe, preset) if i2v else _make_v2v(pipe)
        if runner is None:
            return None
        try:
            call = {
                "height": kwargs["height"],
                "width": kwargs["width"],
                "num_inference_steps": kwargs["num_inference_steps"],
                "guidance_scale": kwargs["guidance_scale"],
            }
            for key in ("prompt", "negative_prompt", "prompt_embeds", "negative_prompt_embeds", "generator"):
                if kwargs.get(key) is not None:
                    call[key] = kwargs[key]
            if i2v:
                from PIL import Image

                call["image"] = Image.open(io.BytesIO(preset["init_frame"])).convert("RGB").resize(
                    (kwargs["width"], kwargs["height"]))
                call["num_frames"] = kwargs["num_frames"]
            else:
                call["video"] = _seed_video(preset["init_frame"], kwargs["width"], kwargs["height"], kwargs["num_frames"])
                call["strength"] = float(preset.get("chain_strength") or 0.75)
            if real:
                call["callback_on_step_end"] = kwargs.get("callback_on_step_end")
            result = runner(**call)
            if i2v or not real:
                return result
            # A video-to-video part that came back frozen is made again once with more freedom.
            level = motion_level(_frame_list(getattr(result, "frames", None)))
            strength = float(call.get("strength") or 0.75)
            if 0 <= level < STATIC_MOTION and strength < 0.96:
                _LOG.warning("continuation came back frozen (motion %.2f); making it again with more freedom", level)
                try:
                    from waerhouse import worker_log

                    worker_log.log("continuation-static", f"motion={level:.2f} strength={strength:.2f}; retrying")
                except Exception:
                    pass
                call["strength"] = min(0.97, strength + 0.1)
                call["video"] = _seed_video(preset["init_frame"], kwargs["width"], kwargs["height"],
                                            kwargs["num_frames"], push=0.12)
                result = runner(**call)
            return result
        except GenerationCancelled:
            raise
        except Exception as exc:
            from waerhouse.gpu_errors import is_gpu_failure

            if is_oom(exc) or is_gpu_failure(exc):
                raise
            _LOG.warning("continuation from the last frame failed (%s); making the part as a new shot", type(exc).__name__)
            try:
                from waerhouse import worker_log

                worker_log.log("continuation-failed", f"{type(exc).__name__}: {exc}"[:400])
            except Exception:
                pass
            return None

    def _cancel_idle(self) -> None:
        self._idle_gen += 1
        timer = self._idle_timer
        self._idle_timer = None
        if timer is not None:
            timer.cancel()

    def _arm_idle(self) -> None:
        if self._closed or not self._pipe_key:
            return
        try:
            seconds = int(_settings().get("local_idle_unload_s") if _settings().get("local_idle_unload_s") is not None else 300)
        except (TypeError, ValueError):
            seconds = 300
        if seconds <= 0:
            return
        self._cancel_idle()
        gen = self._idle_gen
        key = self._pipe_key

        def fire():
            self._idle_fire(gen, key)

        timer = threading.Timer(seconds, fire)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _idle_fire(self, gen: int, key: str) -> None:
        if self._closed or gen != self._idle_gen:
            return
        if not key or self._pipe_key != key:
            return
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            get_scheduler().request_idle_unload(key, self.unload)
        except Exception:
            return


def _sync_resident_file() -> None:
    """Refresh gpu.resident.waerhouse.json (advisory, for Eche). Never raises."""
    try:
        from waerhouse import gpu_resident

        gpu_resident.sync()
    except Exception:
        pass


def reset_engine() -> None:
    LocalMediaEngine.reset()
    _VRAM_CACHE["v"] = None
    _VRAM_CACHE["t"] = 0.0
