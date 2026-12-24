"""Masks for inpainting: which pixels of a picture a named region ("her shirt", "the sky") covers.

CLIPSeg (CIDAS/clipseg-rd64-refined, Apache-2.0, about 0.6 GB) reads the picture and a short phrase and scores every
pixel. It is small enough to run on the CPU in a second or two, so it needs no VRAM and nothing outside transformers,
which works the same on ROCm, CUDA and CPU-only Windows installs. It is optional: it is used only after its Download
button in Settings > Local media (Media models) was pressed, and never fetched on its own. Without it, or when the
phrase matches nothing (or nearly the whole picture), the caller edits the whole picture instead.

The mask is grown a little and feathered, so the change blends in, and `composite` copies every pixel outside it back
from the original, so the rest of the picture stays exactly as it was.
"""

from __future__ import annotations

import logging

_LOG = logging.getLogger(__name__)

MIN_AREA = 0.002   # less than this share of the picture: nothing was found
MAX_AREA = 0.70    # more than this: the "region" is really the whole picture, so a plain edit is better
FLOOR = 0.30       # a pixel must score at least this (after the sigmoid) to be part of the region
RELATIVE = 0.45    # ... and at least this share of the best score in the picture

SEGMENTER_FACTORY = None  # tests: callable() -> callable(image, phrases) -> list of 2-D arrays in 0..1


def mask_preset() -> dict:
    from waerhouse.localgen.models import DEFAULT_MASK, MASK_PRESETS

    return dict(MASK_PRESETS[DEFAULT_MASK])


def mask_ready() -> bool:
    """The mask model is downloaded (or a test segmenter is set)."""
    if SEGMENTER_FACTORY is not None:
        return True
    try:
        from waerhouse.localgen.models import preset_ready

        return bool(preset_ready(mask_preset()))
    except Exception:
        return False


def mask_state() -> tuple[str, str]:
    """('ok' | 'download', plain words) for the inpainting mask model (an app-wide choice: downloaded or not)."""
    if mask_ready():
        return "ok", ""
    preset = mask_preset()
    return "download", (f"The inpainting mask model ({preset['label']}) isn't downloaded, so edits change the whole "
                        f"picture lightly. It is about {preset['size_gb']:g} GB: press its Download button in "
                        f"Settings > Local media (Media models).")


def _default_segmenter():
    import os

    import numpy as np
    import torch
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    from waerhouse.localgen.models import local_dir_for

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    folder = str(local_dir_for(mask_preset()["repo"]))
    processor = CLIPSegProcessor.from_pretrained(folder, local_files_only=True)
    model = CLIPSegForImageSegmentation.from_pretrained(folder, local_files_only=True).float()
    model.eval()  # on the CPU: it is tiny, and the GPU belongs to the picture model

    def run(image, phrases: list[str]) -> list:
        inputs = processor(text=list(phrases), images=[image] * len(phrases), padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        return [torch.sigmoid(row).float().numpy().astype(np.float32) for row in logits]

    return run


def split_region(region: str) -> list[str]:
    return [part.strip() for part in str(region or "").split(",") if part.strip()][:3]


def region_mask(image, region: str):
    """A feathered 'L' mask the size of `image` (white = may change) for the named region(s), or None when the model
    isn't there, nothing matches, or the match covers nearly the whole picture."""
    import numpy as np
    from PIL import Image, ImageFilter

    phrases = split_region(region)
    if not phrases or not mask_ready():
        return None
    try:
        factory = SEGMENTER_FACTORY or _default_segmenter
        scores = factory()(image.convert("RGB"), phrases)
    except Exception as exc:
        _LOG.warning("mask model failed: %s", type(exc).__name__)
        return None
    width, height = image.size
    union = np.zeros((height, width), dtype=np.float32)
    for score in scores or []:
        arr = np.asarray(score, dtype=np.float32)
        if arr.ndim != 2 or arr.size == 0:
            continue
        peak = float(arr.max())
        if peak < FLOOR:
            continue  # this phrase isn't in the picture
        keep = (arr >= max(FLOOR, peak * RELATIVE)).astype(np.uint8) * 255
        resized = np.asarray(Image.fromarray(keep, "L").resize((width, height), Image.BILINEAR), dtype=np.float32)
        union = np.maximum(union, resized)
    binary = union >= 128
    area = float(binary.mean()) if binary.size else 0.0
    if area < MIN_AREA or area > MAX_AREA:
        _LOG.info("mask for %r covers %.1f%% of the picture: not used", region, area * 100)
        return None
    mask = Image.fromarray((binary * 255).astype(np.uint8), "L")
    side = max(width, height)
    grow = max(3, int(side * 0.02)) | 1          # odd, about 2% of the picture: covers the region's edge
    mask = mask.filter(ImageFilter.MaxFilter(grow))
    return mask.filter(ImageFilter.GaussianBlur(max(2.0, side * 0.012)))


def mask_area(mask) -> float:
    import numpy as np

    arr = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    return float(arr.mean()) if arr.size else 0.0


def composite(original, result, mask):
    """The result inside the mask, the original everywhere else (feathered edge), at the original's size."""
    import numpy as np
    from PIL import Image

    if not isinstance(result, Image.Image):
        arr = np.asarray(result)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        result = Image.fromarray(arr)
    base = original.convert("RGB")
    result = result.convert("RGB")
    if result.size != base.size:
        result = result.resize(base.size, Image.LANCZOS)
    alpha = mask.convert("L")
    if alpha.size != base.size:
        alpha = alpha.resize(base.size, Image.BILINEAR)
    return Image.composite(result, base, alpha)


__all__ = ["composite", "mask_area", "mask_ready", "mask_state", "region_mask", "split_region"]
