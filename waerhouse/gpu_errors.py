"""Recognise a GPU or driver failure from an error, and say it plainly."""

from __future__ import annotations

GPU_RESET_TEXT = "the GPU driver reset or crashed during generation"

_MARKERS = (
    "unspecified launch failure",
    "hiperror",
    "hip error",
    "rocm error",
    "device lost",
    "device-side assert",
    "cuda error",
    "gpu-reset",
    "llama-server process has terminated",
    "llama runner process has terminated",
    "0xc0000409",
    "0xc0000005",
    "hipstreamsynchronize",
    "driver reset",
    "amdkmdag",
)


class GpuFailure(RuntimeError):
    """The GPU, the HIP runtime or a model server died under us."""

    def __init__(self, detail: str = ""):
        super().__init__("gpu-reset" + (f": {detail}" if detail else ""))


def is_gpu_failure(value) -> bool:
    """True for an exception or text that looks like a lost device or a crashed runner."""
    if isinstance(value, GpuFailure):
        return True
    text = f"{type(value).__name__} {value}".lower() if isinstance(value, BaseException) else str(value or "").lower()
    if "out of memory" in text or "outofmemory" in text:
        return False
    return any(marker in text for marker in _MARKERS)
