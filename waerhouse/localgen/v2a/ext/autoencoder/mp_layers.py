"""Magnitude-preserving layers for the MMAudio 1D autoencoder (video-to-audio).

Independent implementation written for Waerhouse. It replaces a copy of NVIDIA's
`edm2_utils.py`, which is licensed CC BY-NC-SA 4.0 (non-commercial) and so could
not ship in an MIT release.

The layers follow the magnitude-preserving design published in Karras et al.,
"Analyzing and Improving the Training Dynamics of Diffusion Models" (EDM2, 2024):
a convolution whose weights are forced to unit magnitude before inference, a
scaled SiLU, a scaled residual sum, and pixel-style normalization. The module
keeps the same parameter names and tensor shapes (`weight`), so the MMAudio
checkpoints load unchanged, and the arithmetic is the same as before.

Licensed under the MIT License (see LICENSE).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

# Expected magnitude of SiLU's output for unit-variance Gaussian input (EDM2 paper).
_SILU_GAIN = 0.596


def normalize(x: torch.Tensor, dim=None, eps: float = 1e-4) -> torch.Tensor:
    """Scale x so its vectors along `dim` have unit magnitude (all dims but the first by default)."""
    if dim is None:
        dim = list(range(1, x.ndim))
    length = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    # The length is scaled by the root-mean-square factor sqrt(vectors / elements), then eps is added.
    length = length * math.sqrt(length.numel() / x.numel()) + eps
    return x / length.to(x.dtype)


def mp_silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU scaled back to unit output magnitude."""
    return F.silu(x) / _SILU_GAIN


def mp_sum(a: torch.Tensor, b: torch.Tensor, t: float = 0.5) -> torch.Tensor:
    """Weighted sum of a and b, scaled so unit-variance inputs give a unit-variance output."""
    scale = math.sqrt((1 - t) ** 2 + t ** 2)
    return torch.lerp(a, b, t) / scale


class MPConv1D(nn.Module):
    """1D convolution (or a linear map when the weight is 2D) with forced weight normalization."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.out_channels = out_channels
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.weight_norm_removed = False

    def forward(self, x: torch.Tensor, gain: float = 1) -> torch.Tensor:
        assert self.weight_norm_removed, "call remove_weight_norm() before inference"
        w = self.weight * gain
        if w.ndim == 2:
            return x @ w.t()
        return F.conv1d(x, w, padding=w.shape[-1] // 2)

    def remove_weight_norm(self):
        w = normalize(self.weight.to(torch.float32))
        w = w / math.sqrt(w[0].numel())
        self.weight.data.copy_(w.to(self.weight.dtype))
        self.weight_norm_removed = True
        return self
