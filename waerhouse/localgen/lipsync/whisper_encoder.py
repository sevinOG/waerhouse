"""Whisper's audio encoder, as LatentSync uses it: every encoder layer's output for each 20 ms step of the sound.

Adapted from OpenAI Whisper (MIT licence) and LatentSync's `whisper/audio2feature.py` (Apache-2.0, after MuseTalk).
Only the encoder is built (the text decoder of the checkpoint is never loaded). The sound is read by the caller as
16 kHz mono float32 samples, so nothing here needs ffmpeg-python, librosa, decord or torchaudio.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_FRAMES = 3000          # mel frames in Whisper's 30 s window
FEAT_PER_SECOND = 50     # encoder steps per second (one every 20 ms)
FEAT_LENGTH = (2, 2)     # LatentSync's audio_feat_length: video frames of context before and after


def _torch():
    import torch

    return torch


def build_encoder(dims: dict):
    torch = _torch()
    from torch import nn
    import torch.nn.functional as F

    class LayerNorm(nn.LayerNorm):
        def forward(self, x):
            return super().forward(x.float()).type(x.dtype)

    class Linear(nn.Linear):
        def forward(self, x):
            return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    class Conv1d(nn.Conv1d):
        def _conv_forward(self, x, weight, bias):
            return super()._conv_forward(x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype))

    class MultiHeadAttention(nn.Module):
        def __init__(self, n_state: int, n_head: int):
            super().__init__()
            self.n_head = n_head
            self.query = Linear(n_state, n_state)
            self.key = Linear(n_state, n_state, bias=False)
            self.value = Linear(n_state, n_state)
            self.out = Linear(n_state, n_state)

        def forward(self, x):
            q, k, v = self.query(x), self.key(x), self.value(x)
            n_batch, n_ctx, n_state = q.shape
            scale = (n_state // self.n_head) ** -0.25
            q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3) * scale
            k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 3, 1) * scale
            v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)
            w = F.softmax((q @ k).float(), dim=-1).to(q.dtype)
            return self.out((w @ v).permute(0, 2, 1, 3).flatten(start_dim=2))

    class Block(nn.Module):
        def __init__(self, n_state: int, n_head: int):
            super().__init__()
            self.attn = MultiHeadAttention(n_state, n_head)
            self.attn_ln = LayerNorm(n_state)
            self.mlp = nn.Sequential(Linear(n_state, n_state * 4), nn.GELU(), Linear(n_state * 4, n_state))
            self.mlp_ln = LayerNorm(n_state)

        def forward(self, x):
            x = x + self.attn(self.attn_ln(x))
            return x + self.mlp(self.mlp_ln(x))

    def sinusoids(length, channels, max_timescale=10000):
        increment = np.log(max_timescale) / (channels // 2 - 1)
        inv = torch.exp(-increment * torch.arange(channels // 2))
        scaled = torch.arange(length)[:, None] * inv[None, :]
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)

    class AudioEncoder(nn.Module):
        def __init__(self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
            super().__init__()
            self.conv1 = Conv1d(n_mels, n_state, kernel_size=3, padding=1)
            self.conv2 = Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
            self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))
            self.blocks = nn.ModuleList([Block(n_state, n_head) for _ in range(n_layer)])
            self.ln_post = LayerNorm(n_state)

        def layers(self, x):
            """(batch, n_layer + 1, n_ctx, n_state): the input to the blocks and each block's output (no ln_post)."""
            x = F.gelu(self.conv1(x))
            x = F.gelu(self.conv2(x))
            x = x.permute(0, 2, 1)
            x = (x + self.positional_embedding).to(x.dtype)
            outs = [x]
            for block in self.blocks:
                x = block(x)
                outs.append(x)
            return torch.stack(outs, dim=1)

    return AudioEncoder(int(dims["n_mels"]), int(dims["n_audio_ctx"]), int(dims["n_audio_state"]),
                        int(dims["n_audio_head"]), int(dims["n_audio_layer"]))


def mel_filters():
    with np.load(Path(__file__).with_name("mel_filters.npz")) as data:
        return data["mel_80"]


def log_mel(samples, device="cpu"):
    """Whisper's log-mel spectrogram (80, frames) of 16 kHz mono samples."""
    torch = _torch()
    audio = torch.as_tensor(np.asarray(samples, dtype=np.float32), device=device)
    window = torch.hann_window(N_FFT, device=device)
    stft = torch.stft(audio, N_FFT, HOP_LENGTH, window=window, return_complex=True)
    magnitudes = stft[:, :-1].abs() ** 2
    mel = torch.as_tensor(mel_filters(), device=device) @ magnitudes
    log_spec = torch.clamp(mel, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


class Encoder:
    """Loads the encoder half of `whisper/tiny.pt` and turns sound into LatentSync's per-frame audio features."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu", dtype=None):
        torch = _torch()
        data = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        dims = data["dims"]
        self.model = build_encoder(dims)
        state = {k[len("encoder."):]: v for k, v in data["model_state_dict"].items() if k.startswith("encoder.")}
        self.model.load_state_dict(state, strict=True)
        self.device = device
        self.dtype = dtype or torch.float32
        self.model.to(device=device, dtype=self.dtype).eval()
        self.dim = int(dims["n_audio_state"])

    def features(self, samples) -> "object":
        """(steps, n_layer + 1, dim) float32 on the CPU: one row per 20 ms of the sound (Whisper's 30 s windows,
        each cut to the part that holds sound, as LatentSync's transcribe-based code does)."""
        torch = _torch()
        with torch.no_grad():
            mel = log_mel(samples, device=self.device)
            total = int(mel.shape[-1])
            parts = []
            for seek in range(0, max(total, 1), N_FRAMES):
                end = min(seek + N_FRAMES, total)
                segment = mel[:, seek:seek + N_FRAMES]
                if segment.shape[-1] < N_FRAMES:
                    segment = torch.nn.functional.pad(segment, (0, N_FRAMES - segment.shape[-1]))
                out = self.model.layers(segment.unsqueeze(0).to(self.dtype))  # (1, L+1, 1500, dim)
                out = out.permute(0, 2, 1, 3).squeeze(0).float().cpu()       # (1500, L+1, dim)
                parts.append(out[: int((end - seek) / 2)])
            return torch.cat(parts, dim=0)


def frame_chunk(features, frame_index: int, fps: float = 25.0, feat_length=FEAT_LENGTH):
    """LatentSync's `get_sliced_feature`: the audio context for one video frame, (10 * (n_layer + 1), dim)."""
    torch = _torch()
    length = int(features.shape[0])
    center = int(frame_index * FEAT_PER_SECOND / fps)
    left = center - feat_length[0] * 2
    right = center + (feat_length[1] + 1) * 2
    idx = [min(length - 1, max(0, i)) for i in range(left, right)]
    picked = features[torch.as_tensor(idx)]
    return picked.reshape(-1, features.shape[-1])


def frame_chunks(features, frames: int, fps: float = 25.0) -> list:
    """One audio context per video frame (the clip's length decides, not the sound's)."""
    return [frame_chunk(features, i, fps) for i in range(int(frames))]
