"""MMAudio inference for Waerhouse: a clip's frames (and an optional text prompt) in, a waveform out.

Everything is read from folders the app's Download button filled; nothing is fetched from here. The CLIP model is
loaded with `transformers` (the Hugging Face copy of Apple's DFN5B CLIP that sits in the same repo) so no open_clip,
torchvision, timm or torchaudio is needed. Runs inside the audio worker process (torch's GPU context can't be freed
in-process), never in the app.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np

CLIP_SIZE = 384
CLIP_FPS = 8.0
SYNC_SIZE = 224
SYNC_FPS = 25.0
SAMPLE_RATE = 44100
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TEXT_LEN = 77
SOT, EOT = 49406, 49407


@dataclasses.dataclass
class Files:
    """Where the downloaded pieces are."""
    net: Path
    vae: Path
    synchformer: Path
    clip_dir: Path
    vocoder_dir: Path


def files_for(root: Path | None = None) -> Files:
    from waerhouse.localgen.models import local_dir_for

    mm = local_dir_for("hkchengrex/MMAudio", root)
    return Files(
        net=mm / "weights" / "mmaudio_large_44k_v2.pth",
        vae=mm / "ext_weights" / "v1-44.pth",
        synchformer=mm / "ext_weights" / "synchformer_state_dict.pth",
        clip_dir=local_dir_for("apple/DFN5B-CLIP-ViT-H-14-384", root),
        vocoder_dir=local_dir_for("nvidia/bigvgan_v2_44khz_128band_512x", root),
    )


def window_counts(duration: float) -> tuple[int, int]:
    """(clip frames at 8 fps, sync frames at 25 fps) the model takes for this length."""
    return int(CLIP_FPS * duration), int(SYNC_FPS * duration)


def usable_duration(clip_frames: int, sync_frames: int, wanted: float) -> float:
    """The window length the frames really cover (never more than asked): the model's own truncation rule."""
    return max(0.0, min(float(wanted), clip_frames / CLIP_FPS, sync_frames / SYNC_FPS))


def pad_tokens(ids: list[int]) -> list[int]:
    """CLIP tokens padded with 0 to 77 (that is what the audio model was trained with; the tokenizer's own padding
    would use the end-of-text id and change the sequence). Too long: cut, ending on end-of-text."""
    ids = [int(i) for i in ids]
    if len(ids) > TEXT_LEN:
        ids = ids[:TEXT_LEN]
        ids[-1] = EOT
    return ids + [0] * (TEXT_LEN - len(ids))


class Runner:
    """Loads MMAudio large 44k v2 once and makes the sound for any number of windows."""

    def __init__(self, files: Files, *, device: str | None = None, dtype=None):
        import torch

        self.files = files
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # half precision on a GPU (as the authors run it); CPU stays in float32
        self.dtype = dtype or (torch.bfloat16 if self.device != "cpu" else torch.float32)
        self.net = None
        self.clip = None
        self.tokenizer = None
        self.sync = None
        self.tod = None

    # --- loading -----------------------------------------------------------------------------------------------

    def load(self) -> None:
        import torch

        from waerhouse.localgen.v2a.ext.autoencoder import AutoEncoderModule
        from waerhouse.localgen.v2a.ext.synchformer import Synchformer
        from waerhouse.localgen.v2a.model.networks import get_my_mmaudio

        net = get_my_mmaudio("large_44k_v2")
        net.load_weights(torch.load(str(self.files.net), map_location="cpu", weights_only=True))
        self.net = net.to(self.device, self.dtype).eval()
        sync = Synchformer()
        sync.load_state_dict(torch.load(str(self.files.synchformer), map_location="cpu", weights_only=True))
        self.sync = sync.to(self.device, self.dtype).eval()
        tod = AutoEncoderModule(vae_ckpt_path=str(self.files.vae), vocoder_ckpt_path=str(self.files.vocoder_dir),
                                mode="44k", need_vae_encoder=False)
        self.tod = tod.to(self.device, self.dtype).eval()
        self._load_clip()

    def _load_clip(self) -> None:
        from transformers import CLIPConfig, CLIPModel, CLIPTokenizerFast

        folder = str(self.files.clip_dir)
        config = CLIPConfig.from_pretrained(folder, local_files_only=True)
        # The weights have 27x27 patches either way (378 and 384 both give 27 with a 14 px patch); the audio model
        # feeds 384 pixel frames, so say so, or transformers refuses a picture that isn't 378.
        config.vision_config.image_size = CLIP_SIZE
        key = "dtype" if _accepts_dtype() else "torch_dtype"
        model = CLIPModel.from_pretrained(folder, config=config, local_files_only=True, **{key: self.dtype})
        self.clip = model.to(self.device).eval()
        self.tokenizer = CLIPTokenizerFast.from_pretrained(folder, local_files_only=True)

    # --- encoders (same maths as the reference FeaturesUtils) --------------------------------------------------

    def encode_clip_frames(self, frames, batch_size: int = 40):
        """frames: float (T, 3, 384, 384) in [0, 1] -> (1, T, 1024) normalised image features."""
        import torch
        import torch.nn.functional as F

        mean = torch.tensor(CLIP_MEAN, device=frames.device, dtype=frames.dtype).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=frames.device, dtype=frames.dtype).view(1, 3, 1, 1)
        x = (frames - mean) / std
        out = []
        with torch.inference_mode():
            for i in range(0, x.shape[0], batch_size):
                feats = self._image_features(x[i:i + batch_size])
                out.append(F.normalize(feats, dim=-1))
        return torch.cat(out, dim=0).unsqueeze(0)

    def _image_features(self, pixels):
        vision = self.clip.vision_model(pixel_values=pixels)
        pooled = getattr(vision, "pooler_output", None)
        if pooled is None:
            pooled = vision[1]
        return self.clip.visual_projection(pooled)

    def encode_text(self, texts: list[str]):
        """(B, 77, 1024): the text model's last hidden state, layer-normed and unit-length per token."""
        import torch
        import torch.nn.functional as F

        rows = []
        for text in texts:
            ids = self.tokenizer(str(text or ""), add_special_tokens=True, truncation=True,
                                 max_length=TEXT_LEN)["input_ids"]
            rows.append(pad_tokens(ids))
        tokens = torch.tensor(rows, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.clip.text_model(input_ids=tokens)
            hidden = getattr(out, "last_hidden_state", None)
            if hidden is None:
                hidden = out[0]
            return F.normalize(hidden, dim=-1)

    def encode_sync_frames(self, frames, batch_size: int = 40):
        """frames: float (T, 3, 224, 224) in [-1, 1] -> (1, S*8, 768)."""
        import torch

        x = frames.unsqueeze(0)
        _b, t = x.shape[0], x.shape[1]
        segment, step = 16, 8
        count = (t - segment) // step + 1
        if count <= 0:
            raise ValueError("clip too short for the sync branch")
        parts = [x[:, i * step:i * step + segment] for i in range(count)]
        x = torch.stack(parts, dim=1)  # (1, S, T, C, H, W)
        x = x.reshape(count, 1, segment, *x.shape[3:])
        outputs = []
        with torch.inference_mode():
            for i in range(0, count, batch_size):
                outputs.append(self.sync(x[i:i + batch_size]))
        feats = torch.cat(outputs, dim=0)  # (S, 1, 8, 768)
        return feats.reshape(1, -1, feats.shape[-1])

    # --- one window --------------------------------------------------------------------------------------------

    def generate(self, clip_u8: np.ndarray, sync_u8: np.ndarray, prompt: str, *, duration: float, seed: int = 42,
                 steps: int = 25, cfg: float = 4.5, negative: str = "") -> np.ndarray:
        """Mono float32 samples at 44.1 kHz for one window of at most 8 s (clip_u8 (N,384,384,3), sync_u8 (M,224,224,3))."""
        import torch

        from waerhouse.localgen.v2a.model.flow_matching import FlowMatching
        from waerhouse.localgen.v2a.model.sequence_config import CONFIG_44K

        n_clip, n_sync = window_counts(duration)
        duration = usable_duration(min(len(clip_u8), n_clip), min(len(sync_u8), n_sync), duration)
        n_clip, n_sync = window_counts(duration)
        if n_clip < 1 or n_sync < 16:
            raise ValueError("clip too short")
        seq = dataclasses.replace(CONFIG_44K, duration=duration)
        self.net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len)
        dev, dt = self.device, self.dtype
        clip = torch.from_numpy(clip_u8[:n_clip]).permute(0, 3, 1, 2).to(dev).float() / 255.0
        sync = torch.from_numpy(sync_u8[:n_sync]).permute(0, 3, 1, 2).to(dev).float() / 255.0
        sync = (sync - 0.5) / 0.5
        clip_features = self.encode_clip_frames(clip.to(dt))
        sync_features = self.encode_sync_frames(sync.to(dt))
        text_features = self.encode_text([prompt])
        negative_features = self.encode_text([negative])
        rng = torch.Generator(device=dev)
        rng.manual_seed(int(seed))
        with torch.inference_mode():
            x0 = torch.randn(1, self.net.latent_seq_len, self.net.latent_dim, device=dev, dtype=dt, generator=rng)
            cond = self.net.preprocess_conditions(clip_features, sync_features, text_features.to(dt))
            empty = self.net.get_empty_conditions(1, negative_text_features=negative_features.to(dt))
            fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=int(steps))
            x1 = fm.to_data(lambda t, x: self.net.ode_wrapper(t, x, cond, empty, float(cfg)), x0)
            x1 = self.net.unnormalize(x1)
            spec = self.tod.decode(x1.transpose(1, 2))
            audio = self.tod.vocode(spec)
        samples = audio.float().cpu().numpy()[0].reshape(-1)
        return samples[: int(math.floor(duration * SAMPLE_RATE))]

    def close(self) -> None:
        self.net = self.clip = self.sync = self.tod = self.tokenizer = None


def _accepts_dtype() -> bool:
    """transformers 5 renamed torch_dtype to dtype."""
    try:
        import transformers

        return int(str(transformers.__version__).split(".")[0]) >= 5
    except Exception:
        return False
