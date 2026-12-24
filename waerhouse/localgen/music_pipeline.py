"""ACE-Step 1.5 (turbo) text-to-music for Waerhouse: a caption (and optional lyrics) in, a stereo waveform out.

The DiT code is the model authors' own (vendored in `waerhouse.localgen.acestep`, MIT). Only the plain text-to-music path
is here: no language model, no reference audio, no cover/repaint tasks. Everything is read from folders the app's Download
button filled and nothing is fetched. It runs inside the music worker process (a GPU context can't be freed in-process).
The three parts are loaded one after the other and freed again, so the peak is the DiT (about 5 GB in bf16), not the sum.
"""

from __future__ import annotations

import dataclasses
import gc
import math
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48000
LATENT_RATE = 25            # latent frames per second (1920 samples each)
MIN_SECONDS = 10.0          # the model's documented floor
MAX_SECONDS = 120.0
INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
LYRICS = "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>"
TURBO_STEPS = 8


@dataclasses.dataclass
class Files:
    dit: Path
    vae: Path
    text: Path


def files_for(root: Path | None = None) -> Files:
    from waerhouse.localgen.models import local_dir_for

    base = local_dir_for("ACE-Step/Ace-Step1.5", root)
    return Files(dit=base / "acestep-v15-turbo", vae=base / "vae", text=base / "Qwen3-Embedding-0.6B")


def meta_text(duration: float) -> str:
    return f"- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: {int(duration)} seconds\n"


def prompt_texts(caption: str, lyrics: str, duration: float) -> tuple[str, str]:
    """(caption block, lyric block) exactly as the reference handler formats them for text-to-music."""
    lyric = (lyrics or "").strip() or "[Instrumental]"
    language = "unknown"
    return (PROMPT.format(INSTRUCTION, (caption or "").strip(), meta_text(duration)), LYRICS.format(language, lyric))


def clamp_seconds(value: float) -> float:
    return max(MIN_SECONDS, min(MAX_SECONDS, float(value or 30.0)))


def latent_frames(seconds: float) -> int:
    return int(seconds * SAMPLE_RATE // 1920)


class Runner:
    def __init__(self, files: Files, *, device: str | None = None, dtype=None):
        import torch

        self.files = files
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.bfloat16 if self.device != "cpu" else torch.float32)

    def _free(self, *objs) -> None:
        del objs
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def encode_text(self, caption_block: str, lyric_block: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(self.files.text), local_files_only=True)
        enc = AutoModel.from_pretrained(str(self.files.text), local_files_only=True).to(self.device).to(self.dtype).eval()
        t = tok(caption_block, padding="longest", truncation=True, max_length=256, return_tensors="pt")
        ly = tok(lyric_block, padding="longest", truncation=True, max_length=2048, return_tensors="pt")
        with torch.inference_mode():
            text_h = enc(input_ids=t.input_ids.to(self.device)).last_hidden_state
            lyric_h = enc.embed_tokens(ly.input_ids.to(self.device))
        out = (text_h.to(self.dtype), t.attention_mask.bool().to(self.device),
               lyric_h.to(self.dtype), ly.attention_mask.bool().to(self.device))
        self._free(enc)
        return out

    def generate(self, caption: str, lyrics: str = "", *, seconds: float = 30.0, seed: int = 42,
                 steps: int = TURBO_STEPS) -> np.ndarray:
        """Stereo float32 samples, shape (2, n), 48 kHz."""
        import torch

        from waerhouse.localgen.acestep.configuration import AceStepConfig
        from waerhouse.localgen.acestep.modeling import AceStepConditionGenerationModel

        seconds = clamp_seconds(seconds)
        caption_block, lyric_block = prompt_texts(caption, lyrics, seconds)
        text_h, text_m, lyric_h, lyric_m = self.encode_text(caption_block, lyric_block)
        dit_dir = str(self.files.dit)
        config = AceStepConfig.from_pretrained(dit_dir, local_files_only=True)
        model = self._load_dit(AceStepConditionGenerationModel, config)
        silence = torch.load(str(self.files.dit / "silence_latent.pt"), weights_only=True, map_location="cpu")
        silence = silence.transpose(1, 2).to(self.device).to(self.dtype)  # (1, frames, 64)
        frames = latent_frames(seconds)
        reps = int(math.ceil(frames / silence.shape[1]))
        src = silence[0].repeat(reps, 1)[:frames].unsqueeze(0)
        chunk = torch.ones(1, frames, dtype=torch.bool, device=self.device).unsqueeze(-1).repeat(1, 1, src.shape[2])
        refer = silence[:, :750, :]
        with torch.inference_mode():
            out = model.generate_audio(
                text_hidden_states=text_h, text_attention_mask=text_m,
                lyric_hidden_states=lyric_h, lyric_attention_mask=lyric_m,
                refer_audio_acoustic_hidden_states_packed=refer,
                refer_audio_order_mask=torch.zeros(1, dtype=torch.long, device=self.device),
                src_latents=src, chunk_masks=chunk, is_covers=torch.zeros(1, dtype=torch.bool, device=self.device),
                silence_latent=silence, seed=int(seed), fix_nfe=int(steps), infer_method="ode", shift=3.0,
            )
        latents = out["target_latents"].detach()
        self._free(model)
        return self._decode(latents)

    def _load_dit(self, cls, config):
        """Build on the device and fill from the safetensors file. (`from_pretrained` builds on the meta device, and the
        quantiser's constructor reads a value, which a meta tensor can't give.)"""
        import torch
        from safetensors.torch import load_file

        previous = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        try:
            with torch.device(self.device):
                config._attn_implementation = "sdpa"
                model = cls(config)
        finally:
            torch.set_default_dtype(previous)
        state = load_file(str(self.files.dit / "model.safetensors"), device="cpu")
        result = model.load_state_dict(state, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("The music model's weights don't match its code (%d missing, %d unexpected)."
                               % (len(result.missing_keys), len(result.unexpected_keys)))
        return model.to(self.dtype).eval()

    def _decode(self, latents) -> np.ndarray:
        import torch
        from diffusers.models import AutoencoderOobleck

        vae = AutoencoderOobleck.from_pretrained(str(self.files.vae), local_files_only=True)
        vae = vae.to(self.device).to(self.dtype).eval()
        with torch.inference_mode():
            wav = vae.decode(latents.transpose(1, 2).contiguous().to(self.dtype)).sample
        audio = wav.float().cpu().numpy()[0]
        self._free(vae)
        if audio.shape[0] == 1:
            audio = np.concatenate([audio, audio], axis=0)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        return np.nan_to_num(audio.astype(np.float32))
