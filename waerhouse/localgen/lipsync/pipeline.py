"""LatentSync 1.6 inference: a clip's frames (25 fps) and the sound to match in, the same frames with the mouth redrawn out.

Follows LatentSync's `LipsyncPipeline` and `AlignRestore` (Apache-2.0) step by step, rewritten for Waerhouse:
no DiffusionPipeline base, no kornia (warps, erosion and blur are torch ops), no OpenCV or decord (frames come in as
numpy arrays from ffmpeg), no torchaudio (the sound comes in as 16 kHz samples). Two changes in behaviour:

* the clip's length decides how long the result is (the sound is cut or padded to it; upstream loops the video);
* a frame with no usable face is left as it was instead of failing the whole clip; only a clip with no face at all
  is refused (`NoFace`).

Runs in the worker process on the GPU (half precision), never in the app.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np

from waerhouse.localgen.lipsync.faces import FaceFinder, NoFace  # noqa: F401  (NoFace is re-exported)

FPS = 25
RESOLUTION = 512
NUM_FRAMES = 16          # frames per UNet pass
STEPS = 20
GUIDANCE = 1.5
SEED = 1247
VAE_SCALE = 0.18215
VAE_SLICE = 4            # frames per VAE encode/decode call (keeps the peak well under the UNet's)
TEMPLATE = np.array([[19 - 2, 30 - 10], [56 + 2, 30 - 10], [37.5, 45 - 5]], dtype=np.float64)

UNET_CONFIG = {
    "act_fn": "silu", "add_audio_layer": True, "attention_head_dim": 8, "block_out_channels": [320, 640, 1280, 1280],
    "center_input_sample": False, "cross_attention_dim": 384,
    "down_block_types": ["CrossAttnDownBlock3D", "CrossAttnDownBlock3D", "CrossAttnDownBlock3D", "DownBlock3D"],
    "mid_block_type": "UNetMidBlock3DCrossAttn",
    "up_block_types": ["UpBlock3D", "CrossAttnUpBlock3D", "CrossAttnUpBlock3D", "CrossAttnUpBlock3D"],
    "downsample_padding": 1, "flip_sin_to_cos": True, "freq_shift": 0, "in_channels": 13, "layers_per_block": 2,
    "mid_block_scale_factor": 1, "norm_eps": 1e-5, "norm_num_groups": 32, "out_channels": 4, "sample_size": 64,
    "resnet_time_scale_shift": "default", "use_motion_module": True, "motion_module_resolutions": [1, 2, 4, 8],
    "motion_module_mid_block": False, "motion_module_decoder_only": False, "motion_module_type": "Vanilla",
    "motion_module_kwargs": {
        "num_attention_heads": 8, "num_transformer_block": 1, "attention_block_types": ["Temporal_Self", "Temporal_Self"],
        "temporal_position_encoding": True, "temporal_position_encoding_max_len": 24, "temporal_attention_dim_div": 1,
        "zero_initialize": True,
    },
}
SCHEDULER_CONFIG = {
    "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085, "clip_sample": False,
    "num_train_timesteps": 1000, "set_alpha_to_one": False, "steps_offset": 1, "trained_betas": None,
}


@dataclasses.dataclass
class Files:
    unet: Path
    whisper: Path
    vae_dir: Path
    faces_dir: Path


def files_for(root: Path | None = None) -> Files:
    from waerhouse.localgen.models import local_dir_for

    base = local_dir_for("ByteDance/LatentSync-1.6", root)
    return Files(
        unet=base / "latentsync_unet.pt",
        whisper=base / "whisper" / "tiny.pt",
        vae_dir=local_dir_for("stabilityai/sd-vae-ft-mse", root),
        faces_dir=local_dir_for("public-data/insightface", root) / "models" / "buffalo_l",
    )


# --- face alignment (AlignRestore without kornia) -------------------------------------------------------------------

def face_geometry(resolution: int = RESOLUTION) -> tuple[np.ndarray, tuple[int, int]]:
    """(the three template points, (crop width, crop height)) for the aligned face crop."""
    ratio = resolution / 256 * 2.8
    return TEMPLATE * ratio, (int(75 * ratio), int(100 * ratio))


class Smoother:
    """LatentSync's `transformation_from_points`: a similarity transform from the three points to the template, with
    the nose offset smoothed from frame to frame (80 % new, 20 % previous)."""

    def __init__(self, template: np.ndarray):
        self.template = np.asarray(template, dtype=np.float64)
        self.bias = None

    def matrix(self, points: np.ndarray, smooth: bool = True) -> np.ndarray:
        p1 = np.asarray(points, dtype=np.float64)
        p2 = self.template
        c1, c2 = p1.mean(axis=0), p2.mean(axis=0)
        q1, q2 = p1 - c1, p2 - c2
        s1, s2 = q1.std(ddof=1), q2.std(ddof=1)  # torch.std over all values (unbiased), as upstream
        n1, n2 = q1 / s1, q2 / s2
        u, _s, vt = np.linalg.svd(n1.T @ n2)
        v = vt.T
        r = v @ u.T
        if np.linalg.det(r) < 0:
            v[:, -1] = -v[:, -1]
            r = v @ u.T
        sr = (s2 / s1) * r
        t = c2.reshape(2, 1) - (s2 / s1) * (r @ c1.reshape(2, 1))
        m = np.concatenate([sr, t], axis=1)
        if smooth:
            bias = n2[2] - n1[2]
            if self.bias is not None:
                bias = self.bias * 0.2 + bias * 0.8
            self.bias = bias
            m[:, 2] = m[:, 2] + bias
        return m


def invert_affine(m: np.ndarray) -> np.ndarray:
    full = np.vstack([np.asarray(m, dtype=np.float64), [0.0, 0.0, 1.0]])
    return np.linalg.inv(full)[:2]


def warp_affine(img, matrix: np.ndarray, out_hw: tuple[int, int], fill: float = 0.0):
    """kornia.geometry.warp_affine (bilinear, align_corners=True, constant fill) with torch's grid_sample.
    img: (B, C, H, W) float tensor; matrix: 2x3 from source pixels to output pixels."""
    import torch
    import torch.nn.functional as F

    _, _, h, w = img.shape
    oh, ow = int(out_hw[0]), int(out_hw[1])
    inv = torch.as_tensor(invert_affine(matrix), dtype=torch.float32, device=img.device)
    ys, xs = torch.meshgrid(torch.arange(oh, device=img.device, dtype=torch.float32),
                            torch.arange(ow, device=img.device, dtype=torch.float32), indexing="ij")
    ones = torch.ones_like(xs)
    src = torch.stack([xs, ys, ones], dim=-1) @ inv.T  # (oh, ow, 2) source pixel of each output pixel
    gx = src[..., 0] / max(w - 1, 1) * 2 - 1
    gy = src[..., 1] / max(h - 1, 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(img.shape[0], -1, -1, -1).to(img.dtype)
    out = F.grid_sample(img - fill, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return out + fill


def erode(mask, size: int):
    """cv2.erode / kornia erosion with a size x size box (the border never erodes)."""
    import torch.nn.functional as F

    size = int(size)
    if size <= 1:
        return mask
    left = size // 2
    right = size - 1 - left
    padded = F.pad(mask, (left, right, left, right), value=1.0)
    return -F.max_pool2d(-padded, kernel_size=size, stride=1)


def gaussian_blur(img, size: int, sigma: float):
    """kornia.filters.gaussian_blur2d (reflect border), separable."""
    import torch
    import torch.nn.functional as F

    size = int(size)
    if size <= 1:
        return img
    x = torch.arange(size, dtype=torch.float32, device=img.device) - (size - 1) / 2.0
    kernel = torch.exp(-(x ** 2) / (2.0 * float(sigma) ** 2))
    kernel = (kernel / kernel.sum()).to(img.dtype)
    c = img.shape[1]
    pad = size // 2
    out = F.pad(img, (pad, pad, 0, 0), mode="reflect")
    out = F.conv2d(out, kernel.view(1, 1, 1, size).repeat(c, 1, 1, 1), groups=c)
    out = F.pad(out, (0, 0, pad, pad), mode="reflect")
    return F.conv2d(out, kernel.view(1, 1, size, 1).repeat(c, 1, 1, 1), groups=c)


def restore_frame(frame: np.ndarray, face, matrix: np.ndarray, face_size: tuple[int, int], device="cpu") -> np.ndarray:
    """AlignRestore.restore_img: the redrawn face (3, h, w in -1..1, already at crop size) warped back into the frame
    and blended in with a feathered mask."""
    import torch

    h, w = frame.shape[:2]
    inv = invert_affine(matrix)
    face = face.to(device=device, dtype=torch.float32).unsqueeze(0)
    inv_face = warp_affine(face, inv, (h, w), fill=127.0).squeeze(0)
    inv_face = (inv_face / 2 + 0.5).clamp(0, 1) * 255
    img = torch.as_tensor(frame, device=device, dtype=torch.float32).permute(2, 0, 1)
    ones = torch.ones((1, 1, face_size[1], face_size[0]), device=device, dtype=torch.float32)
    inv_mask = warp_affine(ones, inv, (h, w), fill=0.0)
    inv_mask = erode(inv_mask, 2)
    pasted = inv_mask.squeeze(0).expand_as(inv_face) * inv_face
    area = float(inv_mask.sum())
    edge = int(area ** 0.5) // 20
    center = erode(inv_mask, edge * 2)
    blur = edge * 2 + 1
    sigma = 0.3 * ((blur - 1) * 0.5 - 1) + 0.8
    soft = gaussian_blur(center, blur, sigma).squeeze(0).expand_as(inv_face)
    out = soft * pasted + (1 - soft) * img
    return out.clamp(0, 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def load_mask(resolution: int = RESOLUTION):
    """LatentSync's fixed mouth mask as a (3, res, res) tensor: 1 keeps the picture, 0 is the part redrawn."""
    import torch
    from PIL import Image

    img = Image.open(Path(__file__).with_name("mask.png")).convert("RGB").resize((resolution, resolution), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


def fill_missing(found: list) -> list[int]:
    """For each frame, the index of the frame whose face it uses for the model (itself, else the nearest one that has
    a face). Raises NoFace when no frame has one."""
    have = [i for i, ok in enumerate(found) if ok]
    if not have:
        raise NoFace("no face found in the clip")
    out = []
    for i in range(len(found)):
        out.append(i if found[i] else min(have, key=lambda j: (abs(j - i), j)))
    return out


def fit_samples(samples: np.ndarray, frames: int, rate: int = 16000, fps: int = FPS) -> np.ndarray:
    """The sound cut or padded with silence to exactly the clip's length."""
    want = int(round(frames / float(fps) * rate))
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size >= want:
        return arr[:want]
    return np.concatenate([arr, np.zeros(want - arr.size, dtype=np.float32)])


class Runner:
    """Loads LatentSync once and lip-syncs clips. `progress(done, total)` is told after each 16-frame pass."""

    def __init__(self, files: Files, *, device: str | None = None, dtype=None, steps: int = STEPS,
                 guidance: float = GUIDANCE, seed: int = SEED, faces=None):
        import torch

        self.files = files
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device != "cpu" else torch.float32)
        self.steps = int(steps)
        self.guidance = float(guidance)
        self.seed = int(seed)
        self.faces = faces or FaceFinder(files.faces_dir)
        self.unet = self.vae = self.encoder = self.scheduler = None
        self.last_found: list = []

    def load(self) -> None:
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler

        from waerhouse.localgen.lipsync.model.unet import UNet3DConditionModel
        from waerhouse.localgen.lipsync.whisper_encoder import Encoder

        for path in (self.files.unet, self.files.whisper, self.files.vae_dir, self.files.faces_dir):
            if not Path(path).exists():
                raise FileNotFoundError("the lip-sync model isn't fully downloaded")
        self.faces.load()
        self.encoder = Encoder(self.files.whisper, device=self.device)
        self.vae = AutoencoderKL.from_pretrained(str(self.files.vae_dir), torch_dtype=self.dtype, local_files_only=True)
        self.vae.to(self.device).eval()
        self.scheduler = DDIMScheduler.from_config(dict(SCHEDULER_CONFIG))
        unet = UNet3DConditionModel.from_config(dict(UNET_CONFIG))
        state = torch.load(str(self.files.unet), map_location="cpu", weights_only=True, mmap=True)
        state = state.get("state_dict", state)
        unet.load_state_dict(dict(state), strict=True)  # a partial or wrong file fails here, not as noise
        del state
        self.unet = unet.to(device=self.device, dtype=self.dtype).eval()

    def close(self) -> None:
        self.unet = self.vae = self.encoder = None

    # -- the steps -----------------------------------------------------------------------------------------------
    def align(self, frames: np.ndarray):
        """(faces (N, 3, 512, 512) uint8-range float, crop matrices, per-frame found flags)."""
        import torch
        import torch.nn.functional as F

        template, face_size = face_geometry(RESOLUTION)
        smoother = Smoother(template)
        points = [self.faces.find(frame) for frame in frames]
        found = [p is not None for p in points]
        source = fill_missing(found)
        faces, matrices = [], []
        for i in range(len(frames)):
            j = source[i]
            m = smoother.matrix(points[j], smooth=True)
            img = torch.as_tensor(frames[j], dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
            crop = warp_affine(img, m, (face_size[1], face_size[0]), fill=127.0).clamp(0, 255).round()
            crop = F.interpolate(crop, size=(RESOLUTION, RESOLUTION), mode="bicubic", antialias=True, align_corners=False)
            faces.append(crop.clamp(0, 255).squeeze(0).cpu())
            matrices.append(m)
        return torch.stack(faces), matrices, found

    def _encode(self, pixels, generator):
        import torch

        parts = []
        for start in range(0, pixels.shape[0], VAE_SLICE):
            chunk = pixels[start:start + VAE_SLICE].to(device=self.device, dtype=self.dtype)
            parts.append(self.vae.encode(chunk).latent_dist.sample(generator=generator))
        return torch.cat(parts) * VAE_SCALE

    def _decode(self, latents):
        import torch

        parts = []
        for start in range(0, latents.shape[0], VAE_SLICE):
            parts.append(self.vae.decode(latents[start:start + VAE_SLICE] / VAE_SCALE).sample)
        return torch.cat(parts)

    def sync(self, frames: np.ndarray, samples: np.ndarray, progress=None) -> np.ndarray:
        """frames: (N, H, W, 3) uint8 at 25 fps; samples: 16 kHz mono float32. Returns new (N, H, W, 3) uint8."""
        import torch
        import torch.nn.functional as F
        from einops import rearrange

        from waerhouse.localgen.lipsync.whisper_encoder import frame_chunks

        if self.unet is None:
            self.load()
        total = int(len(frames))
        if total == 0:
            raise ValueError("the clip has no frames")
        samples = fit_samples(samples, total)
        with torch.no_grad():
            chunks = frame_chunks(self.encoder.features(samples), total, FPS)
            faces, matrices, found = self.align(frames)
            self.last_found = list(found)
            mask = load_mask(RESOLUTION)
            generator = torch.Generator(device=self.device).manual_seed(self.seed)
            cfg = self.guidance > 1.0
            self.scheduler.set_timesteps(self.steps, device=self.device)
            timesteps = self.scheduler.timesteps
            latent_hw = RESOLUTION // 8
            noise = torch.randn((1, 4, 1, latent_hw, latent_hw), generator=generator, device=self.device, dtype=self.dtype)
            all_latents = noise.repeat(1, 1, total, 1, 1) * self.scheduler.init_noise_sigma
            passes = int(math.ceil(total / NUM_FRAMES))
            synced = []
            for p in range(passes):
                lo, hi = p * NUM_FRAMES, min(total, (p + 1) * NUM_FRAMES)
                audio = torch.stack(chunks[lo:hi]).to(self.device, dtype=self.dtype)
                if cfg:
                    audio = torch.cat([torch.zeros_like(audio), audio])
                pixels = (faces[lo:hi] / 255.0 - 0.5) / 0.5                         # (f, 3, 512, 512) in -1..1
                masked = pixels * mask
                masks = mask[0:1].unsqueeze(0).expand(hi - lo, -1, -1, -1)       # (f, 1, 512, 512)
                mask_lat = F.interpolate(masks, size=(latent_hw, latent_hw)).to(self.device, dtype=self.dtype)
                masked_lat = self._encode(masked, generator)
                ref_lat = self._encode(pixels, generator)
                mask_lat = rearrange(mask_lat, "f c h w -> 1 c f h w")
                masked_lat = rearrange(masked_lat, "f c h w -> 1 c f h w")
                ref_lat = rearrange(ref_lat, "f c h w -> 1 c f h w")
                if cfg:
                    mask_lat, masked_lat, ref_lat = (torch.cat([t] * 2) for t in (mask_lat, masked_lat, ref_lat))
                latents = all_latents[:, :, lo:hi]
                for t in timesteps:
                    model_in = torch.cat([latents] * 2) if cfg else latents
                    model_in = self.scheduler.scale_model_input(model_in, t)
                    model_in = torch.cat([model_in, mask_lat, masked_lat, ref_lat], dim=1)
                    pred = self.unet(model_in, t, encoder_hidden_states=audio).sample
                    if cfg:
                        uncond, cond = pred.chunk(2)
                        pred = uncond + self.guidance * (cond - uncond)
                    latents = self.scheduler.step(pred, t, latents).prev_sample
                decoded = self._decode(rearrange(latents, "b c f h w -> (b f) c h w"))
                keep = masks.to(self.device, dtype=self.dtype)
                decoded = decoded * (1 - keep) + pixels.to(self.device, dtype=self.dtype) * keep
                synced.append(decoded.float().cpu())
                if progress is not None:
                    progress(p + 1, passes)
            faces_out = torch.cat(synced)
            _template, face_size = face_geometry(RESOLUTION)
            out = np.empty_like(frames)
            for i in range(total):
                if not found[i]:
                    out[i] = frames[i]  # no face here: the frame stays as it was
                    continue
                face = F.interpolate(faces_out[i:i + 1], size=(face_size[1], face_size[0]), mode="bicubic",
                                     antialias=True, align_corners=False).squeeze(0)
                out[i] = restore_frame(frames[i], face, matrices[i], face_size, device=self.device)
            return out
