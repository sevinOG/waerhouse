"""Lip-sync a clip, inside the worker process (see worker.py: kind "lipsync").

The clip in the job folder (`source`) is read at 25 fps (what LatentSync works at) and the mouth is redrawn to match:

* no `driver`: the clip's own sound (a clip that already has a voice on it). The result keeps that sound.
* a `driver` file (a voice line): its sound, starting `start` seconds in. The result has the voice laid over the clip's
  own sound, which is turned down while the voice speaks (the same mix add_voice makes).

ffmpeg reads and writes everything (no decord, OpenCV or torchaudio). No network: the model comes from the folders the
Download button filled.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from waerhouse.localgen import audio_video as av

PART_PREFIX = "WAERHOUSE-PART "
FPS = 25
RATE = 16000
MAX_SECONDS = 30.0      # longer clips are refused (about 35 minutes of work on a 24 GB card)
MAX_SIDE = 1920         # bigger pictures are scaled down first
_SIZE = re.compile(r"Stream #\d+:\d+.*?: Video:.*?(\d{2,5})x(\d{2,5})")


def _tell(done: int, total: int) -> None:
    sys.stdout.write(f"{PART_PREFIX}{done}/{total}\n")
    sys.stdout.flush()


def video_size(path: str | Path) -> tuple[int, int]:
    proc = av._run(["-hide_banner", "-i", str(path)], timeout=30)
    text = ((proc.stderr or b"") + b"\n" + (proc.stdout or b"")).decode("utf-8", "replace")
    match = _SIZE.search(text)
    if not match:
        raise av.AudioVideoError("couldn't read the clip's picture size")
    return int(match.group(1)), int(match.group(2))


def target_size(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """The size the frames are read at: the clip's own (made even), scaled down only past `max_side`."""
    scale = min(1.0, float(max_side) / max(width, height))
    w, h = int(round(width * scale)), int(round(height * scale))
    return max(2, w - w % 2), max(2, h - h % 2)


def read_frames(path: str | Path, width: int, height: int, fps: int = FPS) -> np.ndarray:
    args = ["-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-an",
            "-vf", f"fps={fps},scale={width}:{height}:flags=bicubic", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    proc = av._run(args, timeout=900)
    raw = proc.stdout or b""
    size = width * height * 3
    count = len(raw) // size
    if proc.returncode != 0 or count <= 0:
        av._report("lipsync-read", args, proc)
        raise av.AudioVideoError("couldn't read frames from the clip")
    return np.frombuffer(raw[:count * size], dtype=np.uint8).reshape(count, height, width, 3).copy()


def read_samples(path: str | Path, rate: int = RATE) -> np.ndarray:
    """The file's sound as mono float32 at `rate` (ffmpeg does the decoding and resampling)."""
    args = ["-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(rate),
            "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"]
    proc = av._run(args, timeout=300)
    if proc.returncode != 0:
        av._report("lipsync-audio", args, proc)
        raise av.AudioVideoError("couldn't read the sound to match the lips to")
    return np.frombuffer(proc.stdout or b"", dtype="<i2").astype(np.float32) / 32768.0


def place(samples: np.ndarray, start: float, rate: int = RATE) -> np.ndarray:
    """The voice starting `start` seconds in (silence before it)."""
    lead = int(round(max(0.0, float(start or 0.0)) * rate))
    return np.concatenate([np.zeros(lead, dtype=np.float32), np.asarray(samples, dtype=np.float32).reshape(-1)])


def write_video(path: str | Path, frames: np.ndarray, fps: int = FPS) -> None:
    """The frames as an H.264 mp4 with no sound, piped straight into ffmpeg."""
    count, height, width, _ = frames.shape
    args = [av._ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-movflags", "+faststart", "-f", "mp4", str(path)]
    from waerhouse.winproc import hidden_kwargs

    proc = subprocess.run(args, input=np.ascontiguousarray(frames).tobytes(), capture_output=True, timeout=900,
                          check=False, **hidden_kwargs())
    if proc.returncode != 0 or not Path(path).is_file() or Path(path).stat().st_size == 0:
        av._report("lipsync-write", args[1:], proc)
        raise av.AudioVideoError(f"couldn't write the lip-synced clip ({av._why(proc)})")


def with_sound(picture: str | Path, source: str | Path, out: str | Path, seconds: float) -> None:
    """The new picture with the clip's own sound (copied over, as long as the picture)."""
    args = ["-y", "-hide_banner", "-loglevel", "error", "-i", str(picture), "-i", str(source), "-map", "0:v:0",
            "-map", "1:a:0", "-t", f"{seconds:.3f}", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-f", "mp4", str(out)]
    proc = av._run(args)
    if proc.returncode != 0 or not Path(out).is_file() or Path(out).stat().st_size == 0:
        av._report("lipsync-mux", args, proc)
        raise av.AudioVideoError(f"couldn't put the sound back on the clip ({av._why(proc)})")


def run_lipsync(request: dict, runner_factory=None) -> dict:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"  # nothing is ever fetched from in here
    source, out = str(request["source"]), str(request["out"])
    workdir = str(request.get("workdir") or os.path.dirname(out))
    driver = str(request.get("driver") or "")
    start = max(0.0, float(request.get("start") or 0.0))
    info = av.probe(source)
    total = float(info["duration"])
    if not info["has_video"] or total <= 0:
        raise av.AudioVideoError("that file has no readable video")
    if total > MAX_SECONDS:
        raise av.AudioVideoError(f"the clip is {total:.0f} s; lip sync works on clips up to {MAX_SECONDS:.0f} s")
    if driver:
        if start >= total - 0.2:
            raise av.AudioVideoError(f"the voice would start at {start:g} s but the clip is only {total:.1f} s long")
        samples = place(read_samples(driver), start)
    else:
        if not info["has_audio"]:
            raise av.AudioVideoError("the clip has no sound to match the lips to (add a voice first)")
        samples = read_samples(source)
    if samples.size == 0 or float(np.abs(samples).max()) < 1e-4:
        raise av.AudioVideoError("the sound to match the lips to is silent")
    width, height = target_size(*video_size(source))
    frames = read_frames(source, width, height)
    if runner_factory is None:
        from waerhouse.localgen.lipsync import pipeline as lp

        runner = lp.Runner(lp.files_for())
    else:
        runner = runner_factory()
    _tell(0, 1)
    try:
        runner.load()
        synced = runner.sync(frames, samples, progress=_tell)
        found = getattr(runner, "last_found", None)
    finally:
        try:
            runner.close()
        except Exception:
            pass
    picture = os.path.join(workdir, "synced.mp4")
    write_video(picture, synced)
    seconds = len(synced) / float(FPS)
    if info["has_audio"]:
        both = os.path.join(workdir, "synced_sound.mp4")
        with_sound(picture, source, both, seconds)
        picture = both
    note = ""
    if driver:
        placed = av.mix_voice(picture, driver, out, start=start, duck=True)
        if placed.get("cut"):
            note = f"the clip ends at {placed['clip']:.1f} s, so the last words are cut off"
    else:
        Path(out).write_bytes(Path(picture).read_bytes())
    if found is not None and len(found) and not all(found):
        missing = sum(1 for ok in found if not ok)
        extra = f"no face was found in {missing} of {len(found)} frames; those frames were left as they were"
        note = f"{note}; {extra}" if note else extra
    return {"ok": True, "mode": "lipsync", "label": "LatentSync", "reason": "", "note": note}
