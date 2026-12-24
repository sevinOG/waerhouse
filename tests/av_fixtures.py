"""Tiny real clips for tests (made by ffmpeg, a few KB); no GPU, no network."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from waerhouse.safety.frames import find_ffmpeg
from waerhouse.winproc import hidden_kwargs


def ffmpeg_ok() -> bool:
    return bool(find_ffmpeg())


def make_mp4(seconds: float = 3.0, *, sound: bool = False, cuts: bool = False) -> bytes:
    """A small mp4: flat grey, or (cuts) red then blue then green, optionally with a tone as its sound track."""
    out = Path(tempfile.mkdtemp(prefix="waerhouse-test-")) / "clip.mp4"
    args = [find_ffmpeg(), "-y", "-loglevel", "error"]
    if cuts:
        for color in ("red", "blue", "green"):
            args += ["-f", "lavfi", "-t", f"{seconds / 3:.3f}", "-i", f"color=c={color}:s=96x64:r=10"]
        video = ["-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p[v]", "-map", "[v]"]
        audio_index = 3
    else:
        args += ["-f", "lavfi", "-t", str(seconds), "-i", "color=c=gray:s=96x64:r=10"]
        video = ["-map", "0:v", "-pix_fmt", "yuv420p"]
        audio_index = 1
    if sound:
        args += ["-f", "lavfi", "-t", str(seconds), "-i", "sine=frequency=440"]
        video += ["-map", f"{audio_index}:a"]
    args += [*video, "-c:v", "libx264", str(out)]
    subprocess.run(args, check=True, capture_output=True, **hidden_kwargs())
    return out.read_bytes()
