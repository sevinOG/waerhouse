"""Pick the first, middle, and last frames of a video as PNG.

Uses the ffmpeg binary bundled with imageio-ffmpeg, then `ffmpeg` on PATH.
With neither, or if extraction fails, the result is an error and the video is blocked.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

_LOG = logging.getLogger("waerhouse.safety.frames")
_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FPS = re.compile(r"(\d+(?:\.\d+)?)\s*fps")
_TBR = re.compile(r"(\d+(?:\.\d+)?)\s*tbr")
_FRAME = re.compile(r"frame=\s*(\d+)")
_PNG = b"\x89PNG\r\n\x1a\n"


@dataclass
class Frames:
    frames: list[bytes]
    error: str = ""


def find_ffmpeg() -> str:
    """Bundled imageio-ffmpeg binary, otherwise ffmpeg on PATH. Empty if neither."""
    exe = ""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe() or ""
    except Exception:
        exe = ""
    if exe and os.path.isfile(exe):
        return exe
    found = shutil.which("ffmpeg") or ""
    if found and os.path.isfile(found):
        return found
    return ""


LONG_CLIP_FRAMES = 121  # the most frames one run makes (Wan 2.2 5B)


def review_frame_indexes(count: int) -> list[int]:
    """1-based frames. First, middle, and last (of every run-length stretch in a longer clip). Fewer than three: every frame."""
    if count <= 0:
        return []
    if count < 3:
        return list(range(1, count + 1))
    if count > LONG_CLIP_FRAMES:
        # A clip made of several parts is checked part by part: first, middle and last frame of every stretch of one
        # run's length, so joining the parts into one file never means fewer frames looked at than checking each part.
        picks: set[int] = set()
        for start in range(1, count + 1, LONG_CLIP_FRAMES):
            end = min(count, start + LONG_CLIP_FRAMES - 1)
            picks.update({start, (start + end + 1) // 2, end})
        return sorted(picks)
    middle = (count + 1) // 2
    return sorted({1, middle, count})


def extract_review_frames(data: bytes) -> Frames:
    """PNG frames to check. `error` is set when the video cannot be checked."""
    exe = find_ffmpeg()
    if not exe:
        _LOG.error(
            "No ffmpeg binary found. Install imageio-ffmpeg or put ffmpeg on PATH."
        )
        return Frames([], "no-ffmpeg")
    if not data:
        return Frames([], "frame-extract")
    path = _write_temp(data)
    try:
        duration, fps, count = _probe(exe, path)
        decoded: list[bytes] | None = None

        def all_frames() -> list[bytes]:
            nonlocal decoded
            if decoded is None:
                decoded = _decode_all(exe, path)
            return decoded

        if count <= 0:
            count = len(all_frames())
        if count <= 0:
            return Frames([], "frame-extract")
        indexes = review_frame_indexes(count)
        if count < 3:
            frames = all_frames()
            if len(frames) < count:
                return Frames([], "frame-extract")
            if len(frames) != count:
                indexes = review_frame_indexes(len(frames))
            return Frames([frames[index - 1] for index in indexes if index <= len(frames)], "")
        picked: list[bytes] = []
        for index in indexes:
            blob = _extract_one(exe, path, _timestamp(index, count, duration, fps))
            if not blob.startswith(_PNG):
                frames = all_frames()
                if not frames:
                    return Frames([], "frame-extract")
                indexes = review_frame_indexes(len(frames))
                return Frames([frames[i - 1] for i in indexes if i <= len(frames)], "")
            picked.append(blob)
        if len(picked) != len(indexes):
            return Frames([], "frame-extract")
        return Frames(picked, "")
    except Exception as exc:
        _LOG.error("Frame extract failed: %s", type(exc).__name__)
        return Frames([], "frame-extract")
    finally:
        from waerhouse.safety.burn import secure_delete

        secure_delete(path)  # a review copy of the video: overwritten, then removed


def _write_temp(data: bytes) -> str:
    suffix = ".mp4"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        suffix = ".mp4"
    elif data.startswith(b"\x1a\x45\xdf\xa3"):
        suffix = ".webm"
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        handle.write(data)
    finally:
        handle.close()
    return handle.name


def _probe(exe: str, path: str) -> tuple[float, float, int]:
    info = _run(exe, ["-hide_banner", "-i", path])
    text = _text(info)
    duration = _duration(text)
    fps = _fps(text)
    counted = _run(exe, ["-hide_banner", "-i", path, "-map", "0:v:0", "-f", "null", "-"])
    count = _frame_count(_text(counted))
    if count <= 0 and duration > 0 and fps > 0:
        count = max(1, int(round(duration * fps)))
    return duration, fps, count


def _extract_one(exe: str, path: str, timestamp: float) -> bytes:
    proc = _run(
        exe,
        [
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            path,
            "-ss",
            f"{max(0.0, timestamp):.3f}",
            "-frames:v",
            "1",
            "-an",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
    )
    frames = _split_pngs(proc.stdout or b"")
    return frames[0] if frames else b""


def _decode_all(exe: str, path: str) -> list[bytes]:
    """Every video frame as PNG. Newer ffmpeg dropped -vsync; try both."""
    tail = ["-map", "0:v:0", "-an", "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
    for extra in (["-fps_mode", "passthrough"], ["-vsync", "0"], []):
        proc = _run(exe, ["-hide_banner", "-loglevel", "error", "-i", path, *extra, *tail])
        frames = _split_pngs(proc.stdout or b"")
        if frames:
            return frames
    return []


from waerhouse.winproc import hidden_kwargs


def _run(exe: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [exe, *args],
        capture_output=True,
        timeout=30,
        check=False,
        **hidden_kwargs(),
    )


def _text(proc: subprocess.CompletedProcess) -> str:
    err = proc.stderr or b""
    out = proc.stdout or b""
    return (err + b"\n" + out).decode("utf-8", "replace")


def _duration(text: str) -> float:
    match = _DURATION.search(text)
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _fps(text: str) -> float:
    match = _FPS.search(text) or _TBR.search(text)
    if not match:
        return 0.0
    try:
        return float(match.group(1))
    except ValueError:
        return 0.0


def _frame_count(text: str) -> int:
    found = _FRAME.findall(text)
    if not found:
        return 0
    try:
        return int(found[-1])
    except ValueError:
        return 0


def _timestamp(index: int, count: int, duration: float, fps: float) -> float:
    if index <= 1 or count <= 1:
        return 0.0
    if fps > 0:
        stamp = (index - 1) / fps
    elif duration > 0:
        stamp = duration * (index - 1) / max(count, 1)
    else:
        stamp = 0.0
    if duration > 0:
        slack = 0.5 / fps if fps > 0 else 0.001
        limit = max(0.0, duration - slack)
        stamp = min(stamp, limit)
    return max(0.0, stamp)


def _split_pngs(blob: bytes) -> list[bytes]:
    out: list[bytes] = []
    pos = 0
    while True:
        start = blob.find(_PNG, pos)
        if start < 0:
            break
        cursor = start + len(_PNG)
        end = None
        while cursor + 8 <= len(blob):
            length = int.from_bytes(blob[cursor:cursor + 4], "big")
            marker = blob[cursor + 4:cursor + 8]
            nxt = cursor + 8 + length + 4
            if nxt > len(blob) or length > 40_000_000:
                break
            cursor = nxt
            if marker == b"IEND":
                end = cursor
                break
        if end is None:
            break
        out.append(blob[start:end])
        pos = end
    return out
