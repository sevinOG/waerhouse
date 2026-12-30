"""Configurable ffmpeg/ffprobe discovery, GPU encoder detection, and hidden-console execution."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Callable

from waerhouse.winproc import hidden_kwargs


class FFmpegError(RuntimeError):
    """Raised when ffmpeg or ffprobe fails, times out, or is cancelled."""


_ENCODER_CACHE: dict[str, str] = {}


def find_ffmpeg(configured: str | None = None) -> str | None:
    """Resolve the ffmpeg executable path (configured > env > Windows default > PATH)."""
    candidates: list[str] = []
    if configured:
        candidates.append(str(configured).strip())
    env_path = os.environ.get("WAERHOUSE_FFMPEG") or os.environ.get("FFMPEG_PATH")
    if env_path:
        candidates.append(env_path.strip())
    if os.name == "nt":
        candidates.append(r"C:\ffmpeg\bin\ffmpeg.exe")
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.is_file():
            return str(p)
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    return shutil.which("ffmpeg")


def find_ffprobe(configured_ffmpeg: str | None = None) -> str | None:
    """Resolve ffprobe beside configured ffmpeg, via env, or on PATH."""
    env_path = os.environ.get("WAERHOUSE_FFPROBE") or os.environ.get("FFPROBE_PATH")
    if env_path and Path(env_path).is_file():
        return env_path
    ffmpeg_bin = find_ffmpeg(configured_ffmpeg)
    if ffmpeg_bin:
        exe = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        sibling = Path(ffmpeg_bin).parent / exe
        if sibling.is_file():
            return str(sibling)
    if os.name == "nt":
        win_default = Path(r"C:\ffmpeg\bin\ffprobe.exe")
        if win_default.is_file():
            return str(win_default)
    return shutil.which("ffprobe")


def resolve_ffmpeg_binaries(configured_ffmpeg: str | None = None) -> tuple[str, str]:
    ffmpeg_bin = find_ffmpeg(configured_ffmpeg)
    ffprobe_bin = find_ffprobe(configured_ffmpeg)
    if not ffmpeg_bin:
        raise FFmpegError("ffmpeg not found. Set media_ffmpeg_path or install ffmpeg on PATH.")
    if not ffprobe_bin:
        raise FFmpegError("ffprobe not found alongside ffmpeg or on PATH.")
    return ffmpeg_bin, ffprobe_bin


def detect_video_encoder(
    ffmpeg_bin: str | None = None,
    *,
    prefer_gpu: bool = True,
    nt: bool | None = None,
) -> str:
    """Pick the best H.264 encoder: h264_amf on Windows when available, else libx264."""
    if not prefer_gpu:
        return "libx264"
    is_win = (os.name == "nt") if nt is None else bool(nt)
    resolved = ffmpeg_bin or find_ffmpeg()
    if not resolved:
        return "libx264"
    cache_key = f"{resolved}|win={is_win}"
    if cache_key in _ENCODER_CACHE:
        return _ENCODER_CACHE[cache_key]

    chosen = "libx264"
    try:
        proc = subprocess.run(
            [resolved, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **hidden_kwargs(),
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        if is_win and "h264_amf" in text:
            chosen = "h264_amf"
        elif is_win and "h264_nvenc" in text:
            chosen = "h264_nvenc"
    except Exception:
        chosen = "libx264"

    _ENCODER_CACHE[cache_key] = chosen
    return chosen


def video_encode_args(encoder: str, *, crf: int = 18, preset: str = "fast") -> list[str]:
    """Return encoder-specific ffmpeg quality arguments."""
    if encoder == "h264_amf":
        return [
            "-c:v", "h264_amf",
            "-quality", "quality",
            "-rc", "cqp",
            "-qp_i", str(crf),
            "-qp_p", str(crf),
            "-pix_fmt", "yuv420p",
        ]
    if encoder == "h264_nvenc":
        return [
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-cq", str(crf),
            "-pix_fmt", "yuv420p",
        ]
    return [
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
    ]


def run_ffprobe(cmd: list[str], *, timeout_s: float = 30.0) -> str:
    """Run an ffprobe command with hidden console window and return stdout."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            **hidden_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"ffprobe timed out after {timeout_s}s") from exc
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-400:]
        raise FFmpegError(f"ffprobe failed (exit {proc.returncode}): {err}")
    return proc.stdout


def run_ffmpeg(
    cmd: list[str],
    *,
    duration_s: float | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout_s: float = 600.0,
) -> str:
    """Run an ffmpeg command with hidden console, progress parsing, cancellation, and timeout."""
    full_cmd = list(cmd)
    if on_progress is not None and "-progress" not in full_cmd:
        # Insert -progress pipe:1 right after the binary so stdout emits key=value progress lines.
        full_cmd = [full_cmd[0], "-nostats", "-progress", "pipe:1", *full_cmd[1:]]

    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        **hidden_kwargs(),
    )

    stderr_chunks: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            stderr_chunks.append(line)
            if len(stderr_chunks) > 200:
                del stderr_chunks[:100]

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    start_ts = time.monotonic()
    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise FFmpegError("Cancelled")
                if time.monotonic() - start_ts > timeout_s:
                    proc.kill()
                    raise FFmpegError(f"ffmpeg timed out after {timeout_s:.0f}s")
                line = raw_line.strip()
                if on_progress is not None and duration_s and duration_s > 0:
                    if line.startswith("out_time_us="):
                        try:
                            us = int(line.split("=", 1)[1])
                            frac = max(0.0, min(0.99, (us / 1_000_000.0) / duration_s))
                            on_progress(frac)
                        except ValueError:
                            pass
                    elif line == "progress=end":
                        on_progress(1.0)
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise FFmpegError("Cancelled")
            if time.monotonic() - start_ts > timeout_s:
                proc.kill()
                raise FFmpegError(f"ffmpeg timed out after {timeout_s:.0f}s")
            time.sleep(0.05)
    finally:
        err_thread.join(timeout=2.0)

    stderr_text = "".join(stderr_chunks)
    if proc.returncode != 0:
        tail = stderr_text.strip()[-500:]
        raise FFmpegError(f"ffmpeg failed (exit {proc.returncode}): {tail}")
    return stderr_text
