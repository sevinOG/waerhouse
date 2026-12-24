"""ffmpeg-side helpers for adding sound to a clip: probing, sampling frames for the audio model, windows, the WAV
file and the final mux. No torch here (the model side is `v2a.pipeline`), so all of it is testable anywhere.

The picture of the clip is never re-made: the video stream is copied into the new file and only the sound track is
added (re-encoded to AAC). Sound already on the clip is kept and the new sound is layered onto it (`mux`, `mix_voice`). A clip whose codec can't live in an mp4 as-is is re-encoded once as H.264.
"""

from __future__ import annotations

import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

from waerhouse.winproc import hidden_kwargs

MAX_TOTAL_SECONDS = 32.0  # more than this is refused (four windows): the model is trained on 8 s
_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


class AudioVideoError(RuntimeError):
    """A readable reason (never a path or a command line)."""


def _ffmpeg() -> str:
    from waerhouse.safety.frames import find_ffmpeg

    exe = find_ffmpeg()
    if not exe:
        raise AudioVideoError("ffmpeg is missing")
    return exe


def _run(args: list[str], timeout: int = 600, text: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run([_ffmpeg(), *args], capture_output=True, timeout=timeout, check=False,
                          **hidden_kwargs())


def probe(path: str | Path) -> dict:
    """{duration, has_audio, has_video} of a media file (from ffmpeg's own report)."""
    proc = _run(["-hide_banner", "-i", str(path)], timeout=30)
    text = ((proc.stderr or b"") + b"\n" + (proc.stdout or b"")).decode("utf-8", "replace")
    match = _DURATION.search(text)
    duration = 0.0
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return {
        "duration": duration,
        "has_audio": bool(re.search(r"Stream #\d+:\d+.*?: Audio:", text)),
        "has_video": bool(re.search(r"Stream #\d+:\d+.*?: Video:", text)),
    }


def has_audio_track(data: bytes) -> bool:
    """Does this clip already carry a sound track? (False when it can't be read.)"""
    import os
    import tempfile

    folder = tempfile.mkdtemp(prefix="waerhouse-av-")
    try:
        path = os.path.join(folder, "in.bin")
        Path(path).write_bytes(data)
        return bool(probe(path)["has_audio"])
    except Exception:
        return False
    finally:
        from waerhouse.safety.burn import secure_delete_tree

        secure_delete_tree(folder)


def read_frames(path: str | Path, *, start: float, duration: float, fps: float, size: int, crop: bool) -> np.ndarray:
    """Frames sampled at `fps` from [start, start+duration) as uint8 (N, size, size, 3).
    crop=False squashes the picture to size x size (what the CLIP branch was trained on); crop=True scales the short
    side to `size` and cuts the middle square (the sync branch)."""
    if crop:
        scale = f"scale={size}:{size}:force_original_aspect_ratio=increase:flags=bicubic,crop={size}:{size}"
    else:
        scale = f"scale={size}:{size}:flags=bicubic"
    args = ["-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{duration:.3f}",
            "-i", str(path), "-map", "0:v:0", "-an", "-vf", f"fps={fps:g},{scale}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    proc = _run(args)
    raw = proc.stdout or b""
    frame_bytes = size * size * 3
    count = len(raw) // frame_bytes
    if proc.returncode != 0 or count <= 0:
        raise AudioVideoError("couldn't read frames from the clip")
    return np.frombuffer(raw[:count * frame_bytes], dtype=np.uint8).reshape(count, size, size, 3).copy()


def plan_windows(total: float, max_window: float = 8.0) -> list[tuple[float, float]]:
    """(start, length) windows covering the clip: as few as possible, equal length, none longer than the model's 8 s."""
    total = float(total)
    if total <= 0:
        return []
    count = max(1, int(math.ceil(total / float(max_window) - 1e-6)))
    length = total / count
    return [(round(index * length, 4), round(length, 4)) for index in range(count)]


def join_chunks(chunks: list[np.ndarray], sample_rate: int, fade_s: float = 0.12) -> np.ndarray:
    """Chain the audio of consecutive windows with a short equal-power cross-fade (mono float32)."""
    chunks = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks if len(c)]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    out = chunks[0]
    fade = int(max(0.0, fade_s) * sample_rate)
    for nxt in chunks[1:]:
        n = min(fade, len(out), len(nxt))
        if n <= 0:
            out = np.concatenate([out, nxt])
            continue
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        mixed = out[-n:] * np.cos(ramp * np.pi / 2) + nxt[:n] * np.sin(ramp * np.pi / 2)
        out = np.concatenate([out[:-n], mixed, nxt[n:]])
    return out


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    """16-bit PCM (clipped, not rescaled), written with the standard library. 1-D samples are mono; a (channels, n)
    array is written interleaved."""
    arr = np.asarray(samples, dtype=np.float32)
    channels = arr.shape[0] if arr.ndim == 2 else 1
    flat = arr.T.reshape(-1) if arr.ndim == 2 else arr.reshape(-1)
    pcm = (np.clip(flat, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(int(channels))
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def _why(proc) -> str:
    """The last line ffmpeg said, with any file path taken out: the readable part of why it failed."""
    text = ((proc.stderr or b"") if proc is not None else b"").decode("utf-8", "replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    line = lines[-1] if lines else f"exit {getattr(proc, 'returncode', '?')}"
    line = re.sub(r"(?:[A-Za-z]:)?[\\/][^\s'\"]*", "[file]", line)  # a path is never part of the reason
    return line[:160]


def _report(what: str, args: list[str], proc) -> None:
    """Full command and ffmpeg's own words to the worker's stderr (logs/worker.log keeps it): the exception text stays short."""
    import sys

    try:
        sys.stderr.write(f"ffmpeg-failed {what} rc={getattr(proc, 'returncode', '?')} exe={_ffmpeg()}\n  args={args}\n"
                         f"  stderr={((proc.stderr or b'') if proc is not None else b'').decode('utf-8', 'replace')[-1500:]}\n")
        sys.stderr.flush()
    except Exception:
        pass


def mux(video: str | Path, wav: str | Path, out: str | Path, *, kind: str = "sfx", keep: bool = True) -> dict:
    """New mp4 = the clip's picture (copied) + the sound track. The result is as long as the picture.

    A clip that already has sound keeps it (`keep`, the default): the new track is LAYERED onto it, never put in its
    place, so music added to a clip with sound effects (or a voice) still has them, and sound effects added to a clip
    with music keep the music. kind "music": the music sits under the clip's own sound and dips while that sound is
    loud (a gentle side-chain duck keyed by it). kind "sfx": the effects are mixed in at full level. A limiter keeps
    the sum from clipping. keep=False (or a silent clip) gives the plain track. Returns {"layered": bool}.

    The container is named (-f mp4): a job's output file has no .mp4 name (the worker writes out.bin), and ffmpeg
    refuses an output it can't tell the format of."""
    info = probe(video)
    total = float(info.get("duration") or 0.0)
    layered = bool(keep and info.get("has_audio"))
    tail = ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", str(out)]
    if layered:
        tracks = "aresample=48000,aformat=channel_layouts=stereo"
        runs = []
        for amix in ("amix=inputs=2:duration=longest:dropout_transition=0:normalize=0",
                     "amix=inputs=2:duration=longest:dropout_transition=0,volume=2"):  # older ffmpeg has no `normalize`
            if kind == "music":
                graph = (f"[0:a]{tracks},apad,asplit=2[bg][key];[1:a]{tracks},volume=0.8,apad[mu];"
                         f"[mu][key]sidechaincompress=threshold=0.05:ratio=4:attack=30:release=350[under];"
                         f"[bg][under]{amix},alimiter=limit=0.95[a]")
            else:
                graph = f"[0:a]{tracks},apad[bg];[1:a]{tracks},apad[fx];[bg][fx]{amix},alimiter=limit=0.95[a]"
            runs.append(["-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-i", str(wav),
                         "-filter_complex", graph, "-map", "0:v:0", "-map", "[a]",
                         *(["-t", f"{total:.3f}"] if total > 0 else ["-shortest"])])
    else:
        runs = [["-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-i", str(wav),
                 "-map", "0:v:0", "-map", "1:a:0", "-af", "apad", "-shortest"]]
    proc = None
    for base in runs:
        for video_codec in (["-c:v", "copy"], ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]):
            args = [*base, *video_codec, *tail]
            proc = _run(args)
            if proc.returncode == 0 and Path(out).is_file() and Path(out).stat().st_size > 0:
                return {"layered": layered}
            _report("mux", args, proc)
    raise AudioVideoError(f"couldn't put the sound into the clip ({_why(proc)})")


def strip_audio(data: bytes) -> bytes:
    """The clip with its sound track taken out (picture copied as-is): for a user who asked to REPLACE the sound."""
    import os
    import tempfile

    folder = tempfile.mkdtemp(prefix="waerhouse-av-")
    try:
        src, out = os.path.join(folder, "in.bin"), os.path.join(folder, "out.bin")
        Path(src).write_bytes(data)
        args = ["-y", "-hide_banner", "-loglevel", "error", "-i", src, "-map", "0:v:0", "-c:v", "copy", "-an",
                "-movflags", "+faststart", "-f", "mp4", out]
        proc = _run(args, timeout=120)
        if proc.returncode != 0 or not Path(out).is_file() or Path(out).stat().st_size == 0:
            _report("strip-audio", args, proc)
            raise AudioVideoError(f"couldn't take the old sound out of the clip ({_why(proc)})")
        return Path(out).read_bytes()
    finally:
        from waerhouse.safety.burn import secure_delete_tree

        secure_delete_tree(folder)


def music_card(wav: str | Path, out: str | Path, *, title_color: str = "1b1b2a") -> None:
    """A standalone track as a playable mp4 (a plain dark picture and the music), so the chat's existing player and
    media browser handle it like any clip. The picture is generated by ffmpeg; nothing else is needed."""
    base = ["-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=0x{title_color}:s=640x360:r=2",
            "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-shortest",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-f", "mp4", str(out)]
    proc = _run(base)
    if proc.returncode != 0 or not Path(out).is_file() or Path(out).stat().st_size == 0:
        _report("music-card", base, proc)
        raise AudioVideoError(f"couldn't write the music file ({_why(proc)})")


def normalize_voice(samples: np.ndarray, peak: float = 0.7) -> np.ndarray:
    """The voice brought to a steady peak (a quiet reading and a loud one both sit well over a clip)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    top = float(np.abs(arr).max()) if arr.size else 0.0
    return arr * (peak / top) if top > 1e-6 else arr


def mix_voice(video: str | Path, voice_wav: str | Path, out: str | Path, *, start: float = 0.0,
              duck: bool = True, max_duration: float | None = None) -> dict:
    """New mp4 = the clip's picture (copied) with the voice laid on its sound from `start` seconds.

    A clip that has sound keeps it and the voice goes over it: while the voice speaks, the clip's own sound is turned
    down (ducking, a side-chain compressor keyed by the voice) and comes back after. A clip with no sound just gets
    the voice. The result is as long as the picture. Returns {"start", "ends"} (seconds) for the chat's note."""
    info = probe(video)
    total = float(info["duration"])
    if not info["has_video"] or total <= 0:
        raise AudioVideoError("that file has no readable video")
    spoken = float(probe(voice_wav)["duration"])
    start = max(0.0, float(start or 0.0))
    if start >= total - 0.2:
        raise AudioVideoError(f"the voice would start at {start:g} s but the clip is only {total:.1f} s long")
    delay = int(round(start * 1000))
    # Every branch is padded with silence (apad) and the result is cut to the picture's length (-t): a filter with two
    # inputs (sidechaincompress, amix) stops when one of them runs out, and the voice is usually far shorter than the
    # clip. Unpadded, the clip's own sound ended with the last spoken word (a 9.8 s clip kept 1.3 s of sound).
    voice = f"[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay={delay}:all=1,apad"
    if info["has_audio"]:
        mix = ("amix=inputs=2:duration=first:dropout_transition=0:normalize=0",
               "amix=inputs=2:duration=first:dropout_transition=0,volume=2")  # older ffmpeg has no `normalize`
        background = "[0:a]aresample=48000,aformat=channel_layouts=stereo,apad[bg]"
        graphs = []
        for amix in mix:
            if duck:
                # a moderate duck (about -6 to -10 dB while the voice speaks): the effects/music stay audible under it
                graphs.append(f"{voice},asplit=2[vo][sc];{background};"
                              f"[bg][sc]sidechaincompress=threshold=0.1:ratio=2:attack=20:release=400[ducked];"
                              f"[ducked][vo]{amix},alimiter=limit=0.95[a]")
            else:
                graphs.append(f"{voice}[vo];{background};[bg][vo]{amix},alimiter=limit=0.95[a]")
    else:
        graphs = [f"{voice}[a]"]
    proc = None
    for graph in graphs:
        args = ["-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-i", str(voice_wav),
                "-filter_complex", graph, "-map", "0:v:0", "-map", "[a]", "-t", f"{total:.3f}"]
        for video_codec in (["-c:v", "copy"], ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]):
            run = [*args, *video_codec, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", str(out)]
            proc = _run(run)
            if proc.returncode == 0 and Path(out).is_file() and Path(out).stat().st_size > 0:
                return {"start": start, "ends": min(total, start + spoken), "clip": total, "cut": start + spoken > total + 0.05}
            _report("mix-voice", run, proc)
    raise AudioVideoError(f"couldn't put the voice into the clip ({_why(proc)})")
