"""Watching a video: one shared capability for user-attached clips, clips other agents posted, and the audio tools.

`sample_frames` picks a handful of frames with timestamps (where the picture changes when ffmpeg can tell, otherwise
evenly spaced), capped. `watch` hands them to a vision model (`describe_frames`, the caller's choice: the agent's own
model first, otherwise the configured vision helper) and, when a transcript is supplied, adds what was heard. The result is one
timestamped text the agent can reason over. Pure Python plus ffmpeg: no torch here, so all of it is testable anywhere.

The caller is responsible for the safety gate (the frames are another person's media): `watch` is only called after the
clip passed it. Descriptions are cached beside the media so several agents share one watch.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from waerhouse.localgen import audio_video as av

MAX_FRAMES = 8
MIN_FRAMES = 3
MAX_SECONDS = 600.0          # longer clips are sampled over their first ten minutes
FRAME_SIDE = 512             # the longer edge of a frame handed to the vision model
SCENE_THRESHOLD = 0.3
_PTS = re.compile(r"pts_time:(\d+(?:\.\d+)?)")


def stamp(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    return f"{seconds // 60}:{seconds % 60:02d}"


def even_times(duration: float, count: int) -> list[float]:
    """`count` timestamps at the middle of equal slices (never exactly the last frame)."""
    count = max(1, int(count))
    duration = max(0.0, float(duration))
    return [round((index + 0.5) * duration / count, 2) for index in range(count)]


def scene_times(path: str, duration: float) -> list[float]:
    """Timestamps where the picture changes a lot (ffmpeg's scene score), [] when ffmpeg can't tell."""
    try:
        proc = av._run(["-hide_banner", "-i", str(path), "-t", str(MAX_SECONDS), "-vf",
                        f"select='gt(scene,{SCENE_THRESHOLD})',showinfo", "-an", "-f", "null", "-"], timeout=90)
    except Exception:
        return []
    text = (proc.stderr or b"").decode("utf-8", "replace")
    return [round(float(m.group(1)), 2) for m in _PTS.finditer(text) if float(m.group(1)) < duration]


def pick_times(duration: float, scenes: list[float], max_frames: int = MAX_FRAMES, mode: str = "auto") -> list[float]:
    """Which moments to look at. `auto`: the first moment, scene changes (thinned to fit), topped up evenly so a clip with
    few cuts still gets at least MIN_FRAMES; `even`: evenly spaced only. Always sorted, capped, no near-duplicates."""
    max_frames = max(1, min(int(max_frames), MAX_FRAMES))
    duration = min(float(duration), MAX_SECONDS)
    if duration <= 0:
        return [0.0]
    if mode == "even" or not scenes:
        return even_times(duration, min(max_frames, max(MIN_FRAMES, int(duration // 2) or 1)))
    chosen = [0.0] + [t for t in scenes if t > 0.4]
    if len(chosen) > max_frames:  # thin evenly, keeping the first
        step = (len(chosen) - 1) / (max_frames - 1) if max_frames > 1 else 1
        chosen = [chosen[int(round(i * step))] for i in range(max_frames)]
    if len(chosen) < MIN_FRAMES:
        for t in even_times(duration, MIN_FRAMES):
            if all(abs(t - c) > 0.5 for c in chosen):
                chosen.append(t)
    out: list[float] = []
    for t in sorted(chosen):
        if not out or t - out[-1] >= 0.4:
            out.append(t)
    return out[:max_frames]


def _frame_at(path: str, t: float) -> bytes:
    scale = f"scale='if(gt(iw,ih),{FRAME_SIDE},-2)':'if(gt(iw,ih),-2,{FRAME_SIDE})'"
    proc = av._run(["-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                    "-vf", scale, "-f", "image2pipe", "-vcodec", "png", "-"], timeout=60)
    return bytes(proc.stdout or b"")


def sample_frames(video: bytes, *, max_frames: int = MAX_FRAMES, mode: str = "auto") -> tuple[list[tuple[float, bytes]], float, bool]:
    """([(seconds, png bytes)], duration, has_audio). Raises AudioVideoError with a readable reason."""
    folder = tempfile.mkdtemp(prefix="waerhouse-watch-")
    try:
        path = os.path.join(folder, "clip.bin")
        Path(path).write_bytes(bytes(video))
        info = av.probe(path)
        if not info["has_video"]:
            raise av.AudioVideoError("that file has no readable video")
        duration = float(info["duration"])
        scenes = scene_times(path, duration) if mode != "even" else []
        frames = []
        for t in pick_times(duration, scenes, max_frames, mode):
            blob = _frame_at(path, t)
            if blob.startswith(b"\x89PNG"):
                frames.append((t, blob))
        if not frames:
            raise av.AudioVideoError("couldn't read any frames from the clip")
        return frames, duration, bool(info["has_audio"])
    finally:
        import shutil

        shutil.rmtree(folder, ignore_errors=True)


PROMPT = (
    "You are watching a short video, given as {n} frames in order with their timestamps. Describe what happens over "
    "time: one short line per frame in the form \"[m:ss] what is visible or happening\", then one line starting "
    "\"Overall:\" summarising the clip. Say what you see, not what you guess. No preamble."
)


def render(duration: float, described: str, transcript: list[dict] | None, *, has_audio: bool, listened: bool) -> str:
    """The text the agent reasons over: length, what was seen over time, and what was heard (when it was transcribed)."""
    lines = [f"Video, {stamp(duration)} long."]
    lines.append((described or "").strip() or "(the frames could not be described)")
    if listened and has_audio:
        heard = "; ".join(f"[{stamp(s.get('start', 0))}] {str(s.get('text') or '').strip()}"
                          for s in (transcript or []) if str(s.get("text") or "").strip())
        lines.append(("Heard: " + heard) if heard else "Heard: no speech.")
    elif has_audio and not listened:
        lines.append("It has a sound track that was not transcribed.")
    elif not has_audio:
        lines.append("It has no sound track.")
    return "\n".join(lines)[:2400]


def watch(video: bytes, describe_frames, *, transcribe=None, max_frames: int = MAX_FRAMES, mode: str = "auto") -> str:
    """The timestamped description of a clip.

    `describe_frames(frames: [(t, png)], prompt: str) -> str` is the vision call (the caller picks the model and runs
    it through the GPU queue). `transcribe(video) -> [{"start", "end", "text"}] | None` is optional and is only called when
    the clip has a sound track."""
    frames, duration, has_audio = sample_frames(video, max_frames=max_frames, mode=mode)
    prompt = PROMPT.format(n=len(frames)) + "\nFrames: " + ", ".join(f"{i}. [{stamp(t)}]" for i, (t, _p) in enumerate(frames, 1))
    described = ""
    try:
        described = str(describe_frames(frames, prompt) or "").strip()
    except Exception:
        described = ""
    transcript = None
    listened = False
    if has_audio and callable(transcribe):
        try:
            transcript = transcribe(video)
            listened = transcript is not None
        except Exception:
            transcript = None
    return render(duration, described, transcript, has_audio=has_audio, listened=listened)


# --- the shared cache (one watch serves every agent in the room) -----------------------------------------------------

def cache_path(home, media_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]", "", str(media_id))[:64]
    return Path(home) / "media" / f"{safe}.watch.json"


def cached(home, media_id: str) -> str:
    try:
        return str(json.loads(cache_path(home, media_id).read_text(encoding="utf-8")).get("text") or "")
    except Exception:
        return ""


def remember(home, media_id: str, text: str) -> None:
    try:
        cache_path(home, media_id).write_text(json.dumps({"text": text}), encoding="utf-8")
    except Exception:
        pass
