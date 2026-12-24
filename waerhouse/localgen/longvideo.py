"""Clips longer than one Wan run: plan, chain, stitch.

Why clips stopped at about 3 s: Wan 1.3B makes at most 81 frames per run (5 s at 16 fps) and on this
AMD/ROCm PC "GPU safe mode" caps a run at 49 frames (3 s, long GPU kernels trip the driver watchdog).
The room's tool never carried a duration, so a request for "15 seconds" was ignored and the Settings
frame count (default 33 = 2 s) was used.

How longer clips are made here:
  * Chaining: the clip is made as several runs of at most one run's frames. Each part after the first
    starts from the last frame of the one before (video-to-video from that frame, so scene, colours and
    subject carry over), and the parts are joined with ffmpeg. Every part goes through the full media
    pipeline: prompt checks and the output frame check.
  * Optional slow-motion: generate at half the frame rate and let ffmpeg interpolate (minterpolate) back
    up to 16 fps. That doubles what one run covers (a 49-frame part becomes 6 s) at the price of slower
    motion. It is off by default.
Nothing here touches a GPU: planning, ffmpeg and parsing only.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field

_LOG = logging.getLogger("waerhouse.localgen.longvideo")

FPS = 16
SAFE_CAP_FRAMES = 49   # GPU safe mode: one run never goes past this (3.06 s)
FULL_CAP_FRAMES = 81   # Wan2.1 1.3B's native clip (5.06 s)
MIN_SEGMENT_FRAMES = 17
DEFAULT_MAX_SECONDS = 20
MAX_SECONDS_RANGE = (5, 60)
STRENGTH_RANGE = (0.5, 0.97)
DEFAULT_STRENGTH = 0.88  # 0.75 left the part frozen on the last frame (measured); the model needs room to move
LEGACY_STRENGTH = 0.75
STATIC_MOTION = 0.5     # mean frame-to-frame change (0-255 luma) below which a part counts as frozen

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "sixty": 60,
}
_NUM = r"(\d{1,3}(?:\.\d+)?|" + "|".join(_NUM_WORDS) + r")"
_SECONDS = re.compile(rf"(?<![\w.]){_NUM}[\s-]*(?:s|secs?|seconds?)\b(?!\w)", re.IGNORECASE)
_MINUTES = re.compile(rf"(?<![\w.]){_NUM}[\s-]*(?:mins?|minutes?)\b", re.IGNORECASE)
_HALF_MIN = re.compile(r"\bhalf(?:\s+a)?[\s-]+minute\b", re.IGNORECASE)


def _number(token: str) -> float:
    low = token.lower()
    return float(_NUM_WORDS[low]) if low in _NUM_WORDS else float(low)


def parse_seconds(*texts: str) -> float | None:
    """The clip length a request asks for ('15 second video', '10s clip', 'half a minute'), or None.
    The first text that names one wins; resolution/frame-rate tokens like 4k or 24fps are not durations."""
    for text in texts:
        raw = text or ""
        match = _SECONDS.search(raw)
        if match:
            value = _number(match.group(1))
            if value > 0:
                return value
        if _HALF_MIN.search(raw):
            return 30.0
        match = _MINUTES.search(raw)
        if match:
            value = _number(match.group(1)) * 60
            if value > 0:
                return value
    return None


def normalize_long_settings(settings: dict | None) -> dict:
    s = settings or {}
    try:
        top = float(s.get("local_video_max_seconds") or DEFAULT_MAX_SECONDS)
    except (TypeError, ValueError):
        top = DEFAULT_MAX_SECONDS
    try:
        strength = float(s.get("local_video_chain_strength") or DEFAULT_STRENGTH)
    except (TypeError, ValueError):
        strength = DEFAULT_STRENGTH
    if abs(strength - LEGACY_STRENGTH) < 1e-6:
        strength = DEFAULT_STRENGTH  # the old default, saved by the dialog; it froze the continuation
    return {
        "local_video_max_seconds": int(max(MAX_SECONDS_RANGE[0], min(MAX_SECONDS_RANGE[1], top))),
        "local_video_interpolate": bool(s.get("local_video_interpolate", False)),
        "local_video_chain_strength": round(max(STRENGTH_RANGE[0], min(STRENGTH_RANGE[1], strength)), 2),
    }


_PARTS = re.compile(rf"(?<![\w.]){_NUM}[\s-]*(?:parts?|segments?|chunks?)\b", re.IGNORECASE)
MAX_PARTS = 12


def parse_parts(*texts: str) -> int | None:
    """How many parts a request names ('a two part video', '3 parts', '4-segment clip'), or None."""
    for text in texts:
        match = _PARTS.search(text or "")
        if match:
            value = int(_number(match.group(1)))
            if value >= 1:
                return value
    return None


def _snap_up(frames: int, cap: int) -> int:
    frames = max(MIN_SEGMENT_FRAMES, int(frames))
    if (frames - 1) % 4:
        frames = ((frames - 1) // 4 + 1) * 4 + 1
    return min(frames, cap)


@dataclass
class Plan:
    seconds: float                       # what the clip will last
    requested: float                     # what was asked for
    segments: list[int] = field(default_factory=list)  # frames per run
    slowmo: int = 1                      # 2 = generate at half rate, interpolate up
    capped: bool = False                 # the request was longer than the setting allows
    cap_frames: int = FULL_CAP_FRAMES
    fps: int = FPS                       # the model's frame rate (Wan 2.1: 16, Wan 2.2 5B: 24)
    parts_asked: int = 0                 # an exact number of parts was asked for
    notes: list[str] = field(default_factory=list)  # what was changed to fit the model's limits

    @property
    def part_seconds(self) -> float:
        """What one part lasts."""
        return (self.segments[0] if self.segments else 0) * self.slowmo / max(1, self.fps)

    @property
    def parts(self) -> int:
        return len(self.segments)

    @property
    def chained(self) -> bool:
        return len(self.segments) > 1


def plan_video(seconds: float | None, settings: dict | None = None, *, safe_mode: bool = False,
               fps: int = FPS, full_cap: int = FULL_CAP_FRAMES, parts: int | None = None,
               safe_cap: int | None = None) -> Plan:
    """Split a request into runs. Every run is at most one run's frames (49 in GPU safe mode, else the model's
    own limit: 81 for Wan 2.1 1.3B, 121 for Wan 2.2 5B), equal in size, 4k+1 frames each. With slow-motion each
    frame stands for twice the time.

    `seconds` alone: the fewest parts that reach it. `parts` (exact, honoured): that many parts, each as long as
    `seconds / parts` allows, else as long as one run can be; if the parts can't reach `seconds` the video is
    shorter than asked and the plan says so."""
    opts = normalize_long_settings(settings)
    top = float(opts["local_video_max_seconds"])
    slowmo = 2 if opts["local_video_interpolate"] else 1
    cap = min(int(safe_cap or SAFE_CAP_FRAMES), full_cap) if safe_mode else int(full_cap)
    fps = max(8, int(fps or FPS))
    notes: list[str] = []
    one_part = cap * slowmo / fps  # seconds one run can last
    if parts:
        count = max(1, min(int(parts), MAX_PARTS))
        if count != int(parts):
            notes.append(f"{int(parts)} parts is more than I make in one video, so it is {count}")
        if seconds:
            asked = max(1.0, float(seconds))
            target = min(asked, top)
            per = _snap_up(math.ceil(target * fps / slowmo / count), cap)
        else:
            asked = target = count * one_part
            per = _snap_up(cap, cap)
        total = count * per * slowmo / fps
        if seconds and total > target + 0.5 and per == MIN_SEGMENT_FRAMES:
            notes.append(f"each part lasts at least {per * slowmo / fps:.1f} s, so {count} parts make {total:.1f} s")
            target = total
        if total + 0.01 < target:
            notes.append(f"each part can last at most {one_part:.1f} s here, so {count} parts make {total:.1f} s, not {target:g} s")
        if total > top + 0.01:
            fit = max(1, int(top // (per * slowmo / fps)))
            if fit < count:
                notes.append(f"the longest video allowed in Settings is {top:g} s, so it is {fit} part{'s' if fit != 1 else ''} of "
                             f"{per * slowmo / fps:.1f} s")
                count = fit
                total = count * per * slowmo / fps
        return Plan(seconds=min(target, total) if seconds else total, requested=asked, segments=[per] * count,
                    slowmo=slowmo, capped=False, cap_frames=cap, fps=fps, parts_asked=count, notes=notes)
    asked = max(1.0, float(seconds or 1.0))
    capped = asked > top
    target = min(asked, top)
    needed = math.ceil(target * fps / slowmo)
    count = max(1, math.ceil(needed / cap))
    per = _snap_up(math.ceil(needed / count), cap)
    return Plan(seconds=target, requested=asked, segments=[per] * count, slowmo=slowmo, capped=capped, cap_frames=cap,
                fps=fps, notes=notes)


def part_limits(settings: dict | None, *, safe_mode: bool, fps: int, full_cap: int, safe_cap: int | None = None) -> dict:
    """What one part can last and the longest video, for telling the agent."""
    opts = normalize_long_settings(settings)
    slowmo = 2 if opts["local_video_interpolate"] else 1
    cap = min(int(safe_cap or SAFE_CAP_FRAMES), full_cap) if safe_mode else int(full_cap)
    fps = max(8, int(fps or FPS))
    return {"cap_frames": cap, "fps": fps, "part_seconds": round(cap * slowmo / fps, 1),
            "max_seconds": int(opts["local_video_max_seconds"]), "slowmo": slowmo}


def estimate_plan_seconds(plan: Plan, preset: dict | None, *, kept_loaded: bool = True) -> int:
    """Wall-clock for all parts on a 24 GB card. Measured on the 5B at 832x480, 121 frames, 50 steps: about 10 min for
    one part (model load 1 min, staging 20 s, denoising 5.5 min, VAE decode 2.7 min, export and checks). Parts after
    the first run in the same process with the model already loaded, which saves the load (about 45 s); a
    video-to-video part (1.3B) re-noises only a part of the schedule. Plus joining."""
    from waerhouse.localgen.models import estimate_video_seconds

    total = 0.0
    strength = float((preset or {}).get("chain_strength") or DEFAULT_STRENGTH)
    for index, frames in enumerate(plan.segments):
        row = dict(preset or {}, frames=frames)
        part = float(estimate_video_seconds(row))
        if index and not (preset or {}).get("i2v"):
            part = 40.0 + (part - 40.0) * strength  # video-to-video re-noises only a part of the schedule
        if index and kept_loaded:
            part = max(60.0, part - KEPT_LOADED_SAVING_S)
        total += part
    if plan.slowmo > 1:
        total += 20.0 * plan.seconds  # ffmpeg minterpolate on the CPU: roughly 20 s per second of clip
    return int(total + 15 * max(0, plan.parts - 1))


def estimate_text(seconds: float) -> str:
    """'About 10 min' / 'About 1 h 5 min': what the chat is told about the wait."""
    minutes = max(1, round(seconds / 60))
    if minutes < 90:
        return f"About {minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"About {hours} h {rest} min" if rest else f"About {hours} h"


def describe_plan(plan: Plan, preset: dict | None) -> str:
    wait = estimate_text(estimate_plan_seconds(plan, preset))
    asked = f" (you asked for {plan.requested:g} s; the limit in Settings is {plan.seconds:g} s)" if plan.capped else ""
    how = "in slow motion, " if plan.slowmo > 1 else ""
    fixes = (" Note: " + "; ".join(plan.notes) + ".") if plan.notes else ""
    if plan.chained:
        return (f"Making a {plan.seconds:.1f} s video{asked} {how}in {plan.parts} parts of about "
                f"{plan.part_seconds:.1f} s each, each continuing from the last frame of the one before. "
                f"{wait} in all; I'll post as each part finishes.{fixes}")
    return f"Making a {plan.seconds:.1f} s video{asked}. {wait}.{fixes}"


def single_plan(preset: dict | None) -> Plan:
    """The plan of an ordinary one-run clip (no length asked for): what the preset makes in one run."""
    row = preset or {}
    frames = max(1, int(row.get("frames") or 33))
    fps = max(1, int(row.get("fps") or FPS))
    return Plan(seconds=round(frames / fps, 2), requested=round(frames / fps, 2), segments=[frames], cap_frames=frames, fps=fps)


# --- joining the parts of a clip (frames in memory, CPU) -----------------------------------------------------

OVERLAP_FRAMES = 6            # frames cross-faded at each seam
KEPT_LOADED_SAVING_S = 45.0   # what keeping the model loaded between parts saves per part
CONTINUING_LINE = ("Continuing the same shot with no cut: the same subject, outfit, hair, setting, lighting and "
                   "camera as a moment ago. ")


def continuing_prompt(prompt: str) -> str:
    """The prompt of part 2+: the clip's expanded prompt again (it holds the subject, outfit and setting), led by a
    line that says this is the same shot going on."""
    return CONTINUING_LINE + (prompt or "").strip()


def _as_rgb(frame):
    import numpy as np

    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def match_color(frames: list, reference: list, head: list) -> list:
    """Shift and scale the colour of `frames` (the next part) so that its first frames (`head`) have the mean and
    spread, per channel, of the previous part's last frames (`reference`). Keeps the brightness from jumping at the
    seam. The gain is limited so a real change in the scene is not flattened."""
    import numpy as np

    if not frames or not reference or not head:
        return frames
    ref = np.stack([_as_rgb(f) for f in reference]).astype(np.float32)
    cur = np.stack([_as_rgb(f) for f in head]).astype(np.float32)
    mean_r, std_r = ref.mean(axis=(0, 1, 2)), ref.std(axis=(0, 1, 2))
    mean_c, std_c = cur.mean(axis=(0, 1, 2)), cur.std(axis=(0, 1, 2))
    gain = np.clip(std_r / np.maximum(std_c, 1e-3), 0.8, 1.25)
    if float(np.abs(mean_r - mean_c).max()) < 0.5 and float(np.abs(gain - 1).max()) < 0.01:
        return frames
    out = []
    for frame in frames:
        arr = _as_rgb(frame).astype(np.float32)
        out.append(np.clip((arr - mean_c) * gain + mean_r, 0, 255).astype(np.uint8))
    return out


def blend_parts(parts: list[list], overlap: int = OVERLAP_FRAMES) -> list:
    """One frame list from the parts of a clip. Each part after the first starts on the previous part's last frame
    (a duplicate, dropped), is colour-matched to the previous part's tail, and its first `overlap` frames are
    cross-faded with that tail so the join is not a cut."""
    import numpy as np

    result = [_as_rgb(f) for f in parts[0]] if parts else []
    for part in parts[1:]:
        nxt = [_as_rgb(f) for f in part]
        k = int(overlap)
        if len(nxt) < 2:
            continue
        nxt = nxt[1:]  # the first frame is the one the part was started from: already the last of the part before
        k = min(k, len(result) - 1, len(nxt) - 1)
        if k <= 0:
            result.extend(nxt)
            continue
        nxt = match_color(nxt, result[-k:], nxt[:k])
        tail, head = result[-k:], nxt[:k]
        faded = []
        for i in range(k):
            alpha = (i + 1) / (k + 1)
            mix = tail[i].astype(np.float32) * (1 - alpha) + head[i].astype(np.float32) * alpha
            faded.append(np.clip(mix + 0.5, 0, 255).astype(np.uint8))
        result = result[:-k] + faded + nxt[k:]
    return result


# --- ffmpeg helpers (CPU, hidden console, temp files burned) ---------------------------------------------

def _ffmpeg() -> str:
    from waerhouse.safety.frames import find_ffmpeg

    exe = find_ffmpeg()
    if not exe:
        raise RuntimeError("ffmpeg missing")
    return exe


def _run(args: list[str], timeout: int) -> None:
    from waerhouse.winproc import hidden_kwargs

    proc = subprocess.run(args, capture_output=True, timeout=timeout, check=False, **hidden_kwargs())
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed")


def last_frame_png(mp4: bytes) -> bytes:
    """The final frame of a clip as PNG (the start of the next part)."""
    from waerhouse.safety.burn import secure_delete_tree

    folder = tempfile.mkdtemp(prefix="waerhouse-seg-")
    try:
        src, out = os.path.join(folder, "in.mp4"), os.path.join(folder, "last.png")
        with open(src, "wb") as handle:
            handle.write(mp4)
        _run([_ffmpeg(), "-y", "-sseof", "-0.5", "-i", src, "-update", "1", "-frames:v", "9999", out], 60)
        with open(out, "rb") as handle:
            return handle.read()
    finally:
        secure_delete_tree(folder)


def clip_motion(mp4: bytes) -> float:
    """Mean frame-to-frame change of a clip (0-255 luma), measured with ffmpeg. -1 when it can't be measured."""
    from waerhouse.safety.burn import secure_delete_tree
    from waerhouse.winproc import hidden_kwargs

    folder = tempfile.mkdtemp(prefix="waerhouse-seg-")
    try:
        src = os.path.join(folder, "in.mp4")
        with open(src, "wb") as handle:
            handle.write(mp4)
        proc = subprocess.run(
            [_ffmpeg(), "-hide_banner", "-nostats", "-i", src, "-vf",
             "tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG", "-an", "-f", "null", "-"],
            capture_output=True, text=True, timeout=120, **hidden_kwargs(),
        )
        values = [float(v) for v in re.findall(r"YAVG=([0-9.]+)", proc.stderr + proc.stdout)]
        values = values[1:] if len(values) > 2 else values  # the first frame has nothing before it
        return sum(values) / len(values) if values else -1.0
    except Exception:
        return -1.0
    finally:
        secure_delete_tree(folder)


def join_segments(parts: list[bytes], *, seconds: float, slowmo: int = 1, fps: int = FPS) -> bytes:
    """Concatenate the parts (re-encoded to H.264 yuv420p, 16 fps), optionally slow them 2x and interpolate
    back to 16 fps, and trim to `seconds`."""
    if len(parts) == 1 and slowmo == 1:
        return parts[0]
    from waerhouse.safety.burn import secure_delete_tree

    folder = tempfile.mkdtemp(prefix="waerhouse-seg-")
    try:
        names = []
        for index, data in enumerate(parts):
            path = os.path.join(folder, f"p{index}.mp4")
            with open(path, "wb") as handle:
                handle.write(data)
            names.append(path)
        listing = os.path.join(folder, "list.txt")
        with open(listing, "w", encoding="utf-8") as handle:
            for path in names:
                handle.write("file '" + path.replace("\\", "/").replace("'", "'\\''") + "'\n")
        out = os.path.join(folder, "out.mp4")
        filters = []
        if slowmo > 1:
            filters.append(f"setpts={slowmo}*PTS")
            filters.append(f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1")
        filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
        args = [_ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", listing, "-vf", ",".join(filters),
                "-r", str(fps), "-t", f"{seconds:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", out]
        _run(args, 900 if slowmo > 1 else 300)
        with open(out, "rb") as handle:
            return handle.read()
    finally:
        secure_delete_tree(folder)
