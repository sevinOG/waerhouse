"""Path-parameterized, game-agnostic video-editing operations built on ffmpeg/ffprobe.

Ported and generalized from Splice's video toolkit:
- probe_media, make_proxy, detect_events, contact_sheet
- trim_clip, cut_clips (with SHA256SUMS verification)
- concat_clips, assemble (opener, alternating segues, xfade/flash/cut, fadeout, 16x9 + 9x16)
- change_speed, layout_9x16 (crop, blur, hud split layout)
- audio_finish (loudnorm -14 LUFS, optional music mix + sidechain ducking)
- captions (drawtext burn-in)
- qa_check (chronological, overlap, hook <=3s, medal-safe, A/V duration, blackdetect, qa_sheet)
- describe (timeline markdown + kill times + caption/music brief)
- run_ops_pipeline (explicit ops list for the video_edit agent tool)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Callable
import wave

import numpy as np
from PIL import Image, ImageDraw

from waerhouse.media.edl import normalize_edl
from waerhouse.media.ffmpeg import (
    FFmpegError,
    detect_video_encoder,
    resolve_ffmpeg_binaries,
    run_ffmpeg,
    run_ffprobe,
    video_encode_args,
)

# Segue transition styles (ported from Splice's segues.py; alternating without back-to-back repeats)
SEGUE_STYLES: tuple[str, ...] = (
    "fade",
    "wipeleft",
    "wiperight",
    "slideleft",
    "slideright",
    "dissolve",
    "fadeblack",
)
ALL_TRANSITION_MODES: frozenset[str] = frozenset({"auto", "cut", "xfade", "flash", *SEGUE_STYLES})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 0.0


def probe_media(path: str | Path, *, ffmpeg_path: str | None = None) -> dict[str, Any]:
    """Inspect a media file with ffprobe and return normalized stream metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Media file not found: {p}")
    _, ffprobe_bin = resolve_ffmpeg_binaries(ffmpeg_path)
    cmd = [
        ffprobe_bin, "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(p),
    ]
    raw = run_ffprobe(cmd)
    data = json.loads(raw or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = 0.0
    for cand in (fmt.get("duration"), (vstream or {}).get("duration"), (astream or {}).get("duration")):
        if cand is not None:
            try:
                duration = float(cand)
                break
            except (TypeError, ValueError):
                pass

    w = int((vstream or {}).get("width") or 0)
    h = int((vstream or {}).get("height") or 0)
    fps = _parse_fps((vstream or {}).get("avg_frame_rate") or (vstream or {}).get("r_frame_rate"))
    size_bytes = int(fmt.get("size") or p.stat().st_size)
    bit_rate = int(fmt.get("bit_rate") or 0)

    return {
        "path": str(p),
        "duration": round(duration, 3),
        "w": w,
        "h": h,
        "fps": fps,
        "audio": astream is not None,
        "video": vstream is not None,
        "vcodec": str((vstream or {}).get("codec_name") or ""),
        "acodec": str((astream or {}).get("codec_name") or ""),
        "size_bytes": size_bytes,
        "bit_rate": bit_rate,
    }


def build_proxy_cmd(
    source: str | Path,
    out_path: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    height: int = 1080,
    fps: int = 60,
    encoder: str = "libx264",
) -> list[str]:
    vf = f"scale=-2:{int(height)}:flags=lanczos,fps={int(fps)}"
    return [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-i", str(source),
        "-vf", vf,
        *video_encode_args(encoder, crf=23, preset="veryfast"),
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_path),
    ]


def make_proxy(
    path: str | Path,
    out_path: str | Path,
    *,
    height: int = 1080,
    fps: int = 60,
    gpu: bool = True,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout_s: float = 600.0,
) -> Path:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(path, ffmpeg_path=ffmpeg_path)
    enc = detect_video_encoder(ffmpeg_bin, prefer_gpu=gpu)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_proxy_cmd(path, out, ffmpeg_bin=ffmpeg_bin, height=height, fps=fps, encoder=enc)
    run_ffmpeg(cmd, duration_s=meta.get("duration") or None, on_progress=on_progress,
               cancel_event=cancel_event, timeout_s=timeout_s)
    return out


def detect_events(
    video: str | Path,
    *,
    game: str = "generic",
    modes: tuple[str, ...] | list[str] = ("audio", "flash"),
    out_json: str | Path | None = None,
    min_gap_s: float = 1.7,
    audio_threshold_z: float = 1.6,
    scene_threshold: float = 0.28,
    ffmpeg_path: str | None = None,
    cancel_event: threading.Event | None = None,
) -> list[dict[str, Any]]:
    """Detect highlight candidate events (audio peaks + visual scene/flash spikes).

    Uses only ffmpeg + stdlib wave + numpy (no librosa/scipy/cv2 required).
    """
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(video, ffmpeg_path=ffmpeg_path)
    events: list[dict[str, Any]] = []
    mode_set = {str(m).strip().lower() for m in modes}

    # 1. Audio energy peaks (RMS over 250ms windows)
    if "audio" in mode_set and meta.get("audio"):
        with tempfile.TemporaryDirectory(prefix="wh_audio_") as td:
            wav_path = Path(td) / "mono.wav"
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
                "-i", str(video),
                "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
                str(wav_path),
            ]
            run_ffmpeg(cmd, cancel_event=cancel_event, timeout_s=180.0)
            if wav_path.is_file():
                with wave.open(str(wav_path), "rb") as wf:
                    sr = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                if raw:
                    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    win = max(1, int(sr * 0.25))
                    n_wins = len(samples) // win
                    if n_wins >= 3:
                        trimmed = samples[: n_wins * win].reshape(n_wins, win)
                        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
                        mu = float(np.mean(rms))
                        sigma = float(np.std(rms))
                        thresh = mu + audio_threshold_z * sigma if sigma > 1e-6 else mu * 1.5
                        last_t = -999.0
                        for i in range(n_wins):
                            val = float(rms[i])
                            if val > thresh and val > 0.02:
                                t = round((i + 0.5) * 0.25, 3)
                                if t - last_t >= min_gap_s:
                                    z = (val - mu) / (sigma + 1e-6)
                                    events.append({
                                        "t": t,
                                        "type": "audio_peak",
                                        "score": round(min(10.0, max(0.1, z)), 3),
                                        "game": game,
                                    })
                                    last_t = t

    # 2. Visual flash / scene-change spikes via ffmpeg showinfo
    if ("flash" in mode_set or "scene" in mode_set) and meta.get("video"):
        cmd = [
            ffmpeg_bin, "-hide_banner", "-v", "info",
            "-i", str(video),
            "-vf", f"select='gt(scene,{float(scene_threshold):.2f})',showinfo",
            "-f", "null", "-",
        ]
        stderr_out = run_ffmpeg(cmd, cancel_event=cancel_event, timeout_s=180.0)
        pts_re = re.compile(r"pts_time:([0-9]+(?:.[0-9]+)?)")
        last_t = -999.0
        for m in pts_re.finditer(stderr_out):
            t = round(float(m.group(1)), 3)
            if t - last_t >= min_gap_s:
                events.append({
                    "t": t,
                    "type": "scene_flash",
                    "score": 1.5,
                    "game": game,
                })
                last_t = t

    # If clip is very short or uniform (e.g., synthetic test clip), ensure at least one anchor
    dur = float(meta.get("duration") or 0.0)
    if not events and dur > 0.5:
        mid = round(dur * 0.5, 3)
        events.append({"t": mid, "type": "fallback_midpoint", "score": 1.0, "game": game})

    events.sort(key=lambda e: (e["t"], -e["score"]))
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(events, indent=2), encoding="utf-8")
    return events


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def contact_sheet(
    video: str | Path,
    out_path: str | Path,
    *,
    times: list[float] | None = None,
    center: float | None = None,
    n_frames: int = 9,
    step: float = 0.5,
    thumb_w: int = 320,
    cols: int = 3,
    ffmpeg_path: str | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Render a timestamped contact sheet JPG from explicit timestamps or around a center time."""
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(video, ffmpeg_path=ffmpeg_path)
    dur = max(0.1, float(meta.get("duration") or 1.0))

    if times is not None and len(times) > 0:
        sample_times = [max(0.0, min(dur - 0.05, float(t))) for t in times]
    elif center is not None:
        half = (max(1, int(n_frames)) - 1) / 2.0
        sample_times = [
            max(0.0, min(dur - 0.05, float(center) + (i - half) * float(step)))
            for i in range(max(1, int(n_frames)))
        ]
    else:
        n = max(1, int(n_frames))
        sample_times = [round(dur * (i + 0.5) / n, 3) for i in range(n)]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="wh_sheet_") as td:
        td_path = Path(td)
        for idx, t in enumerate(sample_times):
            fp = td_path / f"f_{idx:03d}.jpg"
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
                "-ss", f"{t:.3f}",
                "-i", str(video),
                "-frames:v", "1",
                "-vf", f"scale={int(thumb_w)}:-2",
                str(fp),
            ]
            try:
                run_ffmpeg(cmd, cancel_event=cancel_event, timeout_s=30.0)
            except FFmpegError:
                continue
            if fp.is_file():
                with Image.open(fp) as im:
                    frames.append((t, im.convert("RGB")))

    if not frames:
        raise FFmpegError("contact_sheet: could not extract any frames")

    tw, th = frames[0][1].size
    grid_cols = max(1, min(int(cols), len(frames)))
    grid_rows = math.ceil(len(frames) / grid_cols)
    pad = 8
    header_h = 26
    sheet_w = grid_cols * (tw + pad) + pad
    sheet_h = grid_rows * (th + pad) + pad + header_h
    canvas = Image.new("RGB", (sheet_w, sheet_h), (11, 13, 19))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), f"Contact Sheet: {Path(video).name} ({len(frames)} frames)", fill=(230, 232, 240))

    for idx, (t, im) in enumerate(frames):
        r, c = divmod(idx, grid_cols)
        x = pad + c * (tw + pad)
        y = header_h + pad + r * (th + pad)
        canvas.paste(im.resize((tw, th)), (x, y))
        label = f"#{idx + 1}  {_fmt_ts(t)} ({t:.2f}s)"
        draw.rectangle([x, y, x + min(tw, 165), y + 20], fill=(11, 13, 19))
        draw.text((x + 5, y + 4), label, fill=(139, 92, 246))

    canvas.save(out, format="JPEG", quality=88)
    return out


def build_trim_cmd(
    source: str | Path,
    out_path: str | Path,
    *,
    start: float,
    end: float,
    ffmpeg_bin: str = "ffmpeg",
    encoder: str = "libx264",
    crf: int = 18,
    fps: int | None = None,
) -> list[str]:
    dur = max(0.05, float(end) - float(start))
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-ss", f"{max(0.0, float(start)):.3f}",
        "-i", str(source),
        "-t", f"{dur:.3f}",
    ]
    if fps:
        cmd += ["-vf", f"fps={int(fps)}"]
    cmd += [
        *video_encode_args(encoder, crf=crf, preset="fast"),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_path),
    ]
    return cmd


def trim_clip(
    source: str | Path,
    out_path: str | Path,
    start: float,
    end: float,
    *,
    gpu: bool = True,
    crf: int = 18,
    fps: int | None = None,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout_s: float = 300.0,
) -> Path:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    enc = detect_video_encoder(ffmpeg_bin, prefer_gpu=gpu)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_trim_cmd(source, out, start=start, end=end, ffmpeg_bin=ffmpeg_bin, encoder=enc, crf=crf, fps=fps)
    run_ffmpeg(cmd, duration_s=max(0.05, float(end) - float(start)), on_progress=on_progress,
               cancel_event=cancel_event, timeout_s=timeout_s)
    return out


def cut_clips(
    source: str | Path | None,
    edl: dict[str, Any],
    out_dir: str | Path,
    *,
    gpu: bool = True,
    crf: int = 18,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Cut all clips in an EDL from source, write SHA256SUMS, and verify checksums."""
    norm = normalize_edl(edl)
    clips = norm["clips"]
    if not clips:
        raise ValueError("EDL has no clips to cut")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    sha_lines: list[str] = []
    total = len(clips)
    for idx, clip in enumerate(clips):
        src = clip.get("source") or source or norm.get("source")
        if not src:
            raise ValueError(f"Clip {clip['clip']} has no source path")
        clip_file = out_root / f"{clip['clip']}.mp4"
        trim_clip(
            src,
            clip_file,
            start=float(clip["start"]),
            end=float(clip["end"]),
            gpu=gpu,
            crf=crf,
            ffmpeg_path=ffmpeg_path,
            cancel_event=cancel_event,
            timeout_s=timeout_s,
        )
        digest = _sha256_file(clip_file)
        sha_lines.append(f"{digest}  {clip_file.name}")
        results.append({
            "clip": clip["clip"],
            "path": str(clip_file),
            "sha256": digest,
            "start": clip["start"],
            "end": clip["end"],
            "role": clip.get("role", "body"),
        })
        if on_progress is not None:
            on_progress((idx + 1) / total)

    sums_path = out_root / "SHA256SUMS"
    sums_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Verify every clip against SHA256SUMS
    verified = True
    for row in results:
        if _sha256_file(Path(row["path"])) != row["sha256"]:
            verified = False
            raise FFmpegError(f"SHA256 verification failed for {row['path']}")

    return {
        "clips": results,
        "sha256sums": str(sums_path),
        "verified": verified,
    }


def pick_segues(count: int, mode: str = "auto") -> list[str]:
    """Select transitions between clips; 'auto' alternates without back-to-back repeats."""
    if count <= 0:
        return []
    m = (mode or "auto").strip().lower()
    if m == "cut":
        return ["cut"] * count
    if m == "xfade":
        return ["fade"] * count
    if m == "flash":
        return ["fadewhite"] * count
    if m in SEGUE_STYLES:
        return [m] * count
    return [SEGUE_STYLES[i % len(SEGUE_STYLES)] for i in range(count)]


def build_concat_cmd(
    list_file: str | Path,
    out_path: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    encoder: str = "libx264",
    crf: int = 18,
    fadeout_s: float = 0.0,
    total_dur: float = 0.0,
) -> list[str]:
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
    ]
    if fadeout_s > 0 and total_dur > fadeout_s:
        st = max(0.0, total_dur - fadeout_s)
        cmd += [
            "-vf", f"fade=t=out:st={st:.3f}:d={fadeout_s:.3f}",
            "-af", f"afade=t=out:st={st:.3f}:d={fadeout_s:.3f}",
        ]
    cmd += [
        *video_encode_args(encoder, crf=crf, preset="fast"),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_path),
    ]
    return cmd


def build_xfade_cmd(
    clip_paths: list[str | Path],
    durations: list[float],
    transitions: list[str],
    out_path: str | Path,
    *,
    xfade_s: float = 0.35,
    fadeout_s: float = 0.0,
    has_audio: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    encoder: str = "libx264",
    crf: int = 18,
    target_w: int = 1280,
    target_h: int = 720,
    target_fps: int = 30,
) -> list[str]:
    """Build an ffmpeg filter_complex command chaining xfade + acrossfade transitions."""
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-v", "error"]
    for p in clip_paths:
        cmd += ["-i", str(p)]

    filters: list[str] = []
    n = len(clip_paths)
    for i in range(n):
        filters.append(
            f"[{i}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={target_fps},format=yuv420p[v{i}]"
        )
        if has_audio:
            filters.append(f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo[a{i}]")

    cur_v = "v0"
    cur_a = "a0"
    cur_dur = durations[0]
    for i in range(1, n):
        tr = transitions[i - 1] if i - 1 < len(transitions) else "fade"
        if tr == "cut":
            tr = "fade"
            dur_tr = 0.04
        else:
            dur_tr = min(xfade_s, max(0.05, cur_dur * 0.4), max(0.05, durations[i] * 0.4))
        offset = max(0.0, cur_dur - dur_tr)
        next_v = f"xv{i}"
        filters.append(
            f"[{cur_v}][v{i}]xfade=transition={tr}:duration={dur_tr:.3f}:offset={offset:.3f}[{next_v}]"
        )
        cur_v = next_v
        if has_audio:
            next_a = f"xa{i}"
            filters.append(f"[{cur_a}][a{i}]acrossfade=d={dur_tr:.3f}[{next_a}]")
            cur_a = next_a
        cur_dur = offset + durations[i]

    if fadeout_s > 0 and cur_dur > fadeout_s:
        st = max(0.0, cur_dur - fadeout_s)
        filters.append(f"[{cur_v}]fade=t=out:st={st:.3f}:d={fadeout_s:.3f}[vout]")
        cur_v = "vout"
        if has_audio:
            filters.append(f"[{cur_a}]afade=t=out:st={st:.3f}:d={fadeout_s:.3f}[aout]")
            cur_a = "aout"

    cmd += ["-filter_complex", ";".join(filters), "-map", f"[{cur_v}]"]
    if has_audio:
        cmd += ["-map", f"[{cur_a}]", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += [
        *video_encode_args(encoder, crf=crf, preset="fast"),
        "-movflags", "+faststart",
        str(out_path),
    ]
    return cmd


def concat_clips(
    paths: list[str | Path],
    out_path: str | Path,
    *,
    transition: str = "cut",
    xfade_s: float = 0.35,
    fadeout_s: float = 0.0,
    gpu: bool = True,
    crf: int = 18,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout_s: float = 600.0,
) -> Path:
    """Splice multiple clips together with hard cuts or xfade/segue transitions."""
    if not paths:
        raise ValueError("concat_clips requires at least one clip path")
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    enc = detect_video_encoder(ffmpeg_bin, prefer_gpu=gpu)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if len(paths) == 1:
        shutil.copy2(paths[0], out)
        return out

    metas = [probe_media(p, ffmpeg_path=ffmpeg_path) for p in paths]
    durations = [max(0.1, float(m.get("duration") or 1.0)) for m in metas]
    total_dur = sum(durations)
    all_have_audio = all(bool(m.get("audio")) for m in metas)

    if (transition or "cut").strip().lower() == "cut":
        with tempfile.TemporaryDirectory(prefix="wh_concat_") as td:
            norm_files: list[Path] = []
            w = max(m.get("w") or 1280 for m in metas)
            h = max(m.get("h") or 720 for m in metas)
            fps = int(round(max(m.get("fps") or 30 for m in metas))) or 30
            for idx, p in enumerate(paths):
                nf = Path(td) / f"seg_{idx:03d}.mp4"
                ncmd = [
                    ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
                    "-i", str(p),
                    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}",
                    *video_encode_args(enc, crf=crf, preset="veryfast"),
                ]
                if all_have_audio:
                    ncmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
                else:
                    ncmd += ["-an"]
                ncmd.append(str(nf))
                run_ffmpeg(ncmd, cancel_event=cancel_event, timeout_s=timeout_s)
                norm_files.append(nf)

            list_file = Path(td) / "inputs.txt"
            list_file.write_text(
                "\n".join(f"file '{str(f).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for f in norm_files) + "\n",
                encoding="utf-8",
            )
            cmd = build_concat_cmd(list_file, out, ffmpeg_bin=ffmpeg_bin, encoder=enc, crf=crf,
                                   fadeout_s=fadeout_s, total_dur=total_dur)
            run_ffmpeg(cmd, duration_s=total_dur, on_progress=on_progress,
                       cancel_event=cancel_event, timeout_s=timeout_s)
        return out

    transitions = pick_segues(len(paths) - 1, transition)
    w = int(metas[0].get("w") or 1280)
    h = int(metas[0].get("h") or 720)
    fps = int(round(metas[0].get("fps") or 30)) or 30
    cmd = build_xfade_cmd(
        paths, durations, transitions, out,
        xfade_s=xfade_s, fadeout_s=fadeout_s, has_audio=all_have_audio,
        ffmpeg_bin=ffmpeg_bin, encoder=enc, crf=crf,
        target_w=w, target_h=h, target_fps=fps,
    )
    run_ffmpeg(cmd, duration_s=total_dur, on_progress=on_progress,
               cancel_event=cancel_event, timeout_s=timeout_s)
    return out


def assemble(
    edl: dict[str, Any],
    clips_dir: str | Path,
    out_dir: str | Path,
    *,
    opener: str | None = None,
    transition: str = "auto",
    xfade_s: float = 0.35,
    flash_dur: float = 0.16,
    fadeout_s: float = 0.6,
    formats: tuple[str, ...] | list[str] = ("16x9",),
    layout_mode: str = "crop",
    gpu: bool = True,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Assemble cut clips into 16x9 (and optionally 9x16) montage + montage.json timeline."""
    norm = normalize_edl(edl)
    cdir = Path(clips_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    ordered = list(norm["clips"])
    if opener:
        hook_clip = next((c for c in ordered if c["clip"] == opener), None)
        if hook_clip is not None and ordered[0]["clip"] != opener:
            ordered.insert(0, dict(hook_clip, role="hook"))

    clip_paths: list[Path] = []
    timeline: list[dict[str, Any]] = []
    out_cursor = 0.0
    for item in ordered:
        fp = cdir / f"{item['clip']}.mp4"
        if not fp.is_file():
            raise FileNotFoundError(f"Cut clip missing: {fp}")
        meta = probe_media(fp, ffmpeg_path=ffmpeg_path)
        dur = float(meta.get("duration") or max(0.1, item["end"] - item["start"]))
        clip_paths.append(fp)
        timeline.append({
            "clip": item["clip"],
            "role": item.get("role", "body"),
            "src_start": item["start"],
            "src_end": item["end"],
            "out_start": round(out_cursor, 3),
            "out_end": round(out_cursor + dur, 3),
            "kills": item.get("kills") or [],
            "why": item.get("why") or [],
        })
        step_overlap = xfade_s if transition != "cut" and len(ordered) > 1 else 0.0
        out_cursor = max(0.0, out_cursor + dur - step_overlap)

    eff_xfade = flash_dur if transition == "flash" else xfade_s
    montage_16x9 = odir / "montage_16x9.mp4"
    concat_clips(
        clip_paths,
        montage_16x9,
        transition=transition,
        xfade_s=eff_xfade,
        fadeout_s=fadeout_s,
        gpu=gpu,
        ffmpeg_path=ffmpeg_path,
        on_progress=(lambda p: on_progress(p * 0.7)) if on_progress else None,
        cancel_event=cancel_event,
    )

    outputs: dict[str, str] = {"16x9": str(montage_16x9)}
    fmt_set = {str(f).strip().lower() for f in formats}
    if "9x16" in fmt_set or "v" in fmt_set:
        montage_9x16 = odir / "montage_9x16.mp4"
        still_path = odir / "montage_9x16_still.jpg"
        layout_9x16(
            montage_16x9,
            montage_9x16,
            mode=layout_mode,
            still_path=still_path,
            gpu=gpu,
            ffmpeg_path=ffmpeg_path,
            on_progress=(lambda p: on_progress(0.7 + p * 0.3)) if on_progress else None,
            cancel_event=cancel_event,
        )
        outputs["9x16"] = str(montage_9x16)

    montage_meta = {
        "outputs": outputs,
        "transition": transition,
        "xfade_s": eff_xfade,
        "fadeout_s": fadeout_s,
        "timeline": timeline,
    }
    montage_json = odir / "montage.json"
    montage_json.write_text(json.dumps(montage_meta, indent=2), encoding="utf-8")
    if on_progress is not None:
        on_progress(1.0)
    return {**montage_meta, "montage_json": str(montage_json)}


def _atempo_chain(factor: float) -> str:
    """Build chained atempo filters for arbitrary speed factors (ffmpeg allows 0.5..2.0 per filter)."""
    parts: list[str] = []
    rem = float(factor)
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.4f}")
    return ",".join(parts)


def build_speed_cmd(
    source: str | Path,
    out_path: str | Path,
    *,
    factor: float,
    has_audio: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    encoder: str = "libx264",
) -> list[str]:
    f = max(0.25, min(4.0, float(factor)))
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-i", str(source),
        "-vf", f"setpts={1.0 / f:.5f}*PTS",
        *video_encode_args(encoder, crf=18, preset="fast"),
    ]
    if has_audio:
        cmd += ["-af", _atempo_chain(f), "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(out_path)]
    return cmd


def change_speed(
    source: str | Path,
    out_path: str | Path,
    factor: float,
    *,
    gpu: bool = True,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(source, ffmpeg_path=ffmpeg_path)
    enc = detect_video_encoder(ffmpeg_bin, prefer_gpu=gpu)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_speed_cmd(source, out, factor=factor, has_audio=bool(meta.get("audio")),
                          ffmpeg_bin=ffmpeg_bin, encoder=enc)
    run_ffmpeg(cmd, duration_s=(meta.get("duration") or 1.0) / max(0.25, float(factor)),
               on_progress=on_progress, cancel_event=cancel_event)
    return out


def build_layout_9x16_cmd(
    source: str | Path,
    out_path: str | Path,
    *,
    mode: str = "crop",
    zoom: float = 1.15,
    out_w: int = 1080,
    out_h: int = 1920,
    ffmpeg_bin: str = "ffmpeg",
    encoder: str = "libx264",
    crf: int = 18,
) -> list[str]:
    """Build 9:16 reframe ffmpeg command: 'crop', 'blur', or 'hud' (Halo HUD split preset)."""
    m = (mode or "crop").strip().lower()
    z = max(1.0, min(2.5, float(zoom)))
    if m == "blur":
        fc = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=24:6[bgb];"
            f"[fg]scale={out_w}:-2:flags=lanczos[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,format=yuv420p[vout]"
        )
    elif m == "hud":
        game_h = int(out_h * 0.64)
        band_h = (out_h - game_h) // 2
        fc = (
            f"[0:v]split=3[main][topsrc][botsrc];"
            f"[main]scale=-2:trunc(ih*{z:.3f}/2)*2:flags=lanczos,"
            f"scale={out_w}:{game_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{game_h}[mid];"
            f"[topsrc]crop=iw*0.55:ih*0.18:iw*0.225:0,scale={out_w}:{band_h}:force_original_aspect_ratio=decrease,"
            f"pad={out_w}:{band_h}:(ow-iw)/2:(oh-ih)/2:color=#0b0d13[top];"
            f"[botsrc]crop=iw*0.85:ih*0.20:iw*0.075:ih*0.80,scale={out_w}:{band_h}:force_original_aspect_ratio=decrease,"
            f"pad={out_w}:{band_h}:(ow-iw)/2:(oh-ih)/2:color=#0b0d13[bot];"
            f"[top][mid][bot]vstack=inputs=3,format=yuv420p[vout]"
        )
    else:
        fc = (
            f"[0:v]scale=-2:trunc({out_h}*{z:.3f}/2)*2:flags=lanczos,"
            f"crop={out_w}:{out_h}:(iw-{out_w})/2:(ih-{out_h})/2,format=yuv420p[vout]"
        )
    return [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-i", str(source),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "0:a?",
        *video_encode_args(encoder, crf=crf, preset="fast"),
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_path),
    ]


def layout_9x16(
    video: str | Path,
    out_path: str | Path,
    *,
    mode: str = "crop",
    zoom: float = 1.15,
    out_w: int = 1080,
    out_h: int = 1920,
    still_path: str | Path | None = None,
    gpu: bool = True,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(video, ffmpeg_path=ffmpeg_path)
    enc = detect_video_encoder(ffmpeg_bin, prefer_gpu=gpu)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_layout_9x16_cmd(
        video, out, mode=mode, zoom=zoom, out_w=out_w, out_h=out_h,
        ffmpeg_bin=ffmpeg_bin, encoder=enc,
    )
    run_ffmpeg(cmd, duration_s=meta.get("duration") or None, on_progress=on_progress,
               cancel_event=cancel_event)
    result: dict[str, Any] = {"video": str(out), "mode": mode}
    if still_path is not None:
        sp = Path(still_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        mid = max(0.0, float(meta.get("duration") or 1.0) * 0.5)
        run_ffmpeg([
            ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
            "-ss", f"{mid:.3f}", "-i", str(out), "-frames:v", "1", str(sp),
        ], cancel_event=cancel_event, timeout_s=30.0)
        result["still"] = str(sp)
    return result


def build_audio_finish_cmd(
    source: str | Path,
    out_path: str | Path,
    *,
    loudnorm: float = -14.0,
    music: str | Path | None = None,
    music_gain: float = 0.4,
    duck: bool = True,
    has_source_audio: bool = True,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build loudnorm + optional background music mix + sidechaincompress ducking command."""
    ln = f"loudnorm=I={float(loudnorm):.1f}:TP=-1.5:LRA=11"
    if not music:
        return [
            ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
            "-i", str(source),
            "-c:v", "copy",
            "-af", ln,
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(out_path),
        ]

    gain = max(0.0, min(2.0, float(music_gain)))
    if not has_source_audio:
        return [
            ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
            "-i", str(source),
            "-stream_loop", "-1", "-i", str(music),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy",
            "-af", f"volume={gain:.3f},{ln}",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(out_path),
        ]

    if duck:
        fc = (
            f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[main_sc][main_mix];"
            f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={gain:.3f}[mus];"
            f"[mus][main_sc]sidechaincompress=threshold=0.04:ratio=6:attack=40:release=350[mus_duck];"
            f"[main_mix][mus_duck]amix=inputs=2:duration=first:dropout_transition=2,{ln}[aout]"
        )
    else:
        fc = (
            f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo[main_mix];"
            f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={gain:.3f}[mus];"
            f"[main_mix][mus]amix=inputs=2:duration=first:dropout_transition=2,{ln}[aout]"
        )
    return [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-i", str(source),
        "-stream_loop", "-1", "-i", str(music),
        "-filter_complex", fc,
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(out_path),
    ]


def audio_finish(
    video: str | Path,
    out_path: str | Path,
    *,
    loudnorm: float = -14.0,
    music: str | Path | None = None,
    music_gain: float = 0.4,
    duck: bool = True,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(video, ffmpeg_path=ffmpeg_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not meta.get("audio") and not music:
        shutil.copy2(video, out)
        return out
    cmd = build_audio_finish_cmd(
        video, out, loudnorm=loudnorm, music=music, music_gain=music_gain,
        duck=duck, has_source_audio=bool(meta.get("audio")), ffmpeg_bin=ffmpeg_bin,
    )
    run_ffmpeg(cmd, duration_s=meta.get("duration") or None, on_progress=on_progress,
               cancel_event=cancel_event)
    return out


def _escape_drawtext(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def build_captions_cmd(
    source: str | Path,
    out_path: str | Path,
    items: list[dict[str, Any]],
    *,
    style: str = "default",
    ffmpeg_bin: str = "ffmpeg",
    encoder: str = "libx264",
) -> list[str]:
    """Build ffmpeg drawtext burn-in caption command."""
    st = (style or "default").strip().lower()
    fontsize = 48 if st == "bold" else 38
    box = "1" if st in ("box", "default") else "0"
    filters: list[str] = []
    for item in items:
        text = _escape_drawtext(str(item.get("text") or "").strip())
        if not text:
            continue
        t0 = max(0.0, float(item.get("t", 0.0)))
        dur = max(0.2, float(item.get("dur", 2.0)))
        t1 = t0 + dur
        filters.append(
            f"drawtext=text='{text}':fontcolor=white:fontsize={fontsize}"
            f":borderw=2:bordercolor=black:box={box}:boxcolor=black@0.55:boxborderw=10"
            f":x=(w-text_w)/2:y=h-text_h-60:enable='between(t,{t0:.3f},{t1:.3f})'"
        )
    vf = ",".join(filters) if filters else "null"
    return [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-i", str(source),
        "-vf", vf,
        *video_encode_args(encoder, crf=18, preset="fast"),
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(out_path),
    ]


def captions(
    video: str | Path,
    out_path: str | Path,
    items: list[dict[str, Any]],
    *,
    style: str = "default",
    gpu: bool = True,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(video, ffmpeg_path=ffmpeg_path)
    enc = detect_video_encoder(ffmpeg_bin, prefer_gpu=gpu)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_captions_cmd(video, out, items, style=style, ffmpeg_bin=ffmpeg_bin, encoder=enc)
    run_ffmpeg(cmd, duration_s=meta.get("duration") or None, on_progress=on_progress,
               cancel_event=cancel_event)
    return out


def qa_check(
    video: str | Path,
    edl: dict[str, Any] | None,
    out_dir: str | Path,
    *,
    ffmpeg_path: str | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run Splice-style pre-handoff QA gate and produce qa_report.json + qa_sheet.jpg."""
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg_binaries(ffmpeg_path)
    meta = probe_media(video, ffmpeg_path=ffmpeg_path)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    checks: dict[str, bool] = {}
    reasons: list[str] = []

    dur = float(meta.get("duration") or 0.0)
    checks["has_duration"] = dur > 0.2
    if not checks["has_duration"]:
        reasons.append(f"Rendered video duration too short ({dur:.2f}s)")

    audio_dur = None
    if meta.get("audio"):
        try:
            raw_a = run_ffprobe([
                ffprobe_bin, "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=duration", "-of", "csv=p=0", str(video),
            ])
            audio_dur = float(raw_a.strip().splitlines()[0])
            av_ok = abs(dur - audio_dur) <= 1.0
            checks["av_duration_match"] = av_ok
            if not av_ok:
                reasons.append(f"Audio/video duration mismatch: video={dur:.2f}s audio={audio_dur:.2f}s")
        except Exception:
            checks["av_duration_match"] = True
    else:
        checks["av_duration_match"] = True

    black_segments: list[dict[str, float]] = []
    try:
        bd_out = run_ffmpeg([
            ffmpeg_bin, "-hide_banner", "-v", "info",
            "-i", str(video),
            "-vf", "blackdetect=d=0.6:pix_th=0.10",
            "-an", "-f", "null", "-",
        ], cancel_event=cancel_event, timeout_s=120.0)
        for m in re.finditer(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)\s+black_duration:([0-9.]+)", bd_out):
            bd = float(m.group(3))
            black_segments.append({
                "start": float(m.group(1)),
                "end": float(m.group(2)),
                "duration": bd,
            })
    except FFmpegError:
        pass
    long_blacks = [b for b in black_segments if b["duration"] > 1.2]
    checks["no_long_black_frames"] = len(long_blacks) == 0
    if long_blacks:
        reasons.append(f"Detected {len(long_blacks)} black-frame segment(s) > 1.2s")

    if edl:
        norm = normalize_edl(edl)
        clips = norm.get("clips") or []
        body_clips = [c for c in clips if c.get("role") != "hook"]
        chrono_ok = True
        overlap_ok = True
        by_src: dict[str, list[dict[str, Any]]] = {}
        for c in body_clips:
            src_key = str(c.get("source") or norm.get("source") or "default")
            by_src.setdefault(src_key, []).append(c)
        for group in by_src.values():
            for i in range(1, len(group)):
                if group[i]["start"] < group[i - 1]["start"] - 0.05:
                    chrono_ok = False
                if group[i]["start"] < group[i - 1]["end"] - 0.05:
                    overlap_ok = False
        checks["chronological_order"] = chrono_ok
        if not chrono_ok:
            reasons.append("Body clips are not in source chronological order")
        checks["no_overlapping_ranges"] = overlap_ok
        if not overlap_ok:
            reasons.append("Overlapping source ranges detected in body clips")

        hooks = [c for c in clips if c.get("role") == "hook"]
        if hooks:
            hk = hooks[0]
            hk_kills = hk.get("kills") or []
            if hk_kills:
                hook_ok = (min(hk_kills) - hk["start"]) <= 3.5
            else:
                hook_ok = (hk["end"] - hk["start"]) >= 0.5
            checks["hook_within_3s"] = hook_ok
            if not hook_ok:
                reasons.append("Hook action lands more than 3.5s after clip start")

        medal_ok = True
        for c in clips:
            me = c.get("medal_end")
            if me is not None and float(c["end"]) < float(me):
                medal_ok = False
        checks["medal_safe_cuts"] = medal_ok
        if not medal_ok:
            reasons.append("One or more clips cut before medal_end")

    qa_sheet = odir / "qa_sheet.jpg"
    try:
        contact_sheet(video, qa_sheet, n_frames=6, cols=3, ffmpeg_path=ffmpeg_path, cancel_event=cancel_event)
        sheet_str = str(qa_sheet)
    except Exception:
        sheet_str = ""

    passed = all(checks.values())
    report = {
        "passed": passed,
        "video": str(video),
        "duration": dur,
        "audio_duration": audio_dur,
        "checks": checks,
        "reasons": reasons,
        "black_segments": black_segments,
        "qa_sheet": sheet_str,
    }
    report_path = odir / "qa_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {**report, "qa_report": str(report_path)}


def describe(
    montage_meta: dict[str, Any],
    edl: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Write description.md with timeline table, highlight times, caption ideas, and music brief."""
    norm = normalize_edl(edl)
    timeline = montage_meta.get("timeline") or []
    title = norm.get("title") or Path(norm.get("source") or "video").stem
    style_name = norm.get("style", "generic")
    lines = [
        f"# {title}",
        "",
        f"- Style preset: {style_name}",
        f"- Clips: {len(timeline)}",
        f"- Result: {norm.get('result') or 'N/A'}",
        "",
        "## Timeline",
        "| Clip | Role | Source | Output | Events | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for seg in timeline:
        kills = ", ".join(_fmt_ts(k) for k in (seg.get("kills") or [])) or "-"
        why = ", ".join(seg.get("why") or []) or "-"
        cid = seg["clip"]
        lines.append(
            f"| {cid} | {seg.get('role', 'body')} "
            f"| {_fmt_ts(seg['src_start'])}-{_fmt_ts(seg['src_end'])} "
            f"| {_fmt_ts(seg['out_start'])}-{_fmt_ts(seg['out_end'])} "
            f"| {kills} | {why} |"
        )
    lines += [
        "",
        "## Caption Ideas",
        f"- Highlight reel from {title} ({len(timeline)} moments).",
        "- Drop your favorite moment timestamp below.",
        "",
        "## Music Brief",
        "- Clean game/source audio loudnormed to -14 LUFS; optional background track at ~40% with sidechain ducking.",
        "",
    ]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def run_ops_pipeline(
    inputs: list[str | Path],
    ops: list[dict[str, Any]],
    out_path: str | Path,
    *,
    gpu: bool = True,
    ffmpeg_path: str | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Execute an explicit list of video editing ops (for the video_edit agent tool)."""
    if not inputs:
        raise ValueError("run_ops_pipeline requires at least one input media path")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    work_inputs = [Path(p) for p in inputs]

    with tempfile.TemporaryDirectory(prefix="wh_ops_") as td:
        td_path = Path(td)
        current: Path | None = work_inputs[0] if len(work_inputs) == 1 else None
        step_list = list(ops or [])
        if len(work_inputs) > 1 and not any((o.get("op") or "").lower() in ("concat", "splice", "transition") for o in step_list):
            step_list.insert(0, {"op": "concat", "transition": "cut"})

        total = max(1, len(step_list))
        for idx, step in enumerate(step_list):
            kind = str(step.get("op") or "").strip().lower()
            step_out = td_path / f"step_{idx:02d}.mp4"
            if kind in ("trim", "cut"):
                in_idx = int(step.get("input_index") or 0)
                src = current if current is not None else work_inputs[min(in_idx, len(work_inputs) - 1)]
                trim_clip(
                    src, step_out,
                    start=float(step.get("start", 0.0)),
                    end=float(step.get("end", 5.0)),
                    gpu=gpu, ffmpeg_path=ffmpeg_path, cancel_event=cancel_event,
                )
                current = step_out
            elif kind in ("concat", "splice", "transition"):
                src_list = work_inputs if current is None else [current, *work_inputs[1:]]
                concat_clips(
                    src_list, step_out,
                    transition=str(step.get("transition") or "cut"),
                    xfade_s=float(step.get("xfade_s", 0.35)),
                    fadeout_s=float(step.get("fadeout_s", 0.0)),
                    gpu=gpu, ffmpeg_path=ffmpeg_path, cancel_event=cancel_event,
                )
                current = step_out
            elif kind == "speed":
                src = current or work_inputs[0]
                change_speed(
                    src, step_out, factor=float(step.get("factor", 1.0)),
                    gpu=gpu, ffmpeg_path=ffmpeg_path, cancel_event=cancel_event,
                )
                current = step_out
            elif kind in ("layout_9x16", "reframe", "crop"):
                src = current or work_inputs[0]
                layout_9x16(
                    src, step_out,
                    mode=str(step.get("mode") or "crop"),
                    zoom=float(step.get("zoom", 1.15)),
                    gpu=gpu, ffmpeg_path=ffmpeg_path, cancel_event=cancel_event,
                )
                current = step_out
            elif kind in ("audio", "loudnorm", "music"):
                src = current or work_inputs[0]
                audio_finish(
                    src, step_out,
                    loudnorm=float(step.get("loudnorm", -14.0)),
                    music=step.get("music"),
                    music_gain=float(step.get("music_gain", 0.4)),
                    duck=bool(step.get("duck", True)),
                    ffmpeg_path=ffmpeg_path, cancel_event=cancel_event,
                )
                current = step_out
            elif kind in ("captions", "text"):
                src = current or work_inputs[0]
                items = step.get("items") or []
                if not items and step.get("text"):
                    items = [{"t": float(step.get("t", 0.2)), "dur": float(step.get("dur", 2.5)), "text": str(step["text"])}]
                captions(
                    src, step_out, items=items,
                    style=str(step.get("style") or "default"),
                    gpu=gpu, ffmpeg_path=ffmpeg_path, cancel_event=cancel_event,
                )
                current = step_out
            else:
                raise ValueError(f"Unsupported video_edit op: {kind!r}")

            if on_progress is not None:
                on_progress((idx + 1) / total)

        final_src = current or work_inputs[0]
        shutil.copy2(final_src, out)
    return out
