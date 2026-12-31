"""Add sound to one clip, inside the worker process (see worker.py: kind "audio").

Reads the clip file in the job folder, samples its frames with ffmpeg, runs the audio model window by window (8 s at
most each, the length it was trained on), joins the windows and layers the result onto the clip's own sound (kept, never replaced) in a new mp4 at `out`. No network:
the models come from the folders the Download button filled.
"""

from __future__ import annotations

import os
import sys

from waerhouse.localgen import audio_video as av
from waerhouse.localgen.v2a import pipeline as pl

PART_PREFIX = "WAERHOUSE-PART "


def _tell(done: int, total: int) -> None:
    sys.stdout.write(f"{PART_PREFIX}{done}/{total}\n")
    sys.stdout.flush()


def run_audio(request: dict, runner_factory=None) -> dict:
    """Make the new mp4 at request["out"]. Returns the worker's result dict (without the ok flag's error fields)."""
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"  # nothing is ever fetched from in here
    source, out = str(request["source"]), str(request["out"])
    workdir = str(request.get("workdir") or os.path.dirname(out))
    info = av.probe(source)
    total = float(info["duration"])
    if not info["has_video"] or total <= 0:
        raise av.AudioVideoError("that file has no readable video")
    if total > av.MAX_TOTAL_SECONDS:
        raise av.AudioVideoError(f"the clip is {total:.0f} s; sound can be added to clips up to "
                                 f"{av.MAX_TOTAL_SECONDS:.0f} s")
    windows = av.plan_windows(total, float(request.get("max_window") or 8.0))
    runner = (runner_factory or (lambda: pl.Runner(pl.files_for())))()
    try:
        runner.load()
        chunks = []
        for index, (start, length) in enumerate(windows, 1):
            clip = av.read_frames(source, start=start, duration=length, fps=pl.CLIP_FPS, size=pl.CLIP_SIZE, crop=False)
            sync = av.read_frames(source, start=start, duration=length, fps=pl.SYNC_FPS, size=pl.SYNC_SIZE, crop=True)
            chunks.append(runner.generate(
                clip, sync, str(request.get("prompt") or ""), duration=length, seed=int(request.get("seed") or 42) + index - 1,
                steps=int(request.get("steps") or 25), cfg=float(request.get("cfg") or 4.5),
            ))
            _tell(index, len(windows))
    finally:
        try:
            runner.close()
        except Exception:
            pass
    samples = av.join_chunks(chunks, pl.SAMPLE_RATE)
    if samples.size == 0:
        raise av.AudioVideoError("the audio model made no sound")
    wav = os.path.join(workdir, "sound.wav")
    av.write_wav(wav, samples, pl.SAMPLE_RATE)
    av.mux(source, wav, out, kind="sfx")  # mixed with the clip's own sound when it has some (kept, not replaced)
    return {"ok": True, "mode": "audio", "label": "MMAudio", "reason": "", "note": ""}
