"""Make music, inside the worker process (see worker.py: kind "music").

The caption and optional lyrics go to ACE-Step; the track is written as a WAV and then either muxed onto the clip in the
job folder (`source`, the result is as long as the picture; sound already on the clip is kept under/over it) or wrapped in a plain card so it plays as a clip. No network:
the models come from the folders the Download button filled.
"""

from __future__ import annotations

import os
import sys

from waerhouse.localgen import audio_video as av
from waerhouse.localgen import music_pipeline as mp

PART_PREFIX = "WAERHOUSE-PART "


def run_music(request: dict, runner_factory=None) -> dict:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    out = str(request["out"])
    workdir = str(request.get("workdir") or os.path.dirname(out))
    source = str(request.get("source") or "")
    seconds = float(request.get("seconds") or 30)
    if source:
        info = av.probe(source)
        if not info["has_video"] or info["duration"] <= 0:
            raise av.AudioVideoError("that file has no readable video")
        seconds = float(info["duration"])  # the track is made to the clip's length (the model's floor aside)
    runner = (runner_factory or (lambda: mp.Runner(mp.files_for())))()
    sys.stdout.write(f"{PART_PREFIX}0/1\n")
    sys.stdout.flush()
    samples = runner.generate(str(request.get("prompt") or ""), str(request.get("lyrics") or ""), seconds=seconds,
                              seed=int(request.get("seed") or 42), steps=int(request.get("steps") or mp.TURBO_STEPS))
    if samples.size == 0:
        raise av.AudioVideoError("the music model made nothing")
    keep = int(seconds * mp.SAMPLE_RATE)
    samples = samples[:, :keep] if samples.ndim == 2 else samples[:keep]
    wav = os.path.join(workdir, "music.wav")
    av.write_wav(wav, samples, mp.SAMPLE_RATE)
    if source:
        av.mux(source, wav, out, kind="music")  # layered under the clip's own sound when it has some
    else:
        av.music_card(wav, out)
    sys.stdout.write(f"{PART_PREFIX}1/1\n")
    sys.stdout.flush()
    return {"ok": True, "mode": "music", "label": "ACE-Step", "reason": "", "note": ""}
