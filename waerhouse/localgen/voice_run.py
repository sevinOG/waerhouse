"""Speak words, inside the worker process (see worker.py: kind "voice").

The text goes to Kokoro (CPU, onnxruntime); the voice is then either laid onto the clip in the job folder (`source`) at
`start` seconds, over the clip's own sound with that sound turned down while the voice speaks, or wrapped in a plain card
so it plays as a clip. No network: the model comes from the folder the Download button filled.
"""

from __future__ import annotations

import os
import sys

from waerhouse.localgen import audio_video as av
from waerhouse.localgen import voice_pipeline as vp

PART_PREFIX = "WAERHOUSE-PART "


def run_voice(request: dict, runner_factory=None) -> dict:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    out = str(request["out"])
    workdir = str(request.get("workdir") or os.path.dirname(out))
    source = str(request.get("source") or "")
    text = str(request.get("prompt") or "").strip()
    if not text:
        raise av.AudioVideoError("there are no words to speak")
    if source:
        info = av.probe(source)
        if not info["has_video"] or info["duration"] <= 0:
            raise av.AudioVideoError("that file has no readable video")
    runner = (runner_factory or (lambda: vp.Runner(vp.files_for())))()
    sys.stdout.write(f"{PART_PREFIX}0/1\n")
    sys.stdout.flush()
    try:
        samples = runner.say(text, str(request.get("voice") or vp.DEFAULT_VOICE), float(request.get("speed") or 1.0))
    finally:
        try:
            runner.close()
        except Exception:
            pass
    if samples.size == 0:
        raise av.AudioVideoError("the voice model made nothing (are there words to say?)")
    wav = os.path.join(workdir, "voice.wav")
    av.write_wav(wav, av.normalize_voice(samples), vp.SAMPLE_RATE)
    note = ""
    if source:
        placed = av.mix_voice(source, wav, out, start=float(request.get("start") or 0.0), duck=bool(request.get("duck", True)))
        if placed.get("cut"):
            note = f"the clip ends at {placed['clip']:.1f} s, so the last words are cut off"
    else:
        av.music_card(wav, out)
    sys.stdout.write(f"{PART_PREFIX}1/1\n")
    sys.stdout.flush()
    return {"ok": True, "mode": "voice", "label": "Kokoro", "reason": "", "note": note}
