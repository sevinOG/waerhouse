"""Transcribe a clip's sound track, inside the worker process (see worker.py: kind "listen").

Whisper small through transformers, read from the folder the Download button filled; nothing is fetched. The sound is
decoded to 16 kHz mono by ffmpeg. The result is JSON, [{"start", "end", "text"}], written to `out`.
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np

from waerhouse.localgen import audio_video as av

RATE = 16000
MAX_SECONDS = 600.0


def read_audio(path: str, limit: float = MAX_SECONDS) -> np.ndarray:
    """Mono float32 at 16 kHz."""
    proc = av._run(["-hide_banner", "-loglevel", "error", "-i", str(path), "-t", str(limit), "-vn", "-ac", "1",
                    "-ar", str(RATE), "-f", "f32le", "-"], timeout=120)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def segments_from(result: dict) -> list[dict]:
    out = []
    for chunk in (result or {}).get("chunks") or []:
        start, end = (chunk.get("timestamp") or (0.0, None))
        text = str(chunk.get("text") or "").strip()
        if text:
            out.append({"start": float(start or 0.0), "end": float(end if end is not None else (start or 0.0)),
                        "text": text})
    if not out and str((result or {}).get("text") or "").strip():
        out.append({"start": 0.0, "end": 0.0, "text": str(result["text"]).strip()})
    return out


def run_listen(request: dict, pipeline_factory=None) -> dict:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    samples = read_audio(str(request["source"]))
    if samples.size == 0:
        segments: list[dict] = []
    else:
        if pipeline_factory is None:
            def pipeline_factory():
                import torch
                from transformers import pipeline

                from waerhouse.localgen.models import DEFAULT_LISTEN, LISTEN_PRESETS, local_dir_for

                folder = local_dir_for(LISTEN_PRESETS[DEFAULT_LISTEN]["repo"])
                device = "cuda" if torch.cuda.is_available() else "cpu"
                return pipeline("automatic-speech-recognition", model=str(folder), device=device,
                                dtype=torch.float16 if device == "cuda" else torch.float32)
        asr = pipeline_factory()
        segments = segments_from(asr({"raw": samples, "sampling_rate": RATE}, return_timestamps=True,
                                     chunk_length_s=30))
    with open(str(request["out"]), "w", encoding="utf-8") as handle:
        json.dump(segments, handle)
    return {"ok": True, "mode": "listen", "label": "Whisper", "reason": "", "note": ""}
