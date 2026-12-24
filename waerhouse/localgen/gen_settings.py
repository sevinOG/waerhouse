"""Per-agent generation settings.

Each agent has its own image model, video model, resolution and quality knobs (the agent window). The app-wide
items stay in Settings: the age gate, the safety rules and checkers, the models folder, GPU safe mode, CPU offload,
attention slicing and idle unload. The engine reads one settings dict, so the generating agent's values are laid over
the app-wide ones for the length of its generation (`bind_gen`), and are sent to the worker process with the job.
"""

from __future__ import annotations

import contextlib
import contextvars

# Every key an agent owns. Same names as the settings the engine already reads.
GEN_KEYS = (
    "local_image_preset", "local_image_repo", "local_video_preset", "local_video_repo",
    "local_wan_quality", "local_video_steps", "local_video_guidance", "local_video_flow_shift", "local_video_frames",
    "local_video_expand",
    "local_wan22_steps", "local_wan22_guidance", "local_wan22_flow_shift", "local_wan22_frames", "local_wan22_resolution",
    "local_chroma_steps", "local_chroma_guidance", "local_chroma_size",
    "local_zimage_steps", "local_zimage_guidance", "local_zimage_size",
    "local_video_max_seconds", "local_video_interpolate", "local_video_chain_strength", "local_edit_strength",
    "local_audio_model", "local_music_model", "local_voice_model", "local_voice", "local_lipsync_model",
)

# What a new agent starts with: Chroma (the engine uses whichever image model is installed when it isn't there),
# Wan 2.2 5B at 832x480, and the models' own recommended quality values.
GEN_DEFAULTS = {
    "local_image_preset": "chroma1-hd", "local_image_repo": "",
    "local_video_preset": "wan-2.2-ti2v-5b", "local_video_repo": "",
    "local_wan_quality": True, "local_video_steps": 30, "local_video_guidance": 5.0, "local_video_flow_shift": 3.0,
    "local_video_frames": 33, "local_video_expand": True,
    "local_wan22_steps": 50, "local_wan22_guidance": 5.0, "local_wan22_flow_shift": 3.0, "local_wan22_frames": 121,
    "local_wan22_resolution": "480p",
    "local_chroma_steps": 40, "local_chroma_guidance": 3.0, "local_chroma_size": 1024,
    "local_zimage_steps": 9, "local_zimage_guidance": 0.0, "local_zimage_size": 1024,
    "local_video_max_seconds": 20, "local_video_interpolate": False, "local_video_chain_strength": 0.88,
    "local_edit_strength": 0.5,  # how far an edit of an earlier picture may depart from it (lower = closer)
    "local_audio_model": "none",  # "none" or a local video-to-audio model id (private build only)
    "local_music_model": "none",  # "none" or "acestep": the model that makes music (only when asked)
    "local_voice_model": "none",  # "none" or "kokoro": the model that speaks lines (only when asked)
    "local_voice": "af_heart",  # which of its voices (a warm American female voice by default)
    "local_lipsync_model": "none",  # "none" or "latentsync": the model that matches a face's lips to a voice (only when asked)
}

GEN_VERSION = 1  # agents saved with their own generation settings


def normalize_gen(raw: dict | None) -> dict:
    """A complete, valid set of an agent's generation settings (missing keys take the new-agent defaults)."""
    from waerhouse.localgen.longvideo import normalize_long_settings
    from waerhouse.localgen.models import normalize_image_quality, normalize_video_quality

    merged = dict(GEN_DEFAULTS)
    for key in GEN_KEYS:
        if raw and key in raw and raw[key] is not None:
            merged[key] = raw[key]
    merged.update(normalize_video_quality(merged))
    merged.update(normalize_image_quality(merged))
    merged.update(normalize_long_settings(merged))
    from waerhouse.edit_intent import clamp_strength

    merged["local_edit_strength"] = clamp_strength(merged.get("local_edit_strength"))
    for key in ("local_image_preset", "local_video_preset"):
        merged[key] = str(merged.get(key) or GEN_DEFAULTS[key])
    for key in ("local_image_repo", "local_video_repo"):
        merged[key] = str(merged.get(key) or "").strip()
    for key in ("local_wan_quality", "local_video_expand", "local_video_interpolate"):
        merged[key] = bool(merged.get(key))
    from waerhouse.localgen.models import AUDIO_NONE, AUDIO_PRESETS, MUSIC_NONE, MUSIC_PRESETS

    audio = str(merged.get("local_audio_model") or AUDIO_NONE).strip().lower()
    merged["local_audio_model"] = audio if audio in AUDIO_PRESETS else AUDIO_NONE
    music = str(merged.get("local_music_model") or MUSIC_NONE).strip().lower()
    merged["local_music_model"] = music if music in MUSIC_PRESETS else MUSIC_NONE
    from waerhouse.localgen.models import VOICE_NONE, VOICE_PRESETS
    from waerhouse.localgen.voice_pipeline import clean_voice

    voice_model = str(merged.get("local_voice_model") or VOICE_NONE).strip().lower()
    merged["local_voice_model"] = voice_model if voice_model in VOICE_PRESETS else VOICE_NONE
    merged["local_voice"] = clean_voice(str(merged.get("local_voice") or ""))
    from waerhouse.localgen.models import LIPSYNC_NONE, LIPSYNC_PRESETS

    lipsync = str(merged.get("local_lipsync_model") or LIPSYNC_NONE).strip().lower()
    merged["local_lipsync_model"] = lipsync if lipsync in LIPSYNC_PRESETS else LIPSYNC_NONE
    return {key: merged[key] for key in GEN_KEYS}


def pick_global(settings: dict | None) -> dict:
    """The generation values the app-wide settings hold right now (what each existing agent keeps on migration)."""
    return normalize_gen({key: (settings or {}).get(key) for key in GEN_KEYS})


AUDIO_MODEL_KEYS = ("local_audio_model", "local_music_model", "local_voice_model", "local_lipsync_model")


def with_audio_defaults(gen: dict) -> dict:
    """An agent with the Audio tools box on but every audio model left at "none" (the default of a new agent) gets the
    downloaded models: ticking the box means it should have audio. Before this, such an agent was offered no audio tool
    at all (live: Atomic Inkling said it had no audio/music tools). A model that isn't downloaded stays "none"; any
    model the user did pick is kept as it is."""
    out = dict(gen or {})
    if any(str(out.get(key) or "none").lower() != "none" for key in AUDIO_MODEL_KEYS):
        return out
    try:
        from waerhouse.localgen import models as m

        for key, presets, default in (("local_audio_model", m.AUDIO_PRESETS, m.DEFAULT_AUDIO),
                                      ("local_music_model", m.MUSIC_PRESETS, m.DEFAULT_MUSIC),
                                      ("local_voice_model", m.VOICE_PRESETS, m.DEFAULT_VOICE_MODEL),
                                      ("local_lipsync_model", m.LIPSYNC_PRESETS, m.DEFAULT_LIPSYNC)):
            preset = presets.get(default)
            if preset is not None and m.preset_ready(preset):
                out[key] = default
    except Exception:
        return dict(gen or {})
    return out


def agent_gen(row: dict | None) -> dict:
    """The generation settings of one agent record."""
    gen = normalize_gen((row or {}).get("gen"))
    return with_audio_defaults(gen) if (row or {}).get("tool_audio") else gen


def effective_settings(settings: dict | None, row: dict | None) -> dict:
    """The app-wide settings with the agent's own generation settings laid over them."""
    return {**(settings or {}), **agent_gen(row)}


GEN_OVERLAY: contextvars.ContextVar[dict | None] = contextvars.ContextVar("waerhouse_gen_overlay", default=None)
WORKER_GEN: dict = {}  # set by the worker process from the job request


def current_gen() -> dict:
    """The generation settings in force for this generation ({} = the app-wide ones)."""
    return dict(GEN_OVERLAY.get() or WORKER_GEN or {})


@contextlib.contextmanager
def bind_gen(gen: dict | None):
    """Generate with this agent's settings (only the generation keys are taken)."""
    token = GEN_OVERLAY.set({k: v for k, v in (gen or {}).items() if k in GEN_KEYS} or None)
    try:
        yield
    finally:
        GEN_OVERLAY.reset(token)
