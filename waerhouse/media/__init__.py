"""Local video-editing toolkit, EDL planner, media library, and job runner for Waerhouse.

Private-build feature: excluded from public exports via waerhouse.features.PUBLIC_EXPORT_DROP_FILES.
All processing is strictly local (ffmpeg/ffprobe + stdlib + PIL/numpy); nothing uploads media externally.
"""

from waerhouse.media.edl import (
    EDLClip,
    EDLDocument,
    load_edl,
    normalize_edl,
    save_edl,
    validate_edl,
)
from waerhouse.media.ffmpeg import (
    FFmpegError,
    detect_video_encoder,
    find_ffmpeg,
    find_ffprobe,
    resolve_ffmpeg_binaries,
)
from waerhouse.media.jobs import MediaJob, MediaJobRunner
from waerhouse.media.library import MediaLibrary
from waerhouse.media.ops import (
    SEGUE_STYLES,
    assemble,
    audio_finish,
    captions,
    change_speed,
    concat_clips,
    contact_sheet,
    cut_clips,
    describe,
    detect_events,
    layout_9x16,
    make_proxy,
    probe_media,
    qa_check,
    run_ops_pipeline,
    trim_clip,
)
from waerhouse.media.planner import STYLE_PRESETS, plan_edit

__all__ = [
    "EDLClip",
    "EDLDocument",
    "FFmpegError",
    "MediaJob",
    "MediaJobRunner",
    "MediaLibrary",
    "SEGUE_STYLES",
    "STYLE_PRESETS",
    "assemble",
    "audio_finish",
    "captions",
    "change_speed",
    "concat_clips",
    "contact_sheet",
    "cut_clips",
    "describe",
    "detect_events",
    "detect_video_encoder",
    "find_ffmpeg",
    "find_ffprobe",
    "layout_9x16",
    "load_edl",
    "make_proxy",
    "normalize_edl",
    "plan_edit",
    "probe_media",
    "qa_check",
    "resolve_ffmpeg_binaries",
    "run_ops_pipeline",
    "save_edl",
    "trim_clip",
    "validate_edl",
]
