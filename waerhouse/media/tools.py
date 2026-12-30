"""Waerhouse agent tools for local video editing, EDL planning, and media library management.

Registered into waerhouse.tools.registry via register_media_tools().
Gated on agent permission (context['allow_video_edit']) and waerhouse.features.media_editor_enabled().
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

from waerhouse.features import media_editor_enabled
from waerhouse.media.jobs import MediaJob, MediaJobRunner
from waerhouse.media.library import MediaLibrary
from waerhouse.media.ops import contact_sheet, detect_events, probe_media, qa_check
from waerhouse.media.planner import plan_edit
from waerhouse.tools.registry import Tool, ToolResult, register

MEDIA_EDITOR_TOOLS: tuple[str, ...] = (
    "media_list",
    "media_probe",
    "video_edit",
    "video_auto_edit",
    "media_job_status",
    "video_contact_sheet",
    "video_plan_edit",
    "video_qa_check",
)

_SINGLETON_LOCK = threading.Lock()
_LIBRARIES: dict[str, MediaLibrary] = {}
_RUNNERS: dict[str, MediaJobRunner] = {}


def get_media_services(data_dir: str | Path, *, ffmpeg_path: str | None = None) -> tuple[MediaLibrary, MediaJobRunner]:
    """Return the shared MediaLibrary and MediaJobRunner for a Waerhouse data_dir."""
    root = str((Path(data_dir) / "media_library").resolve())
    with _SINGLETON_LOCK:
        lib = _LIBRARIES.get(root)
        if lib is None:
            lib = MediaLibrary(root, ffmpeg_path=ffmpeg_path)
            _LIBRARIES[root] = lib
        elif ffmpeg_path and lib.ffmpeg_path != ffmpeg_path:
            lib.ffmpeg_path = ffmpeg_path
        runner = _RUNNERS.get(root)
        if runner is None:
            runner = MediaJobRunner(lib, max_workers=2, ffmpeg_path=ffmpeg_path)
            _RUNNERS[root] = runner
        return lib, runner


def _check_access(context: dict, tool_name: str) -> ToolResult | None:
    settings = context.get("settings")
    if not media_editor_enabled(settings):
        return ToolResult(
            text="Video editing tools are disabled in this build.",
            name=tool_name, declined=True, status="not_allowed",
            notice="video editing is disabled",
        )
    if not context.get("allow_video_edit"):
        return ToolResult(
            text="Video editing is not enabled for this agent.",
            name=tool_name, declined=True, status="not_allowed",
            notice="this agent does not have video editing permission",
        )
    return None


def _services_from_context(context: dict) -> tuple[MediaLibrary, MediaJobRunner]:
    if context.get("media_library") is not None and context.get("media_runner") is not None:
        return context["media_library"], context["media_runner"]
    store = context.get("store")
    settings = context.get("settings") or (store.settings() if store is not None else {})
    ffmpeg_path = str(settings.get("media_ffmpeg_path") or "").strip() or None
    data_dir = context.get("data_dir") or (getattr(store, "root", None) if store is not None else None) or Path.cwd()
    return get_media_services(data_dir, ffmpeg_path=ffmpeg_path)


def _resolve_media_path(ref: str, context: dict, lib: MediaLibrary) -> Path:
    """Resolve a library media_id, filename, or room attachment media_id to a local file path."""
    key = str(ref or "").strip()
    if not key:
        raise ValueError("media reference is empty")
    item = lib.get_item(key)
    if item is not None:
        return Path(item["path"])
    # Check room attachments via store
    store = context.get("store")
    if store is not None and hasattr(store, "read_media"):
        try:
            raw, mime = store.read_media(key)
            ext = ".mp4" if "mp4" in mime else (".webm" if "webm" in mime else (".jpg" if "jpeg" in mime else ".bin"))
            imported = lib.save_bytes(raw, f"room_{key}{ext}", source_room_id=str(context.get("room_id") or ""))
            return Path(imported["path"])
        except Exception:
            pass
    # Allow explicit path ONLY if it resides inside the library root
    cand = Path(key)
    if cand.is_file():
        resolved = cand.resolve()
        if lib.root in resolved.parents:
            return resolved
    raise FileNotFoundError(f"Media item not found in library or room attachments: {key}")


def _post_render_to_room(job: MediaJob, context: dict) -> None:
    """Post a completed render back into the originating room if a callback or store is available."""
    post_cb = context.get("post_media_to_room")
    if callable(post_cb):
        try:
            post_cb(job)
            return
        except Exception:
            pass
    store = context.get("store")
    room_id = str(job.room_id or context.get("room_id") or "")
    if store is None or not room_id or not job.output_path:
        return
    out_file = Path(job.output_path)
    if not out_file.is_file():
        return
    try:
        if hasattr(store, "save_media") and hasattr(store, "add_message"):
            media_id = store.save_media(out_file.read_bytes(), "video/mp4", name=out_file.name)
            store.add_message(
                room_id,
                role="assistant",
                content=f"Finished video render: {out_file.name} (library id: {job.output_media_id})",
                media=[{"id": media_id, "mime": "video/mp4", "name": out_file.name}],
            )
    except Exception:
        pass


def tool_media_list(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "media_list")
    if denied:
        return denied
    lib, _ = _services_from_context(context)
    kind = str((arguments or {}).get("kind") or "all").strip().lower()
    items = lib.list_items(kind=kind)
    room_attachments: list[dict[str, Any]] = []
    store = context.get("store")
    room_id = str(context.get("room_id") or "")
    if store is not None and room_id and hasattr(store, "room_media"):
        try:
            room_attachments = list(store.room_media(room_id))
        except Exception:
            room_attachments = []
    payload = {
        "library": [
            {
                "id": it["id"], "name": it["name"], "kind": it["kind"],
                "duration": it.get("duration", 0.0), "width": it.get("width", 0),
                "height": it.get("height", 0), "size_bytes": it.get("size_bytes", 0),
                "qa_passed": it.get("qa_passed"),
            }
            for it in items
        ],
        "room_attachments": room_attachments[:30],
    }
    return ToolResult(text=json.dumps(payload, indent=2), ran=True, name="media_list", status="ok")


def tool_media_probe(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "media_probe")
    if denied:
        return denied
    lib, _ = _services_from_context(context)
    media_id = str((arguments or {}).get("media_id") or (arguments or {}).get("path") or "").strip()
    path = _resolve_media_path(media_id, context, lib)
    info = probe_media(path, ffmpeg_path=lib.ffmpeg_path)
    return ToolResult(text=json.dumps(info, indent=2), ran=True, name="media_probe", status="ok")


def tool_video_contact_sheet(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "video_contact_sheet")
    if denied:
        return denied
    lib, _ = _services_from_context(context)
    args = arguments or {}
    media_id = str(args.get("media_id") or "").strip()
    src = _resolve_media_path(media_id, context, lib)
    out_file = lib.work_dir / f"sheet_{src.stem}.jpg"
    contact_sheet(
        src, out_file,
        times=args.get("times"),
        center=args.get("center"),
        n_frames=int(args.get("n_frames") or 9),
        step=float(args.get("step") or 0.5),
        ffmpeg_path=lib.ffmpeg_path,
    )
    rec = lib.import_file(out_file, name=f"{src.stem}_sheet.jpg", kind="sheet", source_room_id=str(context.get("room_id") or ""), copy=False)
    return ToolResult(text=json.dumps({"sheet_media_id": rec["id"], "name": rec["name"], "path": rec["path"]}, indent=2),
                      ran=True, name="video_contact_sheet", status="ok")


def tool_video_plan_edit(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "video_plan_edit")
    if denied:
        return denied
    lib, _ = _services_from_context(context)
    args = arguments or {}
    media_id = str(args.get("media_id") or "").strip()
    src = _resolve_media_path(media_id, context, lib)
    meta = probe_media(src, ffmpeg_path=lib.ffmpeg_path)
    style = str(args.get("style") or "generic")
    events = detect_events(src, game=style, modes=("audio", "flash"), ffmpeg_path=lib.ffmpeg_path)
    edl = plan_edit(
        src, events,
        duration_s=float(meta.get("duration") or 5.0),
        style=style,
        target_len=float(args.get("target_len") or 60.0),
        result_onset=args.get("result_onset"),
        result=args.get("result"),
        title=str(args.get("title") or src.stem),
    )
    edl["status"] = "pending_approval" if bool(args.get("require_approval")) else "draft"
    saved = lib.save_edl(edl)
    return ToolResult(text=json.dumps(saved, indent=2), ran=True, name="video_plan_edit", status="ok")


def tool_video_edit(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "video_edit")
    if denied:
        return denied
    lib, runner = _services_from_context(context)
    args = arguments or {}
    raw_inputs = args.get("inputs") or ([args["media_id"]] if args.get("media_id") else [])
    if not isinstance(raw_inputs, list) or not raw_inputs:
        return ToolResult(text="video_edit requires a non-empty 'inputs' list of media_ids.", name="video_edit", status="error")
    paths = [_resolve_media_path(str(x), context, lib) for x in raw_inputs]
    ops = args.get("ops") or []
    if not isinstance(ops, list) or not ops:
        return ToolResult(text="video_edit requires a non-empty 'ops' list.", name="video_edit", status="error")
    output_name = str(args.get("output_name") or "edited.mp4")
    job = runner.submit_video_edit(
        paths, ops,
        output_name=output_name,
        gpu=bool(args.get("gpu", True)),
        room_id=str(context.get("room_id") or ""),
        on_done=lambda j: _post_render_to_room(j, context),
    )
    return ToolResult(
        text=json.dumps({"job_id": job.job_id, "status": job.status, "title": job.title}, indent=2),
        ran=True, name="video_edit", status="ok",
    )


def tool_video_auto_edit(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "video_auto_edit")
    if denied:
        return denied
    lib, runner = _services_from_context(context)
    args = arguments or {}
    raw_inputs = args.get("clips") or args.get("inputs") or ([args["media_id"]] if args.get("media_id") else [])
    if not isinstance(raw_inputs, list) or not raw_inputs:
        return ToolResult(text="video_auto_edit requires 'clips' (list of media_ids).", name="video_auto_edit", status="error")
    paths = [_resolve_media_path(str(x), context, lib) for x in raw_inputs]
    music_path = _resolve_media_path(str(args["music_id"]), context, lib) if args.get("music_id") else None
    job = runner.submit_auto_edit(
        paths,
        title=str(args.get("title") or "auto_edit"),
        style=str(args.get("style") or "generic"),
        target_len=float(args.get("target_len") or 60.0),
        formats=args.get("formats") or ["16x9"],
        transition=str(args.get("transition") or "auto"),
        loudnorm=float(args.get("loudnorm", -14.0)),
        music=music_path,
        music_gain=float(args.get("music_gain", 0.4)),
        duck=bool(args.get("duck", True)),
        require_approval=bool(args.get("require_approval", False)),
        gpu=bool(args.get("gpu", True)),
        room_id=str(context.get("room_id") or ""),
        on_done=lambda j: _post_render_to_room(j, context),
    )
    return ToolResult(
        text=json.dumps({
            "job_id": job.job_id,
            "status": job.status,
            "title": job.title,
            "require_approval": bool(args.get("require_approval", False)),
        }, indent=2),
        ran=True, name="video_auto_edit", status="ok",
    )


def tool_media_job_status(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "media_job_status")
    if denied:
        return denied
    _, runner = _services_from_context(context)
    args = arguments or {}
    job_id = str(args.get("job_id") or "").strip()
    if job_id:
        if args.get("cancel"):
            ok = runner.cancel_job(job_id)
            return ToolResult(text=json.dumps({"job_id": job_id, "cancelled": ok}), ran=True, name="media_job_status", status="ok")
        job = runner.get_job(job_id)
        if job is None:
            return ToolResult(text=f"Unknown media job: {job_id}", name="media_job_status", status="error")
        return ToolResult(text=json.dumps(job, indent=2), ran=True, name="media_job_status", status="ok")
    return ToolResult(text=json.dumps({"jobs": runner.list_jobs()[:20]}, indent=2), ran=True, name="media_job_status", status="ok")


def tool_video_qa_check(context: dict, arguments: dict) -> ToolResult:
    denied = _check_access(context, "video_qa_check")
    if denied:
        return denied
    lib, _ = _services_from_context(context)
    args = arguments or {}
    src = _resolve_media_path(str(args.get("media_id") or ""), context, lib)
    edl = lib.get_edl(str(args["edl_id"])) if args.get("edl_id") else None
    report = qa_check(src, edl, lib.work_dir / f"qa_{src.stem}", ffmpeg_path=lib.ffmpeg_path)
    return ToolResult(text=json.dumps(report, indent=2), ran=True, name="video_qa_check", status="ok")


def register_media_tools() -> None:
    """Register all Waerhouse video-editing agent tools into waerhouse.tools.registry."""
    register(Tool(
        name="media_list",
        description="List videos, audio, renders, and contact sheets in the local Waerhouse Media Library and current room attachments.",
        handler=tool_media_list,
        parameters={
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["all", "clip", "render", "sheet", "audio", "image"], "description": "Optional filter by media kind."},
            },
        },
    ))
    register(Tool(
        name="media_probe",
        description="Inspect a media file (duration, resolution, fps, codecs, audio presence) using ffprobe.",
        handler=tool_media_probe,
        parameters={
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Media library ID, filename, or room attachment ID."},
            },
            "required": ["media_id"],
        },
    ))
    register(Tool(
        name="video_edit",
        description="Run an explicit list of video editing ops (trim/cut, concat/splice, transition, speed, layout_9x16, audio/loudnorm/music, captions/text) as a background job.",
        handler=tool_video_edit,
        parameters={
            "type": "object",
            "properties": {
                "inputs": {"type": "array", "items": {"type": "string"}, "description": "Input media IDs from media_list."},
                "ops": {"type": "array", "items": {"type": "object"}, "description": "Ordered list of editing operations, e.g. {op:'trim', start:0, end:5}, {op:'concat', transition:'auto'}, {op:'captions', items:[{t:0.5, dur:2, text:'Hi'}]}, {op:'audio', loudnorm:-14}."},
                "output_name": {"type": "string", "description": "Filename for the output render."},
                "gpu": {"type": "boolean", "description": "Prefer GPU encoder (h264_amf on Windows) when available."},
            },
            "required": ["inputs", "ops"],
        },
    ))
    register(Tool(
        name="video_auto_edit",
        description="Auto-edit raw clips into a finished montage: detect highlights, plan JSON EDL, optionally pause for UI EDL approval, cut with SHA verification, assemble with transitions, loudnorm, and QA check.",
        handler=tool_video_auto_edit,
        parameters={
            "type": "object",
            "properties": {
                "clips": {"type": "array", "items": {"type": "string"}, "description": "List of input clip media IDs."},
                "title": {"type": "string", "description": "Project/output title."},
                "style": {"type": "string", "enum": ["generic", "halo", "bf6", "comp"], "description": "Editing style preset."},
                "target_len": {"type": "number", "description": "Target output duration in seconds."},
                "formats": {"type": "array", "items": {"type": "string", "enum": ["16x9", "9x16"]}, "description": "Output aspect formats."},
                "transition": {"type": "string", "description": "Transition style: auto, cut, xfade, flash, fade, wipeleft, etc."},
                "loudnorm": {"type": "number", "description": "Target LUFS loudness (default -14)."},
                "music_id": {"type": "string", "description": "Optional background music media ID."},
                "music_gain": {"type": "number", "description": "Background music gain (default 0.4)."},
                "duck": {"type": "boolean", "description": "Sidechain duck music under main audio (default true)."},
                "require_approval": {"type": "boolean", "description": "Pause after planning EDL + contact sheet for user approval in Media tab."},
            },
            "required": ["clips"],
        },
    ))
    register(Tool(
        name="media_job_status",
        description="Check progress/status of a background video-editing job (or list recent jobs, or cancel a job).",
        handler=tool_media_job_status,
        parameters={
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Optional job ID; omit to list recent jobs."},
                "cancel": {"type": "boolean", "description": "Set true to cancel the specified job."},
            },
        },
    ))
    register(Tool(
        name="video_contact_sheet",
        description="Generate a timestamped contact sheet JPG from a video for visual review of cuts and highlights.",
        handler=tool_video_contact_sheet,
        parameters={
            "type": "object",
            "properties": {
                "media_id": {"type": "string"},
                "times": {"type": "array", "items": {"type": "number"}},
                "center": {"type": "number"},
                "n_frames": {"type": "integer"},
                "step": {"type": "number"},
            },
            "required": ["media_id"],
        },
    ))
    register(Tool(
        name="video_plan_edit",
        description="Detect events in a clip and generate a JSON EDL saved to the library for review or approval.",
        handler=tool_video_plan_edit,
        parameters={
            "type": "object",
            "properties": {
                "media_id": {"type": "string"},
                "style": {"type": "string", "enum": ["generic", "halo", "bf6", "comp"]},
                "target_len": {"type": "number"},
                "result_onset": {"type": "number"},
                "result": {"type": "string"},
                "title": {"type": "string"},
                "require_approval": {"type": "boolean"},
            },
            "required": ["media_id"],
        },
    ))
    register(Tool(
        name="video_qa_check",
        description="Run the pre-handoff QA check (duration, A/V sync, black frames, EDL rules, qa_sheet.jpg) on a rendered video.",
        handler=tool_video_qa_check,
        parameters={
            "type": "object",
            "properties": {
                "media_id": {"type": "string"},
                "edl_id": {"type": "string"},
            },
            "required": ["media_id"],
        },
    ))
