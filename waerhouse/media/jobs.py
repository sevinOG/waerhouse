"""Rate-limited background media job runner (never blocks UI or server event loop)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from waerhouse.media.edl import normalize_edl
from waerhouse.media.ffmpeg import FFmpegError
from waerhouse.media.library import MediaLibrary
from waerhouse.media.ops import (
    assemble,
    audio_finish,
    contact_sheet,
    cut_clips,
    describe,
    detect_events,
    probe_media,
    qa_check,
    run_ops_pipeline,
)
from waerhouse.media.planner import STYLE_PRESETS, plan_edit


@dataclass
class MediaJob:
    job_id: str
    kind: str  # "video_edit" | "video_auto_edit" | "edl_render"
    title: str
    status: str = "queued"  # queued | running | awaiting_approval | completed | failed | cancelled
    progress: float = 0.0
    stage: str = "queued"
    message: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    output_media_id: str = ""
    output_path: str = ""
    edl_id: str = ""
    contact_sheet_id: str = ""
    qa_passed: bool | None = None
    qa_report: dict[str, Any] | None = None
    description_path: str = ""
    room_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MediaJobRunner:
    """Background worker pool with concurrency limit, cancellation, timeouts, and EDL approval flow."""

    def __init__(
        self,
        library: MediaLibrary,
        *,
        max_workers: int = 2,
        ffmpeg_path: str | None = None,
        timeout_s: float = 600.0,
        on_complete: Callable[[MediaJob], None] | None = None,
    ):
        self.library = library
        self.max_workers = max(1, min(4, int(max_workers)))
        self.ffmpeg_path = ffmpeg_path or library.ffmpeg_path
        self.timeout_s = float(timeout_s)
        self.on_complete = on_complete
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="wh_media")
        self._lock = threading.RLock()
        self._jobs: dict[str, MediaJob] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._pending_configs: dict[str, dict[str, Any]] = {}
        self._jobs_path = self.library.root / "jobs.json"
        self._load_jobs()

    def _load_jobs(self) -> None:
        if not self._jobs_path.is_file():
            return
        try:
            rows = json.loads(self._jobs_path.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("job_id"):
                        if row.get("status") in ("queued", "running"):
                            row["status"] = "failed"
                            row["error"] = "Interrupted by restart"
                        self._jobs[row["job_id"]] = MediaJob(**{
                            k: v for k, v in row.items() if k in MediaJob.__dataclass_fields__
                        })
        except Exception:
            pass

    def _save_jobs(self) -> None:
        try:
            with self._lock:
                rows = [j.to_dict() for j in sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)[:100]]
            tmp = self._jobs_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            tmp.replace(self._jobs_path)
        except Exception:
            pass

    def _update(self, job_id: str, **fields: Any) -> MediaJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            for k, v in fields.items():
                if hasattr(job, k):
                    setattr(job, k, v)
            job.updated_at = time.time()
        self._save_jobs()
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(str(job_id))
            return job.to_dict() if job else None

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(str(job_id))
            ev = self._cancels.get(str(job_id))
            if job is None:
                return False
            if ev is not None:
                ev.set()
            if job.status in ("queued", "running", "awaiting_approval"):
                job.status = "cancelled"
                job.stage = "cancelled"
                job.message = "Cancelled by user"
                job.updated_at = time.time()
                self._save_jobs()
                return True
            return False

    def submit_video_edit(
        self,
        inputs: list[str | Path],
        ops: list[dict[str, Any]],
        *,
        output_name: str = "edited.mp4",
        gpu: bool = True,
        room_id: str = "",
        on_done: Callable[[MediaJob], None] | None = None,
    ) -> MediaJob:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job = MediaJob(job_id=job_id, kind="video_edit", title=output_name, room_id=room_id)
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancels[job_id] = cancel_ev
        self._save_jobs()

        def _work() -> None:
            self._update(job_id, status="running", stage="editing", progress=0.05, message="Running edit pipeline")
            work_out = self.library.work_dir / f"{job_id}_{Path(output_name).name}"
            if work_out.suffix.lower() != ".mp4":
                work_out = work_out.with_suffix(".mp4")
            try:
                run_ops_pipeline(
                    inputs, ops, work_out,
                    gpu=gpu, ffmpeg_path=self.ffmpeg_path,
                    on_progress=lambda p: self._update(job_id, progress=round(0.05 + p * 0.85, 3)),
                    cancel_event=cancel_ev,
                )
                rec = self.library.import_file(work_out, name=work_out.name, kind="render", source_room_id=room_id, copy=False)
                done_job = self._update(
                    job_id,
                    status="completed",
                    stage="done",
                    progress=1.0,
                    message=f"Saved render {rec['name']}",
                    output_media_id=rec["id"],
                    output_path=rec["path"],
                )
                if done_job:
                    if on_done:
                        on_done(done_job)
                    if self.on_complete:
                        self.on_complete(done_job)
            except Exception as exc:
                status = "cancelled" if cancel_ev.is_set() else "failed"
                self._update(job_id, status=status, stage=status, error=str(exc), message=str(exc))

        self._pool.submit(_work)
        return job

    def submit_auto_edit(
        self,
        inputs: list[str | Path],
        *,
        title: str = "auto_edit",
        style: str = "generic",
        target_len: float = 60.0,
        formats: tuple[str, ...] | list[str] = ("16x9",),
        transition: str = "auto",
        loudnorm: float = -14.0,
        music: str | Path | None = None,
        music_gain: float = 0.4,
        duck: bool = True,
        require_approval: bool = False,
        gpu: bool = True,
        room_id: str = "",
        on_done: Callable[[MediaJob], None] | None = None,
    ) -> MediaJob:
        """Run the Splice-inspired auto-edit pipeline (optionally pausing at EDL approval)."""
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job = MediaJob(job_id=job_id, kind="video_auto_edit", title=title, room_id=room_id)
        cancel_ev = threading.Event()
        cfg = {
            "inputs": [str(p) for p in inputs],
            "title": title,
            "style": style,
            "target_len": float(target_len),
            "formats": list(formats),
            "transition": transition,
            "loudnorm": float(loudnorm),
            "music": str(music) if music else None,
            "music_gain": float(music_gain),
            "duck": bool(duck),
            "gpu": bool(gpu),
            "room_id": room_id,
            "on_done": on_done,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._cancels[job_id] = cancel_ev
            self._pending_configs[job_id] = cfg
        self._save_jobs()

        def _plan_and_maybe_render() -> None:
            work_dir = self.library.work_dir / job_id
            work_dir.mkdir(parents=True, exist_ok=True)
            try:
                src_paths = [Path(p) for p in cfg["inputs"]]
                if not src_paths:
                    raise ValueError("video_auto_edit requires at least one input clip")

                # Phase 1: probe + detect events across inputs + plan EDL
                self._update(job_id, status="running", stage="analyzing", progress=0.1, message="Probing & detecting events")
                all_clips: list[dict[str, Any]] = []
                clip_idx = 1
                first_sheet_path: Path | None = None
                for src in src_paths:
                    if cancel_ev.is_set():
                        raise FFmpegError("Cancelled")
                    meta = probe_media(src, ffmpeg_path=self.ffmpeg_path)
                    events = detect_events(
                        src, game=style, modes=("audio", "flash"),
                        out_json=work_dir / f"events_{src.stem}.json",
                        ffmpeg_path=self.ffmpeg_path, cancel_event=cancel_ev,
                    )
                    sub_budget = max(4.0, float(target_len) / max(1, len(src_paths)))
                    sub_edl = plan_edit(
                        src, events,
                        duration_s=float(meta.get("duration") or 5.0),
                        style=style,
                        target_len=sub_budget,
                        title=title,
                    )
                    for c in sub_edl["clips"]:
                        c_copy = dict(c)
                        c_copy["clip"] = f"clip_{clip_idx:02d}"
                        c_copy["source"] = str(src)
                        if len(src_paths) > 1 and clip_idx > 1 and c_copy.get("role") == "hook":
                            c_copy["role"] = "body"
                        all_clips.append(c_copy)
                        clip_idx += 1

                # Generate review contact sheet from first source
                self._update(job_id, stage="contact_sheet", progress=0.30, message="Generating contact sheet")
                sheet_out = work_dir / f"{job_id}_sheet.jpg"
                sample_times = sorted({round((c["start"] + c["end"]) * 0.5, 2) for c in all_clips[:9]})
                contact_sheet(
                    src_paths[0], sheet_out,
                    times=sample_times if len(src_paths) == 1 and sample_times else None,
                    n_frames=6, cols=3, ffmpeg_path=self.ffmpeg_path, cancel_event=cancel_ev,
                )
                sheet_rec = self.library.import_file(sheet_out, name=f"{title}_sheet.jpg", kind="sheet", source_room_id=room_id)
                first_sheet_path = Path(sheet_rec["path"])

                edl = normalize_edl({
                    "title": title,
                    "source": str(src_paths[0]),
                    "style": style,
                    "status": "pending_approval" if require_approval else "approved",
                    "contact_sheet": sheet_rec["id"],
                    "clips": all_clips,
                })
                saved_edl = self.library.save_edl(edl)
                self._update(
                    job_id,
                    edl_id=saved_edl["edl_id"],
                    contact_sheet_id=sheet_rec["id"],
                    progress=0.40,
                )

                if require_approval:
                    self._update(
                        job_id,
                        status="awaiting_approval",
                        stage="awaiting_approval",
                        message=f"EDL {saved_edl['edl_id']} ready for review ({len(all_clips)} clips)",
                    )
                    return

                self._render_from_edl(job_id, saved_edl, cfg, cancel_ev)
            except Exception as exc:
                status = "cancelled" if cancel_ev.is_set() else "failed"
                self._update(job_id, status=status, stage=status, error=str(exc), message=str(exc))

        self._pool.submit(_plan_and_maybe_render)
        return job

    def approve_and_render_edl(
        self,
        edl_id: str,
        *,
        clips: list[dict[str, Any]] | None = None,
        formats: list[str] | None = None,
        transition: str = "auto",
        gpu: bool = True,
        room_id: str = "",
    ) -> MediaJob:
        """Approve a pending EDL (optionally with edited clips) and render it in the background."""
        edl = self.library.update_edl_status(edl_id, "approved", clips=clips)
        if edl is None:
            raise FileNotFoundError(f"EDL not found: {edl_id}")

        # Reuse existing awaiting_approval job if present, otherwise create a new edl_render job
        existing_job_id: str | None = None
        cfg: dict[str, Any] | None = None
        with self._lock:
            for jid, j in self._jobs.items():
                if j.edl_id == edl_id and j.status == "awaiting_approval":
                    existing_job_id = jid
                    cfg = self._pending_configs.get(jid)
                    break

        if existing_job_id is None:
            existing_job_id = f"job_{uuid.uuid4().hex[:10]}"
            job = MediaJob(
                job_id=existing_job_id,
                kind="edl_render",
                title=edl.get("title") or edl_id,
                edl_id=edl_id,
                room_id=room_id,
            )
            cancel_ev = threading.Event()
            with self._lock:
                self._jobs[existing_job_id] = job
                self._cancels[existing_job_id] = cancel_ev
        else:
            job = self._jobs[existing_job_id]
            cancel_ev = self._cancels.get(existing_job_id) or threading.Event()
            self._cancels[existing_job_id] = cancel_ev

        render_cfg = dict(cfg or {})
        render_cfg.setdefault("title", edl.get("title") or edl_id)
        render_cfg.setdefault("style", edl.get("style") or "generic")
        render_cfg["formats"] = formats or render_cfg.get("formats") or ["16x9"]
        render_cfg["transition"] = transition or render_cfg.get("transition") or "auto"
        render_cfg.setdefault("loudnorm", -14.0)
        render_cfg.setdefault("music", None)
        render_cfg.setdefault("music_gain", 0.4)
        render_cfg.setdefault("duck", True)
        render_cfg["gpu"] = gpu
        render_cfg.setdefault("room_id", room_id)

        self._update(existing_job_id, status="running", stage="cutting", progress=0.45, message="Approved — rendering")

        def _work() -> None:
            try:
                self._render_from_edl(existing_job_id, edl, render_cfg, cancel_ev)
            except Exception as exc:
                status = "cancelled" if cancel_ev.is_set() else "failed"
                self._update(existing_job_id, status=status, stage=status, error=str(exc), message=str(exc))

        self._pool.submit(_work)
        return job

    def _render_from_edl(
        self,
        job_id: str,
        edl: dict[str, Any],
        cfg: dict[str, Any],
        cancel_ev: threading.Event,
    ) -> None:
        work_dir = self.library.work_dir / job_id
        clips_dir = work_dir / "clips"
        out_dir = work_dir / "out"
        clips_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        style = str(cfg.get("style") or edl.get("style") or "generic")
        preset = STYLE_PRESETS.get(style, STYLE_PRESETS["generic"])

        # Step 7: cut clips + SHA verify
        self._update(job_id, status="running", stage="cutting", progress=0.48, message="Cutting clips & verifying SHA256")
        cut_clips(
            edl.get("source"), edl, clips_dir,
            gpu=bool(cfg.get("gpu", True)),
            ffmpeg_path=self.ffmpeg_path,
            on_progress=lambda p: self._update(job_id, progress=round(0.48 + p * 0.17, 3)),
            cancel_event=cancel_ev,
        )

        # Step 8: assemble + transitions + optional 9x16
        self._update(job_id, stage="assembling", progress=0.66, message="Assembling montage & transitions")
        montage = assemble(
            edl, clips_dir, out_dir,
            transition=str(cfg.get("transition") or preset["transition"]),
            formats=cfg.get("formats") or ("16x9",),
            layout_mode=str(preset.get("layout_9x16") or "crop"),
            gpu=bool(cfg.get("gpu", True)),
            ffmpeg_path=self.ffmpeg_path,
            on_progress=lambda p: self._update(job_id, progress=round(0.66 + p * 0.16, 3)),
            cancel_event=cancel_ev,
        )

        # Audio finish (loudnorm + optional music/ducking)
        primary_vid = Path(montage["outputs"].get("9x16") or montage["outputs"]["16x9"])
        finished_vid = out_dir / f"{cfg.get('title', 'render')}_final.mp4"
        self._update(job_id, stage="audio_finish", progress=0.84, message="Normalizing audio (-14 LUFS)")
        audio_finish(
            primary_vid, finished_vid,
            loudnorm=float(cfg.get("loudnorm", -14.0)),
            music=cfg.get("music"),
            music_gain=float(cfg.get("music_gain", 0.4)),
            duck=bool(cfg.get("duck", True)),
            ffmpeg_path=self.ffmpeg_path,
            cancel_event=cancel_ev,
        )

        # Step 9: QA gate + description.md
        self._update(job_id, stage="qa_check", progress=0.92, message="Running QA check & description")
        qa = qa_check(finished_vid, edl, out_dir / "qa", ffmpeg_path=self.ffmpeg_path, cancel_event=cancel_ev)
        desc_path = describe(montage, edl, out_dir / "description.md")

        rec = self.library.import_file(
            finished_vid,
            name=f"{cfg.get('title', 'render')}.mp4",
            kind="render",
            source_room_id=str(cfg.get("room_id") or ""),
            edl_id=str(edl.get("edl_id") or ""),
            qa_passed=bool(qa.get("passed")),
            copy=True,
        )
        if edl.get("edl_id"):
            self.library.update_edl_status(str(edl["edl_id"]), "rendered")

        done_job = self._update(
            job_id,
            status="completed",
            stage="done",
            progress=1.0,
            message=f"Render complete ({rec['name']}, QA={'PASS' if qa.get('passed') else 'WARN'})",
            output_media_id=rec["id"],
            output_path=rec["path"],
            qa_passed=bool(qa.get("passed")),
            qa_report=qa,
            description_path=str(desc_path),
        )
        on_done = cfg.get("on_done")
        if done_job:
            if callable(on_done):
                on_done(done_job)
            if self.on_complete:
                self.on_complete(done_job)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
