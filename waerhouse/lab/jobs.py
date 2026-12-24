"""One Lab job at a time. GPU work uses the scheduler. CPU work does not.

A job starts only after the safety audit accepts `lab_job` and the job log
has been created. Cancel stops the child this job started. Resume is offered
only when a checkpoint file or directory is still there.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from waerhouse.lab.log import LogError, append, log_path, open_log

_SLOT = threading.Lock()
_PROC = threading.Lock()
_PROCS: dict[str, object] = {}
_FILE = threading.Lock()

_DROP_KEYS = {
    "prompt",
    "prompts",
    "messages",
    "content",
    "dataset_text",
    "text",
    "key",
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "authorization",
}


class LabError(Exception):
    """A plain reason a Lab action did not run."""


class StartRefused(LabError):
    """Audit or the job log failed. No child was started."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _job_id(job_id: str) -> str:
    text = str(job_id or "").strip()
    if len(text) < 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise LabError("Bad job id.")
    return text


def jobs_dir() -> Path:
    from waerhouse.paths import data_dir

    path = data_dir() / "lab" / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_file(job_id: str) -> Path:
    return jobs_dir() / f"{_job_id(job_id)}.json"


def _clean(value, key: str = ""):
    low = str(key or "").lower()
    if low in _DROP_KEYS or "token" in low or "secret" in low or "password" in low:
        return None
    if isinstance(value, dict):
        out = {}
        for item_key, item in value.items():
            kept = _clean(item, str(item_key))
            if kept is not None and kept != "":
                out[str(item_key)] = kept
        return out
    if isinstance(value, list):
        kept = [item for item in (_clean(item, key) for item in value) if item is not None]
        return kept
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    text = str(value)
    low_key = str(key or "").lower()
    if low_key in {"checkpoint", "dataset", "base", "output", "gguf", "yaml", "adapter", "log"} or low_key.endswith("path"):
        return text[:1024]
    if len(text) > 500:
        return text[:180]
    return text


def new_job(kind: str, **fields) -> dict:
    kind = str(kind or "").strip().lower()
    if kind not in {"merge", "quantize", "train", "eval", "adapter"}:
        raise LabError("Unknown Lab job.")
    job = {
        "id": uuid.uuid4().hex[:12],
        "kind": kind,
        "status": "new",
        "progress": 0.0,
        "error": "",
        "paths": {},
        "created": _now(),
        "updated": _now(),
        "backend": "",
        "checkpoint": "",
        "gpu": False,
        "scheduler_key": "",
        "params": {},
        "estimates": {},
        "names": [],
        "loss": None,
        "cancel": False,
    }
    for key, value in fields.items():
        kept = _clean(value, key)
        if kept is not None:
            job[key] = kept
    return job


def save_job(job: dict) -> dict:
    clean = _clean(dict(job or {})) or {}
    if not isinstance(clean, dict) or not clean.get("id"):
        raise LabError("Bad job.")
    clean["updated"] = _now()
    path = job_file(str(clean["id"]))
    blob = json.dumps(clean, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_name(path.name + ".part")
    with _FILE:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(blob, encoding="utf-8")
        _replace_job(tmp, path)
    return clean


def _replace_job(tmp: Path, path: Path) -> None:
    """Replace the job file. Windows can deny the rename while a reader has it open."""
    last: Exception | None = None
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except OSError as exc:
            last = exc
            time.sleep(0.02 * (attempt + 1))
    try:
        tmp.unlink()
    except OSError:
        pass
    raise LabError("The job could not be saved.") from last


def load_job(job_id: str) -> dict | None:
    path = job_file(job_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def list_jobs() -> list[dict]:
    rows = []
    try:
        files = sorted(jobs_dir().glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    except OSError:
        return []
    for path in files:
        if path.name.endswith(".part"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("id"):
            rows.append(data)
    return rows


def public_job(job: dict | None) -> dict:
    """Status for the UI and Hero. No dataset text, prompts, or secrets."""
    data = job or {}
    loss = data.get("loss")
    try:
        progress = float(data.get("progress") or 0)
    except (TypeError, ValueError):
        progress = 0.0
    return {
        "id": str(data.get("id") or ""),
        "kind": str(data.get("kind") or ""),
        "status": str(data.get("status") or ""),
        "progress": progress,
        "error": str(data.get("error") or ""),
        "backend": str(data.get("backend") or ""),
        "created": str(data.get("created") or ""),
        "updated": str(data.get("updated") or ""),
        "loss": loss if isinstance(loss, (int, float)) else None,
        "names": [str(item) for item in (data.get("names") or []) if str(item or "").strip()],
        "resume": resume_allowed(data),
        "checkpoint": str(data.get("checkpoint") or "") if resume_allowed(data) else "",
    }


def resume_allowed(job: dict | None) -> bool:
    """True only when the recorded checkpoint path exists."""
    path = str((job or {}).get("checkpoint") or "").strip()
    if not path:
        return False
    try:
        target = Path(path)
        return target.is_file() or target.is_dir()
    except OSError:
        return False


def is_cancelled(job_id: str) -> bool:
    job = load_job(job_id)
    return bool(job and (job.get("cancel") or str(job.get("status") or "") == "cancelled"))


def update_job(job_id: str, **fields) -> dict:
    job = load_job(job_id)
    if job is None:
        raise LabError("No such job.")
    for key, value in fields.items():
        kept = _clean(value, key)
        if kept is None:
            job.pop(key, None)
        else:
            job[key] = kept
    return save_job(job)


def attach_process(job_id: str, proc) -> None:
    """Remember the child. If the job was already cancelled, stop it now."""
    with _PROC:
        _PROCS[_job_id(job_id)] = proc
    if is_cancelled(job_id):
        stop_process(proc)


def process_for(job_id: str):
    with _PROC:
        return _PROCS.get(_job_id(job_id))


def stop_process(proc) -> None:
    """Stop one child. This does not shut WSL down."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        pass
    try:
        proc.terminate()
    except Exception:
        try:
            proc.kill()
        except Exception:
            return
    try:
        proc.wait(timeout=2)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def cancel_job(job_id: str) -> dict:
    job = load_job(job_id)
    if job is None:
        raise LabError("No such job.")
    job["cancel"] = True
    job["status"] = "cancelled"
    if not str(job.get("error") or "").strip():
        job["error"] = "Cancelled."
    saved = save_job(job)
    with _PROC:
        proc = _PROCS.get(saved["id"])
    stop_process(proc)
    try:
        append(saved["id"], "cancelled")
    except LogError:
        pass
    return saved


def lab_busy() -> bool:
    return _SLOT.locked()


def _fail(job: dict, error: str) -> None:
    job["status"] = "failed"
    job["error"] = error
    try:
        save_job(job)
    except Exception:
        pass


def arm(job: dict) -> dict:
    """Audit and open the log. Raises StartRefused when either fails. No child is started here."""
    job = dict(job)
    job["status"] = "new"
    try:
        save_job(job)
    except Exception as exc:
        raise StartRefused("The job could not be saved. Nothing was started.") from exc
    try:
        open_log(str(job["id"]), str(job.get("kind") or ""))
    except LogError as exc:
        _fail(job, "The job log could not be written. Nothing was started.")
        raise StartRefused("The job log could not be written. Nothing was started.") from exc
    try:
        from waerhouse.safety.audit import record

        names = ",".join(str(item) for item in (job.get("names") or []))
        estimates = json.dumps(job.get("estimates") or {}, ensure_ascii=False, default=str)
        record(
            "lab_job",
            required=True,
            kind=str(job.get("kind") or ""),
            names=names,
            estimates=estimates,
            outcome="start",
            backend=str(job.get("backend") or ""),
        )
    except Exception as exc:
        _fail(job, "The job could not be recorded. Nothing was started.")
        raise StartRefused("The job could not be recorded. Nothing was started.") from exc
    job["status"] = "queued"
    job["log"] = str(log_path(str(job["id"])))
    return save_job(job)


def start_job(job: dict, fn, *, scheduler_key: str = "") -> dict:
    """Arm the job, then run it. `scheduler_key` is `lab:train` or `lab:merge-gpu` for GPU work.

    An empty key runs on the Lab CPU runner. That path does not call the GPU scheduler,
    so it does not stop llama-server. Either way the Lab slot is held until the job returns,
    so a CPU job and a GPU job do not overlap.
    """
    armed = arm(job)
    key = str(scheduler_key or "").strip()

    def body():
        _SLOT.acquire()
        try:
            current = load_job(armed["id"]) or armed
            if current.get("cancel"):
                return
            update_job(armed["id"], status="running", error="")
            if key:
                from waerhouse.gpu_scheduler import get_scheduler

                get_scheduler().run(key, lambda: fn(load_job(armed["id"]) or current), label="lab", step=str(armed.get("kind") or ""), timeout=6 * 3600)
            else:
                fn(load_job(armed["id"]) or current)
            latest = load_job(armed["id"]) or {}
            if latest.get("cancel") or str(latest.get("status") or "") in {"cancelled", "failed"}:
                return
            update_job(armed["id"], status="done", progress=1.0, error="")
        except Exception as exc:
            latest = load_job(armed["id"]) or {}
            if latest.get("cancel"):
                return
            message = str(exc).strip() or "The job failed."
            if type(exc).__name__ == "SchedulerTimeout":
                message = "The GPU queue stopped this job."
            try:
                update_job(armed["id"], status="failed", error=message[:300])
                append(armed["id"], "failed " + message[:180])
            except Exception:
                pass
        finally:
            _SLOT.release()

    threading.Thread(target=body, name="waerhouse-lab", daemon=True).start()
    return armed


def prepare_resume(job_id: str) -> dict:
    """Mark a checkpointed job queued again. Does not start a child by itself."""
    job = load_job(job_id)
    if job is None:
        raise LabError("No such job.")
    if not resume_allowed(job):
        raise LabError("Resume needs a checkpoint.")
    job["cancel"] = False
    job["status"] = "queued"
    job["error"] = ""
    return save_job(job)


def ensure_disk(path: Path, need_gb: float) -> None:
    """Hard stop when free space is under need + 1 GB. VRAM is not checked here."""
    from waerhouse.localgen.models import free_disk_gb

    try:
        free = float(free_disk_gb(Path(path)) or 0)
    except Exception:
        free = 0.0
    need = float(need_gb) + 1.0
    if free < need:
        raise LabError(
            f"Not enough free disk ({free:.1f} GB free, about {need:.0f} GB needed). Free some space and try again."
        )


def rough_estimates(kind: str, **hints) -> dict:
    """Rough figures for the start card. They are estimates, not guarantees."""
    kind = str(kind or "")
    if kind == "merge":
        return {
            "disk_gb": 50,
            "vram_gb": 0,
            "note": "A merge of two 8B fp16 trees often wants about 50 GB free (inputs, output, and scratch). This is an estimate.",
        }
    if kind == "quantize":
        quant = str(hints.get("quant") or "Q4_K_M")
        out = {"Q4_K_M": 5, "Q5_K_M": 6, "Q6_K": 7, "Q8_0": 8}.get(quant, 8)
        return {
            "disk_gb": 16 + out,
            "vram_gb": 0,
            "note": f"A temp F16 GGUF for an 8B is about 16 GB, then {quant} is about {out} GB. This is an estimate.",
        }
    if kind == "train":
        ctx = int(hints.get("ctx") or 256)
        warn = ""
        if ctx > 1024:
            warn = " Context longer than 1024 may not fit in 24 GB."
        return {
            "disk_gb": 20,
            "vram_gb": 20,
            "note": "LoRA on an 8B Q8 at context 256 is the 24 GB design point. A 32B model or a long context may not fit." + warn + " This is an estimate.",
        }
    if kind == "eval":
        return {
            "disk_gb": 1,
            "vram_gb": 8,
            "note": "The eval loads one model at a time. VRAM depends on the GGUF. This is an estimate.",
        }
    if kind == "adapter":
        quant = str(hints.get("quant") or "")
        if quant in {"Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"}:
            out = {"Q4_K_M": 5, "Q5_K_M": 6, "Q6_K": 7, "Q8_0": 8}[quant]
            return {
                "disk_gb": 16 + out,
                "vram_gb": 0,
                "note": f"A merge writes a temp GGUF (about 16 GB for an 8B), then {quant} is about {out} GB. This is an estimate.",
            }
        return {
            "disk_gb": 8,
            "vram_gb": 0,
            "note": "Exporting or merging a LoRA writes one GGUF. An 8B Q4 is about 5 GB, plus scratch. This is an estimate.",
        }
    return {"disk_gb": 1, "vram_gb": 0, "note": "This is an estimate."}


def reset_runtime() -> None:
    """Drop remembered children. Tests use this. It does not stop a live child."""
    with _PROC:
        _PROCS.clear()
