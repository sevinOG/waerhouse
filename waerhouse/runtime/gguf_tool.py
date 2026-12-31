"""Hero's GGUF model download tool and host download runner (private build only)."""

from __future__ import annotations

import threading

from waerhouse.safety.audit import AuditError
from waerhouse.features import gguf_download_enabled
from waerhouse.store import new_id
from waerhouse.tools.registry import Tool, ToolResult, register


def download_card(repo: str, filename: str, size: int, sha: str, dest: str, free_gb: float) -> str:
    return "\n".join([
        f"Download {filename} from {repo}?",
        f"Size: {int(size)}",
        f"SHA256: {sha}",
        f"Destination: {dest}",
        f"Free disk: {float(free_gb):.1f} GB",
    ])


def _lookup(context, repo: str, filename: str) -> tuple[int, str]:
    from waerhouse.main_agent.model_tools import gguf_files

    for row in gguf_files(context, repo):
        if str(row.get("file") or "") == filename:
            return int(row.get("size") or 0), str(row.get("sha256") or "")
    return 0, ""


def _background(repo: str, filename: str, size: int, digest: str) -> dict:
    job_id = new_id()

    def work():
        from waerhouse.localgen.models import models_dir
        from waerhouse.runtime.download import download
        from waerhouse.worker_log import log

        try:
            download(repo, filename, models_dir() / "gguf", size, digest, None, None)
            log("hero-download", filename)
        except Exception:
            log("hero-download", f"failed {filename}")

    threading.Thread(target=work, name="waerhouse-gguf", daemon=True).start()
    return {"id": job_id, "status": "running"}


def tool_download_gguf(context, arguments) -> ToolResult:
    from waerhouse.main_agent.model_tools import _blocked, _gguf_name, _noted, _refuse, _repo_ok, _sha

    if not gguf_download_enabled():
        return _refuse("Model downloads are disabled in this build.")
    denied = _blocked(context, "gguf_download")
    if denied is not None:
        return denied
    arguments = arguments or {}
    repo = str(arguments.get("repo") or "").strip()
    filename = _gguf_name(arguments.get("file") or arguments.get("filename") or "")
    if not _repo_ok(repo) or not filename:
        _noted(context, "gguf_download", required=False, outcome="refused")
        return _refuse("Only a .gguf file can be downloaded.")
    try:
        size = int(arguments.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    digest = _sha(arguments.get("sha256") or arguments.get("sha") or "")
    if size <= 0 or not digest:
        try:
            found_size, found_sha = _lookup(context, repo, filename)
        except Exception:
            found_size, found_sha = 0, ""
        size = size or found_size
        digest = digest or found_sha
    if size <= 0 or not digest:
        _noted(context, "gguf_download", required=False, outcome="refused")
        return _refuse("The download needs a size and a checksum.")
    from waerhouse.localgen.models import free_disk_gb, models_dir

    dest = models_dir() / "gguf" / filename
    try:
        free = float(free_disk_gb(dest.parent) or 0)
    except Exception:
        free = 0.0
    card = download_card(repo, filename, size, digest, str(dest), free)
    confirm = context.get("confirm")
    if not callable(confirm):
        _noted(context, "gguf_download", required=False, repo=repo, file=filename, outcome="refused")
        return _refuse("That download needs a confirmation.")
    try:
        allowed = bool(confirm(card))
    except Exception:
        allowed = False
    if not allowed:
        _noted(context, "gguf_download", required=False, repo=repo, file=filename, outcome="refused")
        return _refuse("The download was not confirmed.")
    if not _noted(context, "gguf_download", required=True, repo=repo, file=filename, size=int(size), outcome="confirmed"):
        return ToolResult(text="The download was not started. Details in logs.", declined=True, status="error")
    starter = context.get("start_gguf")
    try:
        if callable(starter):
            job = dict(starter({"repo": repo, "file": filename, "size": int(size), "sha256": digest}) or {})
        else:
            job = _background(repo, filename, int(size), digest)
    except Exception:
        return ToolResult(text="The download failed. Try again.", declined=True, status="error")
    job_id = str(job.get("id") or "")
    if not job_id:
        return ToolResult(text="The download failed. Try again.", declined=True, status="error")
    text = f"Started download {job_id} for {filename} from {repo}."
    progress = context.get("progress")
    if callable(progress):
        try:
            progress(text)
        except Exception:
            pass
    return ToolResult(text=text, ran=True, status="ok", meta={"job_id": job_id})


def register_download_tool() -> None:
    register(Tool(
        name="download_gguf",
        description="Download one .gguf into the models folder after the owner confirms. Returns the job id.",
        handler=tool_download_gguf,
        parameters={
            "type": "object",
            "properties": {
                "repo": {"type": "string"},
                "file": {"type": "string"},
                "size": {"type": "integer"},
                "sha256": {"type": "string"},
            },
            "required": ["repo", "file"],
        },
    ))


def start_host_download(host, body: dict | None) -> dict:
    """Download one GGUF on a background thread. Host only. The Hero model is filled in only when it is empty."""
    from waerhouse.runtime.catalog import alias_for

    body = dict(body or {})
    repo = str(body.get("repo") or "").strip()
    filename = str(body.get("file") or "").strip()
    if not filename or not filename.lower().endswith(".gguf") or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Only a .gguf file can be downloaded.")
    if not repo:
        raise ValueError("The download needs a Hugging Face repo name.")
    size = int(body.get("size") or 0)
    digest = str(body.get("sha256") or "")
    job_id = new_id()
    cancel = threading.Event()
    job = {
        "id": job_id,
        "status": "running",
        "received": 0,
        "total": size,
        "error": "",
        "path": "",
        "alias": "",
        "ok": False,
    }
    with host._jobs_lock:
        host._gguf_jobs[job_id] = job
        host._gguf_cancel[job_id] = cancel

    def progress(done, total):
        with host._jobs_lock:
            current = host._gguf_jobs.get(job_id)
            if current is None:
                return
            current["received"] = int(done or 0)
            if total:
                current["total"] = int(total)

    def work():
        from waerhouse.localgen.models import models_dir
        from waerhouse.runtime.download import DownloadError, download
        from waerhouse.worker_log import log

        try:
            dest = download(
                repo, filename, models_dir() / "gguf", size, digest, progress, cancel,
            )
            alias = alias_for(filename)
            host._assign_hero_model(alias)
            with host._jobs_lock:
                current = host._gguf_jobs.get(job_id)
                if current is not None:
                    current["status"] = "done"
                    current["ok"] = True
                    current["path"] = str(dest)
                    current["alias"] = alias
                    current["error"] = ""
            log("gguf-download", f"saved {filename}")
        except DownloadError as exc:
            with host._jobs_lock:
                current = host._gguf_jobs.get(job_id)
                if current is not None:
                    current["status"] = "cancelled" if exc.outcome == "cancelled" else "error"
                    current["ok"] = False
                    current["error"] = str(exc)
            log("gguf-download", f"{exc.outcome} {filename}")
        except AuditError:
            with host._jobs_lock:
                current = host._gguf_jobs.get(job_id)
                if current is not None:
                    current["status"] = "error"
                    current["ok"] = False
                    current["error"] = "The download could not be recorded. Try again."
            log("gguf-download", "audit failed")
        except Exception:
            with host._jobs_lock:
                current = host._gguf_jobs.get(job_id)
                if current is not None:
                    current["status"] = "error"
                    current["ok"] = False
                    current["error"] = "The download failed. Try again."
            log("gguf-download", "failed")
        finally:
            with host._jobs_lock:
                host._gguf_cancel.pop(job_id, None)

    threading.Thread(target=work, name="waerhouse-gguf", daemon=True).start()
    return {"id": job_id, "status": "running"}
