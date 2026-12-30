"""Host-facing update status, banner state, and the background apply job."""

from __future__ import annotations

import threading
from pathlib import Path

from waerhouse.update.apply import (
    UpdateError,
    current_id,
    previous_id,
    recover_if_unhealthy,
    rollback,
    stage_and_swap,
    versions_dir,
)
from waerhouse.update.check import check_for_update, dismiss_version, local_identity
from waerhouse.update.jobs import jobs_running

_jobs_lock = threading.Lock()
_jobs: dict[int, dict] = {}


def _home(host) -> Path:
    store = getattr(host, "store", None)
    if store is not None and getattr(store, "home", None):
        return Path(store.home)
    from waerhouse.paths import data_dir

    return data_dir()


def _live() -> Path:
    from waerhouse.desktop_boot import install_root

    return install_root()


def job_status(host) -> dict:
    with _jobs_lock:
        job = _jobs.get(id(host) if host is not None else 0)
        return dict(job) if job else {"phase": "idle", "line": "", "error": "", "result": None}


def _set_job(host, **fields) -> None:
    key = id(host) if host is not None else 0
    with _jobs_lock:
        job = _jobs.setdefault(key, {"phase": "idle", "line": "", "error": "", "result": None})
        job.update(fields)


def _is_up_to_date(job: dict) -> bool:
    text = f"{job.get('error') or ''} {job.get('line') or ''}".lower()
    return "already up to date" in text


def _failure_path(home: Path) -> Path:
    return Path(home) / "app_update" / "dismissed_failure.txt"


def _failure_key(job: dict) -> str:
    return str(job.get("error") or job.get("line") or "failed").strip()


def _failure_dismissed(home: Path, job: dict) -> bool:
    try:
        return _failure_path(home).read_text(encoding="utf-8").strip() == _failure_key(job)
    except OSError:
        return False


def banner_state(host=None, *, fetch=None, refresh: bool = False, home: Path | None = None,
                 root: Path | None = None) -> dict:
    home = Path(home) if home is not None else _home(host)
    check = check_for_update(fetch=fetch, refresh=refresh, home=home, root=root)
    job = job_status(host)
    busy = jobs_running(host)
    prev = previous_id(home)
    can_rollback = bool(prev and (versions_dir(home) / prev).is_dir())
    phase = str(job.get("phase") or "idle")
    # Pressing Update when nothing newer exists ends the job with "already up to
    # date". That is not a failure worth a banner, and it used to pin the banner
    # open (with Roll back, Update and Dismiss) on every load until a restart.
    noop = phase == "failed" and _is_up_to_date(job)
    show = bool(check.get("show")) and phase != "running"
    if phase == "running":
        show = True
    if noop:
        job = {"phase": "idle", "line": "", "error": "", "result": None}
        phase = "idle"
    failed = phase == "failed"
    if failed and _failure_dismissed(home, job):
        failed = False
        job = {"phase": "idle", "line": "", "error": "", "result": None}
    if failed:
        show = True
    # Roll back only makes sense right after an update: the running version is the
    # one the updater installed and a previous snapshot exists.
    rollback_ok = bool(can_rollback and current_id(home))
    return {
        "available": bool(check.get("available")),
        "show": show,
        "channel": check.get("channel") or "public",
        "repo": check.get("repo") or "",
        "current": check.get("current") or local_identity(root)["label"],
        "latest": check.get("latest") or "",
        "latest_commit": check.get("latest_commit") or "",
        "source": check.get("source") or "",
        "quiet": bool(check.get("quiet")),
        "busy": busy,
        "can_rollback": rollback_ok,
        "failed": failed,
        "current_id": current_id(home),
        "job": job,
        "message": _message(check, job, busy),
    }


def _message(check: dict, job: dict, busy: bool) -> str:
    phase = str(job.get("phase") or "idle")
    if phase == "running":
        return str(job.get("line") or "Updating Waerhouse…")
    if phase == "failed":
        return str(job.get("error") or "The update failed.")
    if busy and check.get("available"):
        return "A job is running. Wait until it finishes, then update."
    if check.get("show"):
        latest = check.get("latest") or "a new version"
        return f"Update available: {latest}"
    return ""


def dismiss(host=None, *, home: Path | None = None) -> dict:
    home = Path(home) if home is not None else _home(host)
    state = banner_state(host, home=home)
    latest = state.get("latest") or state.get("latest_commit") or ""
    dismiss_version(home, latest)
    job = job_status(host)
    if str(job.get("phase") or "") == "failed":
        # Remember that this failure was dismissed, and clear it so it does not
        # come back on the next poll or reload.
        try:
            path = _failure_path(home)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_failure_key(job) + "\n", encoding="utf-8")
        except OSError:
            pass
        _set_job(host, phase="idle", line="", error="", result=None)
    return banner_state(host, home=home)


def start_update(host, *, confirm: bool = False, fetch=None, download=None, pip=None,
                 restarter=None, restart: bool = True, resolve=None) -> dict:
    if confirm is not True:
        raise UpdateError("Confirm the update first.", "confirm_required", 400)
    if jobs_running(host):
        raise UpdateError(
            "A job is running. Wait until it finishes, then update.",
            "busy",
            409,
        )
    with _jobs_lock:
        job = _jobs.get(id(host) if host is not None else 0)
        if job and job.get("phase") == "running":
            raise UpdateError("An update is already running.", "busy", 409)
        _jobs[id(host) if host is not None else 0] = {
            "phase": "running", "line": "Starting.", "error": "", "result": None,
        }

    home = _home(host)
    live = _live()

    def run() -> None:
        def progress(line: str) -> None:
            _set_job(host, line=str(line))

        try:
            check = check_for_update(fetch=fetch, home=home, root=live, refresh=True)
            commit = str(check.get("latest_commit") or "")
            if resolve is not None:
                commit = str(resolve() or commit)
            if not check.get("available") and resolve is None:
                raise UpdateError("Waerhouse is already up to date.", "up_to_date", 409)
            result = stage_and_swap(
                home, live, commit,
                download=download, pip=pip, restarter=restarter,
                progress=progress, restart=restart,
            )
        except UpdateError as exc:
            _set_job(host, phase="failed", error=exc.line, line=exc.line)
            return
        except Exception:
            _set_job(host, phase="failed", error="The update failed. Details in logs.",
                     line="The update failed.")
            return
        _set_job(host, phase="done", line="Restarting to finish the update.", result=result)

    try:
        _failure_path(home).unlink()
    except OSError:
        pass
    threading.Thread(target=run, name="waerhouse-app-update", daemon=True).start()
    return job_status(host)


def rollback_now(host, *, confirm: bool = False, restarter=None, restart: bool = True) -> dict:
    if confirm is not True:
        raise UpdateError("Confirm the rollback first.", "confirm_required", 400)
    if jobs_running(host):
        raise UpdateError(
            "A job is running. Wait until it finishes, then roll back.",
            "busy",
            409,
        )
    return rollback(_home(host), _live(), restarter=restarter, restart=restart)


def boot_health(home: Path | None = None, live: Path | None = None) -> None:
    """After a successful start, mark healthy. If a previous boot left a pending swap, recover."""
    from waerhouse.desktop_boot import install_root
    from waerhouse.paths import data_dir
    from waerhouse.update.apply import mark_healthy, pending_file

    home = Path(home) if home is not None else data_dir()
    live = Path(live) if live is not None else install_root()
    if pending_file(home).is_file():
        # First successful import/start of the new tree: accept it.
        mark_healthy(home)
        return
    recover_if_unhealthy(home, live, restart=False)


def reset_for_tests() -> None:
    with _jobs_lock:
        _jobs.clear()
    from waerhouse.update.check import reset_for_tests as reset_check

    reset_check()
