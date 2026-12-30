"""Whether the host is busy enough that an update should wait."""

from __future__ import annotations


def jobs_running(host) -> bool:
    """True when a chat run, GPU job, download, or Lab job is in flight."""
    if host is None:
        return False
    runs = getattr(host, "runs", None) or {}
    try:
        for run in list(runs.values()):
            finished = getattr(run, "finished", None)
            if finished is None or not finished.is_set():
                return True
    except Exception:
        pass
    try:
        from waerhouse.gpu_scheduler import get_scheduler

        if get_scheduler().is_busy():
            return True
    except Exception:
        pass
    lock = getattr(host, "_jobs_lock", None)
    jobs = getattr(host, "_jobs", None)
    gguf = getattr(host, "_gguf_jobs", None)
    try:
        rows = []
        if lock is not None and jobs is not None:
            with lock:
                rows.extend(list(jobs.values()))
                if isinstance(gguf, dict):
                    rows.extend(list(gguf.values()))
        elif isinstance(jobs, dict):
            rows.extend(list(jobs.values()))
        for job in rows:
            if str((job or {}).get("status") or "") == "running":
                return True
    except Exception:
        pass
    try:
        from waerhouse.lab.jobs import list_jobs

        for job in list_jobs():
            if str((job or {}).get("status") or "") in {"running", "queued"}:
                return True
    except Exception:
        pass
    try:
        from waerhouse.media.tools import _RUNNERS

        for runner in list(_RUNNERS.values()):
            for job in runner.list_jobs():
                if str((job or {}).get("status") or "") in {"queued", "running"}:
                    return True
    except Exception:
        pass
    return False
