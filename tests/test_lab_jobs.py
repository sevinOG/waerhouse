"""Lab jobs: fail closed, cancel, resume, and one GPU job at a time."""

from __future__ import annotations

import threading
import time

import pytest

from waerhouse.lab import jobs
from waerhouse.lab.jobs import LabError, StartRefused, lab_busy, new_job, public_job, resume_allowed, start_job
from waerhouse.lab.log import append, open_log, tail
from waerhouse.safety.audit import AuditError


class _Proc:
    def __init__(self, hold=False):
        self.hold = hold
        self.terminated = False
        self.killed = False
        self.returncode = None
        self.stdout = ""
        self.stderr = ""
        self._done = threading.Event()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15
        self._done.set()

    def kill(self):
        self.killed = True
        self.returncode = -9
        self._done.set()

    def wait(self, timeout=None):
        if self.hold:
            self._done.wait(timeout or 5)
        return 0 if self.returncode is None else self.returncode


def _wait_done(job_id, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        job = jobs.load_job(job_id)
        if job and str(job.get("status") or "") in {"done", "failed", "cancelled"} and not lab_busy():
            return job
        time.sleep(0.02)
    raise AssertionError(jobs.load_job(job_id))


def test_audit_failure_starts_nothing(monkeypatch):
    ran = []

    def boom(*_args, **kwargs):
        if kwargs.get("required"):
            raise AuditError("disk")

    monkeypatch.setattr("waerhouse.safety.audit.record", boom)
    with pytest.raises(StartRefused):
        start_job(new_job("merge", names=["a"]), lambda job: ran.append(job))
    assert ran == []
    assert not lab_busy()


def test_unwritable_log_starts_nothing(tmp_path):
    ran = []
    blocked = tmp_path / "logs" / "lab"
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("not a directory", encoding="utf-8")
    with pytest.raises(StartRefused):
        start_job(new_job("quantize"), lambda job: ran.append(1))
    assert ran == []


def test_cancel_marks_the_job_and_stops_the_child():
    job = jobs.save_job(new_job("quantize"))
    proc = _Proc()
    jobs.attach_process(job["id"], proc)
    saved = jobs.cancel_job(job["id"])
    assert saved["status"] == "cancelled"
    assert proc.terminated
    assert "cancelled" in tail(job["id"]) or tail(job["id"]) == "" or "cancelled" in (saved.get("error") or "")


def test_cancel_during_a_run_stops_the_fake_process():
    started = threading.Event()
    holder = {}

    def fn(job):
        proc = _Proc(hold=True)
        holder["proc"] = proc
        jobs.attach_process(job["id"], proc)
        started.set()
        proc.wait(5)

    armed = start_job(new_job("merge"), fn, scheduler_key="")
    assert started.wait(5)
    jobs.cancel_job(armed["id"])
    saved = _wait_done(armed["id"])
    assert saved["status"] == "cancelled"
    assert holder["proc"].terminated


def test_resume_is_offered_only_when_the_checkpoint_exists(tmp_path):
    job = jobs.save_job(new_job("train", checkpoint=""))
    assert resume_allowed(job) is False
    with pytest.raises(LabError, match="checkpoint"):
        jobs.prepare_resume(job["id"])
    missing = tmp_path / "gone"
    jobs.update_job(job["id"], checkpoint=str(missing))
    assert resume_allowed(jobs.load_job(job["id"])) is False
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    saved = jobs.update_job(job["id"], checkpoint=str(folder))
    assert resume_allowed(saved) is True
    assert public_job(saved)["resume"] is True
    prepared = jobs.prepare_resume(job["id"])
    assert prepared["status"] == "queued"
    assert prepared["cancel"] is False


def test_a_cpu_job_does_not_stop_llama_or_vacate(monkeypatch):
    calls = []
    sched = __import__("waerhouse.gpu_scheduler", fromlist=["get_scheduler"]).get_scheduler()
    monkeypatch.setattr(sched, "_stop_llama_servers", lambda key: calls.append(("stop", key)))
    monkeypatch.setattr(sched, "vacate_ollama", lambda: calls.append(("vacate",)))
    ran = threading.Event()
    armed = start_job(new_job("quantize", backend="cpu"), lambda job: ran.set(), scheduler_key="")
    assert ran.wait(5)
    saved = _wait_done(armed["id"])
    assert saved["status"] == "done"
    assert calls == []


def test_lab_train_unloads_the_card_including_a_wsl_job(monkeypatch):
    calls = []
    sched = __import__("waerhouse.gpu_scheduler", fromlist=["get_scheduler"]).get_scheduler()
    monkeypatch.setattr(sched, "_stop_llama_servers", lambda key: calls.append(("stop", key)))
    monkeypatch.setattr(sched, "vacate_ollama", lambda: calls.append(("vacate",)))
    ran = threading.Event()
    armed = start_job(new_job("train", backend="wsl"), lambda job: ran.set(), scheduler_key="lab:train")
    assert ran.wait(5)
    saved = _wait_done(armed["id"])
    assert saved["status"] == "done"
    assert ("stop", "lab:train") in calls
    assert ("vacate",) in calls


def test_two_gpu_lab_jobs_do_not_overlap():
    current = {"n": 0, "peak": 0}
    lock = threading.Lock()

    def fn(job):
        with lock:
            current["n"] += 1
            current["peak"] = max(current["peak"], current["n"])
        time.sleep(0.25)
        with lock:
            current["n"] -= 1

    first = start_job(new_job("train", backend="wsl"), fn, scheduler_key="lab:train")
    second = start_job(new_job("train", backend="vulkan"), fn, scheduler_key="lab:train")
    assert _wait_done(first["id"])["status"] == "done"
    assert _wait_done(second["id"])["status"] == "done"
    assert current["peak"] == 1


def test_log_drops_prompt_text(tmp_path):
    job = new_job("eval")
    open_log(job["id"], "eval")
    append(job["id"], 'argv ok')
    append(job["id"], '{"prompt": "SECRET_PROMPT_LINE"}')
    text = tail(job["id"])
    assert "argv ok" in text
    assert "SECRET_PROMPT_LINE" not in text


def test_public_job_hides_dataset_text():
    job = new_job("train", names=["model"])
    job["prompt"] = "SECRET_PROMPT_LINE"
    job["dataset_text"] = "SECRET_DATASET_LINE"
    saved = jobs.save_job(job)
    view = public_job(saved)
    blob = str(view)
    assert "SECRET_PROMPT_LINE" not in blob
    assert "SECRET_DATASET_LINE" not in blob
