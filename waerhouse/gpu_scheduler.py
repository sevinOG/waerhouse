"""One FIFO worker for every local model.

Remote xAI and OpenAI-compatible calls never enter this queue.
Only one local model stays resident. A different model is unloaded and the
unload is checked before the next load. Later steps of a chain that has
already started run ahead of newer unrelated jobs.

Chat models may share the card when a VRAM budget says they fit (gpu_budget.py): the least recently used
ones are unloaded only as far as needed. Consecutive jobs of the model that is already loaded run first, up to a
bypass and a wait limit so nobody starves. Image and video models never share the card with a chat model.

Ollama unloads with keep_alive 0 and GET /api/ps. Diffusers unloads through
the local engine, then free VRAM is polled back toward the pre-load baseline.
"""

from __future__ import annotations

import contextvars
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

from waerhouse.gpu_budget import VramBudget, footprint, guess_bytes
from waerhouse.localgen.vram import log_vram

_CHAIN: contextvars.ContextVar[str] = contextvars.ContextVar("waerhouse_chain", default="")
_AGENT: contextvars.ContextVar[str] = contextvars.ContextVar("waerhouse_sched_agent", default="")
_STEP: contextvars.ContextVar[str] = contextvars.ContextVar("waerhouse_sched_step", default="")
_RUN: contextvars.ContextVar[str] = contextvars.ContextVar("waerhouse_sched_run", default="")

_SINGLETON: "GpuScheduler | None" = None
_SINGLETON_LOCK = threading.Lock()


class SchedulerTimeout(RuntimeError):
    """Unloading a local model did not finish in time. Callers must fail closed."""


@dataclass
class _Job:
    id: str
    model_key: str
    fn: Callable
    label: str
    agent: str
    step: str
    chain_id: str = ""
    run_id: str = ""  # the chat run that asked: Stop cancels its queued and running jobs
    bypassed: int = 0  # times a later job of an already-loaded model was started ahead of this one
    seq: int = 0
    idle: bool = False
    drop_resident: bool = False
    session: object | None = None
    base_url: str = ""
    started: float = 0.0
    active: float = 0.0  # last sign of life (a streamed token); resets the run timeout
    phase: str = ""
    enqueued: float = 0.0
    abandoned: BaseException | None = None
    thread: int = 0
    finished: threading.Event = field(default_factory=threading.Event)
    result: object = None
    error: BaseException | None = None
    done: threading.Event = field(default_factory=threading.Event)


def _norm_ollama(name: str) -> str:
    text = (name or "").strip()
    if text.endswith(":latest"):
        text = text[: -len(":latest")]
    return text


def friendly_model(key: str) -> str:
    """A short name for the queue: 'qwen 27b', 'Wan', 'SDXL'."""
    text = str(key or "")
    if text.startswith("ollama:"):
        name = _norm_ollama(text.split(":", 1)[1])
        return name.replace(":", " ").replace("-", " ") or "model"
    if text.startswith("llamacpp:"):
        return "llama.cpp " + (text.split(":", 1)[1] or "model")
    if text.startswith("diffusers:"):
        low = text.lower()
        if ":listen:" in low:
            return "Whisper"
        if ":voice:" in low:
            return "Kokoro" if "kokoro" in low else "voice model"
        if ":lipsync:" in low:
            return "LatentSync" if "latentsync" in low else "lip-sync model"
        if ":music:" in low:
            return "ACE-Step" if "ace" in low else "music model"
        if ":audio:" in low:
            from waerhouse.localgen.models import AUDIO_PRESETS

            for key, row in AUDIO_PRESETS.items():
                if key in low:
                    return str(row.get("short_name") or row.get("label") or "audio model").split(" (", 1)[0]
            return "audio model"
        if "wan" in low:
            return "Wan"
        if "xl" in low or "sdxl" in low or "turbo" in low or "lightning" in low:
            return "SDXL"
        return "image model" if ":image:" in low else "video model"
    if text == "lab:train":
        return "Lab training"
    if text == "lab:merge-gpu":
        return "Lab merge"
    if text.startswith("lab:"):
        return "Lab"
    return text or "model"


def _default_phase(job: "_Job") -> str:
    if job.label == "show":
        return "Reading model card"  # /api/show: no reply, nothing loaded
    if job.step == "check":
        if "prompt" in (job.label or ""):
            return "Checking prompt"
        return "Checking output"
    if job.step == "generate":
        return f"Generating {job.label or 'media'}"
    if job.step == "audio":
        return "Adding sound to a clip"
    if job.step == "music":
        return "Making music"
    if job.step == "voice":
        return "Speaking a line"
    if job.step == "lipsync":
        return "Syncing the lips to the voice"
    if job.step == "listen":
        return "Listening to a clip"
    if job.step == "prompt":
        return "Writing the media prompt"
    if job.step == "idle":
        return "Unloading idle model"
    return "Replying"


def _llama_served() -> list[str]:
    """The models (lower case) that llama-servers this app started are serving right now; [] when none run."""
    try:
        from waerhouse.providers import llamacpp_server

        manager = llamacpp_server._MANAGER
        if manager is None:
            return []
        return [str(srv.model or "").strip().lower() for srv in manager.running()]
    except Exception:
        return []


def _llama_name(key: str) -> str:
    """'llamacpp:Atomic-Inkling' -> 'atomic-inkling' (an empty model is the server's 'default')."""
    return (str(key).split(":", 1)[1] if ":" in str(key) else "").strip().lower() or "default"


def _same_key(left: str, right: str) -> bool:
    if left == right:
        return True
    if left.startswith("ollama:") and right.startswith("ollama:"):
        return _norm_ollama(left.split(":", 1)[1]) == _norm_ollama(right.split(":", 1)[1])
    return False


def _requests_session(session) -> bool:
    try:
        import requests
    except Exception:
        return False
    return isinstance(session, requests.Session)


class GpuScheduler:
    def __init__(self):
        self._cv = threading.Condition()
        self._queue: list[_Job] = []
        self._current: _Job | None = None
        self._resident = ""
        self._seq = 0
        self._chains: dict[str, dict] = {}
        self._stopped = False
        self._worker: threading.Thread | None = None
        self._worker_idents: set[int] = set()
        self._publisher: Callable | None = None
        self._checked_stray = False
        # Jobs abandoned while running: their thread is still on the GPU. Nothing else
        # starts until they have really stopped.
        self._orphans: list[_Job] = []
        self.orphan_wait = 600.0
        self.fault_cooldown = 10.0
        self.vacate_wait = 0.0 if os.environ.get("WAERHOUSE_NO_VRAM_WAIT") else 20.0
        self._baseline: int | None = None
        self._ollama_session = None
        self._ollama_url = "http://localhost:11434"
        # A 16 GB chat model can take a while to leave the GPU. Both checks return as soon as it is gone.
        self.unload_timeout = 60.0
        self.followup_timeout = 90.0
        # No caller waits forever. Waiting in line, then running, each has a limit.
        self.queue_timeout = 240.0
        self.run_timeout = 300.0
        self.diffusers_run_timeout = 5400.0  # Wan 2.2 5B at 1280x704 can take 30+ min on a 24 GB card
        self.lab_run_timeout = 6 * 3600.0  # a LoRA run is quiet for long stretches; chat keys stay on run_timeout
        # VRAM budget (24 GB card minus the desktop reserve) and the batching/fairness limits.
        self.budget = VramBudget()
        self._loaded: dict[str, float] = {}  # ollama keys this scheduler loaded or saw loaded -> last use
        self._foot_seen: dict[str, int] = {}  # ollama name -> bytes /api/ps reported while it was loaded
        self._tag_sizes: dict[str, int] | None = None
        self.max_bypass = 3
        self.batch_wait = 45.0
        self.ps_sizes: Callable | None = None  # tests: name -> bytes of what is loaded
        self.size_lookup: Callable | None = None  # tests: model name -> weight bytes
        self.on_unload: Callable | None = None
        self.on_verify: Callable | None = None
        self.ps_models: Callable | None = None
        self.vram_free: Callable | None = None
        self._gpu_seconds: dict[str, float] = {}  # run_id -> seconds spent in GPU jobs of that run

    def set_publisher(self, fn: Callable | None) -> None:
        self._publisher = fn

    def close(self) -> None:
        with self._cv:
            self._stopped = True
            for job in self._queue:
                if not job.done.is_set():
                    job.error = SchedulerTimeout("stopped")
                    job.done.set()
            self._queue.clear()
            self._cv.notify_all()
        worker = self._worker
        if worker is not None and worker.is_alive() and threading.get_ident() != worker.ident:
            worker.join(timeout=2.0)

    def configure(self, settings: dict | None) -> None:
        """Take the VRAM budget and the batching limits from the app settings (all optional)."""
        settings = settings or {}
        total = settings.get("gpu_vram_total_gb")
        if not total:
            from waerhouse.localgen.vram import vram_info

            info = vram_info()
            total = round(info[1], 1) if info else None
        reserve = settings.get("gpu_reserve_gb")
        self.budget.set(total, reserve)
        if settings.get("gpu_max_bypass") is not None:
            self.max_bypass = max(0, int(settings["gpu_max_bypass"]))
        if settings.get("gpu_batch_wait") is not None:
            self.batch_wait = max(0.0, float(settings["gpu_batch_wait"]))

    def chain(self, *, agent: str = "", label: str = "media"):
        return _Chain(self, agent=agent, label=label)

    def snapshot(self) -> dict:
        with self._cv:
            running = None
            if self._current is not None and not self._current.idle:
                running = _public(self._current)
            waiting = []
            blocker = self._current if self._current is not None and not self._current.idle else None
            ahead = None
            for job in sorted((j for j in self._queue if not j.idle), key=lambda j: j.seq):
                row = _public(job)
                cause = blocker or ahead
                if cause is not None:
                    row["wait_text"] = wait_text(cause)
                    row["swap"] = self._needs_swap_locked(job.model_key)
                waiting.append(row)
                if ahead is None:
                    ahead = job
            return {
                "running": running,
                "waiting": waiting,
                "resident_model": self._resident or "",
            }

    def needs_swap(self, model_key: str) -> bool:
        """True when running a job for this model now would unload another model first."""
        with self._cv:
            return self._needs_swap_locked(model_key)

    def forget_llama_resident(self) -> None:
        """Called when a llama-server this app started stops: once none runs, no llama.cpp model is resident."""
        with self._cv:
            if self._resident.startswith("llamacpp:") and not _llama_served():
                self._resident = ""

    def is_busy(self) -> bool:
        """True when a non-idle job is running on the GPU worker."""
        with self._cv:
            return self._current is not None and not self._current.idle

    def in_worker(self) -> bool:
        """True when the caller is already the GPU worker (a queued job running its body)."""
        return threading.get_ident() in self._worker_idents

    def _needs_swap_locked(self, model_key: str) -> bool:
        key = str(model_key or "")
        served = _llama_served()
        if key.startswith("llamacpp:"):
            if self._resident.startswith("diffusers:"):
                return True  # never a chat while an image/video pipeline is on the card
            name = _llama_name(key)
            if name in served:
                return False  # its server is up with this model: nothing loads or unloads
            # Starting it stops another llama-server this app runs and unloads every Ollama model (vacate_ollama).
            return bool(served) or any(k.startswith("ollama:") for k in self._loaded)
        if key.startswith("diffusers:"):
            return bool(self._loaded) or bool(served) or bool(self._resident and not _same_key(self._resident, key))
        if served or self._resident.startswith("llamacpp:"):
            return True  # an Ollama model loads only after the llama-server holding the card is stopped
        if any(_same_key(k, key) for k in self._loaded) or _same_key(self._resident, key):
            return False
        if self._resident.startswith("diffusers:"):
            return True
        loaded = [k for k in self._loaded if k.startswith("ollama:")]
        if not loaded:
            return False
        kept = self._plan_keep(key, loaded)
        return kept is None or len(kept) < len(loaded)

    def run(
        self,
        model_key: str,
        fn: Callable,
        *,
        label: str = "",
        agent: str = "",
        step: str = "",
        timeout: float | None = None,
        chain_id: str | None = None,
        session=None,
        base_url: str = "",
        run_limit_scale: int = 1,
    ):
        """Block until `fn` has run on the worker. Remote callers must not use this.

        Never waits forever: `timeout` (seconds, total) when given, otherwise the queue
        limit while waiting in line and the run limit once started. A cancelled or timed-out
        job raises SchedulerTimeout and its result is dropped.
        """
        if self._stopped:
            raise SchedulerTimeout("stopped")
        if threading.get_ident() in self._worker_idents:
            return fn()
        chain = chain_id if chain_id is not None else (_CHAIN.get() or "")
        job = _Job(
            id=uuid.uuid4().hex[:12],
            model_key=str(model_key or ""),
            fn=fn,
            label=label or step or _STEP.get() or "run",
            agent=agent or _AGENT.get() or "",
            step=step or _STEP.get() or "chat",
            chain_id=chain or "",
            run_id=_RUN.get() or "",
            session=session,
            base_url=base_url or "",
        )
        job.enqueued = time.monotonic()
        self._enqueue(job)
        started_wait = job.enqueued
        run_limit = self._run_limit(job.model_key) * max(1, int(run_limit_scale or 1))  # a clip in N parts is N runs
        while not job.done.wait(0.1):
            now = time.monotonic()
            if timeout is not None and now - started_wait > timeout:
                self._abandon(job, SchedulerTimeout("timeout"))
            elif not job.started and self._blocked_by_media():
                job.enqueued = now  # a clip can take half an hour: the wait for it is not a "too busy" timeout
            elif not job.started and str(job.model_key).startswith("lab:"):
                job.enqueued = now  # training waits out whatever is already on the card
            elif not job.started and now - job.enqueued > self.queue_timeout:
                self._abandon(job, SchedulerTimeout("queue-timeout"))
            elif job.started and time.time() - max(job.started, job.active) > run_limit:
                self._abandon(job, SchedulerTimeout("run-timeout"))
        if job.abandoned is not None:
            raise job.abandoned
        if job.error:
            raise job.error
        return job.result

    def _blocked_by_media(self) -> bool:
        cur = self._current
        return bool(cur is not None and str(cur.model_key).startswith("diffusers:") and not cur.idle)

    def gpu_seconds(self, run_id: str) -> float:
        """Wall time this chat run's GPU jobs have spent running (including the current one)."""
        if not run_id:
            return 0.0
        with self._cv:
            total = float(self._gpu_seconds.get(run_id) or 0.0)
            cur = self._current
            if cur is not None and cur.run_id == run_id and cur.started and not cur.idle:
                total += max(0.0, time.time() - cur.started)
            return total

    def cancel_run(self, run_id: str) -> int:
        """Stop: drop every queued job of this chat run and abandon its running one. Returns how many."""
        if not run_id:
            return 0
        with self._cv:
            targets = [job for job in self._queue if job.run_id == run_id and not job.idle]
            cur = self._current
            if cur is not None and cur.run_id == run_id and not cur.idle:
                targets.append(cur)
        for job in targets:
            self._abandon(job, SchedulerTimeout("cancelled"))
        return len(targets)

    def _run_limit(self, model_key: str) -> float:
        key = str(model_key)
        if key.startswith("diffusers:"):
            return float(self.diffusers_run_timeout)
        if key.startswith("lab:"):
            return float(self.lab_run_timeout)
        return float(self.run_timeout)

    def cancel(self, job_id: str) -> bool:
        """Cancel a queued or running job by id. The waiting caller gets SchedulerTimeout('cancelled')."""
        with self._cv:
            target = None
            for job in self._queue:
                if job.id == job_id and not job.idle:
                    target = job
                    break
            if target is None and self._current is not None and self._current.id == job_id and not self._current.idle:
                target = self._current
        if target is None:
            return False
        self._abandon(target, SchedulerTimeout("cancelled"))
        return True

    def touch(self) -> None:
        """A live job says it is still making progress (a token arrived): the run limit restarts."""
        job = self._current
        if job is not None and not job.idle:
            job.active = time.time()

    def restore_phase(self) -> None:
        with self._cv:
            job = self._current
            if job is None or job.idle:
                return
            job.phase = _default_phase(job)
        self._emit()

    def set_phase(self, text: str) -> None:
        """Say what the running job is doing now ("Loading Wan"). Called from the worker thread."""
        with self._cv:
            job = self._current
            if job is None or job.idle:
                return
            job.phase = str(text or "")
        self._emit()

    def request_idle_unload(self, model_key: str, unload_fn: Callable) -> bool:
        """Unload only when the queue is empty. Called by the local idle timer."""
        if self._stopped:
            return False

        def work():
            unload_fn()

        job = _Job(
            id=uuid.uuid4().hex[:12],
            model_key=str(model_key or ""),
            fn=work,
            label="idle",
            agent="",
            step="idle",
            idle=True,
            drop_resident=True,
        )
        with self._cv:
            if self._stopped or self._current is not None:
                return False
            if any(not item.idle for item in self._queue):
                return False
            if self._resident and not _same_key(self._resident, job.model_key):
                return False
            self._seq += 1
            job.seq = self._seq
            self._queue.append(job)
            self._cv.notify_all()
        self._ensure_worker()
        self._emit()
        return True

    def _enqueue(self, job: _Job) -> None:
        with self._cv:
            if job.chain_id:
                info = self._chains.get(job.chain_id)
                if info:
                    if not job.agent:
                        job.agent = info.get("agent") or ""
                    if not job.label:
                        job.label = info.get("label") or job.label
            self._seq += 1
            job.seq = self._seq
            self._queue.append(job)
            self._cv.notify_all()
        self._ensure_worker()
        self._emit()

    def _abandon(self, job: _Job, error: BaseException | None = None) -> None:
        """Stop waiting for a job. A queued job is dropped. A running one is orphaned:
        its worker thread finishes on its own and a fresh worker takes the queue."""
        error = error or SchedulerTimeout("timeout")
        respawn = False
        with self._cv:
            if job.done.is_set():
                return
            job.abandoned = error
            if job in self._queue:
                self._queue.remove(job)
            elif self._current is job:
                self._current = None
                self._worker = None
                if not str(job.model_key).startswith("diffusers:"):
                    self._resident = ""
                self._checked_stray = False
                # Only a pipeline still on the GPU must finish first. An Ollama request cannot be
                # interrupted, and the next job unloads that model anyway.
                if not job.finished.is_set() and str(job.model_key).startswith("diffusers:"):
                    self._orphans.append(job)
                respawn = True
            job.done.set()
            self._cv.notify_all()
        if respawn:
            self._ensure_worker()
        self._emit()

    def is_cancelled(self) -> bool:
        """True when the job running on this thread was cancelled or timed out. The engine
        checks this between diffusion steps so a cancelled generation really stops."""
        ident = threading.get_ident()
        with self._cv:
            jobs = list(self._orphans)
            if self._current is not None:
                jobs.append(self._current)
            for job in jobs:
                if job.thread == ident and job.abandoned is not None:
                    return True
        return False

    def _wait_orphans(self, me) -> None:
        deadline = time.monotonic() + max(0.05, float(self.orphan_wait))
        with self._cv:
            while not self._stopped and self._worker is me:
                self._orphans = [job for job in self._orphans if not job.finished.is_set()]
                if not self._orphans:
                    return
                if time.monotonic() >= deadline:
                    self._orphans = []
                    return
                self._cv.wait(timeout=0.2)

    def _ensure_worker(self) -> None:
        with self._cv:
            if self._stopped:
                return
            worker = self._worker
            if worker is not None and worker.is_alive():
                return
            self._worker = threading.Thread(target=self._loop, name="waerhouse-gpu", daemon=True)
            self._worker.start()

    def _loop(self) -> None:
        me = threading.current_thread()
        self._worker_idents.add(threading.get_ident())
        try:
            self._loop_body(me)
        finally:
            self._worker_idents.discard(threading.get_ident())

    def _loop_body(self, me) -> None:
        while not self._stopped and self._worker is me:
            job = None
            self._wait_orphans(me)
            with self._cv:
                while not self._stopped and self._worker is me and job is None:
                    job = self._take_locked()
                    if job is None:
                        self._cv.wait(timeout=0.4)
                if self._stopped or job is None or self._worker is not me:
                    if job is not None:
                        self._queue.insert(0, job)
                    break
                self._current = job
                job.started = time.time()
            self._emit()
            job.thread = threading.get_ident()
            self._run_job(job)
            if job.run_id and job.started and not job.idle:
                elapsed = max(0.0, time.time() - job.started)
                with self._cv:
                    self._gpu_seconds[job.run_id] = self._gpu_seconds.get(job.run_id, 0.0) + elapsed
            job.finished.set()
            with self._cv:
                self._cv.notify_all()
                if self._worker is not me:
                    # Abandoned while running: a new worker owns the state now.
                    job.done.set()
                    return
                self._current = None
                if job.drop_resident:
                    self._resident = ""
                    self._loaded.pop(job.model_key, None)
                elif job.error is None and not job.idle and job.label != "show":
                    self._resident = job.model_key
                self._cv.notify_all()
            self._emit()
            job.done.set()
            if job.chain_id and not job.idle:
                self._hold_for_chain(job.chain_id)

    def _take_locked(self) -> _Job | None:
        real = [job for job in self._queue if not job.idle]
        if real:
            self._queue = real
            real.sort(key=self._rank)
            chosen = self._batch_choice(real)
            self._queue.remove(chosen)
            return chosen
        if not self._queue:
            return None
        return self._queue.pop(0)

    def _is_loaded(self, model_key: str) -> bool:
        key = str(model_key or "")
        if key.startswith("llamacpp:"):
            served = _llama_served()
            return _llama_name(key) in served or (not served and self._resident.lower() == "llamacpp:" + _llama_name(key))
        return any(_same_key(k, key) for k in self._loaded) or _same_key(self._resident, key)

    def _batch_choice(self, ranked: list[_Job]) -> _Job:
        """The next job. A chain already under way goes first, then the oldest job. Batching: when the oldest job
        would swap models and a later job is for a model that is loaded right now (an Ollama model, or the model a
        llama-server is serving), that one runs first (no unload,
        no reload), at most `max_bypass` times and never past `batch_wait` seconds of the oldest job's waiting."""
        head = ranked[0]
        info = self._chains.get(head.chain_id) if head.chain_id else None
        if info and info.get("started") and info.get("priority") is not None:
            return head
        if self._is_loaded(head.model_key) or str(head.model_key).startswith("diffusers:") and not self._loaded:
            return head
        if head.bypassed >= self.max_bypass or time.monotonic() - head.enqueued >= self.batch_wait:
            return head
        for job in ranked[1:]:
            if str(job.model_key).startswith(("ollama:", "llamacpp:")) and self._is_loaded(job.model_key):
                head.bypassed += 1
                return job
        return head

    def _rank(self, job: _Job) -> tuple:
        info = self._chains.get(job.chain_id) if job.chain_id else None
        if info and info.get("started") and info.get("priority") is not None:
            return (0, int(info["priority"]), job.seq)
        return (1, job.seq, 0)

    def _run_job(self, job: _Job) -> None:
        try:
            self._bind_job(job)
            if job.idle:
                job.fn()
                job.drop_resident = True
                return
            self._mark_chain(job)
            if job.label != "show":  # /api/show reads a model's card; it loads nothing and must not unload anything
                self._prepare(job.model_key)
            if job.label != "show" and str(job.model_key).startswith("ollama:"):
                self._loaded[job.model_key] = time.time()  # on the card from here: the queue's swap view counts it
            job.phase = _default_phase(job)
            show = job.label == "show"  # a model-card read: no VRAM change worth a before/after line
            if not show:
                log_vram("before " + job.phase, model=friendly_model(job.model_key))
            self._emit()
            job.result = job.fn()
            if not show and str(job.model_key).startswith("ollama:"):
                self._loaded[job.model_key] = time.time()
            if not show:
                log_vram("after " + job.phase, model=friendly_model(job.model_key))
        except SchedulerTimeout as exc:
            job.error = exc
        except Exception as exc:
            job.error = exc
            from waerhouse.gpu_errors import is_gpu_failure

            if is_gpu_failure(exc):
                self._after_gpu_fault(job)

    def _after_gpu_fault(self, job: _Job) -> None:
        """A device-lost or crashed runner: drop the pipeline, forget residency, let the driver settle."""
        try:
            log_vram("gpu-fault", job=job.step, model=friendly_model(job.model_key))
        except Exception:
            pass
        try:
            self._unload_diffusers()
        except Exception:
            pass
        self._resident = ""
        self._checked_stray = False
        time.sleep(max(0.0, float(self.fault_cooldown)))

    def _bind_job(self, job: _Job) -> None:
        if job.session is not None:
            self._ollama_session = job.session
        if job.base_url:
            self._ollama_url = job.base_url.rstrip("/")
        try:
            from waerhouse.localgen.vram import set_ollama

            set_ollama(self._ollama_session if _requests_session(self._ollama_session) else None, self._ollama_url or "")
        except Exception:
            pass

    def _mark_chain(self, job: _Job) -> None:
        if not job.chain_id:
            return
        with self._cv:
            info = self._chains.get(job.chain_id)
            if info and info.get("priority") is None:
                info["priority"] = job.seq
                info["started"] = True

    def _phase(self, text: str) -> None:
        job = self._current
        if job is not None:
            job.phase = text
        log_vram("phase " + text)
        self._emit()

    def _prepare(self, model_key: str) -> None:
        """Vacate the GPU before this model loads.

        Every Ollama model that /api/ps lists (other than this one) is unloaded with
        keep_alive 0 and checked gone, then a resident diffusers pipeline is dropped
        (gc and empty_cache) and the freed VRAM is checked. One model at a time.
        """
        if not model_key.startswith("llamacpp:"):
            self._stop_llama_servers(model_key)
        if str(model_key).startswith("lab:"):
            # WSL training shares this card with Windows. Vacate Ollama the same way a llama-server start does.
            self.vacate_ollama()
        if model_key.startswith("llamacpp:"):
            # llama-server holds its own model (the app cannot load or unload it): never a chat while an image/video
            # pipeline is on the card, nothing else to vacate, no wait for VRAM the server keeps by design
            if self._diffusers_loaded() or self._resident.startswith("diffusers:"):
                self._phase("Unloading the image/video model")
                self._unload("diffusers:any")
                self._resident = ""
            self._checked_stray = True
            return
        detail = self._ps_detail()
        names = [name for name, _size in detail]
        for name, size in detail:
            if size:
                self._foot_seen[_norm_ollama(name)] = int(size)
        target_ollama = model_key.startswith("ollama:")
        if target_ollama and not names and self._resident.startswith("ollama:") and not _same_key(self._resident, model_key):
            names = [self._resident.split(":", 1)[1]]  # /api/ps could not be read: go by what this scheduler loaded
        keep: set[str] = set()
        if target_ollama:
            others = ["ollama:" + _norm_ollama(n) for n in names if _norm_ollama(n) and not _same_key("ollama:" + _norm_ollama(n), model_key)]
            planned = self._plan_keep(model_key, others)
            keep = set(planned or [])
            if planned:
                self._phase("Keeping " + ", ".join(friendly_model(k) for k in planned) + " loaded (fits together)")
        for name in names:
            key = "ollama:" + _norm_ollama(name)
            if not _norm_ollama(name) or _same_key(key, model_key) or key in keep:
                continue
            self._phase(f"Unloading {friendly_model(key)}")
            self._unload(key)
            self._loaded.pop(key, None)
            if not self._verify(key):
                raise SchedulerTimeout("unload")
            if _same_key(self._resident, key):
                self._resident = ""
        self._checked_stray = True
        if not model_key.startswith("diffusers:") and self._diffusers_loaded():
            # Never an Ollama call while a pipeline is on the GPU, whatever `_resident` says.
            self._phase("Unloading the image/video model")
            self._unload("diffusers:any")
            self._resident = ""
            self._baseline = self._free_vram()
        if self._resident and not _same_key(self._resident, model_key) and not any(_same_key(self._resident, k) for k in keep):
            old = self._resident
            self._phase(f"Unloading {friendly_model(old)}")
            self._unload(old)
            ok = self._verify(old)
            self._resident = ""
            self._loaded.pop(old, None)
            if not ok:
                raise SchedulerTimeout("unload")
            self._baseline = self._free_vram()
        elif not self._resident:
            self._baseline = self._free_vram()
        self._wait_vacated()
        if not model_key.startswith("ollama:"):
            self._phase(f"Loading {friendly_model(model_key)}")

    def _stop_llama_servers(self, model_key: str) -> None:
        """A llama-server this app started holds its model in VRAM: stopped before an image/video/audio job or an
        Ollama model loads (like unloading an Ollama model). A server the app did not start is never touched."""
        try:
            from waerhouse.providers import llamacpp_server

            if llamacpp_server.stop_all(f"VRAM needed for {friendly_model(model_key)}"):
                self._phase("Stopped llama.cpp server")
        except Exception:
            pass

    def vacate_ollama(self) -> None:
        """Before Waerhouse starts a llama-server (worker thread only): every Ollama model is unloaded, as
        another Ollama model would be. Raises SchedulerTimeout when one does not go."""
        for name, _size in self._ps_detail():
            key = "ollama:" + _norm_ollama(name)
            if not _norm_ollama(name):
                continue
            self._phase(f"Unloading {friendly_model(key)}")
            self._unload(key)
            self._loaded.pop(key, None)
            if not self._verify(key):
                raise SchedulerTimeout("unload")
            if _same_key(self._resident, key):
                self._resident = ""

    def _plan_keep(self, model_key: str, loaded_keys: list[str]) -> list[str] | None:
        """Which of the loaded ollama models can stay while `model_key` loads: those that still fit in the budget,
        most recently used first. [] when none can; None when the new model's size is unknown or too big alone."""
        target = self._foot(model_key)
        if target is None:
            return None
        ordered = sorted(loaded_keys, key=lambda k: self._loaded.get(k, 0.0), reverse=True)
        drop = self.budget.plan([(k, self._foot(k)) for k in ordered], target)
        if drop is None:
            return None
        return [k for k in ordered if k not in drop]

    def _foot(self, key: str) -> int | None:
        """Bytes a model takes on the card: what /api/ps showed while it was loaded, else its size on disk
        (/api/tags) plus the context cache, else a guess from the name; None when nothing says."""
        name = _norm_ollama(str(key).split(":", 1)[1] if ":" in str(key) else str(key))
        seen = self._foot_seen.get(name)
        if seen:
            return int(seen)
        weights = None
        if self.size_lookup is not None:
            try:
                weights = self.size_lookup(name)
            except Exception:
                weights = None
        else:
            weights = self._tag_size(name)
        if not weights:
            weights = guess_bytes(name)
        return footprint(weights)

    def _tag_size(self, name: str) -> int | None:
        if self._tag_sizes is None:
            self._tag_sizes = {}
            session = self._ollama_session
            if _requests_session(session):
                base = (self._ollama_url or "http://localhost:11434").rstrip("/")
                try:
                    data = session.get(base + "/api/tags", timeout=3).json()
                    for item in (data or {}).get("models") or []:
                        label = _norm_ollama(str(item.get("name") or item.get("model") or ""))
                        if label and item.get("size"):
                            self._tag_sizes[label] = int(item["size"])
                except Exception:
                    self._tag_sizes = None
                    return None
        return (self._tag_sizes or {}).get(_norm_ollama(name))

    def _ps_detail(self) -> list[tuple[str, int | None]]:
        """[(name, bytes on the card or None)] of what Ollama has loaded."""
        names = self._list_ps()
        sizes: dict = {}
        if self.ps_sizes is not None:
            try:
                sizes = dict(self.ps_sizes() or {})
            except Exception:
                sizes = {}
        elif self.ps_models is None:
            sizes = self._ps_sizes_http()
        return [(name, sizes.get(name) or sizes.get(_norm_ollama(name))) for name in names]

    def _ps_sizes_http(self) -> dict:
        session = self._ollama_session
        if not _requests_session(session):
            return {}
        base = (self._ollama_url or "http://localhost:11434").rstrip("/")
        try:
            data = session.get(base + "/api/ps", timeout=2).json()
        except Exception:
            return {}
        out = {}
        for item in (data or {}).get("models") or []:
            if isinstance(item, dict):
                label = str(item.get("name") or item.get("model") or "").strip()
                size = item.get("size_vram") or item.get("size")
                if label and size:
                    out[label] = int(size)
        return out

    def _wait_vacated(self) -> None:
        """Poll mem_get_info until the previous model's VRAM is really back (all but ~4 GB
        for the desktop and the stream). Only a measured reading is trusted; no GPU info = no wait."""
        if self.vram_free is not None:
            return
        from waerhouse.localgen.vram import vram_info

        deadline = time.monotonic() + max(0.0, float(self.vacate_wait))
        info = vram_info()
        while info is not None and info[0] < info[1] - 4.0 and time.monotonic() < deadline:
            self._phase("Waiting for the GPU to be free")
            time.sleep(0.5)
            info = vram_info()

    def _diffusers_loaded(self) -> bool:
        try:
            from waerhouse.localgen.engine import LocalMediaEngine

            eng = LocalMediaEngine._instance
            return bool(eng is not None and eng._pipe is not None)
        except Exception:
            return False

    def _unload(self, model_key: str) -> None:
        if self.on_unload is not None:
            self.on_unload(model_key)
            return
        if model_key.startswith("diffusers:"):
            self._unload_diffusers()
            return
        if model_key.startswith("ollama:"):
            self._unload_ollama(model_key.split(":", 1)[1])

    def _verify(self, model_key: str) -> bool:
        if self.on_verify is not None:
            try:
                return bool(self.on_verify(model_key))
            except Exception:
                return False
        if model_key.startswith("diffusers:"):
            return self._verify_vram()
        if model_key.startswith("ollama:"):
            return self._verify_ollama(model_key.split(":", 1)[1])
        return True

    def _unload_diffusers(self) -> None:
        try:
            from waerhouse.localgen.engine import LocalMediaEngine

            LocalMediaEngine.instance().unload()
        except Exception:
            return

    def _verify_vram(self) -> bool:
        baseline = self._baseline
        sample = self._free_vram()
        if baseline is None or sample is None:
            return True
        deadline = time.monotonic() + max(0.05, float(self.unload_timeout))
        while True:
            sample = self._free_vram()
            if sample is None:
                return True
            near = sample + (1 << 30) >= baseline or sample >= int(baseline * 0.85)
            if near:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _free_vram(self) -> int | None:
        if self.vram_free is not None:
            try:
                value = self.vram_free()
            except Exception:
                return None
            if value is None:
                return None
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
        return _probe_free_vram()

    def _unload_ollama(self, name: str) -> None:
        session = self._ollama_session
        if not _requests_session(session):
            return
        base = (self._ollama_url or "http://localhost:11434").rstrip("/")
        bodies = (
            ("/api/generate", {"model": name, "keep_alive": 0}),
            ("/api/chat", {"model": name, "keep_alive": 0, "messages": []}),
        )
        for path, payload in bodies:
            try:
                session.post(base + path, json=payload, timeout=10)
            except Exception:
                continue

    def _verify_ollama(self, name: str) -> bool:
        deadline = time.monotonic() + max(0.05, float(self.unload_timeout))
        resend = time.monotonic() + 2.0
        while True:
            if not self._ollama_resident(name):
                return True
            now = time.monotonic()
            if now >= deadline:
                return False
            if now >= resend:
                # still listed in /api/ps: ask again, then keep checking
                self._unload_ollama(name)
                resend = now + 2.0
            time.sleep(0.05)

    def _ollama_resident(self, name: str) -> bool:
        for item in self._list_ps():
            if _norm_ollama(item) == _norm_ollama(name) or _norm_ollama(name) == _norm_ollama(item):
                return True
        return False

    def _list_ps(self) -> list[str]:
        if self.ps_models is not None:
            try:
                return [str(item) for item in (self.ps_models() or []) if str(item or "").strip()]
            except Exception:
                return []
        session = self._ollama_session
        if not _requests_session(session):
            return []
        base = (self._ollama_url or "http://localhost:11434").rstrip("/")
        try:
            response = session.get(base + "/api/ps", timeout=2)
            data = response.json() if hasattr(response, "json") else {}
        except Exception:
            return []
        if not isinstance(data, dict):
            return []
        names = []
        for item in data.get("models") or []:
            if isinstance(item, dict):
                label = str(item.get("name") or item.get("model") or "").strip()
            else:
                label = str(item or "").strip()
            if label:
                names.append(label)
        return names

    def _hold_for_chain(self, chain_id: str) -> None:
        deadline = time.monotonic() + max(0.2, float(self.followup_timeout))
        with self._cv:
            while not self._stopped and time.monotonic() < deadline:
                info = self._chains.get(chain_id)
                if not info or not info.get("open"):
                    return
                if any(job.chain_id == chain_id for job in self._queue):
                    return
                self._cv.wait(timeout=0.05)

    def _emit(self) -> None:
        _sync_resident_file()
        fn = self._publisher
        if fn is None:
            return
        try:
            fn({"type": "queue", "queue": self.snapshot()})
        except Exception:
            return


def _sync_resident_file() -> None:
    """Refresh gpu.resident.waerhouse.json for Eche. Advisory only: it never changes what this queue does."""
    try:
        from waerhouse import gpu_resident

        gpu_resident.sync()
    except Exception:
        pass


def is_user_cancel(exc: BaseException | None) -> bool:
    """True when `exc` (or what caused it) is the user cancelling a generation, not a failure or a timeout."""
    seen = 0
    while exc is not None and seen < 6:
        name = type(exc).__name__
        text = str(exc).strip().lower()
        if name == "GenerationCancelled" or (name in {"SchedulerTimeout", "ProviderError"} and text == "cancelled"):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


_VERBS = {"chat": "replying", "prompt": "writing a media prompt", "check": "checking a safety step",
          "generate": "generating media", "audio": "adding sound to a clip", "music": "making music", "voice": "speaking a line", "lipsync": "syncing lips to a voice", "listen": "listening to a clip", "idle": "unloading a model", "show": "reading a model card"}


def wait_text(blocker: "_Job") -> str:
    """What a waiting job is waiting for, in words for the chat: 'Waiting for GPU: Ada is replying'."""
    who = (blocker.agent or "").strip()
    verb = _VERBS.get(blocker.step, "using the GPU")
    if blocker.step == "generate" and blocker.label:
        verb = f"generating {blocker.label}"
    if who:
        return f"Waiting for GPU: {who} is {verb}"
    return f"Waiting for GPU: {verb}" if blocker.step in _VERBS else "Waiting for GPU"


@contextmanager
def run_scope(run_id: str):
    """Jobs queued inside belong to this chat run, so Stop can cancel them."""
    token = _RUN.set(run_id or "")
    try:
        yield
    finally:
        _RUN.reset(token)


def _public(job: _Job) -> dict:
    row = {
        "id": job.id,
        "label": job.label,
        "agent": job.agent,
        "model": job.model_key,
        "step": job.step,
    }
    if job.run_id:
        row["run_id"] = job.run_id
    if job.started:
        row["started"] = job.started
    if job.phase:
        row["phase"] = job.phase
    if job.enqueued:
        row["waited_s"] = max(0.0, time.monotonic() - job.enqueued)  # Resources tab: time spent queued
    return row


def _probe_free_vram() -> int | None:
    """Free bytes from torch, else nvidia-smi. None when neither can answer."""
    try:
        import torch

        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            return int(free)
    except Exception:
        pass
    try:
        import subprocess

        from waerhouse.winproc import hidden_kwargs

        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            **hidden_kwargs(),
        )
        line = (proc.stdout or "").strip().splitlines()
        if not line:
            return None
        mb = float(line[0].strip().split()[0])
        return int(mb * 1024 * 1024)
    except Exception:
        return None


class _Chain:
    def __init__(self, scheduler: GpuScheduler, *, agent: str, label: str):
        self.scheduler = scheduler
        self.agent = agent or ""
        self.label = label or "media"
        self.id = uuid.uuid4().hex[:12]
        self._token = None
        self._agent_token = None

    def __enter__(self):
        with self.scheduler._cv:
            self.scheduler._chains[self.id] = {
                "open": True,
                "priority": None,
                "started": False,
                "agent": self.agent,
                "label": self.label,
            }
        self._token = _CHAIN.set(self.id)
        self._agent_token = _AGENT.set(self.agent)
        return self.id

    def __exit__(self, *_args):
        if self._token is not None:
            _CHAIN.reset(self._token)
        if self._agent_token is not None:
            _AGENT.reset(self._agent_token)
        with self.scheduler._cv:
            self.scheduler._chains.pop(self.id, None)
            self.scheduler._cv.notify_all()
        return False


@contextmanager
def step_scope(step: str):
    token = _STEP.set(step or "")
    try:
        yield
    finally:
        _STEP.reset(token)


def get_scheduler() -> GpuScheduler:
    global _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is None or _SINGLETON._stopped:
            _SINGLETON = GpuScheduler()
        return _SINGLETON


def reset_scheduler() -> None:
    global _SINGLETON
    with _SINGLETON_LOCK:
        old = _SINGLETON
        _SINGLETON = None
    if old is not None:
        old.close()
