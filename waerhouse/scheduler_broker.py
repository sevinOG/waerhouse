"""Waerhouse Scheduler & Broker (Protocol v1).

Two-way GPU/CPU work scheduler serving Waerhouse UI, Eche, and future clients
(such as Trade). Implements docs/SCHEDULER_PROTOCOL.md:
- Client registration & resident-model tracking
- Priority + FIFO + anti-starvation queuing (never cancels on busy)
- Slot grants, leases, heartbeats, lease expiry & slot reclamation
- Periodic wait-timer & queue-status event delivery (SSE + long-poll)
- Two-way clear-idle-weights commands (Waerhouse <-> clients)
- UI-compatible /api/v1/resources and /api/v1/queue snapshots
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from waerhouse.scheduler_errors import (
    PROTOCOL_VERSION,
    BrokerError,
    SchedulerErrorCode,
    parse_error_code,
)
from waerhouse.scheduler_resources import GIB, probe_resources

_CLIENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_VALID_KINDS = frozenset({"eche", "trade", "ui", "worker", "other"})
_VALID_RESOURCES = frozenset({"gpu", "cpu"})
_ACTIVE_STATES = frozenset({"granted", "running"})
_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled", "expired"})
_ALL_TOPICS = frozenset({"jobs", "commands", "queue", "resources"})

_EVENT_TOPIC = {
    "job.queued": "jobs",
    "job.wait_timer": "jobs",
    "job.granted": "jobs",
    "job.started": "jobs",
    "job.released": "jobs",
    "job.failed": "jobs",
    "queue.updated": "queue",
    "resources.updated": "resources",
    "command.clear_idle_weights": "commands",
    "command.ack": "commands",
}


@dataclass
class ClientRecord:
    client_id: str
    kind: str
    session_id: str
    capabilities: list[str] = field(default_factory=list)
    pid: int | None = None
    host: str | None = None
    resident_models: list[dict] = field(default_factory=list)
    registered_at: float = 0.0
    last_seen: float = 0.0

    def to_dict(self) -> dict:
        return {
            "client_id": self.client_id,
            "kind": self.kind,
            "session_id": self.session_id,
            "capabilities": list(self.capabilities),
            "pid": self.pid,
            "host": self.host,
            "resident_models": [dict(m) for m in self.resident_models],
            "registered_at": self.registered_at,
            "last_seen": self.last_seen,
        }


@dataclass
class JobRecord:
    job_id: str
    client_id: str
    resource: str
    model: str
    priority: int
    enqueued_seq: int
    enqueued_at: float
    estimated_vram_bytes: int = 0
    label: str = ""
    max_wait_s: float = 0.0
    allow_partial_offload: bool = False
    channel_hint: dict | None = None
    idempotency_key: str | None = None
    state: str = "queued"
    granted_at: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    lease_id: str | None = None
    lease_expires_at: float | None = None
    vram_used_bytes: int | None = None
    progress_pct: float | None = None
    eta_remaining_s: float | None = None
    error_code: str | None = None
    error_detail: str = ""
    last_wait_timer_at: float = 0.0
    last_reported_position: int = -1


@dataclass
class CommandRecord:
    command_id: str
    type: str
    target_client_id: str
    requested_by: str
    reason: str
    needed_vram_bytes: int
    min_residency_s: float
    grace_s: float
    created_at: float
    deadline_at: float
    status: str = "pending"
    freed_vram_bytes: int = 0
    unloaded_models: list[str] = field(default_factory=list)
    error_code: str | None = None
    detail: str = ""
    retry_after_s: float | None = None
    acked_at: float | None = None

    def to_dict(self) -> dict:
        return {
            "command_id": self.command_id,
            "type": self.type,
            "target_client_id": self.target_client_id,
            "requested_by": self.requested_by,
            "reason": self.reason,
            "needed_vram_bytes": self.needed_vram_bytes,
            "min_residency_s": self.min_residency_s,
            "grace_s": self.grace_s,
            "status": self.status,
            "deadline_at": self.deadline_at,
            "freed_vram_bytes": self.freed_vram_bytes,
            "unloaded_models": list(self.unloaded_models),
            "error_code": self.error_code,
            "detail": self.detail,
            "retry_after_s": self.retry_after_s,
            "ts": self.acked_at or self.created_at,
        }


class _Subscriber:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        client_id: str | None,
        topics: frozenset[str],
    ):
        self.loop = loop
        self.client_id = client_id
        self.topics = topics
        self.queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=256)

    def matches(self, envelope: dict) -> bool:
        topic = _EVENT_TOPIC.get(envelope["event"], "")
        if topic and topic not in self.topics:
            return False
        if not self.client_id:
            return True
        data = envelope.get("data") or {}
        if topic == "jobs":
            return data.get("client_id") == self.client_id
        if topic == "commands":
            return (
                data.get("target_client_id") == self.client_id
                or data.get("client_id") == self.client_id
                or data.get("requested_by") == self.client_id
            )
        return True

    def deliver(self, envelope: dict) -> None:
        if not self.matches(envelope):
            return
        if self.loop.is_closed():
            return

        def _put() -> None:
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self.queue.put_nowait(envelope)
            except asyncio.QueueFull:
                pass

        try:
            self.loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass


def _default_local_unload(needed_vram_bytes: int, min_residency_s: float, grace_s: float) -> dict:
    """Best-effort unload of Waerhouse's own idle llama-server when a client asks."""
    try:
        from waerhouse.providers.llamacpp_server import get_manager

        mgr = get_manager()
        status_rows = mgr.status() or []
        busy = any(int(r.get("inflight") or 0) > 0 for r in status_rows)
        if busy:
            return {
                "status": "busy",
                "freed_vram_bytes": 0,
                "unloaded_models": [],
                "error_code": None,
                "detail": "Waerhouse has an active local inference in flight.",
                "retry_after_s": 5.0,
            }
        unloaded: list[str] = []
        for row in status_rows:
            model_name = str(row.get("model") or "")
            if model_name:
                unloaded.append(model_name)
        stop_all = getattr(mgr, "stop_all", None) or getattr(mgr, "unload_idle", None)
        if callable(stop_all) and unloaded:
            stop_all()
        return {
            "status": "ok",
            "freed_vram_bytes": 0,
            "unloaded_models": unloaded,
            "error_code": None,
            "detail": "Unloaded idle local models." if unloaded else "No idle local models loaded.",
        }
    except Exception as exc:
        return {
            "status": "failed",
            "freed_vram_bytes": 0,
            "unloaded_models": [],
            "error_code": SchedulerErrorCode.IDLE_UNLOAD_FAILED.value,
            "detail": f"Idle model unload failed: {type(exc).__name__}",
        }


class SchedulerBroker:
    """In-process scheduler & broker implementing Waerhouse Scheduler Protocol v1."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        gpu_slots: int = 1,
        cpu_slots: int = 2,
        gpu_vram_total_bytes: int | None = None,
        gpu_vram_reserve_bytes: int = int(1.5 * GIB),
        enable_vram_packing: bool = False,
        lease_ttl_s: float = 30.0,
        heartbeat_interval_s: float = 10.0,
        wait_timer_interval_s: float = 5.0,
        fair_wait_s: float = 30.0,
        default_max_wait_s: float = 0.0,
        max_queue_size: int = 256,
        default_eta_per_job_s: float = 20.0,
        auto_clear_idle: bool = True,
        local_unload_fn: Callable[[int, float, float], dict] | None = None,
        resource_probe_fn: Callable[[], dict] | None = None,
    ):
        self._clock = clock
        self.gpu_slots = max(1, int(gpu_slots))
        self.cpu_slots = max(1, int(cpu_slots))
        self.gpu_vram_total_bytes = gpu_vram_total_bytes
        self.gpu_vram_reserve_bytes = max(0, int(gpu_vram_reserve_bytes))
        self.enable_vram_packing = bool(enable_vram_packing)
        self.lease_ttl_s = float(lease_ttl_s)
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self.wait_timer_interval_s = float(wait_timer_interval_s)
        self.fair_wait_s = max(0.0, float(fair_wait_s))
        self.default_max_wait_s = max(0.0, float(default_max_wait_s))
        self.max_queue_size = max(1, int(max_queue_size))
        self.default_eta_per_job_s = max(1.0, float(default_eta_per_job_s))
        self.auto_clear_idle = bool(auto_clear_idle)
        self._local_unload_fn = local_unload_fn or _default_local_unload
        self._resource_probe_fn = resource_probe_fn

        self._lock = threading.RLock()
        self._shutting_down = False
        self._clients: dict[str, ClientRecord] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._commands: dict[str, CommandRecord] = {}
        self._enqueued_seq = 0
        self._event_seq = 0
        self._events: deque[dict] = deque(maxlen=500)
        self._subscribers: set[_Subscriber] = set()
        self._ema_duration: dict[str, float] = {
            "gpu": self.default_eta_per_job_s,
            "cpu": max(5.0, self.default_eta_per_job_s / 2.0),
        }

    # --- Event bus -----------------------------------------------------------------------------------

    def _emit(self, event: str, data: dict) -> dict:
        self._event_seq += 1
        envelope = {
            "seq": self._event_seq,
            "event": event,
            "ts": float(self._clock()),
            "data": data,
        }
        self._events.append(envelope)
        for sub in list(self._subscribers):
            sub.deliver(envelope)
        return envelope

    def events_since(
        self,
        since: int = 0,
        *,
        client_id: str | None = None,
        topics: set[str] | frozenset[str] | None = None,
    ) -> list[dict]:
        topic_set = frozenset(topics) if topics else _ALL_TOPICS
        with self._lock:
            out: list[dict] = []
            for env in self._events:
                if env["seq"] <= since:
                    continue
                topic = _EVENT_TOPIC.get(env["event"], "")
                if topic and topic not in topic_set:
                    continue
                if client_id:
                    data = env.get("data") or {}
                    if topic == "jobs" and data.get("client_id") != client_id:
                        continue
                    if topic == "commands" and not (
                        data.get("target_client_id") == client_id
                        or data.get("client_id") == client_id
                        or data.get("requested_by") == client_id
                    ):
                        continue
                out.append(env)
            return out

    def subscribe(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        client_id: str | None = None,
        topics: set[str] | frozenset[str] | None = None,
        since: int = 0,
    ) -> tuple[_Subscriber, list[dict]]:
        topic_set = frozenset(topics) if topics else _ALL_TOPICS
        sub = _Subscriber(loop, client_id, topic_set)
        with self._lock:
            replay = self.events_since(since, client_id=client_id, topics=topic_set) if since > 0 else []
            self._subscribers.add(sub)
        return sub, replay

    def unsubscribe(self, sub: _Subscriber) -> None:
        with self._lock:
            self._subscribers.discard(sub)

    # --- Client registration -------------------------------------------------------------------------

    def register_client(
        self,
        *,
        client_id: str,
        kind: str,
        protocol_version: int = PROTOCOL_VERSION,
        capabilities: list[str] | None = None,
        pid: int | None = None,
        host: str | None = None,
        resident_models: list[dict] | None = None,
    ) -> dict:
        if protocol_version != PROTOCOL_VERSION:
            raise BrokerError(
                SchedulerErrorCode.INVALID_REQUEST,
                f"Unsupported protocol_version {protocol_version}; expected {PROTOCOL_VERSION}.",
            )
        cid = str(client_id or "").strip()
        if not _CLIENT_ID_RE.match(cid):
            raise BrokerError(
                SchedulerErrorCode.INVALID_REQUEST,
                "client_id must match ^[a-z0-9][a-z0-9._-]{0,63}$.",
            )
        k = str(kind or "").strip()
        if k not in _VALID_KINDS:
            raise BrokerError(
                SchedulerErrorCode.INVALID_REQUEST,
                f"kind must be one of {sorted(_VALID_KINDS)}.",
            )
        now = float(self._clock())
        with self._lock:
            session_id = f"sess_{uuid.uuid4().hex[:12]}"
            rec = ClientRecord(
                client_id=cid,
                kind=k,
                session_id=session_id,
                capabilities=[str(c) for c in (capabilities or [])],
                pid=int(pid) if pid is not None else None,
                host=str(host) if host is not None else None,
                resident_models=[dict(m) for m in (resident_models or []) if isinstance(m, dict)],
                registered_at=now,
                last_seen=now,
            )
            self._clients[cid] = rec
        return {
            "client_id": cid,
            "kind": k,
            "session_id": session_id,
            "protocol_version": PROTOCOL_VERSION,
            "heartbeat_interval_s": self.heartbeat_interval_s,
            "lease_ttl_s": self.lease_ttl_s,
            "wait_timer_interval_s": self.wait_timer_interval_s,
            "server_time": now,
        }

    def unregister_client(self, client_id: str) -> dict:
        cid = str(client_id or "").strip()
        with self._lock:
            if cid not in self._clients:
                raise BrokerError(SchedulerErrorCode.UNKNOWN_CLIENT, f"Unknown client '{cid}'.")
            del self._clients[cid]
            cancelled_ids: list[str] = []
            now = float(self._clock())
            for job in list(self._jobs.values()):
                if job.client_id == cid and job.state == "queued":
                    job.state = "cancelled"
                    job.error_code = SchedulerErrorCode.CLIENT_DISCONNECTED.value
                    job.error_detail = "Client unregistered while queued."
                    job.finished_at = now
                    cancelled_ids.append(job.job_id)
                    self._emit("job.failed", self._job_event_payload(job))
            if cancelled_ids:
                self._emit("queue.updated", self.queue_snapshot())
            return {"client_id": cid, "unregistered": True, "cancelled_jobs": cancelled_ids}

    def list_clients(self) -> list[dict]:
        with self._lock:
            return [c.to_dict() for c in self._clients.values()]

    # --- Helpers: ordering, capacity, ETA ------------------------------------------------------------

    def _effective_priority(self, job: JobRecord, now: float) -> tuple[int, int]:
        wait_s = max(0.0, now - job.enqueued_at)
        boost = int(wait_s // self.fair_wait_s) if self.fair_wait_s > 0 and wait_s >= self.fair_wait_s else 0
        eff = job.priority + boost
        return (-eff, job.enqueued_seq)

    def _active_jobs(self, resource: str) -> list[JobRecord]:
        return [j for j in self._jobs.values() if j.resource == resource and j.state in _ACTIVE_STATES]

    def _queued_jobs(self, resource: str, now: float) -> list[JobRecord]:
        queued = [j for j in self._jobs.values() if j.resource == resource and j.state == "queued"]
        queued.sort(key=lambda j: self._effective_priority(j, now))
        return queued

    def _can_grant(self, job: JobRecord, now: float) -> bool:
        active = self._active_jobs(job.resource)
        if job.resource == "cpu":
            return len(active) < self.cpu_slots
        # GPU resource
        if len(active) == 0:
            return True
        if not self.enable_vram_packing:
            return len(active) < self.gpu_slots
        if self.gpu_vram_total_bytes is None or job.estimated_vram_bytes <= 0:
            return len(active) < self.gpu_slots
        if any(a.estimated_vram_bytes <= 0 for a in active):
            return False
        used = sum(a.estimated_vram_bytes for a in active)
        budget = max(0, self.gpu_vram_total_bytes - self.gpu_vram_reserve_bytes)
        return (used + job.estimated_vram_bytes) <= budget

    def _estimate_eta(self, job: JobRecord, position: int, now: float) -> float | None:
        if job.state in _ACTIVE_STATES:
            if job.eta_remaining_s is not None:
                return round(max(0.0, float(job.eta_remaining_s)), 1)
            elapsed = max(0.0, now - (job.started_at or job.granted_at or job.enqueued_at))
            avg = self._ema_duration.get(job.resource, self.default_eta_per_job_s)
            return round(max(1.0, avg - elapsed), 1)
        if job.state != "queued":
            return None
        active = self._active_jobs(job.resource)
        avg = self._ema_duration.get(job.resource, self.default_eta_per_job_s)
        active_rem = 0.0
        if active:
            rems = []
            for a in active:
                if a.eta_remaining_s is not None:
                    rems.append(max(0.0, float(a.eta_remaining_s)))
                else:
                    el = max(0.0, now - (a.started_at or a.granted_at or a.enqueued_at))
                    rems.append(max(1.0, avg - el))
            active_rem = min(rems)
        slots = self.gpu_slots if job.resource == "gpu" else self.cpu_slots
        ahead_batches = max(0, position - 1) / float(max(1, slots))
        return round(max(1.0, active_rem + ahead_batches * avg), 1)

    def _position_for(self, job: JobRecord, now: float) -> int:
        if job.state in _ACTIVE_STATES:
            return 0
        if job.state != "queued":
            return 0
        ordered = self._queued_jobs(job.resource, now)
        for idx, item in enumerate(ordered, start=1):
            if item.job_id == job.job_id:
                return idx
        return 0

    def _job_to_dict(self, job: JobRecord, now: float) -> dict:
        pos = self._position_for(job, now)
        wait_s = round(max(0.0, (job.granted_at or now) - job.enqueued_at), 2)
        eta_s = self._estimate_eta(job, pos, now)
        return {
            "job_id": job.job_id,
            "client_id": job.client_id,
            "model": job.model,
            "resource": job.resource,
            "state": job.state,
            "priority": job.priority,
            "position": pos,
            "wait_s": wait_s,
            "eta_s": eta_s,
            "enqueued_at": job.enqueued_at,
            "granted_at": job.granted_at,
            "started_at": job.started_at,
            "lease_id": job.lease_id,
            "lease_expires_at": job.lease_expires_at,
            "channel_hint": job.channel_hint,
            "error_code": job.error_code,
        }

    def _job_event_payload(self, job: JobRecord) -> dict:
        now = float(self._clock())
        base = self._job_to_dict(job, now)
        if job.error_detail:
            base["detail"] = job.error_detail
        return base

    def _grant_job(self, job: JobRecord, now: float) -> None:
        job.state = "granted"
        job.granted_at = now
        job.lease_id = f"lease_{uuid.uuid4().hex[:10]}"
        job.lease_expires_at = now + self.lease_ttl_s
        self._emit("job.granted", self._job_event_payload(job))

    def _schedule_next(self, resource: str, now: float) -> list[JobRecord]:
        granted: list[JobRecord] = []
        while True:
            queued = self._queued_jobs(resource, now)
            if not queued:
                break
            candidate = queued[0]
            if not self._can_grant(candidate, now):
                break
            self._grant_job(candidate, now)
            granted.append(candidate)
        if granted:
            self._emit("queue.updated", self.queue_snapshot())
        return granted

    def _emit_wait_timer(self, job: JobRecord, pos: int, now: float) -> None:
        active = self._active_jobs(job.resource)
        holder = active[0].client_id if active else None
        wait_s = round(max(0.0, now - job.enqueued_at), 1)
        eta_s = self._estimate_eta(job, pos, now)
        eta_txt = f"~{int(round(eta_s))}s" if eta_s is not None else "unknown"
        res_label = job.resource.upper()
        job.last_wait_timer_at = now
        job.last_reported_position = pos
        self._emit(
            "job.wait_timer",
            {
                "job_id": job.job_id,
                "client_id": job.client_id,
                "model": job.model,
                "resource": job.resource,
                "position": pos,
                "ahead_count": pos,
                "wait_s": wait_s,
                "eta_s": eta_s,
                "holder_client_id": holder,
                "channel_hint": job.channel_hint,
                "message": f"{res_label} is busy (position #{pos}, {eta_txt} remaining).",
            },
        )

    def _maybe_request_idle_clear(self, job: JobRecord, now: float) -> None:
        if not self.auto_clear_idle or job.resource != "gpu":
            return
        for client in self._clients.values():
            if client.client_id == job.client_id:
                continue
            if "clear-idle-weights" not in client.capabilities:
                continue
            idle_models = [m for m in client.resident_models if not m.get("busy")]
            if not idle_models:
                continue
            # Avoid duplicate pending commands for the same target client
            already_pending = any(
                c.target_client_id == client.client_id and c.status == "pending"
                for c in self._commands.values()
            )
            if already_pending:
                continue
            self.request_clear_idle_weights(
                target_client_id=client.client_id,
                requested_by=job.client_id,
                reason=f"Queued GPU job {job.job_id} ({job.model or 'work'}) needs VRAM",
                needed_vram_bytes=job.estimated_vram_bytes,
            )

    # --- Job lifecycle API ---------------------------------------------------------------------------

    def submit_job(
        self,
        *,
        client_id: str,
        resource: str,
        model: str = "",
        estimated_vram_bytes: int = 0,
        priority: int = 0,
        label: str = "",
        max_wait_s: float | None = None,
        allow_partial_offload: bool = False,
        channel_hint: dict | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[dict, int]:
        if self._shutting_down:
            raise BrokerError(SchedulerErrorCode.BROKER_SHUTTING_DOWN)
        cid = str(client_id or "").strip()
        res = str(resource or "").strip().lower()
        if res not in _VALID_RESOURCES:
            raise BrokerError(
                SchedulerErrorCode.INVALID_REQUEST,
                f"resource must be 'gpu' or 'cpu', got {resource!r}.",
            )
        try:
            prio = int(priority)
        except (TypeError, ValueError):
            raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "priority must be an integer.")
        if prio < -10 or prio > 10:
            raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "priority must be between -10 and 10.")
        try:
            est_vram = int(estimated_vram_bytes or 0)
        except (TypeError, ValueError):
            raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "estimated_vram_bytes must be an integer.")
        if est_vram < 0:
            raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "estimated_vram_bytes must be >= 0.")

        wait_cap = self.default_max_wait_s if max_wait_s is None else float(max_wait_s)
        if wait_cap < 0:
            raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "max_wait_s must be >= 0.")

        now = float(self._clock())
        with self._lock:
            client = self._clients.get(cid)
            if client is None:
                raise BrokerError(SchedulerErrorCode.UNKNOWN_CLIENT, f"Client '{cid}' is not registered.")
            client.last_seen = now

            # Idempotency check for non-terminal jobs
            if idempotency_key:
                for existing in self._jobs.values():
                    if (
                        existing.client_id == cid
                        and existing.idempotency_key == idempotency_key
                        and existing.state not in _TERMINAL_STATES
                    ):
                        status = 201 if existing.state in _ACTIVE_STATES else 202
                        return self._job_to_dict(existing, now), status

            # Static VRAM impossibility check (model-too-big)
            if (
                res == "gpu"
                and est_vram > 0
                and self.gpu_vram_total_bytes is not None
                and not allow_partial_offload
                and "partial-offload" not in client.capabilities
            ):
                budget = max(0, self.gpu_vram_total_bytes - self.gpu_vram_reserve_bytes)
                if est_vram > budget:
                    raise BrokerError(
                        SchedulerErrorCode.MODEL_TOO_BIG,
                        f"Model {model or 'job'} requires {est_vram / GIB:.1f} GB VRAM, "
                        f"exceeding usable GPU VRAM budget ({budget / GIB:.1f} GB).",
                    )

            pending_count = sum(1 for j in self._jobs.values() if j.state == "queued")
            if pending_count >= self.max_queue_size:
                raise BrokerError(
                    SchedulerErrorCode.QUEUE_FULL,
                    f"Queue reached hard cap ({self.max_queue_size} pending jobs).",
                )

            self._enqueued_seq += 1
            job = JobRecord(
                job_id=f"job_{uuid.uuid4().hex[:12]}",
                client_id=cid,
                resource=res,
                model=str(model or ""),
                priority=prio,
                enqueued_seq=self._enqueued_seq,
                enqueued_at=now,
                estimated_vram_bytes=est_vram,
                label=str(label or "")[:200],
                max_wait_s=wait_cap,
                allow_partial_offload=bool(allow_partial_offload),
                channel_hint=dict(channel_hint) if isinstance(channel_hint, dict) else None,
                idempotency_key=str(idempotency_key) if idempotency_key else None,
            )
            self._jobs[job.job_id] = job

            if self._can_grant(job, now):
                self._grant_job(job, now)
                self._emit("queue.updated", self.queue_snapshot())
                return self._job_to_dict(job, now), 201

            # Busy -> ALWAYS queue, never cancel!
            payload = self._job_to_dict(job, now)
            self._emit("job.queued", payload)
            self._emit_wait_timer(job, payload["position"], now)
            self._emit("queue.updated", self.queue_snapshot())
            self._maybe_request_idle_clear(job, now)
            return payload, 202

    def get_job(self, job_id: str) -> dict:
        now = float(self._clock())
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise BrokerError(SchedulerErrorCode.JOB_NOT_FOUND, f"No job '{job_id}'.")
            return self._job_to_dict(job, now)

    def _validate_lease(self, job: JobRecord, client_id: str, lease_id: str, now: float) -> None:
        if job.client_id != client_id:
            raise BrokerError(SchedulerErrorCode.LEASE_MISMATCH, "client_id does not own this job.")
        if job.state == "expired" and job.error_code == SchedulerErrorCode.LEASE_EXPIRED.value:
            raise BrokerError(SchedulerErrorCode.LEASE_EXPIRED)
        if job.state not in _ACTIVE_STATES:
            raise BrokerError(
                SchedulerErrorCode.INVALID_STATE_TRANSITION,
                f"Job is in state '{job.state}', expected granted or running.",
            )
        if job.lease_expires_at is not None and now >= job.lease_expires_at:
            self._expire_lease(job, now)
            raise BrokerError(SchedulerErrorCode.LEASE_EXPIRED)
        if not lease_id or job.lease_id != lease_id:
            raise BrokerError(SchedulerErrorCode.LEASE_MISMATCH)

    def ack_job(
        self,
        job_id: str,
        *,
        client_id: str,
        lease_id: str,
        vram_used_bytes: int | None = None,
    ) -> dict:
        now = float(self._clock())
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise BrokerError(SchedulerErrorCode.JOB_NOT_FOUND, f"No job '{job_id}'.")
            self._validate_lease(job, client_id, lease_id, now)
            job.state = "running"
            if job.started_at is None:
                job.started_at = now
            job.lease_expires_at = now + self.lease_ttl_s
            if vram_used_bytes is not None:
                job.vram_used_bytes = max(0, int(vram_used_bytes))
            self._emit("job.started", self._job_event_payload(job))
            self._emit("queue.updated", self.queue_snapshot())
            return self._job_to_dict(job, now)

    def heartbeat_job(
        self,
        job_id: str,
        *,
        client_id: str,
        lease_id: str,
        state: str | None = None,
        progress_pct: float | None = None,
        eta_remaining_s: float | None = None,
        vram_used_bytes: int | None = None,
    ) -> dict:
        now = float(self._clock())
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise BrokerError(SchedulerErrorCode.JOB_NOT_FOUND, f"No job '{job_id}'.")
            self._validate_lease(job, client_id, lease_id, now)
            if state == "running" and job.state == "granted":
                job.state = "running"
                job.started_at = now
                self._emit("job.started", self._job_event_payload(job))
            job.lease_expires_at = now + self.lease_ttl_s
            if progress_pct is not None:
                job.progress_pct = max(0.0, min(100.0, float(progress_pct)))
            if eta_remaining_s is not None:
                job.eta_remaining_s = max(0.0, float(eta_remaining_s))
            if vram_used_bytes is not None:
                job.vram_used_bytes = max(0, int(vram_used_bytes))
            client = self._clients.get(client_id)
            if client is not None:
                client.last_seen = now
            return {
                "job_id": job.job_id,
                "lease_id": job.lease_id,
                "lease_expires_at": job.lease_expires_at,
                "state": job.state,
            }

    def release_job(
        self,
        job_id: str,
        *,
        client_id: str,
        lease_id: str,
        outcome: str = "completed",
        error_code: str | None = None,
        detail: str = "",
        duration_s: float | None = None,
    ) -> dict:
        if outcome not in ("completed", "failed"):
            raise BrokerError(
                SchedulerErrorCode.INVALID_REQUEST,
                "outcome must be 'completed' or 'failed'.",
            )
        now = float(self._clock())
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise BrokerError(SchedulerErrorCode.JOB_NOT_FOUND, f"No job '{job_id}'.")
            self._validate_lease(job, client_id, lease_id, now)
            job.state = outcome
            job.finished_at = now
            dur = (
                float(duration_s)
                if duration_s is not None
                else max(0.0, now - (job.started_at or job.granted_at or job.enqueued_at))
            )
            if outcome == "completed" and dur > 0:
                prev = self._ema_duration.get(job.resource, self.default_eta_per_job_s)
                self._ema_duration[job.resource] = 0.7 * prev + 0.3 * dur
            if outcome == "failed":
                parsed = parse_error_code(error_code)
                job.error_code = parsed.value if parsed else SchedulerErrorCode.INTERNAL_ERROR.value
                job.error_detail = str(detail or "")
                self._emit("job.failed", self._job_event_payload(job))
            else:
                payload = self._job_event_payload(job)
                payload["outcome"] = outcome
                payload["duration_s"] = round(dur, 2)
                self._emit("job.released", payload)

            self._schedule_next(job.resource, now)
            self._emit("queue.updated", self.queue_snapshot())
            return self._job_to_dict(job, now)

    def cancel_job(self, job_id: str, *, client_id: str | None = None) -> dict:
        now = float(self._clock())
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise BrokerError(SchedulerErrorCode.JOB_NOT_FOUND, f"No job '{job_id}'.")
            if client_id and job.client_id != client_id:
                raise BrokerError(SchedulerErrorCode.LEASE_MISMATCH, "client_id does not own this job.")
            if job.state in _TERMINAL_STATES:
                raise BrokerError(
                    SchedulerErrorCode.INVALID_STATE_TRANSITION,
                    f"Job is already terminal ({job.state}).",
                )
            was_active = job.state in _ACTIVE_STATES
            job.state = "cancelled"
            job.finished_at = now
            self._emit("job.released", {**self._job_event_payload(job), "outcome": "cancelled", "duration_s": 0.0})
            if was_active:
                self._schedule_next(job.resource, now)
            self._emit("queue.updated", self.queue_snapshot())
            return self._job_to_dict(job, now)

    # --- Maintenance tick (lease expiry, timeouts, wait timers) --------------------------------------

    def _expire_lease(self, job: JobRecord, now: float) -> None:
        job.state = "expired"
        job.finished_at = now
        job.error_code = SchedulerErrorCode.LEASE_EXPIRED.value
        job.error_detail = "Job lease expired without heartbeat."
        self._emit("job.failed", self._job_event_payload(job))
        self._schedule_next(job.resource, now)
        self._emit("queue.updated", self.queue_snapshot())

    def tick(self) -> dict:
        """Advance broker timers: expire leases/timeouts/commands and emit wait timers."""
        now = float(self._clock())
        expired_leases = 0
        expired_waits = 0
        timers_emitted = 0
        with self._lock:
            # 1. Lease expirations
            for job in list(self._jobs.values()):
                if job.state in _ACTIVE_STATES and job.lease_expires_at is not None and now >= job.lease_expires_at:
                    self._expire_lease(job, now)
                    expired_leases += 1

            # 2. Queue wait timeouts
            queue_changed = False
            for job in list(self._jobs.values()):
                if job.state == "queued" and job.max_wait_s > 0 and (now - job.enqueued_at) >= job.max_wait_s:
                    job.state = "expired"
                    job.finished_at = now
                    job.error_code = SchedulerErrorCode.QUEUE_TIMEOUT.value
                    job.error_detail = f"Job waited longer than max_wait_s ({job.max_wait_s}s)."
                    self._emit("job.failed", self._job_event_payload(job))
                    expired_waits += 1
                    queue_changed = True
            if queue_changed:
                self._emit("queue.updated", self.queue_snapshot())

            # 3. Wait timer events for queued jobs
            for res in ("gpu", "cpu"):
                ordered = self._queued_jobs(res, now)
                for pos, job in enumerate(ordered, start=1):
                    pos_changed = pos != job.last_reported_position
                    interval_due = (now - job.last_wait_timer_at) >= self.wait_timer_interval_s
                    if pos_changed or interval_due:
                        self._emit_wait_timer(job, pos, now)
                        timers_emitted += 1

            # 4. Command deadlines
            for cmd in list(self._commands.values()):
                if cmd.status == "pending" and now >= cmd.deadline_at:
                    cmd.status = "failed"
                    cmd.error_code = SchedulerErrorCode.GPU_SHARE_TIMEOUT.value
                    cmd.detail = "Target client did not acknowledge clear-idle-weights before deadline."
                    cmd.acked_at = now
                    self._emit("command.ack", cmd.to_dict())

        return {
            "expired_leases": expired_leases,
            "expired_waits": expired_waits,
            "timers_emitted": timers_emitted,
        }

    # --- Two-way clear-idle-weights ------------------------------------------------------------------

    def request_clear_idle_weights(
        self,
        *,
        target_client_id: str,
        requested_by: str = "waerhouse",
        reason: str = "",
        needed_vram_bytes: int = 0,
        min_residency_s: float = 45.0,
        grace_s: float = 5.0,
        timeout_s: float = 30.0,
    ) -> tuple[dict, int]:
        target = str(target_client_id or "").strip()
        if not target:
            raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "target_client_id is required.")
        now = float(self._clock())
        cmd_id = f"cmd_{uuid.uuid4().hex[:12]}"

        # Inbound: client asks Waerhouse itself to clear its own idle models
        if target == "waerhouse":
            result = self._local_unload_fn(
                int(needed_vram_bytes or 0),
                float(min_residency_s),
                float(grace_s),
            )
            cmd = CommandRecord(
                command_id=cmd_id,
                type="clear_idle_weights",
                target_client_id="waerhouse",
                requested_by=str(requested_by or "client"),
                reason=str(reason or ""),
                needed_vram_bytes=max(0, int(needed_vram_bytes or 0)),
                min_residency_s=max(0.0, float(min_residency_s)),
                grace_s=max(0.0, float(grace_s)),
                created_at=now,
                deadline_at=now + max(1.0, float(timeout_s)),
                status=str(result.get("status") or "ok"),
                freed_vram_bytes=max(0, int(result.get("freed_vram_bytes") or 0)),
                unloaded_models=list(result.get("unloaded_models") or []),
                error_code=result.get("error_code"),
                detail=str(result.get("detail") or ""),
                retry_after_s=result.get("retry_after_s"),
                acked_at=now,
            )
            with self._lock:
                self._commands[cmd_id] = cmd
                self._emit("command.ack", cmd.to_dict())
            return cmd.to_dict(), 200

        # Outbound: Waerhouse (or another client) asks a registered client to clear idle weights
        with self._lock:
            if target not in self._clients:
                raise BrokerError(SchedulerErrorCode.UNKNOWN_CLIENT, f"Target client '{target}' is not registered.")
            cmd = CommandRecord(
                command_id=cmd_id,
                type="clear_idle_weights",
                target_client_id=target,
                requested_by=str(requested_by or "waerhouse"),
                reason=str(reason or ""),
                needed_vram_bytes=max(0, int(needed_vram_bytes or 0)),
                min_residency_s=max(0.0, float(min_residency_s)),
                grace_s=max(0.0, float(grace_s)),
                created_at=now,
                deadline_at=now + max(1.0, float(timeout_s)),
            )
            self._commands[cmd_id] = cmd
            self._emit(
                "command.clear_idle_weights",
                {
                    "command_id": cmd.command_id,
                    "type": cmd.type,
                    "target_client_id": cmd.target_client_id,
                    "requested_by": cmd.requested_by,
                    "reason": cmd.reason,
                    "needed_vram_bytes": cmd.needed_vram_bytes,
                    "min_residency_s": cmd.min_residency_s,
                    "grace_s": cmd.grace_s,
                    "deadline_at": cmd.deadline_at,
                },
            )
            return cmd.to_dict(), 202

    def ack_command(
        self,
        command_id: str,
        *,
        client_id: str,
        status: str,
        freed_vram_bytes: int = 0,
        unloaded_models: list[str] | None = None,
        error_code: str | None = None,
        detail: str = "",
        retry_after_s: float | None = None,
    ) -> dict:
        if status not in ("ok", "busy", "deferred", "failed"):
            raise BrokerError(
                SchedulerErrorCode.INVALID_REQUEST,
                "status must be one of 'ok', 'busy', 'deferred', 'failed'.",
            )
        now = float(self._clock())
        with self._lock:
            cmd = self._commands.get(command_id)
            if cmd is None:
                raise BrokerError(SchedulerErrorCode.COMMAND_NOT_FOUND, f"No command '{command_id}'.")
            if cmd.target_client_id != client_id:
                raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "client_id does not match command target.")
            cmd.status = status
            cmd.freed_vram_bytes = max(0, int(freed_vram_bytes or 0))
            cmd.unloaded_models = [str(m) for m in (unloaded_models or [])]
            if status == "failed":
                parsed = parse_error_code(error_code)
                cmd.error_code = parsed.value if parsed else SchedulerErrorCode.IDLE_UNLOAD_FAILED.value
            else:
                cmd.error_code = None
            cmd.detail = str(detail or "")
            cmd.retry_after_s = float(retry_after_s) if retry_after_s is not None else None
            cmd.acked_at = now

            # Update client's resident_models if any models were unloaded
            client = self._clients.get(client_id)
            if client is not None and cmd.unloaded_models:
                dropped = set(cmd.unloaded_models)
                client.resident_models = [
                    m for m in client.resident_models if str(m.get("model") or "") not in dropped
                ]

            payload = cmd.to_dict()
            self._emit("command.ack", payload)
            return payload

    # --- UI Snapshots --------------------------------------------------------------------------------

    def queue_snapshot(self) -> dict:
        """Exact shape for GET /api/v1/queue (and /v1/queue)."""
        now = float(self._clock())
        with self._lock:
            entries: list[dict] = []
            for res in ("gpu", "cpu"):
                for job in self._active_jobs(res):
                    entries.append(
                        {
                            "job_id": job.job_id,
                            "client_id": job.client_id,
                            "model": job.model,
                            "resource": job.resource,
                            "state": job.state,
                            "position": 0,
                            "wait_s": round(max(0.0, (job.granted_at or now) - job.enqueued_at), 2),
                            "eta_s": self._estimate_eta(job, 0, now),
                            "enqueued_at": job.enqueued_at,
                        }
                    )
                for pos, job in enumerate(self._queued_jobs(res, now), start=1):
                    entries.append(
                        {
                            "job_id": job.job_id,
                            "client_id": job.client_id,
                            "model": job.model,
                            "resource": job.resource,
                            "state": job.state,
                            "position": pos,
                            "wait_s": round(max(0.0, now - job.enqueued_at), 2),
                            "eta_s": self._estimate_eta(job, pos, now),
                            "enqueued_at": job.enqueued_at,
                        }
                    )
            return {"entries": entries, "ts": now}

    def resources_snapshot(self) -> dict:
        """Exact shape for GET /api/v1/resources (and /v1/resources)."""
        if self._resource_probe_fn is not None:
            return self._resource_probe_fn()
        with self._lock:
            tracked = 0
            for j in self._jobs.values():
                if j.resource == "gpu" and j.state in _ACTIVE_STATES:
                    tracked += int(j.vram_used_bytes or j.estimated_vram_bytes or 0)
            for c in self._clients.values():
                for m in c.resident_models:
                    tracked = max(tracked, int(m.get("vram_bytes") or 0))
        return probe_resources(
            clock=self._clock,
            tracked_vram_bytes=tracked if tracked > 0 else None,
        )

    def shutdown(self) -> None:
        with self._lock:
            self._shutting_down = True


_GLOBAL_LOCK = threading.Lock()
_GLOBAL_BROKER: SchedulerBroker | None = None


def get_broker() -> SchedulerBroker:
    global _GLOBAL_BROKER
    with _GLOBAL_LOCK:
        if _GLOBAL_BROKER is None:
            _GLOBAL_BROKER = SchedulerBroker()
        return _GLOBAL_BROKER


def set_broker(broker: SchedulerBroker | None) -> None:
    global _GLOBAL_BROKER
    with _GLOBAL_LOCK:
        _GLOBAL_BROKER = broker
