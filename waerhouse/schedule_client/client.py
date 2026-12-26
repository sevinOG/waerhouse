"""Scheduling client: register, queue, heartbeats, wait timers, idle unload.

``schedule`` maps the Phase 1 sketch onto protocol v1 ``POST /api/v1/jobs``.
A busy GPU queues work; it is never treated as an error. Cancel is sent only
when the caller passes ``user_stop=True``. Heartbeats keep a granted or
running lease alive for waits longer than the 600 s bridge reply deadline.
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from typing import Any, AsyncIterator, Callable

from waerhouse.schedule_client.backoff import reconnect_delay_s
from waerhouse.schedule_client.errors import (
    AuthError,
    ConnectionLost,
    ProtocolError,
    ScheduleError,
    WaitTimeout,
)
from waerhouse.schedule_client.http_transport import HttpSseTransport
from waerhouse.schedule_client.logutil import emit
from waerhouse.schedule_client.protocol import (
    DEFAULT_HEARTBEAT_S,
    DEFAULT_LEASE_TTL_S,
    KIND_RESOURCE,
    PATHS,
    PROTOCOL_VERSION,
    canonical_error,
    is_retryable,
    origin_to_channel_hint,
    vram_mb_to_bytes,
)

WaitHandler = Callable[[dict], Any]
ClearHandler = Callable[[dict], Any]


def _path(template: str, **parts: str) -> str:
    out = template
    for key, value in parts.items():
        out = out.replace("{" + key + "}", str(value))
    return out


class Job:
    def __init__(self, client: "SchedulerClient", record: dict, *, client_req_id: str):
        self._client = client
        self.record = dict(record or {})
        self.job_id = str(self.record.get("job_id") or "")
        self.client_req_id = client_req_id
        self._queue: asyncio.Queue = asyncio.Queue()
        self._terminal: dict | None = None
        self._started = asyncio.Event()
        self._lease_id = self.record.get("lease_id")
        self._heartbeat_task: asyncio.Task | None = None

    def _push(self, event: dict) -> None:
        if self._terminal is not None:
            return
        kind = event.get("type")
        if kind in {"done", "error"}:
            self._terminal = event
        if kind == "started":
            self._started.set()
        self._queue.put_nowait(event)

    async def events(self) -> AsyncIterator[dict]:
        """Yield ``queued|started|done|error`` until a terminal event."""
        while True:
            event = await self._queue.get()
            yield event
            if event.get("type") in {"done", "error"}:
                return

    async def wait_started(self, timeout: float | None = None) -> dict:
        try:
            await asyncio.wait_for(self._started.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise WaitTimeout("wait timer elapsed; job stays queued", job_id=self.job_id) from exc
        if self._terminal and self._terminal.get("type") == "error":
            raise ScheduleError(
                self._terminal.get("code") or "error",
                self._terminal.get("message") or "",
                retryable=bool(self._terminal.get("retryable")),
                job_id=self.job_id,
            )
        return {"type": "started", "job_id": self.job_id, "started_at": self.record.get("started_at")}

    async def cancel(self, *, user_stop: bool = False) -> dict:
        return await self._client.cancel(self, user_stop=user_stop)

    async def release(
        self,
        *,
        outcome: str = "completed",
        error_code: str | None = None,
        detail: str = "",
        duration_s: float | None = None,
    ) -> dict:
        return await self._client.release(
            self, outcome=outcome, error_code=error_code, detail=detail, duration_s=duration_s
        )


class SchedulerClient:
    def __init__(
        self,
        base_url: str = "",
        token: str = "",
        *,
        client_id: str = "trade",
        kind: str | None = None,
        transport=None,
        log: Callable | None = None,
        auto_reconnect: bool = True,
        capabilities: list[str] | None = None,
    ):
        self.client_id = str(client_id or "trade")
        self.kind = str(kind or self.client_id)
        self._log = log
        self._auto_reconnect = bool(auto_reconnect)
        self._capabilities = list(capabilities or ["gpu", "cpu", "clear-idle-weights", "wait-timers"])
        if transport is not None:
            self.transport = transport
        else:
            self.transport = HttpSseTransport(base_url, token, log=log)
        self._token_set = bool(token) or transport is not None
        self._jobs: dict[str, Job] = {}
        self._wait_handlers: list[WaitHandler] = []
        self._clear_handlers: list[ClearHandler] = []
        self._event_task: asyncio.Task | None = None
        self._closed = False
        self._since = 0
        self.session: dict = {}
        self.heartbeat_interval_s = DEFAULT_HEARTBEAT_S
        self.lease_ttl_s = DEFAULT_LEASE_TTL_S
        self._lock = asyncio.Lock()

    def __repr__(self) -> str:
        return f"SchedulerClient(client_id={self.client_id!r}, token={'set' if self._token_set else 'missing'})"

    def on_wait(self, handler: WaitHandler) -> None:
        self._wait_handlers.append(handler)

    def on_clear_idle_weights(self, handler: ClearHandler) -> None:
        self._clear_handlers.append(handler)

    async def start(self) -> dict:
        self._closed = False
        await self.transport.start()
        status, body = await self.transport.request(
            "POST",
            PATHS["register"],
            {
                "client_id": self.client_id,
                "kind": self.kind if self.kind in {"eche", "trade", "ui", "worker", "other"} else "other",
                "protocol_version": PROTOCOL_VERSION,
                "capabilities": self._capabilities,
            },
        )
        if status >= 400:
            self._raise_http(status, body)
        self.session = body
        self.heartbeat_interval_s = float(body.get("heartbeat_interval_s") or DEFAULT_HEARTBEAT_S)
        self.lease_ttl_s = float(body.get("lease_ttl_s") or DEFAULT_LEASE_TTL_S)
        self._event_task = asyncio.create_task(self._event_loop(), name="schedule-events")
        # Give the SSE reader a moment to subscribe before the first job.
        await asyncio.sleep(0.05)
        emit(self._log, "info", "registered", client_id=self.client_id)
        return body

    async def close(self) -> None:
        self._closed = True
        if self._event_task is not None:
            self._event_task.cancel()
            try:
                await self._event_task
            except (asyncio.CancelledError, Exception):
                pass
            self._event_task = None
        for job in list(self._jobs.values()):
            if job._heartbeat_task is not None:
                job._heartbeat_task.cancel()
        try:
            await self.transport.request("DELETE", _path(PATHS["unregister"], client_id=self.client_id), None)
        except Exception:
            pass
        await self.transport.close()

    async def schedule(
        self,
        kind: str,
        origin: dict | None = None,
        priority: int = 0,
        *,
        client_req_id: str | None = None,
        est_vram_mb=None,
        resource: str | None = None,
        model: str = "",
        max_wait_s: float | None = None,
        label: str = "",
    ) -> Job:
        req_id = str(client_req_id or uuid.uuid4().hex)
        job_kind = str(kind or "chat")
        body = {
            "client_id": self.client_id,
            "resource": resource or KIND_RESOURCE.get(job_kind, "gpu"),
            "model": str(model or ""),
            "priority": int(priority or 0),
            "label": str(label or job_kind)[:200],
            "idempotency_key": req_id,
        }
        hint = origin_to_channel_hint(origin)
        if hint:
            body["channel_hint"] = hint
        vram = vram_mb_to_bytes(est_vram_mb)
        if vram is not None:
            body["estimated_vram_bytes"] = vram
        if max_wait_s is not None:
            body["max_wait_s"] = float(max_wait_s)
        status, record = await self.transport.request("POST", PATHS["jobs"], body)
        if status >= 400:
            self._raise_http(status, record, request_id=req_id)
        job = Job(self, record, client_req_id=req_id)
        self._jobs[job.job_id] = job
        state = str(record.get("state") or "")
        if state == "queued":
            queued = {
                "type": "queued",
                "job_id": job.job_id,
                "client_req_id": req_id,
                "position": record.get("position"),
                "eta_s": record.get("eta_s"),
                "channel_hint": record.get("channel_hint"),
            }
            job._push(queued)
            await self._fire_wait(queued)
        elif state in {"granted", "running"}:
            await self._on_granted(job, record)
        emit(self._log, "info", "scheduled", job_id=job.job_id, state=state)
        return job

    async def cancel(self, job: Job | str, *, user_stop: bool = False) -> dict:
        if not user_stop:
            raise ScheduleError(
                "invalid-request",
                "cancel is sent only on explicit user Stop",
                retryable=False,
            )
        target = job if isinstance(job, Job) else self._jobs.get(str(job))
        job_id = target.job_id if isinstance(target, Job) else str(job)
        status, body = await self.transport.request(
            "POST",
            _path(PATHS["cancel"], job_id=job_id),
            {"client_id": self.client_id},
        )
        if status >= 400:
            self._raise_http(status, body, job_id=job_id)
        if isinstance(target, Job):
            target._push(
                {
                    "type": "error",
                    "job_id": job_id,
                    "code": "cancelled",
                    "message": "cancelled by user",
                    "retryable": False,
                }
            )
        return body

    async def release(
        self,
        job: Job,
        *,
        outcome: str = "completed",
        error_code: str | None = None,
        detail: str = "",
        duration_s: float | None = None,
    ) -> dict:
        if job._heartbeat_task is not None:
            job._heartbeat_task.cancel()
            job._heartbeat_task = None
        payload = {
            "client_id": self.client_id,
            "lease_id": job._lease_id,
            "outcome": outcome,
            "error_code": error_code,
            "detail": detail,
            "duration_s": duration_s,
        }
        status, body = await self.transport.request(
            "POST",
            _path(PATHS["release"], job_id=job.job_id),
            payload,
        )
        if status >= 400:
            self._raise_http(status, body, job_id=job.job_id)
        if outcome == "completed":
            job._push({"type": "done", "job_id": job.job_id, "result_ref": body.get("result_ref")})
        else:
            code = canonical_error(error_code or "internal-error")
            job._push(
                {
                    "type": "error",
                    "job_id": job.job_id,
                    "code": code,
                    "message": detail or code,
                    "retryable": is_retryable(code),
                }
            )
        return body

    async def clear_idle_weights(self, *, target_client_id: str = "waerhouse", reason: str = "") -> dict:
        status, body = await self.transport.request(
            "POST",
            PATHS["clear"],
            {
                "target_client_id": target_client_id,
                "requested_by": self.client_id,
                "reason": reason,
            },
        )
        if status >= 400:
            self._raise_http(status, body)
        return body

    async def _event_loop(self) -> None:
        attempt = 0
        while not self._closed:
            try:
                async for event in self.transport.events(client_id=self.client_id, since=self._since):
                    attempt = 0
                    await self._dispatch(event)
                if self._closed or not self._auto_reconnect:
                    return
            except AuthError:
                emit(self._log, "warning", "event stream unauthorized")
                return
            except asyncio.CancelledError:
                return
            except Exception as exc:
                emit(self._log, "warning", "event stream dropped", error=type(exc).__name__)
                if self._closed or not self._auto_reconnect:
                    return
            attempt += 1
            delay = reconnect_delay_s(attempt)
            emit(self._log, "info", "reconnect backoff", attempt=attempt, delay_s=round(delay, 3))
            await asyncio.sleep(delay)
            try:
                await self.transport.request(
                    "POST",
                    PATHS["register"],
                    {
                        "client_id": self.client_id,
                        "kind": self.kind if self.kind in {"eche", "trade", "ui", "worker", "other"} else "other",
                        "protocol_version": PROTOCOL_VERSION,
                        "capabilities": self._capabilities,
                    },
                )
            except Exception:
                pass

    async def _dispatch(self, envelope: dict) -> None:
        if not isinstance(envelope, dict):
            return
        seq = envelope.get("seq")
        if isinstance(seq, int) and seq > self._since:
            self._since = seq
        name = str(envelope.get("event") or envelope.get("type") or "")
        data = envelope.get("data") if isinstance(envelope.get("data"), dict) else envelope
        if name in {"job.queued", "job.wait_timer"}:
            await self._on_queued(data, wait=name == "job.wait_timer")
        elif name == "job.granted":
            job = self._jobs.get(str(data.get("job_id") or ""))
            if job is not None:
                await self._on_granted(job, data)
        elif name == "job.started":
            job = self._jobs.get(str(data.get("job_id") or ""))
            if job is not None and not job._started.is_set():
                job.record["started_at"] = data.get("started_at") or data.get("ts") or time.time()
                job._push({"type": "started", "job_id": job.job_id, "started_at": job.record.get("started_at")})
        elif name == "job.released":
            job = self._jobs.get(str(data.get("job_id") or ""))
            if job is not None:
                job._push({"type": "done", "job_id": job.job_id, "result_ref": data.get("result_ref")})
        elif name == "job.failed":
            job = self._jobs.get(str(data.get("job_id") or ""))
            if job is not None:
                code = canonical_error(data.get("error_code") or data.get("code") or "internal-error")
                job._push(
                    {
                        "type": "error",
                        "job_id": job.job_id,
                        "code": code,
                        "message": str(data.get("detail") or data.get("message") or code),
                        "retryable": is_retryable(code, data.get("retryable")),
                    }
                )
        elif name == "command.clear_idle_weights":
            await self._on_clear(data)

    async def _on_queued(self, data: dict, *, wait: bool) -> None:
        job_id = str(data.get("job_id") or "")
        job = self._jobs.get(job_id)
        event = {
            "type": "queued",
            "job_id": job_id,
            "client_req_id": (job.client_req_id if job else data.get("idempotency_key")),
            "position": data.get("position"),
            "eta_s": data.get("eta_s"),
            "wait_s": data.get("wait_s"),
            "channel_hint": data.get("channel_hint"),
            "message": data.get("message"),
        }
        if job is not None:
            job._push(event)
        await self._fire_wait(event)

    async def _on_granted(self, job: Job, data: dict) -> None:
        if job._started.is_set():
            return
        job._lease_id = data.get("lease_id") or job._lease_id
        job.record.update({k: data.get(k) for k in ("lease_id", "lease_expires_at", "state") if k in data})
        status, body = await self.transport.request(
            "POST",
            _path(PATHS["ack"], job_id=job.job_id),
            {"client_id": self.client_id, "lease_id": job._lease_id},
        )
        if status >= 400:
            self._raise_http(status, body, job_id=job.job_id)
        job.record["started_at"] = body.get("started_at") or time.time()
        job.record["state"] = body.get("state") or "running"
        if job._heartbeat_task is None or job._heartbeat_task.done():
            job._heartbeat_task = asyncio.create_task(self._heartbeat_loop(job), name=f"hb-{job.job_id}")
        if not job._started.is_set():
            job._push({"type": "started", "job_id": job.job_id, "started_at": job.record.get("started_at")})

    async def _heartbeat_loop(self, job: Job) -> None:
        interval = max(0.2, float(self.heartbeat_interval_s))
        try:
            while not self._closed and job._terminal is None:
                await asyncio.sleep(interval)
                if job._terminal is not None or not job._lease_id:
                    return
                try:
                    status, body = await self.transport.request(
                        "POST",
                        _path(PATHS["heartbeat"], job_id=job.job_id),
                        {
                            "client_id": self.client_id,
                            "lease_id": job._lease_id,
                            "state": "running",
                        },
                    )
                    if status >= 400:
                        emit(self._log, "warning", "heartbeat rejected", job_id=job.job_id, status=status)
                        if status in {409, 410}:
                            return
                    elif isinstance(body, dict) and body.get("lease_expires_at"):
                        job.record["lease_expires_at"] = body.get("lease_expires_at")
                except Exception as exc:
                    emit(self._log, "warning", "heartbeat failed", error=type(exc).__name__)
        except asyncio.CancelledError:
            return

    async def _on_clear(self, data: dict) -> None:
        command_id = str(data.get("command_id") or "")
        result = {"status": "ok", "freed_vram_bytes": 0, "unloaded_models": [], "detail": ""}
        for handler in list(self._clear_handlers):
            try:
                outcome = handler(data)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            except Exception as exc:
                result = {
                    "status": "failed",
                    "error_code": "idle-unload-failed",
                    "detail": type(exc).__name__,
                    "freed_vram_bytes": 0,
                }
                break
            if isinstance(outcome, dict):
                result = _normalize_clear_ack(outcome)
                break
            if outcome is False:
                result = {"status": "busy", "freed_vram_bytes": 0, "detail": "client is busy"}
                break
        if command_id:
            try:
                await self.transport.request(
                    "POST",
                    _path(PATHS["command_ack"], command_id=command_id),
                    {"client_id": self.client_id, **result},
                )
            except Exception as exc:
                emit(self._log, "warning", "clear ack failed", error=type(exc).__name__)

    async def _fire_wait(self, event: dict) -> None:
        for handler in list(self._wait_handlers):
            try:
                outcome = handler(event)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                pass

    def _raise_http(self, status: int, body: dict, *, request_id: str | None = None, job_id: str | None = None) -> None:
        body = body if isinstance(body, dict) else {}
        code = canonical_error(body.get("error") or body.get("code") or "internal-error")
        detail = str(body.get("detail") or body.get("message") or code)
        retryable = body.get("retryable")
        if retryable is None:
            retryable = is_retryable(code)
        if status == 401 or code == "unauthorized":
            raise AuthError(detail, request_id=request_id)
        raise ScheduleError(code, detail, request_id=request_id, retryable=bool(retryable), job_id=job_id)


def _normalize_clear_ack(outcome: dict) -> dict:
    """Accept contract ack fields or the sketch ``unloaded/freed_mb`` shape."""
    if "status" in outcome:
        status = str(outcome.get("status") or "ok")
    elif outcome.get("unloaded") is True:
        status = "ok"
    elif outcome.get("unloaded") is False:
        status = "busy"
    else:
        status = "ok"
    freed = outcome.get("freed_vram_bytes")
    if freed is None and outcome.get("freed_mb") is not None:
        try:
            freed = int(float(outcome["freed_mb"]) * 1024 * 1024)
        except (TypeError, ValueError):
            freed = 0
    return {
        "status": status if status in {"ok", "busy", "deferred", "failed"} else "ok",
        "freed_vram_bytes": int(freed or 0),
        "unloaded_models": list(outcome.get("unloaded_models") or []),
        "error_code": outcome.get("error_code"),
        "detail": str(outcome.get("detail") or outcome.get("reason") or ""),
        "retry_after_s": outcome.get("retry_after_s"),
    }


async def run_when_started(job: Job, fn: Callable, *args, **kwargs):
    """Wait until the job starts, run ``fn``, then release the slot.

    A wait timeout is not used here: the job stays queued until grant or a
    broker failure. Cancel is never sent from this helper.
    """
    started = False
    async for event in job.events():
        kind = event.get("type")
        if kind == "queued":
            continue
        if kind == "error":
            raise ScheduleError(
                event.get("code") or "error",
                event.get("message") or "",
                retryable=bool(event.get("retryable")),
                job_id=job.job_id,
            )
        if kind == "started":
            started = True
            break
        if kind == "done":
            return event
    if not started:
        raise ConnectionLost("job ended before start", request_id=job.client_req_id)
    t0 = time.monotonic()
    try:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        await job.release(outcome="failed", error_code="internal-error", detail=type(exc).__name__, duration_s=time.monotonic() - t0)
        raise
    await job.release(outcome="completed", duration_s=time.monotonic() - t0)
    return result
