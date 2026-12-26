"""HTTP & SSE routes for Waerhouse Scheduler Protocol v1.

Mounted onto the aiohttp application in waerhouse/mobile/runtime.py under
canonical /api/v1/... paths AND exact 1:1 /v1/... aliases.
"""

from __future__ import annotations

import asyncio
import json
import time

from aiohttp import web

from waerhouse.scheduler_broker import SchedulerBroker
from waerhouse.scheduler_errors import BrokerError, SchedulerErrorCode


def _error_response(exc: BrokerError) -> web.Response:
    return web.json_response(exc.to_dict(), status=exc.http_status)


async def _read_json_obj(request: web.Request) -> dict:
    try:
        body = await request.json()
    except Exception:
        raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "Request body must be valid JSON.")
    if not isinstance(body, dict):
        raise BrokerError(SchedulerErrorCode.INVALID_REQUEST, "Request body must be a JSON object.")
    return body


def _parse_topics(raw: str | None) -> frozenset[str] | None:
    if not raw:
        return None
    parts = {p.strip().lower() for p in str(raw).split(",") if p.strip()}
    return frozenset(parts) if parts else None


def _parse_since(request: web.Request) -> int:
    raw = request.query.get("since") or request.headers.get("Last-Event-ID") or "0"
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def register_scheduler_routes(app: web.Application, broker: SchedulerBroker) -> None:
    async def get_resources(request: web.Request) -> web.Response:
        snap = await asyncio.to_thread(broker.resources_snapshot)
        return web.json_response(snap)

    async def get_queue(request: web.Request) -> web.Response:
        return web.json_response(broker.queue_snapshot())

    async def register_client(request: web.Request) -> web.Response:
        try:
            body = await _read_json_obj(request)
            res = broker.register_client(
                client_id=str(body.get("client_id") or ""),
                kind=str(body.get("kind") or ""),
                protocol_version=int(body.get("protocol_version", 1)),
                capabilities=body.get("capabilities"),
                pid=body.get("pid"),
                host=body.get("host"),
                resident_models=body.get("resident_models"),
            )
            return web.json_response(res, status=200)
        except BrokerError as exc:
            return _error_response(exc)
        except (TypeError, ValueError) as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def list_clients(request: web.Request) -> web.Response:
        return web.json_response({"clients": broker.list_clients(), "ts": time.time()})

    async def unregister_client(request: web.Request) -> web.Response:
        cid = request.match_info["client_id"]
        try:
            res = broker.unregister_client(cid)
            return web.json_response(res)
        except BrokerError as exc:
            return _error_response(exc)

    async def submit_job(request: web.Request) -> web.Response:
        try:
            body = await _read_json_obj(request)
            payload, status = broker.submit_job(
                client_id=str(body.get("client_id") or ""),
                resource=str(body.get("resource") or ""),
                model=str(body.get("model") or ""),
                estimated_vram_bytes=int(body.get("estimated_vram_bytes") or 0),
                priority=int(body.get("priority", 0)),
                label=str(body.get("label") or ""),
                max_wait_s=body.get("max_wait_s"),
                allow_partial_offload=bool(body.get("allow_partial_offload", False)),
                channel_hint=body.get("channel_hint"),
                idempotency_key=body.get("idempotency_key"),
            )
            return web.json_response(payload, status=status)
        except BrokerError as exc:
            return _error_response(exc)
        except (TypeError, ValueError) as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def get_job(request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        try:
            return web.json_response(broker.get_job(job_id))
        except BrokerError as exc:
            return _error_response(exc)

    async def ack_job(request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        try:
            body = await _read_json_obj(request)
            res = broker.ack_job(
                job_id,
                client_id=str(body.get("client_id") or ""),
                lease_id=str(body.get("lease_id") or ""),
                vram_used_bytes=body.get("vram_used_bytes"),
            )
            return web.json_response(res)
        except BrokerError as exc:
            return _error_response(exc)
        except (TypeError, ValueError) as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def heartbeat_job(request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        try:
            body = await _read_json_obj(request)
            res = broker.heartbeat_job(
                job_id,
                client_id=str(body.get("client_id") or ""),
                lease_id=str(body.get("lease_id") or ""),
                state=body.get("state"),
                progress_pct=body.get("progress_pct"),
                eta_remaining_s=body.get("eta_remaining_s"),
                vram_used_bytes=body.get("vram_used_bytes"),
            )
            return web.json_response(res)
        except BrokerError as exc:
            return _error_response(exc)
        except (TypeError, ValueError) as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def release_job(request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        try:
            body = await _read_json_obj(request)
            res = broker.release_job(
                job_id,
                client_id=str(body.get("client_id") or ""),
                lease_id=str(body.get("lease_id") or ""),
                outcome=str(body.get("outcome") or "completed"),
                error_code=body.get("error_code"),
                detail=str(body.get("detail") or ""),
                duration_s=body.get("duration_s"),
            )
            return web.json_response(res)
        except BrokerError as exc:
            return _error_response(exc)
        except (TypeError, ValueError) as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def cancel_job(request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        try:
            client_id = None
            if request.can_read_body:
                raw = await request.text()
                if raw.strip():
                    data = json.loads(raw)
                    if isinstance(data, dict) and data.get("client_id"):
                        client_id = str(data["client_id"])
            res = broker.cancel_job(job_id, client_id=client_id)
            return web.json_response(res)
        except BrokerError as exc:
            return _error_response(exc)
        except Exception as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def clear_idle_weights(request: web.Request) -> web.Response:
        try:
            body = await _read_json_obj(request)
            res, status = broker.request_clear_idle_weights(
                target_client_id=str(body.get("target_client_id") or ""),
                requested_by=str(body.get("requested_by") or "client"),
                reason=str(body.get("reason") or ""),
                needed_vram_bytes=int(body.get("needed_vram_bytes") or 0),
                min_residency_s=float(body.get("min_residency_s", 45.0)),
                grace_s=float(body.get("grace_s", 5.0)),
                timeout_s=float(body.get("timeout_s", 30.0)),
            )
            return web.json_response(res, status=status)
        except BrokerError as exc:
            return _error_response(exc)
        except (TypeError, ValueError) as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def ack_command(request: web.Request) -> web.Response:
        command_id = request.match_info["command_id"]
        try:
            body = await _read_json_obj(request)
            res = broker.ack_command(
                command_id,
                client_id=str(body.get("client_id") or ""),
                status=str(body.get("status") or ""),
                freed_vram_bytes=int(body.get("freed_vram_bytes") or 0),
                unloaded_models=body.get("unloaded_models"),
                error_code=body.get("error_code"),
                detail=str(body.get("detail") or ""),
                retry_after_s=body.get("retry_after_s"),
            )
            return web.json_response(res)
        except BrokerError as exc:
            return _error_response(exc)
        except (TypeError, ValueError) as exc:
            return _error_response(BrokerError(SchedulerErrorCode.INVALID_REQUEST, str(exc)))

    async def events_sse(request: web.Request) -> web.StreamResponse:
        client_id = (request.query.get("client_id") or "").strip() or None
        topics = _parse_topics(request.query.get("topics"))
        since = _parse_since(request)
        loop = asyncio.get_running_loop()
        sub, replay = broker.subscribe(loop, client_id=client_id, topics=topics, since=since)

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)
        try:
            for env in replay:
                frame = f"id: {env['seq']}\nevent: {env['event']}\ndata: {json.dumps(env)}\n\n"
                await resp.write(frame.encode("utf-8"))
            while True:
                try:
                    env = await asyncio.wait_for(sub.queue.get(), timeout=15.0)
                    frame = f"id: {env['seq']}\nevent: {env['event']}\ndata: {json.dumps(env)}\n\n"
                    await resp.write(frame.encode("utf-8"))
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            broker.unsubscribe(sub)
        return resp

    async def events_poll(request: web.Request) -> web.Response:
        client_id = (request.query.get("client_id") or "").strip() or None
        topics = _parse_topics(request.query.get("topics"))
        since = _parse_since(request)
        try:
            timeout_s = max(0.0, min(60.0, float(request.query.get("timeout_s", "25"))))
        except (TypeError, ValueError):
            timeout_s = 25.0

        loop = asyncio.get_running_loop()
        sub, replay = broker.subscribe(loop, client_id=client_id, topics=topics, since=since)
        try:
            events = list(replay)
            if not events and timeout_s > 0:
                try:
                    first = await asyncio.wait_for(sub.queue.get(), timeout=timeout_s)
                    events.append(first)
                    while not sub.queue.empty() and len(events) < 100:
                        events.append(sub.queue.get_nowait())
                except asyncio.TimeoutError:
                    pass
            last_seq = events[-1]["seq"] if events else since
            return web.json_response({"events": events, "last_seq": last_seq, "ts": time.time()})
        finally:
            broker.unsubscribe(sub)

    for prefix in ("/api/v1", "/v1"):
        app.router.add_get(f"{prefix}/resources", get_resources)
        app.router.add_get(f"{prefix}/queue", get_queue)
        app.router.add_post(f"{prefix}/clients/register", register_client)
        app.router.add_get(f"{prefix}/clients", list_clients)
        app.router.add_delete(f"{prefix}/clients/{{client_id}}", unregister_client)
        app.router.add_post(f"{prefix}/jobs", submit_job)
        app.router.add_get(f"{prefix}/jobs/{{job_id}}", get_job)
        app.router.add_post(f"{prefix}/jobs/{{job_id}}/ack", ack_job)
        app.router.add_post(f"{prefix}/jobs/{{job_id}}/heartbeat", heartbeat_job)
        app.router.add_post(f"{prefix}/jobs/{{job_id}}/release", release_job)
        app.router.add_post(f"{prefix}/jobs/{{job_id}}/cancel", cancel_job)
        app.router.add_post(f"{prefix}/commands/clear-idle-weights", clear_idle_weights)
        app.router.add_post(f"{prefix}/commands/{{command_id}}/ack", ack_command)
        app.router.add_get(f"{prefix}/events", events_sse)
        app.router.add_get(f"{prefix}/events/poll", events_poll)
