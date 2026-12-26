"""In-process fake scheduler broker. Binds 127.0.0.1 only. Never talks to a live PC."""

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class FakeSchedulerServer:
    def __init__(
        self,
        token: str = "test-pairing-token",
        *,
        grant_immediately: bool = True,
        start_delay_s: float = 0.0,
        fail_code: str | None = None,
        queue_full: bool = False,
        drop_sse_once: bool = False,
        heartbeat_interval_s: float = 0.3,
        lease_ttl_s: float = 2.0,
        emit_clear_on_register: bool = False,
    ):
        self.token = token
        self.grant_immediately = grant_immediately
        self.start_delay_s = start_delay_s
        self.fail_code = fail_code
        self.queue_full = queue_full
        self.drop_sse_once = drop_sse_once
        self.heartbeat_interval_s = heartbeat_interval_s
        self.lease_ttl_s = lease_ttl_s
        self.emit_clear_on_register = emit_clear_on_register
        self.received: list[dict] = []
        self.cancels = 0
        self.heartbeats = 0
        self.acks = 0
        self.releases = 0
        self.command_acks: list[dict] = []
        self.register_count = 0
        self.sse_count = 0
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._queue: list[str] = []
        self._active: str | None = None
        self._subs: list = []
        self._history: list[dict] = []
        self._seq = 0
        self._httpd = None
        self._thread = None
        self.port = 0
        self._drop_sse = drop_sse_once
        self._grant_timer: threading.Timer | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _token_ok(self) -> bool:
                header = self.headers.get("Authorization") or ""
                got = header[7:].strip() if header.lower().startswith("bearer ") else ""
                return got == owner.token

            def _read_json(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8") or "{}")
                except ValueError:
                    data = {}
                return data if isinstance(data, dict) else {}

            def _send(self, status: int, payload: dict):
                blob = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

            def _deny(self):
                self._send(401, {"error": "unauthorized", "detail": "Sign in with a pairing code.", "retryable": False})

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if path in {"/api/v1/events", "/v1/events"}:
                    if not self._token_ok():
                        self._deny()
                        return
                    owner._serve_sse(self)
                    return
                if path in {"/api/v1/events/poll", "/v1/events/poll"}:
                    if not self._token_ok():
                        self._deny()
                        return
                    self._send(200, {"events": [], "last_seq": owner._seq, "ts": time.time()})
                    return
                if path.startswith("/api/v1/jobs/") or path.startswith("/v1/jobs/"):
                    if not self._token_ok():
                        self._deny()
                        return
                    job_id = path.rstrip("/").split("/")[-1]
                    job = owner._jobs.get(job_id)
                    if not job:
                        self._send(404, {"error": "job-not-found", "detail": "missing", "retryable": False})
                        return
                    self._send(200, job)
                    return
                self.send_error(404)

            def do_DELETE(self):
                if not self._token_ok():
                    self._deny()
                    return
                self._send(200, {"ok": True})

            def do_POST(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if not self._token_ok():
                    self._deny()
                    return
                body = self._read_json()
                with owner._lock:
                    owner.received.append({"path": path, "body": {k: v for k, v in body.items() if k != "lease_id"}})
                if path in {"/api/v1/clients/register", "/v1/clients/register"}:
                    owner.register_count += 1
                    self._send(
                        200,
                        {
                            "client_id": body.get("client_id") or "trade",
                            "kind": body.get("kind") or "trade",
                            "session_id": "sess_fake",
                            "protocol_version": 1,
                            "heartbeat_interval_s": owner.heartbeat_interval_s,
                            "lease_ttl_s": owner.lease_ttl_s,
                            "wait_timer_interval_s": 0.2,
                            "server_time": time.time(),
                        },
                    )
                    if owner.emit_clear_on_register:
                        owner._emit(
                            "command.clear_idle_weights",
                            {
                                "command_id": "cmd_fake",
                                "target_client_id": body.get("client_id") or "trade",
                                "requested_by": "waerhouse",
                                "reason": "need vram",
                                "needed_vram_bytes": 1024,
                                "min_residency_s": 0,
                                "grace_s": 0,
                                "deadline_at": time.time() + 5,
                            },
                        )
                    return
                if path in {"/api/v1/jobs", "/v1/jobs"}:
                    owner._submit(self, body)
                    return
                if path.endswith("/ack") and "/jobs/" in path:
                    owner.acks += 1
                    job_id = path.split("/jobs/")[1].split("/")[0]
                    job = owner._jobs.get(job_id)
                    if not job:
                        self._send(404, {"error": "job-not-found", "detail": "missing", "retryable": False})
                        return
                    job["state"] = "running"
                    job["started_at"] = time.time()
                    owner._emit("job.started", {"job_id": job_id, "client_id": job["client_id"], "lease_id": job.get("lease_id")})
                    self._send(200, job)
                    return
                if path.endswith("/heartbeat") and "/jobs/" in path:
                    owner.heartbeats += 1
                    job_id = path.split("/jobs/")[1].split("/")[0]
                    job = owner._jobs.get(job_id) or {}
                    job["lease_expires_at"] = time.time() + owner.lease_ttl_s
                    self._send(
                        200,
                        {
                            "job_id": job_id,
                            "lease_id": job.get("lease_id"),
                            "lease_expires_at": job["lease_expires_at"],
                            "state": job.get("state") or "running",
                        },
                    )
                    return
                if path.endswith("/release") and "/jobs/" in path:
                    owner.releases += 1
                    job_id = path.split("/jobs/")[1].split("/")[0]
                    job = owner._jobs.get(job_id)
                    if job:
                        job["state"] = "completed" if body.get("outcome") == "completed" else "failed"
                        owner._active = None
                        owner._emit(
                            "job.released" if body.get("outcome") == "completed" else "job.failed",
                            {
                                "job_id": job_id,
                                "client_id": job.get("client_id"),
                                "outcome": body.get("outcome"),
                                "error_code": body.get("error_code"),
                                "detail": body.get("detail") or "",
                            },
                        )
                        owner._grant_next()
                    self._send(200, job or {"job_id": job_id})
                    return
                if path.endswith("/cancel") and "/jobs/" in path:
                    owner.cancels += 1
                    job_id = path.split("/jobs/")[1].split("/")[0]
                    job = owner._jobs.get(job_id)
                    if job:
                        job["state"] = "cancelled"
                        if owner._active == job_id:
                            owner._active = None
                        if job_id in owner._queue:
                            owner._queue.remove(job_id)
                        owner._emit(
                            "job.failed",
                            {
                                "job_id": job_id,
                                "client_id": job.get("client_id"),
                                "error_code": "cancelled",
                                "detail": "cancelled by user",
                            },
                        )
                        owner._grant_next()
                    self._send(200, job or {"job_id": job_id, "state": "cancelled"})
                    return
                if path in {"/api/v1/commands/clear-idle-weights", "/v1/commands/clear-idle-weights"}:
                    self._send(
                        202,
                        {
                            "command_id": "cmd_client",
                            "type": "clear_idle_weights",
                            "target_client_id": body.get("target_client_id"),
                            "status": "pending",
                            "deadline_at": time.time() + 5,
                            "ts": time.time(),
                        },
                    )
                    return
                if "/commands/" in path and path.endswith("/ack"):
                    owner.command_acks.append(body)
                    self._send(200, {"ok": True})
                    return
                self._send(400, {"error": "invalid-request", "detail": "unknown path", "retryable": False})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._grant_timer is not None:
            self._grant_timer.cancel()
        for sub in list(self._subs):
            try:
                sub.put(None)
            except Exception:
                pass
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _submit(self, handler, body: dict) -> None:
        if self.fail_code:
            handler._send(
                503,
                {"error": self.fail_code, "detail": self.fail_code, "retryable": True, "protocol_version": 1},
            )
            return
        if self.queue_full:
            handler._send(503, {"error": "queue-full", "detail": "queue full", "retryable": True, "protocol_version": 1})
            return
        job_id = "job_" + uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "client_id": body.get("client_id"),
            "model": body.get("model") or "",
            "resource": body.get("resource") or "gpu",
            "state": "queued",
            "priority": body.get("priority") or 0,
            "position": 1,
            "wait_s": 0.0,
            "eta_s": 1.0,
            "enqueued_at": time.time(),
            "granted_at": None,
            "started_at": None,
            "lease_id": None,
            "lease_expires_at": None,
            "channel_hint": body.get("channel_hint"),
            "error_code": None,
            "idempotency_key": body.get("idempotency_key"),
        }
        self._jobs[job_id] = job
        busy = self._active is not None or not self.grant_immediately
        if busy:
            self._queue.append(job_id)
            job["position"] = len(self._queue)
            self._emit(
                "job.queued",
                {
                    "job_id": job_id,
                    "client_id": job["client_id"],
                    "position": job["position"],
                    "eta_s": job["eta_s"],
                    "channel_hint": job.get("channel_hint"),
                    "state": "queued",
                },
            )
            handler._send(202, job)
            if self.start_delay_s > 0 and self._active is None:
                self._grant_timer = threading.Timer(self.start_delay_s, self._grant_next)
                self._grant_timer.daemon = True
                self._grant_timer.start()
            elif self.grant_immediately:
                self._grant_next()
            return
        self._grant(job)
        handler._send(201, job)

    def _grant(self, job: dict) -> None:
        job["state"] = "granted"
        job["position"] = 0
        job["granted_at"] = time.time()
        job["lease_id"] = "lease_" + uuid.uuid4().hex[:10]
        job["lease_expires_at"] = time.time() + self.lease_ttl_s
        self._active = job["job_id"]
        self._emit(
            "job.granted",
            {
                "job_id": job["job_id"],
                "client_id": job["client_id"],
                "lease_id": job["lease_id"],
                "lease_expires_at": job["lease_expires_at"],
                "channel_hint": job.get("channel_hint"),
            },
        )

    def _grant_next(self) -> None:
        with self._lock:
            if self._active is not None:
                return
            while self._queue:
                job_id = self._queue.pop(0)
                job = self._jobs.get(job_id)
                if not job or job.get("state") != "queued":
                    continue
                for index, queued_id in enumerate(self._queue, start=1):
                    queued = self._jobs.get(queued_id)
                    if queued:
                        queued["position"] = index
                        self._emit(
                            "job.queued",
                            {
                                "job_id": queued_id,
                                "client_id": queued["client_id"],
                                "position": index,
                                "eta_s": queued.get("eta_s"),
                                "channel_hint": queued.get("channel_hint"),
                            },
                        )
                self._grant(job)
                return

    def _emit(self, name: str, data: dict) -> None:
        with self._lock:
            self._seq += 1
            envelope = {"seq": self._seq, "event": name, "ts": time.time(), "data": data}
            self._history.append(envelope)
            if len(self._history) > 500:
                self._history = self._history[-500:]
            subs = list(self._subs)
        dead = []
        for sub in subs:
            try:
                sub.put(envelope)
            except Exception:
                dead.append(sub)
        for sub in dead:
            if sub in self._subs:
                self._subs.remove(sub)

    def _serve_sse(self, handler) -> None:
        import queue
        from urllib.parse import parse_qs, urlparse

        self.sse_count += 1
        drop = False
        with self._lock:
            if self._drop_sse:
                drop = True
                self._drop_sse = False
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.end_headers()
        if drop:
            try:
                handler.wfile.write(b": drop\n\n")
                handler.wfile.flush()
            except Exception:
                pass
            return
        q: queue.Queue = queue.Queue()
        since = 0
        try:
            query = parse_qs(urlparse(handler.path).query)
            since = int((query.get("since") or ["0"])[0] or 0)
        except (TypeError, ValueError):
            since = 0
        last_header = handler.headers.get("Last-Event-ID")
        if last_header:
            try:
                since = max(since, int(last_header))
            except ValueError:
                pass
        with self._lock:
            replay = [item for item in self._history if int(item.get("seq") or 0) > since]
        for item in replay:
            blob = (
                f"id: {item['seq']}\nevent: {item['event']}\ndata: {json.dumps(item)}\n\n"
            ).encode("utf-8")
            try:
                handler.wfile.write(blob)
                handler.wfile.flush()
            except Exception:
                return
        self._subs.append(q)
        try:
            while True:
                try:
                    item = q.get(timeout=0.5)
                except Exception:
                    try:
                        handler.wfile.write(b": ping\n\n")
                        handler.wfile.flush()
                    except Exception:
                        break
                    continue
                if item is None:
                    break
                blob = (
                    f"id: {item['seq']}\nevent: {item['event']}\ndata: {json.dumps(item)}\n\n"
                ).encode("utf-8")
                try:
                    handler.wfile.write(blob)
                    handler.wfile.flush()
                except Exception:
                    break
        finally:
            if q in self._subs:
                self._subs.remove(q)
