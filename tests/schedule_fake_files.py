"""Fake HMAC file broker for FileHmacTransport tests. Temp dirs only."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

from waerhouse.schedule_client.file_transport import write_atomic
from waerhouse.schedule_client.signing import ReplayGuard, stamp, verify


class FakeFileBroker:
    def __init__(self, root: Path, key: str):
        self.root = Path(root)
        self.key = key
        self.inbox = self.root / "inbox"
        self.outbox = self.root / "outbox"
        self.events = self.root / "events"
        for folder in (self.inbox, self.outbox, self.events):
            folder.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._thread = None
        self._guard = ReplayGuard()
        self._seq = 0
        self.cancels = 0
        self.jobs: dict[str, dict] = {}

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _reply(self, req_id: str, status: int, body: dict) -> None:
        payload = stamp({"v": 1, "req_id": req_id, "status": status, "body": body}, self.key)
        write_atomic(self.outbox / f"{req_id}.json", payload)

    def _emit(self, name: str, data: dict) -> None:
        self._seq += 1
        payload = stamp({"seq": self._seq, "event": name, "ts": time.time(), "data": data}, self.key)
        write_atomic(self.events / f"{self._seq:06d}.json", payload)

    def _loop(self) -> None:
        while not self._stop.is_set():
            for path in list(self.inbox.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                why = verify(raw, self.key, self._guard)
                try:
                    path.unlink()
                except OSError:
                    pass
                req_id = str((raw or {}).get("req_id") or path.stem)
                if why:
                    self._reply(req_id, 401, {"error": "unauthorized", "detail": why, "retryable": False})
                    continue
                self._handle(req_id, raw)
            time.sleep(0.02)

    def _handle(self, req_id: str, raw: dict) -> None:
        method = str(raw.get("method") or "")
        path = str(raw.get("path") or "")
        body = raw.get("body") if isinstance(raw.get("body"), dict) else {}
        if path.endswith("/clients/register"):
            self._reply(
                req_id,
                200,
                {
                    "client_id": body.get("client_id") or "trade",
                    "kind": "trade",
                    "session_id": "sess_file",
                    "protocol_version": 1,
                    "heartbeat_interval_s": 10,
                    "lease_ttl_s": 30,
                    "wait_timer_interval_s": 5,
                    "server_time": time.time(),
                },
            )
            return
        if path.endswith("/jobs") and method == "POST":
            job_id = "job_" + uuid.uuid4().hex[:10]
            job = {
                "job_id": job_id,
                "client_id": body.get("client_id"),
                "model": "",
                "resource": body.get("resource") or "gpu",
                "state": "granted",
                "position": 0,
                "wait_s": 0,
                "eta_s": 0,
                "enqueued_at": time.time(),
                "lease_id": "lease_file",
                "lease_expires_at": time.time() + 30,
                "channel_hint": body.get("channel_hint"),
            }
            self.jobs[job_id] = job
            self._reply(req_id, 201, job)
            self._emit("job.granted", {"job_id": job_id, "client_id": job["client_id"], "lease_id": job["lease_id"]})
            return
        if path.endswith("/ack"):
            job_id = path.split("/jobs/")[1].split("/")[0]
            job = self.jobs.get(job_id) or {"job_id": job_id}
            job["state"] = "running"
            job["started_at"] = time.time()
            self._reply(req_id, 200, job)
            return
        if path.endswith("/heartbeat"):
            self._reply(req_id, 200, {"job_id": path, "state": "running", "lease_expires_at": time.time() + 30})
            return
        if path.endswith("/release"):
            job_id = path.split("/jobs/")[1].split("/")[0]
            self._reply(req_id, 200, {"job_id": job_id, "state": "completed"})
            self._emit("job.released", {"job_id": job_id, "outcome": "completed"})
            return
        if path.endswith("/cancel"):
            self.cancels += 1
            self._reply(req_id, 200, {"state": "cancelled"})
            return
        if method == "DELETE":
            self._reply(req_id, 200, {"ok": True})
            return
        self._reply(req_id, 400, {"error": "invalid-request", "detail": path, "retryable": False})
