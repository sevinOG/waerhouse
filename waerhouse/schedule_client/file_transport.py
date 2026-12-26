"""HMAC-signed file transport with freshness and replay checks.

Each request is a JSON file under ``inbox/``. The broker writes a signed
reply under ``outbox/`` and signed events under ``events/``. This path is
optional; the contract default is HTTP + SSE. Keys are never written.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import AsyncIterator

from waerhouse.schedule_client.errors import AuthError, ConnectionLost, ProtocolError, Timeout
from waerhouse.schedule_client.signing import ReplayGuard, stamp, verify


def write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class FileHmacTransport:
    def __init__(
        self,
        root: str | Path,
        key: str,
        *,
        poll_s: float = 0.05,
        timeout_s: float = 30.0,
        clock=time.time,
    ):
        self.root = Path(root)
        self._key = str(key or "")
        self._poll_s = float(poll_s)
        self._timeout_s = float(timeout_s)
        self._clock = clock
        self._guard = ReplayGuard()
        self._closed = False
        self._seen_events: set[str] = set()

    def __repr__(self) -> str:
        return f"FileHmacTransport(root={str(self.root)!r}, key={'set' if self._key else 'missing'})"

    def _dirs(self) -> tuple[Path, Path, Path]:
        inbox = self.root / "inbox"
        outbox = self.root / "outbox"
        events = self.root / "events"
        for folder in (inbox, outbox, events):
            folder.mkdir(parents=True, exist_ok=True)
        return inbox, outbox, events

    async def start(self) -> None:
        if not self._key:
            raise AuthError("missing signing key")
        self._closed = False
        self._dirs()

    async def close(self) -> None:
        self._closed = True

    def _read_json(self, path: Path) -> dict | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    async def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        if self._closed:
            raise ConnectionLost("transport closed")
        inbox, outbox, _events = self._dirs()
        req_id = uuid.uuid4().hex
        envelope = stamp(
            {
                "v": 1,
                "method": method.upper(),
                "path": path,
                "body": body or {},
                "req_id": req_id,
            },
            self._key,
            now=self._clock(),
        )
        write_atomic(inbox / f"{req_id}.json", envelope)
        deadline = time.monotonic() + self._timeout_s
        reply_path = outbox / f"{req_id}.json"
        while time.monotonic() < deadline:
            if reply_path.is_file():
                raw = self._read_json(reply_path)
                if raw is None:
                    await asyncio.sleep(self._poll_s)
                    continue
                why = verify(raw, self._key, self._guard, now=self._clock())
                try:
                    reply_path.unlink()
                except OSError:
                    pass
                if why:
                    raise ProtocolError(why)
                status = int(raw.get("status") or 200)
                payload = raw.get("body") if isinstance(raw.get("body"), dict) else {}
                if status == 401:
                    raise AuthError(str(payload.get("detail") or "unauthorized"))
                return status, payload
            await asyncio.sleep(self._poll_s)
        raise Timeout("signed file reply timed out")

    async def events(self, *, client_id: str, since: int = 0) -> AsyncIterator[dict]:
        _inbox, _outbox, events_dir = self._dirs()
        last = int(since or 0)
        while not self._closed:
            files = sorted(events_dir.glob("*.json"))
            for path in files:
                if path.name in self._seen_events:
                    continue
                raw = self._read_json(path)
                if raw is None:
                    continue
                why = verify(raw, self._key, now=self._clock())
                if why:
                    continue
                seq = int(raw.get("seq") or 0)
                if seq and seq <= last:
                    self._seen_events.add(path.name)
                    continue
                self._seen_events.add(path.name)
                if seq:
                    last = seq
                payload = {k: v for k, v in raw.items() if k not in {"sig", "created", "nonce"}}
                target = ((payload.get("data") or {}) if isinstance(payload.get("data"), dict) else {}).get("client_id")
                if target and client_id and str(target) not in {client_id, ""}:
                    command_target = (payload.get("data") or {}).get("target_client_id")
                    if str(command_target or "") not in {client_id, ""}:
                        continue
                yield payload
            await asyncio.sleep(self._poll_s)
