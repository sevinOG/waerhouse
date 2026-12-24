"""Pairing codes and bearer tokens for the phone server.

Codes last 5 minutes and work once. Five bad tries from one address lock that
address out for 60 seconds. Tokens are random and only their SHA-256 is stored.
Compares are constant-time. Tokens and codes are never written to logs here.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path


PAIR_TTL = 300
FAILS_BEFORE_LOCK = 5
LOCK_S = 60


class InvalidCode(ValueError):
    pass


class RateLimited(PermissionError):
    pass


def _ct_eq(left: str, right: str) -> bool:
    a = str(left or "").encode("utf-8")
    b = str(right or "").encode("utf-8")
    if len(a) != len(b) or not a:
        hmac.compare_digest(b or b"\0", b or b"\0")
        return False
    return hmac.compare_digest(a, b)


def _token_hash(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()


class PairingStore:
    def __init__(self, home: str | Path, *, clock=None):
        self.home = Path(home)
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._code = ""
        self._expires = 0.0
        self._fails: dict[str, list[float]] = {}
        self._locked_until: dict[str, float] = {}
        self._devices = self._load()

    def _path(self) -> Path:
        return self.home / "mobile_devices.json"

    def _load(self) -> list[dict]:
        path = self._path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        rows = data.get("devices") if isinstance(data, dict) else None
        return [row for row in rows or [] if isinstance(row, dict)]

    def _save(self) -> None:
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"devices": self._devices}, ensure_ascii=False, indent=2).encode("utf-8")
        tmp = path.with_suffix(".json.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _ensure_locked(self) -> None:
        now = self._clock()
        if self._code and now <= self._expires:
            return
        self._code = f"{secrets.randbelow(1_000_000):06d}"
        self._expires = now + PAIR_TTL

    def ensure_code(self) -> str:
        with self._lock:
            self._ensure_locked()
            return self._code

    def public_code(self) -> tuple[str, int]:
        """The current code and the seconds left. For the desktop UI only."""
        with self._lock:
            self._ensure_locked()
            left = max(0, int(self._expires - self._clock()))
            return self._code, left

    def _locked(self, ip: str) -> bool:
        now = self._clock()
        until = float(self._locked_until.get(ip) or 0)
        if until > now:
            return True
        if until:
            self._locked_until.pop(ip, None)
            self._fails.pop(ip, None)
        return False

    def _fail(self, ip: str) -> None:
        now = self._clock()
        rows = [stamp for stamp in self._fails.get(ip, []) if now - stamp < LOCK_S]
        rows.append(now)
        self._fails[ip] = rows
        if len(rows) >= FAILS_BEFORE_LOCK:
            self._locked_until[ip] = now + LOCK_S
            self._fails[ip] = []

    def pair(self, code: str, device_name: str, ip: str) -> dict:
        """Return {token, device_id}. Raises RateLimited or InvalidCode."""
        with self._lock:
            if self._locked(ip or ""):
                raise RateLimited("rate")
            self._ensure_locked()
            offered = str(code or "").strip()
            match = _ct_eq(offered, self._code)
            fresh = bool(self._code) and self._clock() <= self._expires
            if not (match and fresh):
                self._fail(ip or "")
                raise InvalidCode("invalid")
            # Single use: drop it before doing anything else, then mint the next one.
            self._code = ""
            self._expires = 0.0
            token = secrets.token_urlsafe(32)
            name = " ".join(str(device_name or "").split())[:60] or "Phone"
            device = {
                "id": secrets.token_hex(8),
                "name": name,
                "token_hash": _token_hash(token),
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock())),
                "last_read": {},
            }
            self._devices.append(device)
            self._save()
            self._fails.pop(ip or "", None)
            self._ensure_locked()
            return {"token": token, "device_id": device["id"]}

    def device_for_token(self, token: str) -> dict | None:
        """The device row for this bearer token, or None. Does not include the token."""
        digest = _token_hash(token)
        found = None
        with self._lock:
            rows = list(self._devices)
        dummy = "0" * 64
        for row in rows:
            stored = str(row.get("token_hash") or "")
            compare = stored if len(stored) == 64 else dummy
            if hmac.compare_digest(digest, compare) and stored == compare:
                found = row
        if found is None:
            return None
        return {
            "id": str(found.get("id") or ""),
            "name": str(found.get("name") or "Phone"),
        }

    def public_devices(self) -> list[dict]:
        with self._lock:
            return [
                {"id": str(row.get("id") or ""), "name": str(row.get("name") or "Phone"),
                 "created": str(row.get("created") or "")}
                for row in self._devices
            ]

    def revoke(self, device_id: str) -> bool:
        wanted = str(device_id or "")
        with self._lock:
            kept = [row for row in self._devices if str(row.get("id") or "") != wanted]
            if len(kept) == len(self._devices):
                return False
            self._devices = kept
            self._save()
            return True

    def note_reads(self, device_id: str, cursors: dict) -> None:
        """Plant a read cursor where this device does not have one yet. Does not move an existing cursor."""
        if not device_id or not isinstance(cursors, dict):
            return
        with self._lock:
            for row in self._devices:
                if str(row.get("id") or "") != str(device_id):
                    continue
                seen = row.get("last_read")
                if not isinstance(seen, dict):
                    seen = {}
                    row["last_read"] = seen
                changed = False
                for chat_id, message_id in cursors.items():
                    key = str(chat_id or "")
                    marker = str(message_id or "")
                    if key and marker and not seen.get(key):
                        seen[key] = marker
                        changed = True
                if changed:
                    self._save()
                return

    def mark_read(self, device_id: str, chat_id: str, message_id: str) -> None:
        if not device_id or not chat_id or not message_id:
            return
        with self._lock:
            for row in self._devices:
                if str(row.get("id") or "") != device_id:
                    continue
                seen = row.get("last_read")
                if not isinstance(seen, dict):
                    seen = {}
                    row["last_read"] = seen
                seen[str(chat_id)] = str(message_id)
                self._save()
                return

    def last_read(self, device_id: str, chat_id: str) -> str:
        with self._lock:
            for row in self._devices:
                if str(row.get("id") or "") != device_id:
                    continue
                seen = row.get("last_read")
                if isinstance(seen, dict):
                    return str(seen.get(str(chat_id)) or "")
        return ""
