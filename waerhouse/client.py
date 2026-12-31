"""Typed client for the Waerhouse host. The desktop window uses only this module."""

from __future__ import annotations

import json
import os
import socket
from base64 import b64encode
from urllib.parse import urlparse

import requests

from waerhouse.host.ws import FrameBuffer, encode_frame


class ClientError(RuntimeError):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(f"HTTP {status}: {message[:700]}")


class HostClient:
    def __init__(self, base_url: str, token: str, session=None):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.session = session or requests.Session()

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}

    def request(self, method: str, path: str, json_body=None, params=None, raw: bool = False):
        response = self.session.request(
            method,
            self.base_url + path,
            json=json_body,
            params=params,
            headers=self._headers(),
            timeout=30,
        )
        if response.status_code >= 400:
            detail = ""
            try:
                detail = (response.json() or {}).get("error") or ""
            except Exception:
                detail = response.text[:700]
            raise ClientError(response.status_code, detail or response.reason or "error")
        if raw:
            return response.content, response.headers.get("Content-Type", "")
        if not response.content:
            return {}
        ctype = response.headers.get("Content-Type", "")
        if "json" not in ctype and path.startswith("/api/v1/media/"):
            return response.content
        return response.json()

    def list_agents(self) -> list[dict]:
        return self.request("GET", "/api/v1/agents").get("agents") or []

    def create_agent(self, **fields) -> dict:
        return self.request("POST", "/api/v1/agents", fields)

    def update_agent(self, agent_id: str, **fields) -> dict:
        return self.request("PATCH", f"/api/v1/agents/{agent_id}", fields)

    def delete_agent(self, agent_id: str) -> dict:
        return self.request("DELETE", f"/api/v1/agents/{agent_id}")

    def put_avatar(self, agent_id: str, raw: bytes) -> dict:
        return self.request("PUT", f"/api/v1/agents/{agent_id}/avatar", {"b64": b64encode(raw).decode("ascii")})

    def delete_avatar(self, agent_id: str) -> dict:
        return self.request("DELETE", f"/api/v1/agents/{agent_id}/avatar")

    def get_avatar(self, agent_id: str) -> bytes:
        data, _mime = self.request("GET", f"/api/v1/agents/{agent_id}/avatar", raw=True)
        return data

    def test_agent(self, agent_id: str) -> dict:
        return self.request("POST", f"/api/v1/agents/{agent_id}/test", {})

    def agent_tools(self, agent_id: str, limit: int = 50) -> list[dict]:
        return self.request("GET", f"/api/v1/agents/{agent_id}/tools", params={"limit": limit}).get("tools") or []

    def list_providers(self) -> list[dict]:
        return self.request("GET", "/api/v1/providers").get("providers") or []

    def create_provider(self, **fields) -> dict:
        return self.request("POST", "/api/v1/providers", fields)

    def update_provider(self, provider_id: str, **fields) -> dict:
        return self.request("PATCH", f"/api/v1/providers/{provider_id}", fields)

    def set_key(self, provider_id: str, key: str) -> dict:
        return self.request("POST", f"/api/v1/providers/{provider_id}/key", {"key": key})

    def test_provider(self, provider_id: str, key: str = "") -> dict:
        """Test the saved key. A non-blank `key` is the one typed in the field (not saved by this call)."""
        body: dict = {}
        if str(key or "").strip():
            body["key"] = key
        return self.request("POST", f"/api/v1/providers/{provider_id}/test", body)

    def list_models(self, provider_id: str) -> list[str]:
        return self.request("GET", f"/api/v1/providers/{provider_id}/models").get("models") or []

    def set_agent_key(self, agent_id: str, key: str) -> dict:
        """Store an agent's own key (Unique key). The answer holds only the masked hint, never the key."""
        return self.request("POST", f"/api/v1/agents/{agent_id}/key", {"key": key})

    def clear_agent_key(self, agent_id: str) -> dict:
        return self.request("POST", f"/api/v1/agents/{agent_id}/key", {"clear": True})

    def agent_models(self, provider_id: str, agent_id: str = "", key: str = "") -> dict:
        """The model list for the agent editor: the typed key (not saved yet), else the agent's own, else the global
        one. {"models": [...], "error": why it is empty ('' when it is not)}."""
        body: dict = {}
        if agent_id:
            body["agent_id"] = agent_id
        if key:
            body["key"] = key
        data = self.request("POST", f"/api/v1/providers/{provider_id}/models", body) or {}
        return {"models": list(data.get("models") or []), "error": str(data.get("error") or "")}

    def models_status(self, provider_id: str) -> dict:
        """{"models": [...], "error": why the list is empty ('' when it is not)}."""
        data = self.request("GET", f"/api/v1/providers/{provider_id}/models") or {}
        return {"models": list(data.get("models") or []), "error": str(data.get("error") or "")}

    def cloud_models(self, slot: str, refresh: int = 0) -> dict:
        """Cached model ids for a built-in cloud slot. refresh=1 fetches again."""
        data = self.request("GET", f"/api/v1/cloud/{slot}/models", params={"refresh": int(refresh)}) or {}
        return {
            "models": list(data.get("models") or []),
            "fetched_at": str(data.get("fetched_at") or ""),
            "error": str(data.get("error") or ""),
            "key_set": bool(data.get("key_set")),
        }

    def clear_key(self, provider_id: str) -> dict:
        return self.request("POST", f"/api/v1/providers/{provider_id}/key", {"clear": True})

    def runtime_download(self, repo: str = "", file: str = "", size: int = 0, sha256: str = "") -> dict:
        body: dict = {}
        if repo:
            body["repo"] = repo
        if file:
            body["file"] = file
        if size:
            body["size"] = int(size)
        if sha256:
            body["sha256"] = sha256
        return self.request("POST", "/api/v1/runtime/download", body)

    def runtime_download_status(self, job_id: str) -> dict:
        return self.request("GET", f"/api/v1/runtime/download/{job_id}")

    def runtime_download_cancel(self, job_id: str) -> dict:
        return self.request("POST", f"/api/v1/runtime/download/{job_id}/cancel", {})

    def lab_jobs(self) -> dict:
        return self.request("GET", "/api/v1/lab/jobs")

    def lab_job(self, job_id: str) -> dict:
        return self.request("GET", f"/api/v1/lab/jobs/{job_id}")

    def lab_log(self, job_id: str) -> dict:
        return self.request("GET", f"/api/v1/lab/jobs/{job_id}/log")

    def lab_start(self, body: dict) -> dict:
        """Start a Lab job. The caller sets confirmed to True. This does not add that flag."""
        return self.request("POST", "/api/v1/lab/jobs", dict(body or {}))

    def lab_cancel(self, job_id: str) -> dict:
        return self.request("POST", f"/api/v1/lab/jobs/{job_id}/cancel", {})

    def lab_resume(self, job_id: str, body: dict | None = None) -> dict:
        """Resume a Lab job. The caller sets confirmed to True. This does not add that flag."""
        return self.request("POST", f"/api/v1/lab/jobs/{job_id}/resume", dict(body or {}))

    def lab_vote(self, eval_id: str, index: int, vote: str) -> dict:
        return self.request("POST", f"/api/v1/lab/evals/{eval_id}/vote", {"index": int(index), "vote": vote})

    def list_rooms(self) -> list[dict]:
        return self.request("GET", "/api/v1/rooms").get("rooms") or []

    def create_room(self, name: str, member_ids: list | None = None, **extra) -> dict:
        """extra: mode ("delegation" or "eval") and delegation (worker, delegator, rounds, brief)."""
        body = {"name": name, "member_ids": member_ids or []}
        body.update({key: value for key, value in extra.items() if value not in (None, "")})
        return self.request("POST", "/api/v1/rooms", body)

    def rate_message(self, room_id: str, message_id: str, rating: str) -> dict:
        return self.request("POST", f"/api/v1/rooms/{room_id}/messages/{message_id}/rating", {"rating": rating})

    def start_training(self, worker_id: str, evaluator_id: str, goal: str, *, max_rounds: int = 5,
                       dataset: str = "", workspace: str = "") -> dict:
        """Lab Training: the host makes the locked evaluation chat and starts the run (desktop owner only)."""
        return self.request("POST", "/api/v1/lab/training/start", {
            "worker_id": worker_id, "evaluator_id": evaluator_id, "goal": goal, "max_rounds": max_rounds,
            "dataset": dataset, "workspace": workspace,
        })

    def get_profile(self) -> dict:
        return self.request("GET", "/api/v1/profile")

    def update_profile(self, name: str, dob: str) -> dict:
        return self.request("PUT", "/api/v1/profile", {"name": name, "dob": dob})

    def update_room(self, room_id: str, **fields) -> dict:
        return self.request("PATCH", f"/api/v1/rooms/{room_id}", fields)

    def delete_room(self, room_id: str) -> dict:
        return self.request("DELETE", f"/api/v1/rooms/{room_id}")

    def status(self) -> dict:
        return self.request("GET", "/api/v1/status")

    def bridge_bots(self) -> list[dict]:
        return self.request("GET", "/api/v1/bridge/bots").get("bots") or []

    def queue(self) -> dict:
        return self.request("GET", "/api/v1/queue")

    def cancel_queue_job(self, job_id: str) -> dict:
        return self.request("POST", f"/api/v1/queue/{job_id}/cancel", {})

    def local_media_status(self) -> dict:
        return self.request("GET", "/api/v1/local-media/status")

    def local_media_install(self) -> dict:
        return self.request("POST", "/api/v1/local-media/install", {})

    def local_media_download(self, kind: str, preset: str = "", repo: str | None = None) -> dict:
        """Download the model the caller has selected (a preset id, or a custom repo), not the saved one."""
        body: dict = {"kind": kind}
        if preset:
            body["preset"] = preset
        if repo is not None:
            body["repo"] = repo
        return self.request("POST", "/api/v1/local-media/download", body)

    def local_media_job(self, job_id: str) -> dict:
        return self.request("GET", f"/api/v1/local-media/jobs/{job_id}")

    def add_member(self, room_id: str, agent_id: str) -> dict:
        return self.request("POST", f"/api/v1/rooms/{room_id}/members", {"agent_id": agent_id})

    def remove_member(self, room_id: str, agent_id: str) -> dict:
        return self.request("DELETE", f"/api/v1/rooms/{room_id}/members/{agent_id}")

    def list_messages(self, room_id: str, limit: int = 50, before: str | None = None) -> list[dict]:
        params = {"limit": limit}
        if before:
            params["before"] = before
        return self.request("GET", f"/api/v1/rooms/{room_id}/messages", params=params).get("messages") or []

    def post_message(self, room_id: str, text: str, images: list | None = None, reply_to: str = "",
                    reply_media_id: str = "", reply_message_id: str = "", target_agent_id: str = "",
                    ui_tab: str = "") -> dict:
        body = {"text": text}
        if reply_media_id:
            body["reply_media_id"] = reply_media_id
        if reply_message_id:
            body["reply_message_id"] = reply_message_id
        if reply_to:
            body["reply_to"] = reply_to
        if target_agent_id:
            body["target_agent_id"] = target_agent_id
        if images:
            body["images"] = images
        if ui_tab:
            body["ui_tab"] = ui_tab
        return self.request("POST", f"/api/v1/rooms/{room_id}/messages", body)

    def post_guide(self, room_id: str, tab: str) -> dict:
        return self.request("POST", f"/api/v1/rooms/{room_id}/guide", {"tab": tab})

    def cancel(self, room_id: str, run_id: str = "") -> dict:
        return self.request("POST", f"/api/v1/rooms/{room_id}/cancel", {"run_id": run_id})

    def get_media(self, media_id: str) -> tuple[bytes, str]:
        return self.request("GET", f"/api/v1/media/{media_id}", raw=True)

    def list_room_media(self, room_id: str) -> list[dict]:
        return self.request("GET", f"/api/v1/rooms/{room_id}/media").get("media") or []

    def get_room_media(self, room_id: str, media_id: str) -> tuple[bytes, str]:
        return self.request("GET", f"/api/v1/rooms/{room_id}/media/{media_id}", raw=True)

    def delete_room_media(self, room_id: str, media_id: str) -> dict:
        return self.request("DELETE", f"/api/v1/rooms/{room_id}/media/{media_id}")

    def eche_status(self) -> dict:
        return self.request("GET", "/api/v1/eche/status")

    def eche_events(self) -> list:
        return self.request("GET", "/api/v1/eche/events").get("events") or []

    def eche_install_status(self) -> dict:
        return self.request("GET", "/api/v1/eche/install")

    def eche_start(self) -> dict:
        return self.request("POST", "/api/v1/eche/start", {})

    def eche_stop(self) -> dict:
        return self.request("POST", "/api/v1/eche/stop", {})

    def eche_command(self, command: str) -> dict:
        return self.request("POST", "/api/v1/eche/command", {"command": command})

    def eche_voice(self, action: str = "get", **fields) -> dict:
        if str(action or "get") == "get":
            return self.request("GET", "/api/v1/eche/voice")
        body = {"action": str(action)}
        body.update({k: v for k, v in fields.items() if v is not None})
        return self.request("POST", "/api/v1/eche/voice", body)

    def eche_install(self) -> dict:
        return self.request("POST", "/api/v1/eche/install", {})

    def eche_rollback(self) -> dict:
        return self.request("POST", "/api/v1/eche/rollback", {})

    def eche_settings(self, changes: dict) -> dict:
        return self.request("PUT", "/api/v1/eche/settings", {"set": dict(changes or {})})

    def eche_settings_read(self) -> dict:
        return self.request("GET", "/api/v1/eche/settings")

    def eche_models(self, slot: str, *, refresh: bool = False, key: str = "") -> dict:
        body = {"slot": str(slot or ""), "refresh": bool(refresh)}
        typed = str(key or "").strip()
        if typed:
            body["key"] = typed
        return self.request("POST", "/api/v1/eche/models", body)

    def app_update(self) -> dict:
        return self.request("GET", "/api/v1/update")

    def start_app_update(self) -> dict:
        return self.request("POST", "/api/v1/update", {"confirm": True})

    def rollback_app_update(self) -> dict:
        return self.request("POST", "/api/v1/update/rollback", {"confirm": True})

    def dismiss_app_update(self) -> dict:
        return self.request("POST", "/api/v1/update/dismiss", {})

    def get_settings(self) -> dict:
        return self.request("GET", "/api/v1/settings")

    def update_settings(self, **fields) -> dict:
        return self.request("PATCH", "/api/v1/settings", fields)

    def create_pairing_code(self) -> dict:
        return self.request("POST", "/api/v1/pairing-codes", {})

    def pair(self, code: str) -> dict:
        # Pairing has no bearer token yet. Use a bare request.
        response = self.session.post(
            self.base_url + "/api/v1/pair",
            json={"code": code},
            timeout=15,
        )
        if response.status_code >= 400:
            detail = ""
            try:
                detail = (response.json() or {}).get("error") or ""
            except Exception:
                detail = response.text[:700]
            raise ClientError(response.status_code, detail or "pair failed")
        return response.json()

    def list_devices(self) -> list[dict]:
        return self.request("GET", "/api/v1/devices").get("devices") or []

    def revoke_device(self, device_id: str) -> dict:
        return self.request("DELETE", f"/api/v1/devices/{device_id}")

    def openapi(self) -> dict:
        return self.request("GET", "/api/v1/openapi.json")

    def events(self, stop=None):
        """Yield event dicts from the WebSocket. Blocks until the socket closes.

        `stop` is an optional threading.Event. When it is set, the iterator returns.
        """
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        sock = socket.create_connection((host, port), timeout=5)
        key = b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET /api/v1/events HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"Authorization: Bearer {self.token}\r\n"
            f"\r\n"
        )
        sock.sendall(request.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ClientError(0, "socket closed")
            buf += chunk
        head, rest = buf.split(b"\r\n\r\n", 1)
        status_line = head.split(b"\r\n", 1)[0]
        if b" 101 " not in status_line:
            sock.close()
            raise ClientError(401, status_line.decode("utf-8", "replace"))
        reader = FrameBuffer(sock)
        reader.feed(rest)
        sock.settimeout(0.5)
        try:
            while True:
                if stop is not None and stop.is_set():
                    break
                try:
                    opcode, payload = reader.read()
                except (socket.timeout, TimeoutError):
                    continue
                except (ConnectionError, OSError):
                    break
                if opcode == 0x8:
                    break
                if opcode == 0x9:
                    sock.sendall(encode_frame(payload.decode("utf-8", "replace"), mask=True))
                    continue
                if opcode == 0x1:
                    yield json.loads(payload.decode("utf-8"))
        finally:
            try:
                sock.close()
            except Exception:
                pass
