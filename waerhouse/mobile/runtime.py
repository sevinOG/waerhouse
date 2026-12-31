"""The phone server. One asyncio loop on a background thread.

HTTP and WebSocket handlers call Host.post_message for anything the phone
sends, which is the same method the desktop composer reaches. Agent token
deltas arrive on the host event bus from RoomEngine, the same turn the
desktop window is already showing.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import queue
import ssl
import threading
import time
from pathlib import Path

# The phone app is ES modules plus a web manifest. Guessing those types wrong
# makes the browser refuse the script and the service worker.
mimetypes.add_type("text/javascript", ".js", strict=True)
mimetypes.add_type("text/css", ".css", strict=True)
mimetypes.add_type("application/manifest+json", ".webmanifest", strict=True)

from aiohttp import web

from waerhouse import __version__
from waerhouse import attachments as attachment_rules
from waerhouse.mobile.auth import InvalidCode, PairingStore, RateLimited
from waerhouse.mobile.bind import (
    BindError,
    choose_addresses,
    detect_host_ips,
    magic_dns,
    pair_url,
    preferred_host,
)
from waerhouse.mobile.views import (
    activity_status,
    agent_view,
    chat_view,
    message_view,
    streaming_message,
)

# Access logs include the request target. A WebSocket may carry ?token=, so they stay off.
# Upload bodies are file bytes. They are not logged.
logging.getLogger("aiohttp.access").disabled = True
logging.getLogger("aiohttp.server").setLevel(logging.ERROR)


class _QuietDisconnect(logging.Filter):
    """A phone that hangs up mid-response is not a server error."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.exc_info:
            return True
        return not isinstance(record.exc_info[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError))


logging.getLogger("aiohttp.server").addFilter(_QuietDisconnect())

# Ordinary JSON stays small. A message with files may be as large as the desktop clip ceiling.
_JSON_MAX_BODY = 1_000_000
_UPLOAD_SLACK = 2_000_000


def _upload_max_body() -> int:
    return attachment_rules.MAX_VIDEO_BYTES * attachment_rules.MAX_ATTACHMENTS + _UPLOAD_SLACK


def _json_error(status: int, code: str, detail: str) -> web.Response:
    return web.json_response({"error": code, "detail": detail}, status=status)


def make_ssl(cert: str, key: str):
    cert = str(cert or "").strip()
    key = str(key or "").strip()
    if not cert and not key:
        return None
    if not cert or not key:
        raise ValueError("TLS needs both a certificate file and a private key file.")
    if not Path(cert).is_file() or not Path(key).is_file():
        raise ValueError("The TLS certificate or key file was not found.")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=cert, keyfile=key)
    return ctx


def find_web_root(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if path.is_dir() and (path / "index.html").is_file():
            return path
        return None
    here = Path(__file__).resolve()
    candidates = [here.parents[2] / "mobile_web", Path.cwd() / "mobile_web"]
    for path in candidates:
        if path.is_dir() and (path / "index.html").is_file():
            return path
    return None


_PLACEHOLDER = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waerhouse</title>
</head>
<body>
<p>Waerhouse mobile access is on.</p>
<p>The phone app is not in the mobile_web folder yet. Pair this phone from Settings, Mobile on the desktop.</p>
</body>
</html>
"""


class _Client:
    def __init__(self, ws: web.WebSocketResponse):
        self.ws = ws
        self.device_id = ""
        self.authed = False
        self.chat_ids: set[str] | None = None


def _static_file(path: Path) -> web.FileResponse:
    """Serve a phone app file that must be revalidated, so an updated eche.js is not kept by the WebView cache."""
    response = web.FileResponse(path)
    response.headers["Cache-Control"] = "no-cache"
    return response


class MobileRuntime:
    def __init__(self, host, *, detect=None, web_root: str | Path | None = None, ping_interval: float = 20.0, broker=None):
        self.host = host
        if broker is None:
            from waerhouse.scheduler_broker import get_broker
            broker = get_broker()
        self.broker = broker
        self.detect = detect or detect_host_ips
        self._web_root_override = web_root
        self.ping_interval = float(ping_interval)
        home = getattr(getattr(host, "store", None), "home", None) or Path.cwd()
        self.auth = PairingStore(home)
        self._lock = threading.Lock()
        self.running = False
        self.desired = False
        self.error = ""
        self.addresses: list[str] = []
        self.port = 7488
        self.tls = False
        self.loopback = False
        self._signature = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_async: asyncio.Event | None = None
        self._clients: set[_Client] = set()
        self._queue = None
        self._pump: threading.Thread | None = None
        self._pump_stop = threading.Event()
        self._open: dict[str, dict] = {}
        self._live_status: dict[str, str] = {}
        self._sent: dict[tuple[str, str], str] = {}
        self.on_change = None

    def snapshot(self) -> dict:
        with self._lock:
            running = self.running
            addresses = list(self.addresses)
            port = self.port
            tls = self.tls
            error = self.error
            desired = self.desired
            loopback = self.loopback
        code, left = ("", 0)
        pair = ""
        urls = [pair_url(addr, port, tls=tls) for addr in addresses] if running else []
        if running:
            code, left = self.auth.public_code()
            host = preferred_host(addresses, magic_dns())
            if host:
                pair = pair_url(host, port, tls=tls, code=code)
        if running and not error:
            status = "Running"
        elif desired and error:
            status = error
        elif error:
            status = error
        else:
            status = "Off"
        return {
            "desired": desired,
            "running": running,
            "status": status,
            "error": error,
            "port": port,
            "addresses": addresses,
            "urls": urls,
            "pair_url": pair,
            "code": code if running else "",
            "code_expires_in": left if running else 0,
            "devices": self.auth.public_devices(),
            "tls": tls,
            "loopback": loopback,
        }

    def _notify(self) -> None:
        fn = self.on_change
        if fn is None:
            return
        try:
            fn()
        except Exception:
            return

    def _signature_of(self, settings: dict):
        return (
            int(settings.get("mobile_port") or 7488),
            bool(settings.get("mobile_allow_loopback")),
            str(settings.get("mobile_tls_cert") or "").strip(),
            str(settings.get("mobile_tls_key") or "").strip(),
        )

    def apply(self, settings: dict) -> dict:
        """Start or stop to match settings. Returns a snapshot. Does not raise."""
        desired = bool(settings.get("mobile_enabled"))
        with self._lock:
            self.desired = desired
        if not desired:
            self.stop()
            with self._lock:
                self.error = ""
            self._notify()
            return self.snapshot()
        signature = self._signature_of(settings)
        with self._lock:
            same = self.running and signature == self._signature
        if same:
            self._notify()
            return self.snapshot()
        self.stop()
        ok, err = self._start(settings, signature)
        with self._lock:
            self.error = "" if ok else err
            self.desired = True
        self._notify()
        return self.snapshot()

    def _start(self, settings: dict, signature) -> tuple[bool, str]:
        try:
            addresses = choose_addresses(
                self.detect, allow_loopback=bool(settings.get("mobile_allow_loopback")),
            )
        except BindError as exc:
            return False, str(exc)
        port = int(settings.get("mobile_port") or 7488)
        try:
            ssl_ctx = make_ssl(str(settings.get("mobile_tls_cert") or ""), str(settings.get("mobile_tls_key") or ""))
        except (OSError, ValueError, ssl.SSLError) as exc:
            return False, str(exc)
        ready = threading.Event()
        result: dict = {}

        def runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                loop.run_until_complete(self._main(addresses, port, ssl_ctx, ready, result))
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
                self._loop = None

        self._thread = threading.Thread(target=runner, name="waerhouse-mobile", daemon=True)
        self._thread.start()
        if not ready.wait(8):
            self.stop()
            return False, "The mobile server did not start."
        if not result.get("ok"):
            self.stop()
            return False, str(result.get("error") or "The mobile server did not start.")
        with self._lock:
            self.running = True
            self.addresses = list(addresses)
            self.port = port
            self.tls = ssl_ctx is not None
            self.loopback = "127.0.0.1" in addresses
            self._signature = signature
        self.auth.ensure_code()
        self._install_listener()
        self._listen_bus()
        return True, ""

    def stop(self) -> None:
        self._remove_listener()
        self._pump_stop.set()
        bus = getattr(self.host, "bus", None)
        if self._queue is not None and bus is not None:
            try:
                bus.unsubscribe(self._queue)
            except Exception:
                pass
        self._queue = None
        pump = self._pump
        if pump is not None and pump is not threading.current_thread():
            pump.join(timeout=2)
        self._pump = None
        loop = self._loop
        stop = self._stop_async
        if loop is not None and stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5)
        self._thread = None
        self._stop_async = None
        with self._lock:
            self.running = False
            self.addresses = []
            self._signature = None

    def _install_listener(self) -> None:
        engine = getattr(self.host, "engine", None)
        if engine is None:
            return
        try:
            engine.reply_listener = self._on_reply
            from waerhouse.mobile.phone_bridge import PhoneBridge

            if getattr(engine, "phone_bridge", None) is None:
                engine.phone_bridge = PhoneBridge()
            self.phone_bridge = engine.phone_bridge
        except Exception:
            return

    def _remove_listener(self) -> None:
        engine = getattr(self.host, "engine", None)
        if engine is None:
            return
        try:
            if getattr(engine, "reply_listener", None) is self._on_reply:
                engine.reply_listener = None
        except Exception:
            return

    def _on_reply(self, event: dict) -> None:
        """RoomEngine calls this on the turn thread. The event joins the same bus the desktop reads."""
        bus = getattr(self.host, "bus", None)
        if bus is None:
            return
        try:
            bus.publish(dict(event))
        except Exception:
            return

    def _listen_bus(self) -> None:
        bus = getattr(self.host, "bus", None)
        if bus is None or not hasattr(bus, "subscribe"):
            return
        self._pump_stop = threading.Event()
        self._queue = bus.subscribe()
        self._pump = threading.Thread(target=self._pump_loop, name="waerhouse-mobile-events", daemon=True)
        self._pump.start()

    def _pump_loop(self) -> None:
        while not self._pump_stop.is_set():
            item = self._queue
            if item is None:
                return
            try:
                event = item.get(timeout=0.2)
            except queue.Empty:
                continue
            loop = self._loop
            if loop is None or loop.is_closed():
                continue
            try:
                fut = asyncio.run_coroutine_threadsafe(self._fanout(event), loop)
                fut.result(timeout=5)
            except Exception:
                continue

    # --- the desktop send path -------------------------------------------------------------------------------

    def send_chat_message(self, chat_id: str, text: str, images: list | None = None, phone_apk: bool = False) -> dict:
        """Phone text and files go through Host.post_message, the same method the desktop composer ends in.

        MainWindow._send calls HostClient.post_message, and that HTTP route calls
        Host.post_message. source="desktop" keeps the owner's safety and moderation
        path, including delegation, which only starts from the owner's own message.
        Files are the same {b64} list the desktop composer sends, so attachments.clean
        and the adult-profile gate run inside post_message. File bytes are not logged.
        """
        try:
            return self.host.post_message(
                chat_id, text, images or None, source="desktop", phone_apk=phone_apk,
            )
        except TypeError as exc:
            if "phone_apk" not in str(exc):
                raise
            return self.host.post_message(chat_id, text, images or None, source="desktop")

    # --- HTTP ----------------------------------------------------------------------------------------------------------------

    def _build_app(self) -> web.Application:
        app = web.Application(middlewares=[self._errors, self._auth], client_max_size=_upload_max_body())
        app.router.add_get("/api/v1/health", self._health)
        app.router.add_post("/api/v1/pair", self._pair)
        app.router.add_get("/api/v1/me", self._me)
        app.router.add_get("/api/v1/agent-editor", self._agent_editor)
        app.router.add_get("/api/v1/providers/{provider_id}/models", self._provider_models)
        app.router.add_get("/api/v1/phone-control/models", self._phone_control_models)
        app.router.add_post("/api/v1/phone-control/chat", self._phone_control_chat)
        app.router.add_get("/api/v1/phone/job", self._phone_job)
        app.router.add_post("/api/v1/phone/result", self._phone_result)
        app.router.add_post("/api/v1/phone/stop", self._phone_stop)
        app.router.add_get("/api/v1/agents", self._agents)
        app.router.add_post("/api/v1/agents", self._create_agent)
        app.router.add_get("/api/v1/agents/{agent_id}", self._agent)
        app.router.add_patch("/api/v1/agents/{agent_id}", self._patch_agent)
        app.router.add_get("/api/v1/chats", self._chats)
        app.router.add_post("/api/v1/chats", self._create_chat)
        app.router.add_patch("/api/v1/chats/{chat_id}", self._patch_chat)
        app.router.add_post("/api/v1/chats/{chat_id}/members", self._add_member)
        app.router.add_delete("/api/v1/chats/{chat_id}/members/{agent_id}", self._remove_member)
        app.router.add_get("/api/v1/chats/{chat_id}/settings", self._room_settings)
        app.router.add_patch("/api/v1/chats/{chat_id}/settings", self._patch_room_settings)
        app.router.add_delete("/api/v1/chats/{chat_id}", self._delete_chat)
        app.router.add_get("/api/v1/chats/{chat_id}/messages", self._messages)
        app.router.add_post("/api/v1/chats/{chat_id}/messages", self._post_message)
        app.router.add_post("/api/v1/chats/{chat_id}/stop", self._stop)
        app.router.add_get("/api/v1/chats/{chat_id}/tools", self._tool_runs)
        app.router.add_get("/api/v1/chats/{chat_id}/tools/{run_id}", self._tool_calls)
        app.router.add_get("/api/v1/chats/{chat_id}/media", self._chat_media)
        app.router.add_get("/api/v1/media/avatar/{agent_id}", self._avatar)
        app.router.add_get("/api/v1/media/{media_id}", self._media)
        app.router.add_get("/api/v1/stream", self._stream)
        # Generic extension hooks: discovery, health, static assets, custom routes, and HTTP proxy.
        from waerhouse import extensions as _extensions

        _extensions.discover()
        app.router.add_get("/api/v1/extensions", self._extensions_list)
        app.router.add_get("/api/v1/extensions/{ext_id}/health", self._extension_health)
        app.router.add_get("/ext/{ext_id}/{tail:.*}", self._extension_asset)
        for _ext in _extensions.registry().all():
            if _ext.register_routes is not None:
                try:
                    _ext.register_routes(app, self)
                except Exception:
                    pass
            if _ext.base_url and _ext.api_prefix:
                _proxy = self._make_extension_proxy(_ext)
                for _method in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                    app.router.add_route(_method, _ext.api_prefix, _proxy)
                    app.router.add_route(_method, f"{_ext.api_prefix}/{{tail:.*}}", _proxy)
        # Standalone app installer & one-time migration routes (authenticated via bearer middleware)
        app.router.add_get("/api/v1/standalone/migration", self._standalone_migration)
        app.router.add_post("/api/v1/standalone/migration/dismiss", self._standalone_migration_dismiss)
        app.router.add_get("/api/v1/standalone/install/{app_id}", self._standalone_install_status)
        app.router.add_post("/api/v1/standalone/install/{app_id}", self._standalone_install_start)
        # Eche on the phone: status light plus Run / Stop. Same bearer auth. Calls the desktop host's own methods.
        app.router.add_get("/api/v1/eche/status", self._eche_status)
        app.router.add_post("/api/v1/eche/run", self._eche_run)
        app.router.add_post("/api/v1/eche/stop", self._eche_stop)
        # Read-only live feed (chat, tools, log, errors). Never drains the desktop Eche tab's event queue.
        app.router.add_get("/api/v1/eche/feed", self._eche_feed)
        # Eche versions on the phone: list, switch (confirm), previous (confirm), switch progress.
        app.router.add_get("/api/v1/eche/versions", self._eche_versions)
        app.router.add_get("/api/v1/update", self._app_update)
        app.router.add_post("/api/v1/update", self._app_update_start)
        app.router.add_post("/api/v1/update/rollback", self._app_update_rollback)
        app.router.add_post("/api/v1/update/dismiss", self._app_update_dismiss)
        app.router.add_get("/api/v1/eche/versions/status", self._eche_versions_status)
        app.router.add_post("/api/v1/eche/versions/switch", self._eche_versions_switch)
        app.router.add_post("/api/v1/eche/versions/previous", self._eche_versions_previous)
        app.router.add_get("/api/v1/eche/models", self._eche_models)
        app.router.add_post("/api/v1/eche/model", self._eche_set_model)
        app.router.add_get("/api/v1/eche/reasoning", self._eche_reasoning)
        # Voice chat settings per server (same store as ?voice set). Needs Eche running.
        app.router.add_get("/api/v1/eche/voice", self._eche_voice_get)
        app.router.add_post("/api/v1/eche/voice", self._eche_voice_post)
        app.router.add_post("/api/v1/eche/reasoning", self._eche_set_reasoning)
        from waerhouse.mobile.scheduler_routes import register_scheduler_routes

        register_scheduler_routes(app, self.broker)
        app.router.add_get("/", self._page)
        app.router.add_get("/{tail:.*}", self._page)
        return app

    @web.middleware
    async def _errors(self, request: web.Request, handler):
        try:
            return await handler(request)
        except web.HTTPException as exc:
            if request.path.startswith("/api/") or request.path.startswith("/v1/"):
                if exc.status == 413:
                    return _json_error(413, "bad_request", "That request is too large.")
                code = "not_found" if exc.status == 404 else "error"
                return _json_error(exc.status, code, exc.reason or "error")
            raise

    @web.middleware
    async def _auth(self, request: web.Request, handler):
        path = request.path
        # The stream authenticates with ?token= or a first auth frame, not this header.
        is_api = path.startswith("/api/") or path.startswith("/v1/")
        if path in {"/api/v1/health", "/api/v1/pair", "/api/v1/stream"} or not is_api:
            return await handler(request)
        header = request.headers.get("Authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        allow_query_token = (
            path in {"/api/v1/events", "/v1/events"}
            or (
                request.method in {"GET", "HEAD"}
                and (
                    path.startswith("/api/v1/media/")
                    or path.startswith("/api/v1/avatars/")
                    or path.endswith("/file")
                    or path.endswith("/thumb")
                )
            )
        )
        if not token and allow_query_token:
            token = (request.query.get("token") or "").strip()
        device = self.auth.device_for_token(token) if token else None
        if device is None:
            return _json_error(401, "unauthorized", "Sign in with a pairing code.")
        request["device"] = device
        return await handler(request)

    def _features(self) -> dict[str, bool]:
        from waerhouse.features import features_dict

        store = getattr(self.host, "store", None)
        settings = store.settings() if store is not None else None
        return features_dict(settings)

    def _extensions(self) -> list[dict]:
        from waerhouse import extensions

        extensions.discover()
        return extensions.registry().mobile_descriptors()

    async def _health(self, request: web.Request) -> web.Response:
        return web.json_response({
            "ok": True,
            "version": __version__,
            "features": self._features(),
            "extensions": self._extensions(),
        })

    async def _pair(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_error(400, "bad_request", "Send JSON.")
        if not isinstance(body, dict):
            return _json_error(400, "bad_request", "Send a JSON object.")
        ip = request.remote or ""
        try:
            result = self.auth.pair(str(body.get("code") or ""), str(body.get("device_name") or ""), ip)
        except RateLimited:
            return _json_error(429, "rate_limited", "Too many attempts. Wait a minute and try again.")
        except InvalidCode:
            return _json_error(400, "invalid_code", "That pairing code is not valid.")
        self._baseline(str(result.get("device_id") or ""))
        return web.json_response(result)

    def _baseline(self, device_id: str) -> None:
        """Old history is already read. Messages that arrive after pairing count."""
        if not device_id:
            return
        store = getattr(self.host, "store", None)
        if store is None:
            return
        cursors = {}
        try:
            rooms = store.list_rooms()
        except Exception:
            return
        for room in rooms:
            room_id = str(room.get("id") or "")
            if not room_id:
                continue
            try:
                rows = store.list_messages(room_id, limit=1)
            except Exception:
                continue
            if rows:
                cursors[room_id] = str(rows[-1].get("id") or "")
        self.auth.note_reads(device_id, cursors)

    async def _extensions_list(self, request: web.Request) -> web.Response:
        return web.json_response({"extensions": self._extensions()})

    async def _extension_health(self, request: web.Request) -> web.Response:
        from waerhouse import extensions

        ext = extensions.registry().get(request.match_info.get("ext_id", ""))
        if ext is None:
            return _json_error(404, "not_found", "Unknown extension.")
        payload = await extensions.check_extension_health(ext)
        return web.json_response(payload, status=200 if payload.get("online") else 503)

    async def _extension_asset(self, request: web.Request) -> web.StreamResponse:
        from waerhouse import extensions

        ext = extensions.registry().get(request.match_info.get("ext_id", ""))
        if ext is None:
            return web.Response(status=404, text="Not found")
        tail = request.match_info.get("tail", "")
        local = extensions.resolve_extension_asset(ext, tail)
        if local is not None:
            return web.FileResponse(local, headers={"Cache-Control": "no-store"})
        if ext.base_url:
            clean = tail.lstrip("/")
            if not clean or ".." in Path(clean).parts:
                return web.Response(status=404, text="Not found")
            return await extensions.proxy_extension_request(request, ext, target_path=f"/mobile/{clean}")
        return web.Response(status=404, text="Not found")

    def _make_extension_proxy(self, ext):
        from waerhouse import extensions

        async def _handler(request: web.Request) -> web.StreamResponse:
            return await extensions.proxy_extension_request(request, ext)

        return _handler

    async def _app_update(self, request: web.Request) -> web.Response:
        from waerhouse.update.service import banner_state

        return web.json_response(await asyncio.to_thread(banner_state, self.host))

    async def _app_update_body(self, request: web.Request) -> dict | None:
        try:
            body = await request.json()
        except Exception:
            body = None
        return body if isinstance(body, dict) else None

    async def _app_update_start(self, request: web.Request) -> web.Response:
        from waerhouse.update.apply import UpdateError
        from waerhouse.update.service import start_update

        body = await self._app_update_body(request)
        if body is None or body.get("confirm") is not True:
            return _json_error(400, "confirm_required", "Confirm the action first.")
        try:
            return web.json_response(await asyncio.to_thread(start_update, self.host, confirm=True))
        except UpdateError as exc:
            return _json_error(exc.status, exc.code, exc.line)

    async def _app_update_rollback(self, request: web.Request) -> web.Response:
        from waerhouse.update.apply import UpdateError
        from waerhouse.update.service import rollback_now

        body = await self._app_update_body(request)
        if body is None or body.get("confirm") is not True:
            return _json_error(400, "confirm_required", "Confirm the action first.")
        try:
            return web.json_response(await asyncio.to_thread(rollback_now, self.host, confirm=True))
        except UpdateError as exc:
            return _json_error(exc.status, exc.code, exc.line)

    async def _app_update_dismiss(self, request: web.Request) -> web.Response:
        from waerhouse.update.service import dismiss

        return web.json_response(await asyncio.to_thread(dismiss, self.host))

    async def _standalone_migration(self, request: web.Request) -> web.Response:
        from waerhouse.standalone_migration import check_migration

        store = getattr(self.host, "store", None)
        settings = store.settings() if store is not None else {}
        return web.json_response(await asyncio.to_thread(check_migration, settings=settings))

    async def _standalone_migration_dismiss(self, request: web.Request) -> web.Response:
        from waerhouse.standalone_migration import dismiss_migration

        body = await self._app_update_body(request) or {}
        apps = body.get("apps") if isinstance(body.get("apps"), list) else None
        return web.json_response(await asyncio.to_thread(dismiss_migration, apps))

    async def _standalone_install_status(self, request: web.Request) -> web.Response:
        from waerhouse.standalone_installer import manager as install_manager

        app_id = str(request.match_info.get("app_id") or "").strip().lower()
        return web.json_response(await asyncio.to_thread(install_manager().status, app_id))

    async def _standalone_install_start(self, request: web.Request) -> web.Response:
        from waerhouse import extensions, standalone as sa
        from waerhouse.standalone_installer import known_spec, manager as install_manager

        app_id = str(request.match_info.get("app_id") or "").strip().lower()
        ext = extensions.registry().get(app_id)
        spec = sa.spec_for_extension(ext) if ext is not None else known_spec(app_id)
        if spec is None:
            return _json_error(404, "not_found", f"Unknown standalone app: {app_id}")
        if not spec.can_auto_install():
            return _json_error(400, "not_auto_installable", f"{spec.label} cannot be auto-installed.")
        return web.json_response(await asyncio.to_thread(install_manager().start_install, spec))

    async def _eche_status(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import eche_view

        return web.json_response(await asyncio.to_thread(eche_view.status, self.host))

    async def _eche_action(self, request: web.Request, action: str) -> web.Response:
        from waerhouse.mobile import eche_view

        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict) or body.get("confirm") is not True:
            return _json_error(400, "confirm_required", "Confirm the action first.")
        fn = eche_view.run if action == "run" else eche_view.stop
        try:
            return web.json_response(await asyncio.to_thread(fn, self.host))
        except eche_view.Busy as exc:
            return _json_error(409, "busy", str(exc))
        except eche_view.NotInstalled as exc:
            return _json_error(409, "not_installed", str(exc))
        except eche_view.Failed as exc:
            return _json_error(500, "eche_failed", str(exc))

    async def _eche_feed(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import eche_view

        since = request.query.get("since", "")
        kinds = request.query.get("kinds")
        return web.json_response(await asyncio.to_thread(eche_view.feed, self.host, since, kinds))

    async def _eche_versions(self, request: web.Request) -> web.Response:
        from waerhouse.eche import versions

        refresh = request.query.get("refresh") in {"1", "true"}
        return web.json_response(await asyncio.to_thread(lambda: versions.list_versions(self.host, refresh=refresh)))

    async def _eche_versions_status(self, request: web.Request) -> web.Response:
        from waerhouse.eche import versions

        return web.json_response(versions.job_status(self.host))

    async def _eche_versions_switch(self, request: web.Request, *, previous: bool = False) -> web.Response:
        from waerhouse.eche import versions
        from waerhouse.mobile import eche_view

        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict) or body.get("confirm") is not True:
            return _json_error(400, "confirm_required", "Confirm the action first.")
        if eche_view.is_busy(self.host):
            return _json_error(409, "busy", "Eche is busy. Try again in a moment.")
        try:
            if previous:
                ref = await asyncio.to_thread(versions.previous_target, self.host)
            else:
                ref = str(body.get("commit") or "")
            return web.json_response(versions.start_switch(self.host, ref), status=202)
        except versions.SwitchError as exc:
            return _json_error(exc.status, exc.code, exc.line)

    async def _eche_versions_previous(self, request: web.Request) -> web.Response:
        return await self._eche_versions_switch(request, previous=True)

    async def _eche_run(self, request: web.Request) -> web.Response:
        return await self._eche_action(request, "run")

    async def _eche_stop(self, request: web.Request) -> web.Response:
        return await self._eche_action(request, "stop")

    async def _phone_control_models(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import phone_control

        try:
            payload = await asyncio.to_thread(phone_control.list_models, self.host)
        except Exception as exc:
            return self._fail(exc)
        return web.json_response(payload)

    async def _phone_control_chat(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import phone_control
        from waerhouse.providers.base import ProviderError, describe_exception

        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        try:
            payload = await asyncio.to_thread(phone_control.chat, self.host, body)
        except ProviderError as exc:
            return _json_error(502, "error", describe_exception(exc)[:180])
        except Exception as exc:
            return self._fail(exc)
        return web.json_response(payload)

    def _bridge(self):
        bridge = getattr(self, "phone_bridge", None)
        if bridge is None:
            engine = getattr(self.host, "engine", None)
            bridge = getattr(engine, "phone_bridge", None) if engine is not None else None
        return bridge

    def _phone_apk(self, request: web.Request) -> bool:
        if (request.headers.get("X-Waerhouse-Phone") or "").strip() == "1":
            return True
        return "WaerhouseAndroid/" in (request.headers.get("User-Agent") or "")

    async def _phone_job(self, request: web.Request) -> web.Response:
        bridge = self._bridge()
        job = bridge.claim() if bridge is not None else None
        return web.json_response({"job": job})

    async def _phone_result(self, request: web.Request) -> web.Response:
        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        bridge = self._bridge()
        if bridge is None:
            return _json_error(409, "error", "No phone action is waiting.")
        ok = bridge.finish(str(body.get("id") or ""), str(body.get("result") or ""))
        if not ok:
            return _json_error(409, "error", "That phone action is no longer waiting.")
        return web.json_response({"ok": True})

    async def _phone_stop(self, request: web.Request) -> web.Response:
        bridge = self._bridge()
        if bridge is not None:
            bridge.stop()
        return web.json_response({"stopped": True})

    async def _provider_models(self, request: web.Request) -> web.Response:
        provider_id = str(request.match_info.get("provider_id") or "").strip()
        agent_id = str(request.query.get("agent_id") or "").strip()
        if not provider_id:
            return _json_error(400, "bad_request", "Provider id is required.")
        try:
            payload = await asyncio.to_thread(self.host.agent_model_list, provider_id, agent_id)
        except Exception as exc:
            return self._fail(exc)
        models_out = [str(m).strip() for m in (payload.get("models") or []) if str(m or "").strip()]
        return web.json_response({
            "provider_id": provider_id,
            "models": models_out,
            "error": str(payload.get("error") or ""),
        })

    async def _eche_voice_get(self, request: web.Request) -> web.Response:
        host = self.host
        return web.json_response(await asyncio.to_thread(host.eche_voice, "get", None))

    async def _eche_voice_post(self, request: web.Request) -> web.Response:
        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        try:
            payload = await asyncio.to_thread(self.host.eche_voice, str(body.get("action") or "set"), body)
        except ValueError as exc:
            return _json_error(400, "bad_request", str(exc)[:180])
        return web.json_response(payload)

    async def _eche_models(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import eche_view

        slot = str(request.query.get("slot") or "").strip()
        refresh = request.query.get("refresh") in {"1", "true"}
        try:
            payload = await asyncio.to_thread(eche_view.models, self.host, slot=slot, refresh=refresh)
        except ValueError as exc:
            return _json_error(400, "bad_request", str(exc)[:180])
        return web.json_response(payload)

    async def _eche_set_model(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import eche_view

        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        model = str(body.get("model") or "")
        slot = str(body.get("slot") or "")
        try:
            payload = await asyncio.to_thread(eche_view.set_model, self.host, model, slot=slot)
        except ValueError as exc:
            return _json_error(400, "bad_request", str(exc)[:180])
        except eche_view.NotInstalled as exc:
            return _json_error(409, "not_installed", str(exc))
        except eche_view.Failed as exc:
            return _json_error(500, "eche_failed", str(exc))
        return web.json_response(payload)

    async def _eche_reasoning(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import eche_view

        slot = str(request.query.get("slot") or "").strip()
        try:
            payload = await asyncio.to_thread(eche_view.reasoning, self.host, slot=slot)
        except ValueError as exc:
            return _json_error(400, "bad_request", str(exc)[:180])
        return web.json_response(payload)

    async def _eche_set_reasoning(self, request: web.Request) -> web.Response:
        from waerhouse.mobile import eche_view

        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        if "enabled" not in body or not isinstance(body.get("enabled"), bool):
            return _json_error(400, "bad_request", "enabled must be a boolean.")
        slot = str(body.get("slot") or "")
        try:
            payload = await asyncio.to_thread(eche_view.set_reasoning, self.host, body["enabled"], slot=slot)
        except ValueError as exc:
            return _json_error(400, "bad_request", str(exc)[:180])
        except eche_view.NotInstalled as exc:
            return _json_error(409, "not_installed", str(exc))
        except eche_view.Failed as exc:
            return _json_error(500, "eche_failed", str(exc))
        return web.json_response(payload)

    async def _me(self, request: web.Request) -> web.Response:
        device = request["device"]
        return web.json_response({
            "device_id": device["id"],
            "device_name": device["name"],
            "features": self._features(),
            "extensions": self._extensions(),
        })

    async def _agents(self, request: web.Request) -> web.Response:
        store = self.host.store
        home = store.home
        rows = []
        try:
            agents = store.list_agents()
        except Exception:
            agents = []
        for row in agents:
            agent_id = str(row.get("id") or "")
            status = self._live_status.get(agent_id) or "idle"
            rows.append(agent_view(home, row, status))
        return web.json_response(rows)

    async def _read_body(self, request: web.Request):
        try:
            body = await request.json()
        except Exception:
            return _json_error(400, "bad_request", "Send JSON.")
        if not isinstance(body, dict):
            return _json_error(400, "bad_request", "Send a JSON object.")
        return body

    def _fail(self, exc: Exception) -> web.Response:
        if isinstance(exc, PermissionError):
            detail = str(exc or "")
            if detail == "not_available":
                detail = "Not available."
            elif not detail:
                detail = "Not allowed."
            return _json_error(403, "forbidden", detail[:180])
        if isinstance(exc, KeyError):
            return _json_error(404, "not_found", "No chat or agent with that id.")
        if isinstance(exc, ValueError):
            detail = str(exc or "")[:180] or "Check the form and try again."
            return _json_error(400, "bad_request", detail)
        return _json_error(500, "error", "That change was not saved.")

    async def _agent_editor(self, request: web.Request) -> web.Response:
        from waerhouse.host.records import editor_catalog

        loop = asyncio.get_running_loop()
        try:
            payload = await loop.run_in_executor(None, lambda: editor_catalog(self.host))
        except Exception:
            return _json_error(500, "error", "The agent editor could not be loaded.")
        return web.json_response(payload)

    async def _agent(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import editor_agent

        agent_id = request.match_info["agent_id"]
        if not _safe_id(agent_id):
            return _json_error(404, "not_found", "No agent with that id.")
        row = self.host.store.get_agent(agent_id)
        if row is None:
            return _json_error(404, "not_found", "No agent with that id.")
        shown = editor_agent(row)
        status = self._live_status.get(agent_id) or "idle"
        summary = agent_view(self.host.store.home, row, status)
        shown["avatar_url"] = summary["avatar_url"]
        shown["status"] = summary["status"]
        return web.json_response(shown)

    async def _create_agent(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import create_mobile_agent, editor_agent

        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        loop = asyncio.get_running_loop()
        try:
            saved = await loop.run_in_executor(None, lambda: create_mobile_agent(self.host, body))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The agent was not saved.")
        return web.json_response(editor_agent(saved), status=201)

    async def _patch_agent(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import editor_agent, update_mobile_agent

        agent_id = request.match_info["agent_id"]
        if not _safe_id(agent_id):
            return _json_error(404, "not_found", "No agent with that id.")
        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        loop = asyncio.get_running_loop()
        try:
            saved = await loop.run_in_executor(None, lambda: update_mobile_agent(self.host, agent_id, body))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The agent was not saved.")
        return web.json_response(editor_agent(saved))

    async def _create_chat(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import create_mobile_chat

        device = request["device"]
        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        loop = asyncio.get_running_loop()
        try:
            room = await loop.run_in_executor(None, lambda: create_mobile_chat(self.host, body))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The chat was not created.")
        seen = self.auth.last_read(device["id"], str(room.get("id") or ""))
        return web.json_response({"chat": chat_view(self.host.store, room, seen_id=seen)}, status=201)

    async def _delete_chat(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import delete_mobile_chat

        chat_id = request.match_info["chat_id"]
        if not _safe_id(chat_id):
            return _json_error(404, "not_found", "No chat with that id.")
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, lambda: delete_mobile_chat(self.host, chat_id))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The chat was not deleted.")
        return web.json_response({"ok": True})

    def _chat_response(self, request: web.Request, room: dict) -> web.Response:
        device = request["device"]
        room_id = str(room.get("id") or "")
        seen = self.auth.last_read(device["id"], room_id)
        return web.json_response({"chat": chat_view(self.host.store, room, seen_id=seen)})

    async def _patch_chat(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import rename_mobile_chat

        chat_id = request.match_info["chat_id"]
        if not _safe_id(chat_id):
            return _json_error(404, "not_found", "No chat with that id.")
        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        loop = asyncio.get_running_loop()
        try:
            room = await loop.run_in_executor(None, lambda: rename_mobile_chat(self.host, chat_id, body))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The room was not renamed.")
        return self._chat_response(request, room)

    async def _add_member(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import add_mobile_member

        chat_id = request.match_info["chat_id"]
        if not _safe_id(chat_id):
            return _json_error(404, "not_found", "No chat with that id.")
        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        loop = asyncio.get_running_loop()
        try:
            room = await loop.run_in_executor(None, lambda: add_mobile_member(self.host, chat_id, body))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The agent was not added.")
        return self._chat_response(request, room)

    async def _remove_member(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import remove_mobile_member

        chat_id = request.match_info["chat_id"]
        agent_id = request.match_info["agent_id"]
        if not _safe_id(chat_id) or not _safe_id(agent_id):
            return _json_error(404, "not_found", "No chat or agent with that id.")
        loop = asyncio.get_running_loop()
        try:
            room = await loop.run_in_executor(None, lambda: remove_mobile_member(self.host, chat_id, agent_id))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The agent was not removed.")
        return self._chat_response(request, room)

    async def _room_settings(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import room_settings_view

        chat_id = request.match_info["chat_id"]
        if not _safe_id(chat_id):
            return _json_error(404, "not_found", "No chat with that id.")
        try:
            return web.json_response({"settings": room_settings_view(self.host, chat_id)})
        except KeyError:
            return _json_error(404, "not_found", "No chat with that id.")

    async def _patch_room_settings(self, request: web.Request) -> web.Response:
        from waerhouse.mobile.mutate import update_room_settings

        chat_id = request.match_info["chat_id"]
        if not _safe_id(chat_id):
            return _json_error(404, "not_found", "No chat with that id.")
        body = await self._read_body(request)
        if isinstance(body, web.Response):
            return body
        loop = asyncio.get_running_loop()
        try:
            settings = await loop.run_in_executor(None, lambda: update_room_settings(self.host, chat_id, body))
        except Exception as exc:
            if isinstance(exc, (PermissionError, KeyError, ValueError)):
                return self._fail(exc)
            return _json_error(500, "error", "The room settings were not saved.")
        return web.json_response({"settings": settings})

    async def _chats(self, request: web.Request) -> web.Response:
        device = request["device"]
        store = self.host.store
        try:
            rooms = store.list_rooms()
        except Exception:
            rooms = []
        chats = []
        for room in rooms:
            seen = self.auth.last_read(device["id"], str(room.get("id") or ""))
            chats.append(chat_view(store, room, seen_id=seen))
        chats.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
        return web.json_response(chats)

    async def _messages(self, request: web.Request) -> web.Response:
        device = request["device"]
        chat_id = request.match_info["chat_id"]
        store = self.host.store
        if store.get_room(chat_id) is None:
            return _json_error(404, "not_found", "No chat with that id.")
        before = request.query.get("before") or None
        try:
            limit = int(request.query.get("limit") or 50)
        except (TypeError, ValueError):
            limit = 50
        limit = max(1, min(limit, 200))
        try:
            all_rows = store._read_messages(chat_id)
        except Exception:
            all_rows = []
        ids = [str(row.get("id") or "") for row in all_rows]
        if before:
            if before in ids:
                ids = ids[:ids.index(before)]
            else:
                ids = []
        page_ids = ids[-limit:]
        has_more = bool(ids) and (not page_ids or ids[0] != page_ids[0])
        by_id = {str(row.get("id") or ""): row for row in all_rows}
        messages = [message_view(store.home, by_id[item]) for item in page_ids if item in by_id]
        if not before and page_ids:
            self.auth.mark_read(device["id"], chat_id, page_ids[-1])
        return web.json_response({"messages": messages, "has_more": has_more})

    async def _tool_runs(self, request: web.Request) -> web.Response:
        """Runs in this chat that called tools, oldest first, plus the newest run id (for a live view)."""
        from waerhouse import tool_trace

        chat_id = request.match_info["chat_id"]
        store = self.host.store
        if store.get_room(chat_id) is None:
            return _json_error(404, "not_found", "No chat with that id.")
        items = tool_trace.runs(store.home, chat_id)
        return web.json_response({"runs": items, "latest_run_id": items[-1]["run_id"] if items else ""})

    async def _tool_calls(self, request: web.Request) -> web.Response:
        """Every tool call of one run, in order. `run_id` may be 'latest' for the newest run (live runs too)."""
        from waerhouse import tool_trace

        chat_id = request.match_info["chat_id"]
        run_id = request.match_info["run_id"]
        store = self.host.store
        if store.get_room(chat_id) is None:
            return _json_error(404, "not_found", "No chat with that id.")
        if run_id == "all":
            calls = tool_trace.recent_calls(store.home, chat_id, limit=120)
            source = "all"
        else:
            if run_id == "latest":
                run_id = tool_trace.latest_run(store.home, chat_id, request.query.get("agent_id") or "")
            calls = tool_trace.calls_for_run(store.home, chat_id, run_id) if run_id else []
            source = "trace"
            if not calls and run_id:
                calls = tool_trace.audit_calls_for_run(store.home, chat_id, run_id)
                source = "audit" if calls else "none"
        errors = sum(1 for c in calls if c.get("declined") or str(c.get("status") or "ok") not in {"ok", ""})
        return web.json_response({
            "chat_id": chat_id,
            "run_id": run_id,
            "agent_name": str(calls[0].get("agent_name") or "") if calls else "",
            "count": len(calls),
            "errors": errors,
            "source": source,
            "calls": calls,
        })

    async def _post_message(self, request: web.Request) -> web.Response:
        chat_id = request.match_info["chat_id"]
        store = self.host.store
        if store.get_room(chat_id) is None:
            return _json_error(404, "not_found", "No chat with that id.")
        parsed = await self._parse_outgoing(request)
        if isinstance(parsed, web.Response):
            return parsed
        text, client_id, images = parsed
        if client_id:
            previous = self._sent.get((chat_id, client_id))
            if previous:
                return web.json_response({"message_id": previous, "client_id": client_id}, status=202)
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(
                None, lambda: self.send_chat_message(chat_id, text, images, phone_apk=self._phone_apk(request)),
            )
        except PermissionError:
            return _json_error(403, "forbidden", "Not available.")
        except KeyError:
            return _json_error(404, "not_found", "No chat with that id.")
        except ValueError as exc:
            detail = str(exc or "")[:180] or "The message was refused."
            return _json_error(400, "bad_request", detail)
        except Exception:
            return _json_error(500, "error", "The message was not sent.")
        message = (result or {}).get("message") if isinstance(result, dict) else None
        message_id = str((message or {}).get("id") or "")
        if not message_id:
            return _json_error(500, "error", "The message was not saved.")
        if client_id:
            self._sent[(chat_id, client_id)] = message_id
        return web.json_response({"message_id": message_id, "client_id": client_id}, status=202)

    async def _parse_outgoing(self, request: web.Request):
        """(text, client_id, images|None) or an error response. images is the desktop {b64, name} list."""
        ctype = (request.content_type or "").split(";", 1)[0].strip().lower()
        try:
            if ctype == "multipart/form-data":
                return await self._parse_multipart(request)
            length = request.content_length
            if length is not None and length > _JSON_MAX_BODY:
                return _json_error(400, "bad_request", "That request is too large.")
            try:
                body = await request.json()
            except Exception:
                return _json_error(400, "bad_request", "Send JSON.")
            if not isinstance(body, dict):
                return _json_error(400, "bad_request", "Send a JSON object.")
            raw = body.get("text")
            if not isinstance(raw, str):
                return _json_error(400, "bad_request", "The message text has to be a string.")
            images = _json_images(body)
            text = raw.strip()
            if not text and not images:
                return _json_error(400, "empty", "A message needs text.")
            client_id = str(body.get("client_id") or "")[:80]
            return text, client_id, images
        except ValueError as exc:
            detail = str(exc or "")[:180] or "The message was refused."
            return _json_error(400, "bad_request", detail)

    async def _parse_multipart(self, request: web.Request):
        try:
            reader = await request.multipart()
        except Exception:
            return _json_error(400, "bad_request", "Send the message as form data.")
        text = ""
        client_id = ""
        images: list[dict] = []
        saw_text = False
        file_parts = 0
        while True:
            try:
                part = await reader.next()
            except Exception:
                return _json_error(400, "bad_request", "Send the message as form data.")
            if part is None:
                break
            name = str(part.name or "")
            if part.filename:
                file_parts += 1
                try:
                    if file_parts > attachment_rules.MAX_ATTACHMENTS + 1:
                        # clean() refuses anything past the desktop ceiling. Drain the rest so the
                        # connection stays usable, and do not keep the bytes.
                        await _discard_part(part, attachment_rules.MAX_VIDEO_BYTES)
                        continue
                    raw = await _read_part(part, attachment_rules.MAX_VIDEO_BYTES)
                except ValueError:
                    return _json_error(400, "bad_request", "an attachment is too large")
                images.append({
                    "b64": base64.b64encode(raw).decode("ascii"),
                    "name": attachment_rules.display_name(part.filename),
                })
                continue
            if name == "text" and not saw_text:
                saw_text = True
                try:
                    text = (await part.text()).strip()
                except Exception:
                    return _json_error(400, "bad_request", "The message text has to be a string.")
            elif name == "client_id" and not client_id:
                try:
                    client_id = (await part.text())[:80]
                except Exception:
                    client_id = ""
        if not text and not images:
            return _json_error(400, "empty", "A message needs text.")
        return text, client_id, images or None

    async def _stop(self, request: web.Request) -> web.Response:
        chat_id = request.match_info["chat_id"]
        store = self.host.store
        if store.get_room(chat_id) is None:
            return _json_error(404, "not_found", "No chat with that id.")
        cancel = getattr(self.host, "cancel", None)
        if not callable(cancel):
            return _json_error(501, "not_supported", "Stopping a generation is not available.")
        loop = asyncio.get_running_loop()
        try:
            count = await loop.run_in_executor(None, lambda: cancel(chat_id))
        except Exception:
            return _json_error(500, "error", "Could not stop the generation.")
        return web.json_response({"stopped": bool(count)}, status=202)

    async def _chat_media(self, request: web.Request) -> web.Response:
        """All images, videos, and audio shared in one chat (chat attachments + Media Studio outputs)."""
        from aiohttp import ClientError, ClientSession, ClientTimeout
        from waerhouse import extensions

        chat_id = request.match_info["chat_id"]
        store = self.host.store
        if store.get_room(chat_id) is None:
            return _json_error(404, "not_found", "No chat with that id.")

        items: list[dict] = []
        media_dir = Path(store.home) / "media"
        for row in store.room_media(chat_id):
            mid = str(row.get("id") or "").strip()
            if not mid:
                continue
            meta: dict = {}
            meta_path = media_dir / f"{mid}.json"
            if meta_path.is_file():
                try:
                    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        meta = loaded
                except Exception:
                    pass
            mime = str(row.get("mime") or meta.get("mime") or "application/octet-stream")
            if mime.startswith("video/"):
                kind = "video"
            elif mime.startswith("audio/"):
                kind = "audio"
            else:
                kind = "image"
            blob = media_dir / mid
            size_bytes = int(meta.get("size") or (blob.stat().st_size if blob.is_file() else 0))
            items.append({
                "id": mid,
                "name": str(meta.get("name") or mid),
                "kind": kind,
                "mime": mime,
                "size_bytes": size_bytes,
                "url": f"/api/v1/media/{mid}",
                "thumb_url": f"/api/v1/media/{mid}" if kind == "image" else "",
                "speaker_name": str(row.get("speaker_name") or ""),
                "role": str(row.get("role") or ""),
                "ts": str(row.get("ts") or ""),
                "source": "chat",
            })

        # Best-effort: include Media Studio outputs linked to this chat (source_room_id == chat_id).
        extensions.discover()
        media_ext = extensions.registry().get("media")
        if media_ext is not None and media_ext.base_url:
            try:
                url = f"{media_ext.base_url}/api/v1/media-lib/items?room_id={chat_id}"
                async with ClientSession(timeout=ClientTimeout(total=1.5), trust_env=False) as session:
                    async with session.get(url) as resp:
                        if resp.status == 200:
                            body = await resp.json()
                            for rec in (body.get("items") or []):
                                if not isinstance(rec, dict) or not rec.get("id"):
                                    continue
                                rid = str(rec["id"])
                                raw_kind = str(rec.get("kind") or "clip").lower()
                                kind = "video" if raw_kind in ("video", "clip", "render") else ("audio" if raw_kind == "audio" else "image")
                                created = rec.get("created_at")
                                ts_str = ""
                                if isinstance(created, (int, float)) and created > 0:
                                    from datetime import datetime, timezone

                                    ts_str = datetime.fromtimestamp(created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                                items.append({
                                    "id": rid,
                                    "name": str(rec.get("name") or rid),
                                    "kind": kind,
                                    "mime": "video/mp4" if kind == "video" else ("audio/mpeg" if kind == "audio" else "image/jpeg"),
                                    "size_bytes": int(rec.get("size_bytes") or 0),
                                    "duration": float(rec.get("duration") or 0.0),
                                    "url": f"/api/v1/media-lib/items/{rid}/file",
                                    "thumb_url": f"/api/v1/media-lib/items/{rid}/thumb",
                                    "speaker_name": "Media Studio",
                                    "role": "agent",
                                    "ts": ts_str,
                                    "source": "media_studio",
                                })
            except (ClientError, asyncio.TimeoutError, OSError, ValueError):
                pass

        items.sort(key=lambda it: str(it.get("ts") or ""), reverse=True)
        return web.json_response({"chat_id": chat_id, "items": items})

    async def _media(self, request: web.Request) -> web.StreamResponse:
        media_id = request.match_info["media_id"]
        if not _safe_id(media_id):
            return _json_error(404, "not_found", "No such file.")
        store = self.host.store
        blob = Path(store.home) / "media" / media_id
        if blob.is_file():
            mime = "application/octet-stream"
            meta_path = Path(store.home) / "media" / f"{media_id}.json"
            if meta_path.is_file():
                try:
                    mime = json.loads(meta_path.read_text(encoding="utf-8")).get("mime") or mime
                except Exception:
                    pass
            return web.FileResponse(blob, headers={"Content-Type": mime, "Accept-Ranges": "bytes"})
        try:
            data, mime = store.read_media(media_id)
        except Exception:
            return _json_error(404, "not_found", "No such file.")
        return web.Response(body=data, content_type=mime or "application/octet-stream", headers={"Accept-Ranges": "bytes"})

    async def _avatar(self, request: web.Request) -> web.Response:
        agent_id = request.match_info["agent_id"]
        if not _safe_id(agent_id):
            return _json_error(404, "not_found", "No picture.")
        path = Path(self.host.store.home) / "avatars" / f"{agent_id}.png"
        if not path.is_file():
            return _json_error(404, "not_found", "No picture.")
        return web.FileResponse(path)

    async def _page(self, request: web.Request) -> web.Response:
        if request.path.startswith("/api/") or request.path.startswith("/v1/"):
            return _json_error(404, "not_found", "No such endpoint.")
        root = find_web_root(self._web_root_override)
        if root is None:
            if request.path not in {"/", ""} and "." in Path(request.path).name:
                return web.Response(status=404, text="Not found", content_type="text/plain")
            return web.Response(text=_PLACEHOLDER, content_type="text/html")
        rel = request.path.lstrip("/")
        if not rel:
            return _static_file(root / "index.html")
        target = (root / rel).resolve()
        try:
            target.relative_to(root.resolve())
        except ValueError:
            return web.Response(status=404, text="Not found", content_type="text/plain")
        if target.is_file():
            return _static_file(target)
        if "." not in Path(rel).name and (root / "index.html").is_file():
            return _static_file(root / "index.html")
        return web.Response(status=404, text="Not found", content_type="text/plain")

    async def _stream(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=None)
        await ws.prepare(request)
        client = _Client(ws)
        # The query string may hold a token. It is not logged.
        query_token = request.query.get("token") or ""
        if query_token:
            device = self.auth.device_for_token(query_token)
            if device is None:
                await self._reject_socket(ws)
                return ws
            self._accept(client, device)
            await ws.send_json({"type": "hello", "server_version": __version__})
        ping_task = asyncio.create_task(self._ping(client))
        try:
            async for msg in ws:
                if msg.type != web.WSMsgType.TEXT:
                    if msg.type in {web.WSMsgType.CLOSE, web.WSMsgType.CLOSING, web.WSMsgType.ERROR}:
                        break
                    continue
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                kind = str(data.get("type") or "")
                if not client.authed:
                    if kind != "auth":
                        continue
                    device = self.auth.device_for_token(str(data.get("token") or ""))
                    if device is None:
                        await self._reject_socket(ws)
                        break
                    self._accept(client, device)
                    await ws.send_json({"type": "hello", "server_version": __version__})
                    continue
                if kind == "pong":
                    continue
                if kind == "subscribe":
                    ids = data.get("chat_ids")
                    if isinstance(ids, list):
                        client.chat_ids = {str(item) for item in ids}
                    else:
                        client.chat_ids = None
        finally:
            ping_task.cancel()
            self._clients.discard(client)
        return ws

    async def _reject_socket(self, ws: web.WebSocketResponse) -> None:
        """1008 is what the phone treats as "this token is dead" before hello."""
        try:
            await ws.send_json({"error": "unauthorized", "detail": "Sign in with a pairing code."})
        except Exception:
            pass
        try:
            await ws.close(code=1008, message=b"unauthorized")
        except Exception:
            pass

    def drop_device(self, device_id: str) -> None:
        """Close this phone's live sockets. Revoke already deleted the token."""
        loop = self._loop
        if loop is None or loop.is_closed() or not device_id:
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(self._drop_device(str(device_id)), loop)
            fut.result(timeout=3)
        except Exception:
            return

    async def _drop_device(self, device_id: str) -> None:
        for client in list(self._clients):
            if client.device_id != device_id:
                continue
            self._clients.discard(client)
            try:
                await client.ws.close(code=1008, message=b"unauthorized")
            except Exception:
                pass

    def _accept(self, client: _Client, device: dict) -> None:
        client.authed = True
        client.device_id = str(device.get("id") or "")
        self._clients.add(client)

    async def _ping(self, client: _Client) -> None:
        try:
            while True:
                await asyncio.sleep(self.ping_interval)
                if client.authed and not client.ws.closed:
                    await client.ws.send_json({"type": "ping"})
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def _main(self, addresses, port, ssl_ctx, ready: threading.Event, result: dict) -> None:
        runner = web.AppRunner(self._build_app(), access_log=None)
        try:
            await runner.setup()
            for host in addresses:
                if host in {"0.0.0.0", "::", "::0"}:
                    raise BindError("Refusing to listen on every address.")
                site = web.TCPSite(runner, host, port, ssl_context=ssl_ctx)
                await site.start()
        except Exception as exc:
            result["ok"] = False
            result["error"] = f"Could not listen: {exc}"
            ready.set()
            try:
                await runner.cleanup()
            except Exception:
                pass
            return
        result["ok"] = True
        ready.set()
        stop = asyncio.Event()
        self._stop_async = stop

        async def _broker_ticker() -> None:
            while not stop.is_set():
                try:
                    self.broker.tick()
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

        ticker_task = asyncio.create_task(_broker_ticker())
        await stop.wait()
        ticker_task.cancel()
        try:
            await ticker_task
        except asyncio.CancelledError:
            pass
        for client in list(self._clients):
            try:
                await client.ws.close()
            except Exception:
                pass
        self._clients.clear()
        try:
            await runner.cleanup()
        except Exception:
            pass

    # --- bus events -> WebSocket frames -----------------------------------------------------------------------

    async def _fanout(self, event: dict) -> None:
        if not isinstance(event, dict):
            return
        kind = str(event.get("type") or "")
        if kind == "rooms_changed":
            await self._fanout_rooms(event)
            return
        if kind == "agents_changed":
            await self._fanout_agents(event)
            return
        shared, chat_id = self._shared_frames(event)
        if not shared and not chat_id:
            return
        dead = []
        for client in list(self._clients):
            if not client.authed:
                continue
            frames = [frame for frame in shared if _wants(client, frame)]
            if chat_id and _wants(client, {"chat_id": chat_id}):
                try:
                    room = self.host.store.get_room(chat_id)
                except Exception:
                    room = None
                if room is not None:
                    seen = self.auth.last_read(client.device_id, chat_id)
                    frames.append({"type": "chat.updated", "chat": chat_view(self.host.store, room, seen_id=seen)})
            for frame in frames:
                try:
                    await client.ws.send_json(frame)
                except Exception:
                    dead.append(client)
                    break
        for client in dead:
            self._clients.discard(client)

    async def _send_frame(self, client: _Client, frame: dict) -> bool:
        try:
            await client.ws.send_json(frame)
            return True
        except Exception:
            return False

    async def _fanout_rooms(self, event: dict) -> None:
        """chat.created and chat.deleted reach every paired phone, even one that subscribed to other chats."""
        action = str(event.get("action") or "")
        room_id = str(event.get("room_id") or "")
        room = None
        if action != "deleted" and room_id:
            try:
                room = self.host.store.get_room(room_id)
            except Exception:
                room = None
        dead = []
        for client in list(self._clients):
            if not client.authed:
                continue
            if action == "deleted":
                frame = {"type": "chat.deleted", "chat_id": room_id}
            elif room is None:
                continue
            else:
                seen = self.auth.last_read(client.device_id, room_id)
                chat = chat_view(self.host.store, room, seen_id=seen)
                frame = {"type": "chat.created" if action == "created" else "chat.updated", "chat": chat}
            if not await self._send_frame(client, frame):
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    async def _fanout_agents(self, event: dict) -> None:
        action = str(event.get("action") or "")
        agent_id = str(event.get("agent_id") or "")
        frame = None
        if action == "deleted":
            frame = {"type": "agent.deleted", "agent_id": agent_id}
        else:
            try:
                row = self.host.store.get_agent(agent_id)
            except Exception:
                row = None
            if row is not None:
                status = self._live_status.get(agent_id) or "idle"
                frame = {"type": "agent.updated", "agent": agent_view(self.host.store.home, row, status)}
        if frame is None:
            return
        dead = []
        for client in list(self._clients):
            if not client.authed:
                continue
            if not await self._send_frame(client, frame):
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    def _shared_frames(self, event: dict) -> tuple[list[dict], str]:
        kind = str(event.get("type") or "")
        if kind == "reply_delta":
            return self._delta_frames(event), ""
        if kind == "reply_aborted":
            message_id = str(event.get("message_id") or "")
            slot = self._open.pop(message_id, None)
            chat_id = str((slot or {}).get("chat_id") or event.get("room_id") or "")
            if not message_id:
                return [], ""
            # Stop keeps the tokens already sent. The phone replaces the streaming
            # bubble with message.done. The desktop still discards the unstored reply.
            if slot and slot.get("text"):
                done = streaming_message(slot, message_id)
                done["text"] = slot["text"]
                done["status"] = "done"
                return [{
                    "type": "message.done",
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "message": done,
                }], chat_id
            return [{
                "type": "message.error",
                "chat_id": chat_id,
                "message_id": message_id,
                "error": str(event.get("error") or "cancelled"),
            }], chat_id
        if kind == "message":
            row = event.get("message") if isinstance(event.get("message"), dict) else {}
            return self._message_frames(row), str(row.get("room_id") or event.get("room_id") or "")
        if kind == "activity":
            agent_id = str(event.get("agent_id") or "")
            if not agent_id:
                return [], ""
            status = activity_status(str(event.get("state") or ""))
            self._live_status[agent_id] = status
            return [{"type": "agent.status", "agent_id": agent_id, "status": status}], ""
        if kind == "typing":
            agent_id = str(event.get("agent_id") or "")
            if not agent_id:
                return [], ""
            status = "thinking" if event.get("on") else "idle"
            self._live_status[agent_id] = status
            return [{"type": "agent.status", "agent_id": agent_id, "status": status}], ""
        return [], ""

    def _delta_frames(self, event: dict) -> list[dict]:
        message_id = str(event.get("message_id") or "")
        delta = str(event.get("delta") or "")
        if not message_id or not delta:
            return []
        slot = self._open.get(message_id)
        frames = []
        if slot is None:
            slot = {
                "chat_id": str(event.get("room_id") or ""),
                "agent_id": str(event.get("agent_id") or ""),
                "agent_name": str(event.get("agent_name") or "Agent"),
                "text": "",
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._open[message_id] = slot
            frames.append({"type": "message.created", "message": streaming_message(slot, message_id)})
        slot["text"] += delta
        frames.append({
            "type": "message.delta",
            "chat_id": slot["chat_id"],
            "message_id": message_id,
            "delta": delta,
        })
        return frames

    def _message_frames(self, row: dict) -> list[dict]:
        message_id = str(row.get("id") or "")
        if not message_id:
            return []
        home = self.host.store.home
        if message_id in self._open:
            self._open.pop(message_id, None)
            if str(row.get("kind") or "") == "error":
                return [{
                    "type": "message.error",
                    "chat_id": str(row.get("room_id") or ""),
                    "message_id": message_id,
                    "error": str(row.get("text") or "error")[:180],
                }]
            return [{"type": "message.done", "chat_id": str(row.get("room_id") or ""),
                     "message_id": message_id, "message": message_view(home, row, status="done")}]
        status = "error" if str(row.get("kind") or "") == "error" else "done"
        return [{"type": "message.created", "message": message_view(home, row, status=status)}]


def _json_images(body: dict) -> list | None:
    """The desktop attachment list. Type and size are checked later by attachments.clean."""
    if "attachments" in body:
        raw = body.get("attachments")
    elif "images" in body:
        raw = body.get("images")
    else:
        return None
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("Attachments have to be a list.")
    images = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("an attachment could not be read")
        payload = item.get("b64")
        if not isinstance(payload, str) or not payload.strip():
            raise ValueError("an attachment could not be read")
        images.append({
            "b64": payload.strip(),
            "mime": str(item.get("mime") or ""),
            "name": attachment_rules.display_name(item.get("name")),
        })
    return images or None


async def _read_part(part, limit: int) -> bytes:
    chunks = []
    total = 0
    while True:
        block = await part.read_chunk(65536)
        if not block:
            return b"".join(chunks)
        total += len(block)
        if total > limit:
            raise ValueError("an attachment is too large")
        chunks.append(block)


async def _discard_part(part, limit: int) -> None:
    total = 0
    while True:
        block = await part.read_chunk(65536)
        if not block:
            return
        total += len(block)
        if total > limit:
            raise ValueError("an attachment is too large")


def _safe_id(value: str) -> bool:
    text = str(value or "")
    if not text or len(text) > 80:
        return False
    return all(ch.isalnum() or ch in "-_" for ch in text)


def _wants(client: _Client, frame: dict) -> bool:
    if client.chat_ids is None:
        return True
    chat_id = str(frame.get("chat_id") or "")
    if not chat_id:
        message = frame.get("message")
        if isinstance(message, dict):
            chat_id = str(message.get("chat_id") or "")
        chat = frame.get("chat")
        if not chat_id and isinstance(chat, dict):
            chat_id = str(chat.get("id") or "")
    if not chat_id:
        return True
    return chat_id in client.chat_ids
