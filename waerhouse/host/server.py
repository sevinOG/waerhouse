"""stdlib HTTP + WebSocket host. Loopback unless remote access is switched on."""

from __future__ import annotations

import hashlib
import hmac
import json
import queue
import random
import secrets
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import requests

from waerhouse.agents import agent_from_dict
from waerhouse.host.records import (
    add_room_member,
    create_room,
    publish_change,
    remove_room_member,
    room_default_reply,
    save_agent,
)
from waerhouse.host.schemas import REMOTE_WARNING, openapi
from waerhouse.host.ws import accept_value, encode_frame
from waerhouse.paths import data_dir
from waerhouse.providers.base import build_provider
from waerhouse.rooms import RoomEngine, Run
from waerhouse.media_policy import media_allowed
from waerhouse.profile import load_profile, parse_profile, public_view, save_profile
from waerhouse.safety.audit import AuditError, record, register_secret
from waerhouse.safety.checker import FallbackChecker, GrokChecker, LocalChecker
from waerhouse.secrets import Secrets, load_host_token, save_host_token
from waerhouse.store import Store, new_id
from waerhouse.ui.theme import ACCENT

_MEM_TOKENS: dict[str, str] = {}
PAIR_TTL = 300
PAIR_LIMIT = 5


def _media_backend(value) -> str:
    text = str(value or "auto").strip().lower()
    return text if text in {"auto", "local", "imagine"} else "auto"


def _media_backends(body: dict) -> list:
    from waerhouse.media_backends import normalize_backends

    return normalize_backends(
        body.get("media_backends"), _media_backend(body.get("media_backend")), body.get("media_backends_v") or 0,
    )


def _public_job(job: dict) -> dict:
    return {
        "id": job.get("id"),
        "kind": job.get("kind"),
        "status": job.get("status"),
        "lines": list(job.get("lines") or []),
        "ok": bool(job.get("ok")),
        "summary": job.get("summary") or "",
        "error": job.get("error") or "",
        "progress": job.get("progress") or "",
        "download_kind": job.get("download_kind") or "",
    }


class EventBus:
    def __init__(self):
        self._lock = threading.Lock()
        self._subs: list[queue.Queue] = []

    def subscribe(self) -> queue.Queue:
        item: queue.Queue = queue.Queue()
        with self._lock:
            self._subs.append(item)
        return item

    def unsubscribe(self, item: queue.Queue) -> None:
        with self._lock:
            if item in self._subs:
                self._subs.remove(item)

    def publish(self, event: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for sub in subs:
            try:
                sub.put_nowait(event)
            except Exception:
                pass


class SettingsChecker:
    """Prompt and image checks. The local vision model first; Grok if it cannot answer and a key is set.

    A real block from either is final. If both fail, the check is an error, and errors block.
    """

    def __init__(self, host: "Host"):
        self.host = host

    def _xai_key(self) -> str:
        for row in self.host.store.list_providers():
            if row.get("kind") != "xai":
                continue
            key = self.host.secrets.get_key(row.get("id") or "")
            if key:
                return key
        return ""

    def _ollama_url(self) -> str:
        for row in self.host.store.list_providers():
            if row.get("kind") == "ollama" and row.get("base_url"):
                return str(row["base_url"]).rstrip("/")
        return "http://localhost:11434"

    def _inner(self):
        """The local check model first; Grok only if the local one cannot answer (and a key is set).

        Exception: when the GPU is already busy and this is not a job on the GPU worker, Grok is
        tried first so a cloud tool (Imagine) or a cloud check does not wait for the card.
        """
        from waerhouse.safety import local_model

        from waerhouse.safety import check_runtime
        from waerhouse.safety.output_check import DEFAULT_LOCAL_CHECK_MODEL, DEFAULT_XAI_CHECK_MODEL

        settings = self.host.store.settings()
        chain = []
        op = check_runtime.refine_operating(local_model.current_operating())
        if op is not None and settings.get("check_with_chat_model", True):
            chain.append(LocalChecker(self.host.session, model=op.model, base_url=op.base or "", operating=op))
        backup_model = settings.get("local_check_model") or DEFAULT_LOCAL_CHECK_MODEL
        backup_model = check_runtime.alias_for(backup_model) or backup_model
        if not chain or backup_model.strip().casefold() != chain[0].model.casefold():
            chain.append(LocalChecker(self.host.session, model=backup_model, base_url=""))
        key = self._xai_key()
        grok = None
        if key:
            grok = GrokChecker(
                self.host.session,
                key,
                model=settings.get("checker_model") or settings.get("xai_check_model") or DEFAULT_XAI_CHECK_MODEL,
                base_url=settings.get("checker_base") or "https://api.x.ai/v1",
            )
        # Local first when the card is free. If the GPU is already busy and this check is not itself
        # running on the GPU worker, Grok goes first so Imagine / a cloud check does not wait in the
        # GPU queue; local remains the fallback if Grok cannot answer.
        busy = False
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            sched = get_scheduler()
            busy = (not sched.in_worker()) and sched.is_busy()
        except Exception:
            busy = False
        if grok is not None and busy:
            chain = [grok, *chain]
        elif grok is not None:
            chain.append(grok)
        return chain[0] if len(chain) == 1 else FallbackChecker(*chain)

    def check_text(self, text: str) -> str:
        return self._inner().check_text(text)

    def check_image(self, data: bytes, *, adult: bool = False) -> str:
        return self._inner().check_image(data, adult=adult)


_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _client_gone() -> bool:
    """True while handling the exception a dropped phone socket just raised."""
    return isinstance(sys.exc_info()[1], _CLIENT_GONE)


class BoundServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        # The phone drops a long-poll or websocket. That is not a server fault.
        if _client_gone():
            return
        super().handle_error(request, client_address)


class Host:
    def __init__(
        self,
        home=None,
        *,
        provider_factory=None,
        confirm=None,
        checker=None,
        session=None,
    ):
        self.store = Store(home or data_dir())
        try:
            self.store.apply_check_model_aliases()
        except Exception:
            pass
        self.secrets = Secrets()
        self.session = session or requests.Session()
        from waerhouse.providers.base import disarm_outbound

        disarm_outbound(self.session)
        self.confirm = confirm if confirm is not None else (lambda _command: False)
        self.checker = checker if checker is not None else SettingsChecker(self)
        self.provider_factory = provider_factory or build_provider
        self.bus = EventBus()
        from waerhouse.gpu_scheduler import get_scheduler

        get_scheduler().set_publisher(self.bus.publish)
        self._jobs: dict[str, dict] = {}
        self._job_cancel: dict[str, threading.Event] = {}
        self._jobs_lock = threading.Lock()
        self._gguf_jobs: dict[str, dict] = {}
        self._gguf_cancel: dict[str, threading.Event] = {}
        self.engine = RoomEngine(
            self.store,
            self.secrets,
            provider_factory=self.provider_factory,
            confirm=self.confirm,
            checker=self.checker,
            session=self.session,
            publish=self.bus.publish,
        )
        self.engine.start_gguf = self.start_gguf_download
        self.token = self._load_token()
        self.pair_codes: dict[str, dict] = {}
        self.pair_hits: dict[str, list[float]] = {}
        self.runs: dict[str, Run] = {}
        self.remote = bool(self.store.settings().get("allow_remote"))
        self.httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.stopped = False
        self._ensure_providers()
        self._repair_ollama_provider()
        self._ensure_builtin_providers()
        self._migrate_llamacpp_into_settings()
        self._migrate_bridge_bots()
        self._register_agent_keys()
        self._abandon_stale_bridge_requests()
        self._report_gpu_crash()
        self._publish_gpu_resident()
        from waerhouse.eche.bridge_api import BridgeRateLimiter, BridgeRunBuffer, DiscordOutboxBridge, IdempotencyCache
        from waerhouse.eche.process import EcheProcess
        from waerhouse.providers.eche import set_running

        self._bridge_rate = BridgeRateLimiter()
        self._bridge_idem = IdempotencyCache()
        self._bridge_runs = BridgeRunBuffer()
        self._discord_bridge = DiscordOutboxBridge()
        self.engine.discord_bridge = self._discord_bridge
        self.eche = EcheProcess(self.store.home, xai_key=self._eche_xai_key, bridge_url=self.base_url)
        set_running(lambda: self.eche.running)

    def _eche_xai_key(self) -> str:
        """The xAI provider key Eche runs with: the one saved for the xAI provider here, so Eche never keeps its own.
        Cleaned like every provider key; "" when none is saved. Never logged."""
        from waerhouse.secrets import is_masked_placeholder, normalize_api_key

        for row in self.store.list_providers():
            if row.get("kind") != "xai":
                continue
            key = normalize_api_key(self.secrets.get_key(row.get("id") or ""))
            if key and not is_masked_placeholder(key):
                return key
        return ""

    def _register_agent_keys(self) -> None:
        """Agents' own keys join the live-secret list at start, so an error line, a log or a Lab export that would hold
        one shows [redacted] even before that agent's first call. Never raises, never logs."""
        try:
            from waerhouse import agent_keys

            for row in self.store.list_agents():
                if row.get("unique_key"):
                    agent_keys.stored_key(str(row.get("id") or ""), self.secrets)  # get_key registers it
        except Exception:
            pass

    def _publish_gpu_resident(self) -> None:
        """Write gpu.resident.waerhouse.json (empty at start) so Eche sees this pid. Advisory; never raises."""
        try:
            from waerhouse import gpu_resident

            gpu_resident.sync(force=True)
        except Exception:
            pass

    def _report_gpu_crash(self) -> None:
        """A previous run left its generation marker: it died mid-generation. Say so in that chat."""
        from waerhouse import gpu_marker

        info = gpu_marker.take_stale(self.store.home)
        if not info:
            return
        room_id = str(info.get("room_id") or "")
        rooms = {str(r.get("id")) for r in self.store.list_rooms()} if hasattr(self.store, "list_rooms") else set()
        if not room_id or (rooms and room_id not in rooms):
            return
        kind = str(info.get("kind") or "media")
        try:
            self.engine._message(
                room_id,
                role="system",
                speaker_id="",
                speaker_name=str(info.get("agent") or "Waerhouse"),
                color="#F87171",
                text=(
                    f"Waerhouse stopped while making that {kind}, most likely because the GPU driver reset. "
                    "Nothing was lost. Try again; Settings > Local media > GPU safe mode keeps the GPU gentler."
                ),
                kind="error",
            )
        except Exception:
            pass

    def __repr__(self) -> str:
        return f"Host(home={str(self.store.home)!r})"

    def _home_key(self) -> str:
        return hashlib.sha256(str(self.store.home.resolve()).encode()).hexdigest()[:16]

    def _load_token(self) -> str:
        key = self._home_key()
        existing = load_host_token(key)
        if existing:
            return existing
        if key in _MEM_TOKENS:
            return _MEM_TOKENS[key]
        token = secrets.token_urlsafe(32)
        if save_host_token(key, token):
            return token
        _MEM_TOKENS[key] = token
        return token

    def _ensure_providers(self) -> None:
        """Fresh installs get the built-in slots from _ensure_builtin_providers. Ollama is not seeded."""
        return

    BUILTIN_PROVIDERS = (
        ("llamacpp", "Local runtime", {
            "base_url": "http://127.0.0.1:8081/v1", "default_model": "", "builtin": True,
        }),
        ("bridge", "Grok Bot bridge", {"base_url": "", "default_model": "grok-bot", "reply_timeout_s": 600}),
        ("eche", "Eche", {"default_model": "eche", "reply_timeout_s": 300}),
    )

    def _adopt_xai_slot(self, rows: list) -> list:
        """An existing xAI row becomes the slot. Its id, name, key, and agents stay."""
        for row in rows:
            if str(row.get("kind") or "") != "xai":
                continue
            if not row.get("builtin"):
                row["builtin"] = True
                self.store.save_providers(rows)
            return rows
        return rows

    def _ensure_builtin_providers(self) -> None:
        """Cloud slots, the local runtime, and the bridge are always there (one of each kind). An existing provider
        of that kind counts. An existing xAI row is adopted and is not replaced."""
        try:
            from waerhouse.providers.cloud_slots import builtin_rows

            self._adopt_xai_slot(self.store.list_providers())
            rows = self.store.list_providers()
            kinds = {str(r.get("kind") or "") for r in rows}
            ids = {str(r.get("id") or "") for r in rows}
            names = {str(r.get("name") or "").strip().lower() for r in rows}
            for kind, name, extra in builtin_rows() + self.BUILTIN_PROVIDERS:
                if kind in kinds:
                    continue
                row = {"id": kind if kind not in ids else f"{kind}-{new_id()[:6]}",
                       "name": name if name.lower() not in names else f"{name} (built-in)", "kind": kind, **extra}
                if kind == "llamacpp":
                    row.update(_llamacpp_fields({}, {}))
                self.store.upsert_provider(row)
                ids.add(row["id"])
                names.add(row["name"].lower())
        except Exception:
            pass

    def _abandon_stale_bridge_requests(self) -> None:
        """At start no agent can be waiting: requests left in the inbox by an app that closed mid-run are filed as
        cancelled (with a cancel marker), so a late reply to them is never picked up."""
        try:
            from waerhouse import bridge

            bridge.abandon_pending(self.store.home, reason="the app closed before a reply was used")
        except Exception:
            pass

    def _migrate_bridge_bots(self) -> None:
        """Once: a bridge provider's webhook URL (and key) also becomes a registered bot for the agent dropdown."""
        try:
            from waerhouse.bridge import bots

            bots.migrate_providers(self.store, self.secrets, self.store.home)
        except Exception:
            pass

    def _repair_ollama_provider(self) -> None:
        """One-time repair (d631fda): the Providers dialog's New overwrote the selected provider, so a user's Ollama
        entry could become another kind under the id 'ollama'. When no Ollama provider exists: the entry holding the
        id 'ollama' moves to a fresh id (its saved key moves with it), and the default Ollama provider is recreated
        as 'ollama', so agents that pointed at it (local Ollama models) work again. Runs once, then is marked done."""
        try:
            marks = self.store._read_json("repairs.json", {})
            if not isinstance(marks, dict) or marks.get("ollama_provider_restored"):
                return
            rows = self.store.list_providers()
            note = "not needed"
            if rows and not any(str(r.get("kind") or "") == "ollama" for r in rows):
                ids = {str(r.get("id") or "") for r in rows}
                moved = ""
                for row in rows:
                    if row.get("id") != "ollama":
                        continue
                    new = str(row.get("kind") or "") or "provider"
                    if new in ids:
                        new = f"{new}-{new_id()[:6]}"
                    key = self.secrets.get_key("ollama")
                    if key:
                        self.secrets.set_key(new, key)  # never logged or shown
                        self.secrets.delete_key("ollama")
                    row["id"] = new
                    moved = new
                names = {str(r.get("name") or "").strip().lower() for r in rows}
                rows.append({"id": "ollama", "name": "Ollama" if "ollama" not in names else "Ollama (restored)",
                             "kind": "ollama", "base_url": "http://127.0.0.1:11434", "default_model": ""})
                self.store.save_providers(rows)
                note = "restored the Ollama provider" + (f"; the entry that held its id is now '{moved}'" if moved else "")
            marks["ollama_provider_restored"] = note
            self.store._write_json("repairs.json", marks)
            try:
                from waerhouse.worker_log import log

                log("provider-repair", note)
            except Exception:
                pass
        except Exception:
            pass

    def start(self, port: int = 0) -> None:
        self.stopped = False
        try:
            from waerhouse.safety.burn import retry_pending

            retry_pending()  # files an earlier burn could not delete
        except Exception:
            pass
        bind = "0.0.0.0" if self.remote else "127.0.0.1"
        server = BoundServer((bind, port), Handler)
        server.host = self  # type: ignore[attr-defined]
        self.httpd = server
        self._thread = threading.Thread(target=server.serve_forever, name="waerhouse-host", daemon=True)
        self._thread.start()
        if not getattr(self, "_posts_thread", None) or not self._posts_thread.is_alive():
            self._posts_thread = threading.Thread(target=self._watch_posts, name="waerhouse-bridge-posts", daemon=True)
            self._posts_thread.start()
        self._start_runtime_gateway()

    def _start_runtime_gateway(self) -> None:
        """The stable loopback. A busy port is logged; the rest of the app still starts."""
        try:
            from waerhouse.runtime.api import RuntimeClient
            from waerhouse.runtime.config import RuntimeConfig
            from waerhouse.runtime.gateway import Gateway

            port = RuntimeConfig.from_settings(self.store.settings()).port
            self.runtime_gateway = Gateway(
                "127.0.0.1", port, RuntimeClient(lambda: self.store.settings(), self.session),
            )
            self.runtime_gateway.start()
        except Exception:
            self.runtime_gateway = None

    def base_url(self) -> str:
        if self.httpd is None:
            raise RuntimeError("Host is not started.")
        port = self.httpd.server_address[1]
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        eche = getattr(self, "eche", None)
        if eche is not None:
            try:
                record("eche_stop", required=True, outcome="quit")
            except Exception:
                pass
            try:
                eche.stop()
            except Exception:
                pass
        gateway = getattr(self, "runtime_gateway", None)
        if gateway is not None:
            try:
                gateway.stop()
            except Exception:
                pass
        try:
            from waerhouse.providers import llamacpp_server

            llamacpp_server.shutdown("app exit")  # llama-servers this app started, then the rest of the tree
        except Exception:
            pass
        try:
            from waerhouse import gpu_marker

            gpu_marker.end(self.store.home)
        except Exception:
            pass
        try:
            from waerhouse import gpu_resident

            gpu_resident.sync()  # the llama-servers just stopped: an empty list first,
            gpu_resident.clear()  # then no file at all (a missing file is known empty to Eche)
        except Exception:
            pass
        server = self.httpd
        if server is not None:
            threading.Thread(target=server.shutdown, daemon=True).start()
            try:
                server.server_close()
            except Exception:
                pass

    def schedule_rebind(self) -> None:
        port = self.httpd.server_address[1] if self.httpd else 0

        def go():
            time.sleep(0.2)
            old = self.httpd
            try:
                if old is not None:
                    old.shutdown()
                    old.server_close()
            except Exception:
                pass
            self.remote = bool(self.store.settings().get("allow_remote"))
            self.start(port=port)

        threading.Thread(target=go, daemon=True).start()

    def identify(self, token: str) -> str | None:
        if not token:
            return None
        try:
            if hmac.compare_digest(token, self.token):
                return "host"
        except Exception:
            return None
        digest = hashlib.sha256(token.encode()).hexdigest()
        for device in self.store.list_devices():
            stored = str(device.get("token_hash") or "")
            if len(stored) == len(digest) and hmac.compare_digest(stored, digest):
                return "device:" + str(device.get("id") or "")
        eche = getattr(self, "eche", None)
        if eche is not None and eche.running and eche.key:
            from waerhouse.eche.bridge_api import derive_bridge_token

            expected = derive_bridge_token(eche.key)
            if len(token) == len(expected) and hmac.compare_digest(token, expected):
                return "eche_bridge"
        return None

    def cloud_model_list(self, slot: str, *, refresh: bool = False) -> dict:
        """Cached model ids for one cloud slot. The key is never part of the result."""
        from waerhouse.providers.cloud_slots import SLOTS, models_for

        if slot not in SLOTS:
            raise KeyError(slot)
        row = next((item for item in self.store.list_providers() if str(item.get("kind") or "") == slot), None)
        provider_id = str((row or {}).get("id") or "")
        key = self.secrets.get_key(provider_id) if provider_id else ""
        return models_for(
            slot, key, self.session, refresh=refresh, base_url=str((row or {}).get("base_url") or ""),
        )

    def refresh_cloud_slot(self, provider_id: str) -> None:
        """After a key is saved, refresh that slot's model list. Failures stay off the request."""
        row = self.store.get_provider(provider_id) or {}
        kind = str(row.get("kind") or "")
        if kind not in {"xai", "meta", "groq", "openrouter"}:
            return

        def work() -> None:
            try:
                self.cloud_model_list(kind, refresh=True)
            except Exception:
                try:
                    from waerhouse.worker_log import log

                    log("cloud-models", f"{kind} list failed")
                except Exception:
                    pass

        threading.Thread(target=work, name="waerhouse-cloud-models", daemon=True).start()

    def public_provider(self, row: dict) -> dict:
        kind = row.get("kind") or "xai"
        has = False if kind == "ollama" else self.secrets.has_key(row.get("id") or "")
        return {
            "id": row.get("id"),
            "name": row.get("name") or kind,
            "kind": kind,
            "base_url": row.get("base_url") or "",
            "default_model": row.get("default_model") or "",
            "key_set": bool(has),
            "key_status": "set" if has else "not set",
            **({"reply_timeout_s": int(row.get("reply_timeout_s") or 600)} if kind == "bridge" else {}),
            **(_llamacpp_public(row) if kind == "llamacpp" else {}),
        }

    def status_snapshot(self) -> dict:
        """What is running now (status bar): llama-server, Ollama's loaded model, GPU queue, bridge, outside processes."""
        from waerhouse import status_probe

        return status_probe.snapshot(home=self.store.home, session=self.session, ollama_base=self.engine._ollama_url())

    def queue_snapshot(self) -> dict:
        from waerhouse.gpu_scheduler import get_scheduler

        snap = get_scheduler().snapshot()
        snap["downloads"] = self._download_rows()
        return snap

    def _download_rows(self) -> list:
        rows = []
        with self._jobs_lock:
            for job in self._jobs.values():
                if job.get("kind") == "download" and job.get("status") == "running":
                    rows.append({
                        "id": job["id"],
                        "label": f"Downloading {job.get('download_kind') or 'model'} model",
                        "kind": job.get("download_kind") or "",
                        "progress": job.get("progress") or (job["lines"][-1] if job.get("lines") else "Starting"),
                    })
        return rows

    def _publish_queue(self) -> None:
        try:
            self.bus.publish({"type": "queue", "queue": self.queue_snapshot()})
        except Exception:
            pass

    def cancel_queue_job(self, job_id: str) -> bool:
        from waerhouse.gpu_scheduler import get_scheduler

        job_id = str(job_id or "")
        with self._jobs_lock:
            event = self._job_cancel.get(job_id)
            running = (self._jobs.get(job_id) or {}).get("status") == "running"
        if event is not None and running:
            event.set()
            return True
        return get_scheduler().cancel(job_id)

    def local_media_status(self) -> dict:
        from waerhouse.localgen.install import local_media_status

        return local_media_status()

    def local_media_job(self, job_id: str) -> dict:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return _public_job(job)

    def start_local_install(self) -> dict:
        with self._jobs_lock:
            for job in self._jobs.values():
                if job.get("kind") == "install" and job.get("status") == "running":
                    return _public_job(job)
            job = self._new_job("install")
        self._start_job(job["id"], self._run_install)
        return self.local_media_job(job["id"])

    @staticmethod
    def _preset_for(kind: str, settings: dict, vram: float, picked: str = "") -> dict:
        """The preset a download of this kind is for. Audio is its own list: only what the user chose to download."""
        from waerhouse.localgen.models import (
            AUDIO_PRESETS, DEFAULT_AUDIO, DEFAULT_LIPSYNC, DEFAULT_LISTEN, DEFAULT_MUSIC, DEFAULT_VOICE_MODEL,
            LIPSYNC_PRESETS, LISTEN_PRESETS, MUSIC_PRESETS, VOICE_PRESETS, image_preset, video_preset,
        )
        from waerhouse.localgen.models import DEFAULT_MASK, MASK_PRESETS

        if kind == "mask":
            return dict(MASK_PRESETS.get(str(picked or DEFAULT_MASK)) or MASK_PRESETS[DEFAULT_MASK])

        if kind == "audio":
            from waerhouse.features import video_to_audio_enabled

            if not video_to_audio_enabled(settings) or not AUDIO_PRESETS:
                raise ValueError("Video-to-audio is not available in this build.")
            row = AUDIO_PRESETS.get(str(picked or DEFAULT_AUDIO)) or next(iter(AUDIO_PRESETS.values()))
            return dict(row)
        if kind == "listen":
            return dict(LISTEN_PRESETS[DEFAULT_LISTEN])
        if kind == "music":
            row = MUSIC_PRESETS.get(str(picked or DEFAULT_MUSIC)) or MUSIC_PRESETS[DEFAULT_MUSIC]
            return dict(row)
        if kind == "voice":
            row = VOICE_PRESETS.get(str(picked or DEFAULT_VOICE_MODEL)) or VOICE_PRESETS[DEFAULT_VOICE_MODEL]
            return dict(row)
        if kind == "lipsync":
            row = LIPSYNC_PRESETS.get(str(picked or DEFAULT_LIPSYNC)) or LIPSYNC_PRESETS[DEFAULT_LIPSYNC]
            return dict(row)
        return image_preset(settings) if kind == "image" else video_preset(settings, vram)

    @staticmethod
    def _download_settings(settings: dict, kind: str, preset: str, repo) -> dict:
        """The saved settings with the model the dialog has selected laid over them."""
        merged = dict(settings or {})
        if kind in ("audio", "music", "listen", "voice", "lipsync", "mask"):
            return merged
        key = "local_image" if kind == "image" else "local_video"
        if preset:
            merged[f"{key}_preset"] = str(preset)
        if repo is not None:
            merged[f"{key}_repo"] = str(repo).strip()
        return merged

    def start_local_download(self, kind: str, preset: str = "", repo=None) -> dict:
        kind = (kind or "").strip().lower()
        if kind not in {"image", "video", "audio", "music", "listen", "voice", "lipsync", "mask"}:
            raise ValueError("kind")
        from waerhouse.localgen.install import local_media_status
        from waerhouse.localgen.models import image_preset, models_dir, plan_download, video_preset

        status = local_media_status()
        if not status.get("installed"):
            raise ValueError("not installed")
        vram = float((status.get("gpu") or {}).get("vram_gb") or 0)
        settings = self._download_settings(self.store.settings(), kind, preset, repo)
        preset = self._preset_for(kind, settings, vram, preset)
        root = models_dir()
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / ".waerhouse-write-test"
            probe.write_text("x", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            from waerhouse.localgen.models import explain_download_error

            raise ValueError(f"Can't write to the Models folder {root}: {explain_download_error(exc, root)}") from exc
        plan = plan_download(preset, root)
        if not plan["ok"]:
            raise ValueError(plan["message"])
        with self._jobs_lock:
            target = str(preset.get("repo") or preset.get("id") or "")
            for job in self._jobs.values():
                if (job.get("kind") == "download" and job.get("status") == "running"
                        and job.get("download_kind") == kind and job.get("download_target", target) == target):
                    return _public_job(job)
            job = self._new_job("download")
            job["download_kind"] = kind
            job["download_target"] = target
            self._job_cancel[job["id"]] = threading.Event()
        chosen = (str(settings.get(f"local_{kind}_preset") or ""), settings.get(f"local_{kind}_repo"))
        if kind in ("audio", "music", "listen", "voice", "lipsync", "mask"):
            chosen = (str(preset.get("id") or ""), None)
        self._start_job(job["id"], lambda: self._run_download(kind, job["id"], chosen[0], chosen[1]))
        self._publish_queue()
        return self.local_media_job(job["id"])

    def _new_job(self, kind: str) -> dict:
        job = {
            "id": new_id(),
            "kind": kind,
            "status": "running",
            "lines": [],
            "ok": False,
            "summary": "",
            "error": "",
        }
        self._jobs[job["id"]] = job
        return job

    def _start_job(self, job_id: str, fn) -> None:
        def work():
            try:
                fn()
            except Exception as exc:
                self._finish_job(job_id, False, "", type(exc).__name__)

        threading.Thread(target=work, name="waerhouse-local-media", daemon=True).start()

    def _job_line(self, job_id: str, line: str) -> None:
        text = str(line or "").replace("\r", "").rstrip("\n")
        if not text:
            return
        if len(text) > 500:
            text = text[:500]
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if text.startswith("Downloading "):
                job["progress"] = text  # one live line, not hundreds
            else:
                job["lines"].append(text)
                if len(job["lines"]) > 400:
                    del job["lines"][:-400]
        if text.startswith("Downloading "):
            self._publish_queue()

    def _finish_job(self, job_id: str, ok: bool, summary: str, error: str = "") -> None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = "done" if ok else "error"
            job["ok"] = bool(ok)
            job["summary"] = summary or ""
            job["error"] = "" if ok else (error or summary or "error")
            self._job_cancel.pop(job_id, None)
        self._publish_queue()

    def _run_install(self) -> None:
        job_id = ""
        with self._jobs_lock:
            for job in self._jobs.values():
                if job.get("kind") == "install" and job.get("status") == "running":
                    job_id = job["id"]
                    break
        from waerhouse.localgen.install import run_install

        ok, summary = run_install(lambda line: self._job_line(job_id, line))
        self._finish_job(job_id, ok, summary, "" if ok else summary)

    def _run_download(self, kind: str, job_id: str = "", preset_id: str = "", repo=None) -> None:
        from waerhouse.localgen.install import local_media_status
        from waerhouse.localgen.models import download_preset, image_preset, video_preset

        if not job_id:
            with self._jobs_lock:
                for job in self._jobs.values():
                    if job.get("kind") == "download" and job.get("status") == "running" and job.get("download_kind") == kind:
                        job_id = job["id"]
                        break
        status = local_media_status()
        vram = float((status.get("gpu") or {}).get("vram_gb") or 0)
        settings = self._download_settings(self.store.settings(), kind, preset_id, repo)
        preset = self._preset_for(kind, settings, vram, preset_id)
        detail: list = []
        if kind in ("audio", "music", "voice", "lipsync"):
            # its small helper packages first (pip --no-deps, never touches torch), then the model files
            from waerhouse.localgen.audio import install_packages

            if not install_packages(lambda line: self._job_line(job_id, line), kind):
                message = f"Couldn't install the {kind} helper packages."
                self._finish_job(job_id, False, message, message)
                return
        err = download_preset(
            preset,
            lambda line: self._job_line(job_id, line),
            cancel=self._job_cancel.get(job_id),
            detail=detail,
        )
        if err:
            message = detail[-1] if detail else f"Download failed ({err})."
            self._finish_job(job_id, False, message, message)
            return
        self._finish_job(job_id, True, "Downloaded.", "")

    def remove_agent(self, agent_id: str) -> None:
        if self.store.get_agent(agent_id) is None:
            raise KeyError(agent_id)
        self.store.delete_agent(agent_id)
        try:
            from waerhouse import agent_keys

            agent_keys.clear_key(agent_id, self.secrets)  # an agent's own key goes with it
        except Exception:
            pass
        for room in self.store.list_rooms():
            members = list(room.get("member_ids") or [])
            if agent_id in members:
                room["member_ids"] = [item for item in members if item != agent_id]
                self.store.upsert_room(room)
        self._drop_workspace(agent_id)
        publish_change(self, {"type": "agents_changed", "action": "deleted", "agent_id": str(agent_id)})

    def remove_room(self, room_id: str) -> None:
        room = self.store.get_room(room_id)
        if room is None:
            raise KeyError(room_id)
        self._drop_room_workspace(room)
        own = set(self.store.message_media_ids(room_id))
        shared: set[str] = set()
        for room in self.store.list_rooms():
            if room.get("id") == room_id:
                continue
            shared.update(self.store.message_media_ids(room.get("id") or ""))
        self.store.delete_room(room_id)
        self.store.delete_messages_file(room_id)
        for media_id in own - shared:
            self.store.delete_media(media_id)
        publish_change(self, {"type": "rooms_changed", "action": "deleted", "room_id": str(room_id)})

    def delete_room_media(self, room_id: str, media_id: str) -> dict:
        """Delete one item of this chat: hide it first, then burn the file, its metadata and any cached copies.
        The audit log keeps only a short hash of the bytes."""
        import hashlib

        from waerhouse.safety.audit import record

        if self.store.get_room(room_id) is None or media_id not in self.store.message_media_ids(room_id):
            raise KeyError(media_id)
        try:
            data, _mime = self.store.read_media(media_id)
            digest = hashlib.sha256(data).hexdigest()[:16]
        except FileNotFoundError:
            digest = ""
        shared = any(
            media_id in self.store.message_media_ids(room.get("id") or "")
            for room in self.store.list_rooms() if room.get("id") != room_id
        )
        self.store.mark_media_deleted(room_id, media_id)  # from here on it is never shown, whatever happens to the burn
        clean = True if shared else self.store.delete_media(media_id)
        try:
            record("media deleted", sha256=digest, result="ok" if clean else "pending")
        except Exception:
            pass
        self.bus.publish({"type": "media_deleted", "room_id": room_id, "media_id": media_id})
        return {"ok": True, "burned": bool(clean and not shared)}

    def _drop_workspace(self, agent_id: str) -> None:
        root = (self.store.home / "workspaces").resolve()
        path = (root / str(agent_id)).resolve()
        if path == root or root not in path.parents:
            return
        if self._workspace_claimed(path):
            return
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)

    def _workspace_claimed(self, path: Path, *, except_id: str = "") -> bool:
        """True when a room's picked folder is this directory or lives inside it."""
        from pathlib import Path

        try:
            target = path.resolve()
        except OSError:
            target = path
        for room in self.store.list_rooms():
            if except_id and str(room.get("id") or "") == except_id:
                continue
            raw = str(room.get("workspace") or "").strip()
            if not raw:
                continue
            try:
                chosen = Path(raw).resolve()
            except OSError:
                continue
            if chosen == target or target in chosen.parents:
                return True
        return False

    def _drop_room_workspace(self, room: dict) -> None:
        """Deleting a room removes only its default folder. A picked folder stays."""
        from waerhouse.workspace import default_room_workspace, is_default_workspace

        if not is_default_workspace(self.store.home, room):
            return
        root = (self.store.home / "workspaces").resolve()
        path = default_room_workspace(self.store.home, str(room.get("id") or "")).resolve()
        if path == root or root not in path.parents:
            return
        if self._workspace_claimed(path, except_id=str(room.get("id") or "")):
            return
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)

    def public_settings(self, *, host: bool = True) -> dict:
        data = self.store.settings()
        data["data_dir"] = str(self.store.home)
        data["remote_warning"] = REMOTE_WARNING
        data["allow_remote"] = bool(self.remote)
        if not host:
            data.pop("eche_owner_uid", None)
        return data

    def _migrate_llamacpp_into_settings(self) -> None:
        """Once: a llama.cpp provider's models folder and idle minutes move into app settings."""
        try:
            marks = self.store._read_json("repairs.json", {})
            if not isinstance(marks, dict):
                marks = {}
            if marks.get("llamacpp_settings_merged"):
                return
            raw = self.store._read_json("settings.json", {})
            if not isinstance(raw, dict):
                raw = {}
            updates = {}
            rows = self.store.list_providers()
            changed = False
            for row in rows:
                if str(row.get("kind") or "") != "llamacpp":
                    continue
                models = str(row.pop("models_dir", "") or "").strip()
                if models and not str(raw.get("models_dir") or updates.get("models_dir") or "").strip():
                    updates["models_dir"] = models
                if "idle_min" in row and "local_idle_unload_s" not in raw:
                    try:
                        updates["local_idle_unload_s"] = int(float(row["idle_min"]) * 60)
                    except (TypeError, ValueError):
                        pass
                row.pop("idle_min", None)
                changed = True
            if updates:
                self.store.save_settings(updates)
            if changed:
                self.store.save_providers(rows)
            marks["llamacpp_settings_merged"] = True
            self.store._write_json("repairs.json", marks)
        except Exception:
            pass

    def ensure_main_agent(self) -> str:
        """The owner's DM agent. Not called from Host.__init__; the app calls it after demo seed."""
        settings = self.store.settings()
        existing = str(settings.get("main_agent_id") or "")
        if existing and self.store.get_agent(existing):
            self._ensure_main_room(existing)
            return existing
        providers = self.store.list_providers()
        provider = next((row for row in providers if row.get("kind") == "llamacpp"), None)
        if provider is None:
            provider = next((row for row in providers if row.get("kind") == "xai"), None)
        if provider is None and providers:
            provider = providers[0]
        from waerhouse.agents import Agent
        from waerhouse.runtime.catalog import first_alias

        model = ""
        if provider and str(provider.get("kind") or "") == "llamacpp":
            model = first_alias(settings)
        elif provider:
            model = str(provider.get("default_model") or "")
        agent_id = new_id()
        agent = Agent(
            id=agent_id,
            name="Hero",
            provider_id=str((provider or {}).get("id") or ""),
            model=model,
            personality="You are the owner's hands-on agent.",
            reply_mode="always",
            enabled=True,
            toolsets_v=1,
        )
        self.store.upsert_agent(agent.to_dict())
        self.store.save_settings({"main_agent_id": agent_id})
        self._ensure_main_room(agent_id)
        return agent_id

    def ensure_eche_agent(self) -> dict:
        """The owner's Eche DM. Not called at startup; the DM Eche button calls it."""
        from waerhouse.bridge.posts import ensure_eche_dm

        room, why = ensure_eche_dm(self.store)
        if room is None:
            raise RuntimeError(why or "Eche provider is missing.")
        members = [str(item) for item in (room.get("member_ids") or []) if str(item)]
        return {"agent_id": members[0] if members else "", "room": room}

    def _ensure_eche_room(self, agent_id: str) -> dict:
        from waerhouse.bridge.posts import ensure_eche_dm

        room, why = ensure_eche_dm(self.store, agent_id=str(agent_id or ""))
        if room is None:
            raise RuntimeError(why or "no Eche DM")
        return room

    def _ensure_main_room(self, agent_id: str) -> None:
        for room in self.store.list_rooms():
            if str(room.get("kind") or "") == "dm" and agent_id in (room.get("member_ids") or []):
                return
        self.store.upsert_room({
            "id": new_id(),
            "name": "Main",
            "kind": "dm",
            "member_ids": [agent_id],
            "default_reply": agent_id,
            "workspace": "",
            "sandbox_locked": True,
        })

    def start_gguf_download(self, body: dict | None) -> dict:
        from waerhouse.features import gguf_download_enabled

        if not gguf_download_enabled(self.store.settings()):
            raise PermissionError("Model downloads are disabled in this build.")
        from waerhouse.runtime.gguf_tool import start_host_download

        return start_host_download(self, body)

    def gguf_job(self, job_id: str) -> dict:
        with self._jobs_lock:
            job = self._gguf_jobs.get(str(job_id or ""))
            if job is None:
                raise KeyError(job_id)
            return dict(job)

    def cancel_gguf_download(self, job_id: str) -> dict:
        with self._jobs_lock:
            job = self._gguf_jobs.get(str(job_id or ""))
            cancel = self._gguf_cancel.get(str(job_id or ""))
            if job is None:
                raise KeyError(job_id)
        if cancel is not None:
            cancel.set()
        return self.gguf_job(job_id)

    def lab_jobs(self) -> dict:
        from waerhouse.lab.jobs import list_jobs, public_job

        return {"jobs": [public_job(job) for job in list_jobs()]}

    def lab_job(self, job_id: str) -> dict:
        from waerhouse.lab.jobs import load_job, public_job

        job = load_job(job_id)
        if job is None:
            raise KeyError(job_id)
        return public_job(job)

    def lab_log(self, job_id: str) -> dict:
        from waerhouse.lab.log import LogError, tail

        try:
            text = tail(job_id)
        except LogError as exc:
            raise KeyError(job_id) from exc
        return {"id": str(job_id or ""), "tail": text}

    def lab_start(self, body: dict | None) -> dict:
        from waerhouse.lab.jobs import LabError, public_job

        raw = dict(body or {})
        for key in ("prompt", "prompts", "messages", "content", "dataset_text", "text", "key", "token", "secret", "password"):
            raw.pop(key, None)
        if raw.get("confirmed") is not True:
            raise ValueError("Confirm this Lab job first. Nothing was started.")
        kind = str(raw.get("kind") or "").strip().lower()
        try:
            if kind == "merge":
                from waerhouse.lab.merge import start_merge

                job = start_merge(
                    list(raw.get("models") or []),
                    str(raw.get("preset") or "linear"),
                    raw.get("yaml"),
                    gpu=bool(raw.get("gpu")),
                )
            elif kind == "quantize":
                from waerhouse.lab.quantize import start_quantize

                job = start_quantize(str(raw.get("source") or ""), str(raw.get("quant") or ""), str(raw.get("dest_name") or ""))
            elif kind == "train":
                from waerhouse.lab.train import start_train

                job = start_train(
                    str(raw.get("base") or ""),
                    str(raw.get("dataset") or ""),
                    preference=str(raw.get("preference") or "auto"),
                )
            elif kind == "eval":
                from waerhouse.lab.eval import start_eval

                job = start_eval(str(raw.get("name_a") or ""), str(raw.get("name_b") or ""), str(raw.get("prompt_file") or ""))
            elif kind == "adapter":
                from waerhouse.lab.adapters import start_adapter

                job = start_adapter(
                    str(raw.get("action") or ""),
                    str(raw.get("base") or ""),
                    str(raw.get("dest_name") or ""),
                    raw.get("adapters"),
                    quant=str(raw.get("quant") or ""),
                )
            else:
                raise ValueError("Pick merge, quantize, train, eval, or adapter.")
        except LabError as exc:
            raise ValueError(str(exc)) from exc
        return public_job(job)

    def lab_cancel(self, job_id: str) -> dict:
        from waerhouse.lab.jobs import LabError, cancel_job, public_job

        try:
            return public_job(cancel_job(job_id))
        except LabError as exc:
            raise KeyError(job_id) from exc

    def lab_resume(self, job_id: str, body: dict | None = None) -> dict:
        from waerhouse.lab.jobs import LabError, load_job, prepare_resume, public_job

        if dict(body or {}).get("confirmed") is not True:
            raise ValueError("Confirm this Lab resume first. Nothing was started.")
        job = load_job(job_id)
        if job is None:
            raise KeyError(job_id)
        try:
            if str(job.get("kind") or "") == "train":
                from waerhouse.lab.train import resume_train

                return public_job(resume_train(job_id))
            return public_job(prepare_resume(job_id))
        except LabError as exc:
            raise ValueError(str(exc)) from exc

    def lab_vote(self, eval_id: str, body: dict | None) -> dict:
        from waerhouse.lab.eval import apply_vote, score
        from waerhouse.lab.jobs import LabError

        raw = dict(body or {})
        try:
            data = apply_vote(eval_id, int(raw.get("index") or 0), str(raw.get("vote") or ""))
        except LabError as exc:
            raise ValueError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise ValueError("Vote A, B, or tie.") from exc
        return {"id": str(eval_id or ""), "scores": score(data.get("rows") or [])}

    def _assign_hero_model(self, alias: str) -> None:
        """Point Hero at a GGUF only when Hero has no model yet."""
        alias = str(alias or "").strip()
        if not alias:
            return
        agent_id = str(self.store.settings().get("main_agent_id") or "")
        agent = self.store.get_agent(agent_id) if agent_id else None
        if not agent or str(agent.get("model") or "").strip():
            return
        agent = dict(agent)
        agent["model"] = alias
        # The alias is a local GGUF, so Hero must be on the local runtime too, not a cloud provider.
        runtime = next((row for row in self.store.list_providers() if str(row.get("kind") or "") == "llamacpp"), None)
        if runtime and runtime.get("id"):
            agent["provider_id"] = str(runtime["id"])
        self.store.upsert_agent(agent)

    def start_eche(self) -> dict:
        try:
            from waerhouse.eche.gui_app import window_open

            if window_open(self.store.home):
                raise RuntimeError("Eche's window is open. Close it before starting Eche here.")
        except RuntimeError:
            raise
        except Exception:
            pass
        record("eche_start", required=True, outcome="start")
        uid = str(self.store.settings().get("eche_owner_uid") or "")
        if uid:
            register_secret(uid)
        from waerhouse.eche.runtime_file import write_for_home

        write_for_home(self.store.home, uid)
        if uid:
            try:
                from waerhouse.eche.settings_client import SettingsClient

                SettingsClient(self.store.home).apply({}, owner_uid=uid, ensure_owner=True)
            except Exception:
                pass
        self.eche.start()
        return {"running": bool(self.eche.running)}

    def stop_eche(self) -> dict:
        """The Stop button. A failed audit does not stop the process."""
        record("eche_stop", required=True, outcome="stop")
        self.eche.stop()
        return {"running": False}

    def eche_command(self, command: str) -> dict:
        self.eche.send(command)
        return {"ok": True}

    def eche_apply(self, changes: dict) -> dict:
        from waerhouse.eche.settings_client import SettingsClient

        uid = str(self.store.settings().get("eche_owner_uid") or "")
        return SettingsClient(self.store.home).apply(dict(changes or {}), owner_uid=uid, ensure_owner=bool(uid))

    def eche_read(self) -> dict:
        from waerhouse.eche.settings_client import SettingsClient

        return SettingsClient(self.store.home).read()

    def eche_models(self, slot: str, *, refresh: bool = False, key: str = "") -> dict:
        """Public model ids for one Eche provider. Never returns a key."""
        from waerhouse.eche.settings_client import SettingsClient

        try:
            return SettingsClient(self.store.home).list_models(slot, refresh=refresh, key=key)
        except Exception as exc:
            shown = str(exc).strip()
            known = {
                "Eche is not installed.",
                "Update Eche to load model lists",
                "The model list could not be fetched. Try again.",
            }
            error = shown if shown in known else "The model list could not be fetched. Try again."
            return {"ok": True, "models": [], "error": error}

    def eche_voice(self, action: str = "get", body: dict | None = None) -> dict:
        """Voice settings per server, read or changed in the running Eche (same store as ?voice set)."""
        from waerhouse.eche.voice_control import request

        return request(getattr(self, "eche", None), action, body)

    def eche_events(self) -> list:
        out = []
        eche = getattr(self, "eche", None)
        if eche is None:
            return out
        q = eche.events()
        while True:
            try:
                out.append(q.get_nowait())
            except Exception:
                break
        return out

    def eche_status(self) -> dict:
        from waerhouse.eche.install import peek_latest_sha
        from waerhouse.eche.paths import active_backend, current_file, previous_file

        running = bool(getattr(getattr(self, "eche", None), "running", False))
        pointer = current_file(self.store.home)
        commit = pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else ""
        prev_pointer = previous_file(self.store.home)
        previous = prev_pointer.read_text(encoding="utf-8").strip() if prev_pointer.is_file() else ""
        return {
            "running": running,
            "installed": active_backend(self.store.home) is not None,
            "commit": commit,
            "previous": previous,
            "latest": peek_latest_sha(),
        }

    def eche_install(self) -> dict:
        from waerhouse.eche.install import InstallJob, install_running

        with self._eche_install_lock():
            job = getattr(self, "_eche_job", None)
            if job is not None and job.alive():
                row = job.status()
                row["already_running"] = True
                return row
            if install_running():
                return {
                    "phase": "running", "line": "An Eche install or update is already running.",
                    "ok": False, "error": "", "percent": None, "outcome": "", "already_running": True,
                }

            def audit(event, **fields):
                record(event, required=True, **fields)

            # The running check lives in install(): an up-to-date install answers
            # "already up to date" even while Eche runs; otherwise it refuses before downloading.
            self._eche_job = InstallJob(
                self.store.home, audit=audit,
                eche_running=lambda: bool(getattr(getattr(self, "eche", None), "running", False)),
            )
            self._eche_job.start()
            return self._eche_job.status()

    def _eche_install_lock(self):
        lock = getattr(self, "_eche_job_lock", None)
        if lock is None:
            import threading

            lock = threading.Lock()
            self._eche_job_lock = lock
        return lock

    def eche_install_status(self) -> dict:
        from waerhouse.eche.install import install_running

        job = getattr(self, "_eche_job", None)
        if job is None or (not job.alive() and job.phase == "idle"):
            if install_running():
                return {"phase": "running", "line": "An Eche install or update is already running.",
                        "ok": False, "error": "", "percent": None, "outcome": ""}
            if job is None:
                return {"phase": "idle", "line": "", "ok": False, "error": "", "percent": None, "outcome": ""}
        return job.status()

    def eche_rollback(self) -> dict:
        if getattr(getattr(self, "eche", None), "running", False):
            raise RuntimeError("Stop Eche before rolling back. Details in logs.")
        from waerhouse.eche.install import rollback

        sha = rollback(self.store.home)
        return {"ok": True, "commit": sha}

    def set_room_workspace(self, room_id: str, path: str, *, by: str = "desktop") -> dict:
        from waerhouse.workspace import mask_path, room_workspace, workspace_refusal

        room = self.store.get_room(room_id)
        if room is None:
            raise KeyError(room_id)
        why = workspace_refusal(path, self.store.home, self.store.list_rooms(), room_id=room_id)
        if why:
            record("workspace_change", required=False, room=room_id, by=by, outcome="refused")
            raise ValueError("That folder can't be a workspace. Details in logs.")
        old = str(room.get("workspace") or "")
        record("workspace_change", required=True, room=room_id, old=mask_path(old), new=mask_path(path),
               by=by, outcome="applied")
        room["workspace"] = str(path or "")
        self.store.upsert_room(room)
        return {"room": room, "path": str(room_workspace(self.store.home, room, create=False))}

    def set_room_sandbox(self, room_id: str, locked: bool, *, by: str = "desktop") -> dict:
        room = self.store.get_room(room_id)
        if room is None:
            raise KeyError(room_id)
        record("sandbox_change", required=True, room=room_id, locked=bool(locked), by=by, outcome="applied")
        room["sandbox_locked"] = bool(locked)
        self.store.upsert_room(room)
        return room

    def mint_code(self) -> str:
        code = f"{random.randint(0, 999999):06d}"
        self.pair_codes[code] = {"expires": time.time() + PAIR_TTL, "used": False}
        return code

    def pair(self, code: str, ip: str) -> dict:
        if not self._pair_allowed(ip):
            raise PermissionError("rate")
        row = self.pair_codes.get((code or "").strip())
        if row is None:
            raise ValueError("invalid")
        if row.get("used"):
            raise ValueError("used")
        if time.time() > float(row.get("expires") or 0):
            raise ValueError("expired")
        row["used"] = True
        self.pair_codes.pop(code, None)
        token = secrets.token_urlsafe(32)
        device = {
            "id": new_id(),
            "name": "Paired device",
            "token_hash": hashlib.sha256(token.encode()).hexdigest(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        devices = self.store.list_devices()
        devices.append(device)
        self.store.save_devices(devices)
        try:
            record("pair", outcome="success", device_id=device["id"])
        except Exception:
            pass
        return {"device_id": device["id"], "token": token, "name": device["name"]}

    def _pair_allowed(self, ip: str) -> bool:
        now = time.time()
        rows = [stamp for stamp in self.pair_hits.get(ip, []) if now - stamp < 60]
        if len(rows) >= PAIR_LIMIT:
            self.pair_hits[ip] = rows
            return False
        rows.append(now)
        self.pair_hits[ip] = rows
        return True

    def revoke(self, device_id: str) -> bool:
        devices = self.store.list_devices()
        kept = [row for row in devices if row.get("id") != device_id]
        if len(kept) == len(devices):
            return False
        self.store.save_devices(kept)
        try:
            record("revoke", outcome="success", device_id=device_id)
        except Exception:
            pass
        return True

    def profile_view(self) -> dict:
        return public_view(load_profile(self.store.home))

    def save_user_profile(self, name, dob) -> dict:
        """Store the profile. A date change is audited before the file is replaced."""
        profile = parse_profile(name, dob)
        previous = load_profile(self.store.home)
        if previous is not None and previous.dob != profile.dob:
            record(
                "profile dob_changed",
                safety=True,
                adult_before=bool(previous.is_adult),
                adult_after=bool(profile.is_adult),
            )
        save_profile(self.store.home, profile)
        register_secret(profile.dob.isoformat())
        return public_view(profile)

    def rate_message(self, room_id: str, message_id: str, rating: str) -> dict:
        """A thumb on a Worker reply in an evaluation chat. It overrides the Delegator's grade in the datasets."""
        from waerhouse import delegation
        from waerhouse.delegation import is_eval_room
        from waerhouse.lab import datasets

        room = self.store.get_room(room_id)
        if room is None:
            raise KeyError(room_id)
        if not is_eval_room(room):
            raise ValueError("Thumbs are only in evaluation chats.")
        rating = str(rating or "").strip().lower()
        if rating not in ("up", "down", ""):
            raise ValueError("A rating is up, down, or empty.")
        message = self.store.get_message(room_id, message_id)
        worker = str((room.get("delegation") or {}).get("worker_id") or "")
        if message is None or str(message.get("speaker_id") or "") != worker or message.get("role") != "agent":
            raise ValueError("Only the Worker's replies are rated.")
        self.store.update_message(room_id, message_id, {"rating": rating})
        entry = self.store.get_exchange(room_id, message_id)
        result = {"written": False, "file": "", "why": "no exchange"}
        if entry is not None:
            entry.setdefault("room_id", room_id)
            if rating:
                outcome = "chosen" if rating == "up" else "rejected"
                result = datasets.record_exchange(entry, outcome, reason=f"thumbs {rating}", source="thumbs",
                                                  dataset=delegation.dataset_of(room))
            else:
                # thumb cleared: the Delegator's grade applies again
                verdict = {"pass": "chosen", "fail": "rejected"}.get(str(entry.get("verdict") or ""))
                if verdict:
                    result = datasets.record_exchange(entry, verdict, reason=str(entry.get("reason") or ""),
                                                      source="evaluator", dataset=delegation.dataset_of(room))
        self.bus.publish({"type": "message_update", "room_id": room_id, "message_id": message_id,
                          "fields": {"rating": rating}})
        return {"rating": rating, "dataset": result}

    def start_training(self, worker_id: str, evaluator_id: str, max_rounds, goal: str, dataset: str = "",
                       workspace: str = "") -> dict:
        """Lab Training: make the evaluation chat, then run it from the owner's goal text.

        Called only for the owner pressing Start in the desktop app (the route is host-only). The chat is a
        locked evaluation chat named from the goal, with the chosen workspace already set so the Worker runs
        there from round 1. The goal is posted as the owner's own message, so it takes the same path as a typed
        one: the Evaluator writes the brief from it and the Worker starts. An invalid workspace is refused and
        no chat is created (the same rules as the room workspace bar).
        """
        from waerhouse import delegation
        from waerhouse.workspace import workspace_refusal

        goal = str(goal or "").strip()
        if not goal:
            raise ValueError("Say what you want to train.")
        cfg = delegation.normalize_config({
            "worker_id": str(worker_id or ""), "delegator_id": str(evaluator_id or ""),
            "max_rounds": max_rounds, "auto_brief": True, "dataset": dataset,
        })
        for agent_id in (cfg["worker_id"], cfg["delegator_id"]):
            if self.store.get_agent(agent_id) is None:
                raise ValueError("The Worker or the Evaluator is not an agent.")
        path = str(workspace or "").strip()
        room_id = new_id()
        why = workspace_refusal(path, self.store.home, self.store.list_rooms(), room_id=room_id)
        if why:
            raise ValueError("That folder can't be a workspace. Details in logs.")
        title = " ".join(goal.split())[:48].rstrip()
        room = {
            "id": room_id,
            "name": title or "Training",
            "member_ids": [cfg["worker_id"], cfg["delegator_id"]],
            "default_reply": "first",
            "workspace": "",
            "sandbox_locked": True,
            "kind": "",
            "mode": "eval",
            "delegation": cfg,
            "activity": "setup",
        }
        self.store.upsert_room(room)
        if path:
            self.set_room_workspace(room_id, path, by="desktop")
        # activity stays 'setup' until the Evaluator finishes the brief (RoomEngine clears or sets working)
        self.post_message(room_id, goal, [], source="desktop")
        saved = self.store.get_room(room_id) or room
        return {"room_id": room_id, "name": saved.get("name") or room["name"], "dataset": cfg["dataset"],
                "workspace": str(saved.get("workspace") or "")}

    def engine_ask_task(self, room: dict) -> None:
        """The Delegator asks for the task, once, with no model call. State becomes 'asked'."""
        from waerhouse import delegation

        if not delegation.is_delegation_room(room):
            return
        cfg = room.get("delegation") if isinstance(room.get("delegation"), dict) else {}
        if not cfg.get("auto_brief") or not str(cfg.get("delegator_id") or "").strip():
            return
        state_row = room.get("delegation_state") if isinstance(room.get("delegation_state"), dict) else {}
        if str(state_row.get("state") or "idle") == "confirmed":
            return
        rows = self.store._read_messages(room["id"])
        if rows and rows[-1].get("delegation_ask"):
            room["delegation_state"] = {
                "state": "asked", "message_id": "", "task": str(state_row.get("task") or ""),
            }
            self.store.upsert_room(room)
            return
        boss = self.store.get_agent(str(cfg.get("delegator_id") or ""))
        if not boss:
            return
        worker = self.store.get_agent(str(cfg.get("worker_id") or ""))
        self.engine._message(
            room["id"], role="agent", speaker_id=str(boss.get("id") or ""),
            speaker_name=str(boss.get("name") or "Delegator"),
            color=str(boss.get("avatar_color") or "#64748B"),
            text=delegation.ask_text(str((worker or {}).get("name") or "the Worker")),
            kind="chat", extra={"delegation_ask": True},
        )
        room["delegation_state"] = {"state": "asked", "message_id": "", "task": ""}
        self.store.upsert_room(room)

    def halt_delegation(self, room: dict) -> None:
        """Cancel unfinished runs (the engine closes the brief block) and leave the stored config in place."""
        self.cancel(room["id"])
        room["delegation_state"] = {"state": "idle", "message_id": "", "task": ""}

    def post_message(self, room_id: str, text: str, images: list | None = None, reply_to: str = "",
                    reply_media_id: str = "", reply_message_id: str = "", target_agent_id: str = "",
                    *, source: str = "desktop", ui_tab: str = "", phone_apk: bool = False) -> dict:
        room = self.store.get_room(room_id)
        if room is None:
            raise KeyError(room_id)
        bridge = getattr(self.engine, "phone_bridge", None)
        if bridge is not None:
            bridge.note_client(room_id, bool(phone_apk))
        media_ids: list[str] = []
        if images:
            if not media_allowed(load_profile(self.store.home)):
                raise PermissionError("not_available")
            from waerhouse.attachments import clean, display_name

            kept = [item for item in images if isinstance(item, dict)]
            # clean() raises ValueError: a bad file refuses the whole message. Names are display-only.
            for (raw, mime), item in zip(clean(images), kept):
                media_ids.append(self.store.save_media(raw, mime, name=display_name(item.get("name"))))
        media_id = media_ids[0] if media_ids else ""
        if reply_to and reply_to not in (room.get("member_ids") or []):
            reply_to = ""
        target_agent_id = str(target_agent_id or "")
        member_ids = [str(item) for item in (room.get("member_ids") or [])]
        target_row = self.store.get_agent(target_agent_id) if target_agent_id in member_ids else None
        if not target_row or target_row.get("enabled", True) is False:
            target_agent_id = ""
        target = next((m for m in self.store.room_media(room_id) if str(m.get("id")) == reply_media_id), None) \
            if reply_media_id else None
        if target is None:
            reply_media_id = ""  # only this chat's own media can be replied to
        extra = {}
        if target is not None:
            # kept ON the stored message so the "Replying to" chip survives a reload: what it was, who made it, and
            # which message holds it (the chip scrolls there)
            extra = {"reply_media_id": reply_media_id, "reply_media_kind": str(target.get("kind") or "image"),
                     "reply_media_message_id": str(target.get("message_id") or ""),
                     "reply_media_by": str(target.get("speaker_name") or "")}
        elif reply_message_id:
            extra = self._text_reply_fields(room_id, reply_message_id)
        message = self._user_message(room_id, text, media_id, reply_to, extra)
        self.bus.publish({"type": "message", "room_id": room_id, "message": message})
        for more in media_ids[1:]:  # the other attachments: a picture or clip row each, right after the words
            self.bus.publish({"type": "message", "room_id": room_id,
                              "message": self._user_message(room_id, "", more, "", {})})
        # A picture attached to this very message is what "remove the hat from this" / "make this black and white"
        # means: it is the run's edit source when nothing else was replied to (it used to reach the model only as
        # pixels, with no id, so the edit became a brand new picture from the description).
        attached = ""
        if media_ids and not reply_media_id:
            try:
                first = next((m for m in self.store.room_media(room_id) if str(m.get("id")) == media_ids[0]), None)
            except Exception:
                first = None
            if first is not None and str(first.get("kind") or "") == "image":
                attached = media_ids[0]
        origin = "owner" if source == "desktop" else "agent"
        run = self._start_run(room, text or "", reply_to,
                              Run(id=new_id(), room_id=room_id, reply_media_id=reply_media_id or attached,
                                  attached_media_id=attached, origin=origin, source=source or "desktop",
                                  target_agent_id=target_agent_id,
                                  ui_tab=self._accept_ui_tab(room, source, ui_tab)))
        return {"message": message, "run_id": run.id}

    def _hero_dm(self, room: dict | None) -> bool:
        """The owner's DM: the main agent, alone, in a DM room."""
        if not room:
            return False
        main_id = str(self.store.settings().get("main_agent_id") or "")
        if not main_id or str(room.get("kind") or "") != "dm":
            return False
        members = [str(item) for item in (room.get("member_ids") or [])]
        return members == [main_id]

    def _accept_ui_tab(self, room: dict, source: str, ui_tab: str) -> str:
        """A tab name only for a desktop post in the Hero DM. Anything else is ignored."""
        if str(source or "") != "desktop" or not self._hero_dm(room):
            return ""
        from waerhouse.main_agent.tab_guides import TABS

        tab = str(ui_tab or "").strip().lower()
        return tab if tab in TABS else ""

    def post_guide(self, room_id: str, tab: str) -> dict:
        """Post one tab guide into the Hero DM. No model call. A tab is posted once."""
        from waerhouse.main_agent.tab_guides import GUIDES, TABS

        key = str(tab or "").strip().lower()
        if key not in TABS:
            raise ValueError("Unknown tab.")
        room = self.store.get_room(room_id)
        if room is None:
            raise KeyError(room_id)
        if not self._hero_dm(room):
            raise ValueError("Guides are only posted in the Hero DM.")
        seen = list(self.store.settings().get("hero_tabs_seen") or [])
        if key in seen:
            return {"posted": False, "message": None, "tab": key, "seen": seen}
        main_id = str(self.store.settings().get("main_agent_id") or "")
        agent = self.store.get_agent(main_id) or {}
        message = self.engine._message(
            room_id,
            role="agent",
            speaker_id=main_id,
            speaker_name=str(agent.get("name") or "Hero"),
            color=str(agent.get("avatar_color") or "#7c6df2"),
            text=GUIDES[key],
            kind="guide",
        )
        seen.append(key)
        saved = self.store.save_settings({"hero_tabs_seen": seen})
        return {"posted": True, "message": message, "tab": key, "seen": list(saved.get("hero_tabs_seen") or seen)}

    def _start_run(self, room: dict, text: str, reply_to: str, run: Run) -> Run:
        room_id = room["id"]
        from waerhouse.delegation import is_delegation_room

        if str(room.get("default_reply") or "") == "collab" or is_delegation_room(room):
            # Collaboration and delegation chats: the new message carries the room on in a fresh run; an older run still going in this
            # room starts no new round (turns already in flight finish and post). Two live runs in one room answered
            # each other and re-prompted agents on their own lines.
            for old in list(self.runs.values()):
                if old.room_id == room_id and not old.finished.is_set():
                    old.superseded.set()
        for done_id in [rid for rid, r in self.runs.items() if r.finished.is_set() and r.room_id == room_id]:
            self.runs.pop(done_id, None)  # finished runs need no Stop
        self.runs[run.id] = run
        threading.Thread(
            target=self.engine.run,
            args=(room, run, text, reply_to),
            name="waerhouse-run",
            daemon=True,
        ).start()
        return run

    # --- unprompted posts from registered bridge bots (bridge/posts) -------------------------------------------

    POSTS_POLL_S = 1.0

    def process_posts(self) -> int:
        """Handle every post file waiting in bridge/posts. Eche posts use the in-memory relay key.
        A failed audit leaves the file pending. Text, keys and signatures are never recorded."""
        from waerhouse.bridge import posts

        try:
            posts.prune_done(self.store.home)
        except Exception:
            pass
        count = 0
        for path in posts.pending(self.store.home):
            try:
                post = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                post = None
            bot = str((post or {}).get("bot") or "")[:60] if isinstance(post, dict) else ""
            room_ref = str((post or {}).get("room") or "")[:80] if isinstance(post, dict) else ""
            if bot == "eche":
                key = str(getattr(getattr(self, "eche", None), "key", "") or "")
                uid = str(self.store.settings().get("eche_owner_uid") or "")
                main_id = str(self.store.settings().get("main_agent_id") or "")
                ok, why = posts.check_eche(post, self.store, key, uid, self.store.home, main_agent_id=main_id)
            else:
                ok, why = posts.check(post, self.store, self.secrets, self.store.home)
            if ok is None:
                try:
                    record("bridge_post_rejected", required=True, bot=bot, room=room_ref, reason=why)
                except AuditError:
                    continue
                posts.file_done(path, "rejected: " + why, self.store.home)
                continue
            try:
                record("bridge_post", required=True, bot=bot, room_id=ok["room"]["id"], agent_id=ok["agent_id"],
                       chars=len(ok["text"]), run=bool(ok["run"]), outcome="accepted")
            except AuditError:
                continue
            try:
                if bot == "eche":
                    self._post_eche_owner(ok)
                else:
                    self.post_as_agent(ok["room"], ok["agent_id"], ok["text"], run=ok["run"],
                                       origin=ok.get("origin") or "agent", source=ok.get("source") or "bridge")
            except Exception as exc:
                try:
                    record("bridge_post_rejected", required=True, bot=bot, room=room_ref,
                           reason=f"failed: {type(exc).__name__}")
                except AuditError:
                    continue
                posts.file_done(path, f"failed: {type(exc).__name__}", self.store.home)
                continue
            posts.note_seen(self.store.home, str((post or {}).get("id") or ""), str((post or {}).get("nonce") or ""))
            posts.file_done(path, "accepted", self.store.home)
            count += 1
        return count

    def _post_eche_owner(self, ok: dict) -> dict:
        """A verified owner post is the user's own message in the Eche DM. That room's agent answers it."""
        room = ok["room"]
        if self._hero_dm(room) or str(room.get("name") or "") in {"Main", "Hero"}:
            raise RuntimeError("refusing the main DM")
        text = str(ok.get("text") or "")
        room_id = room["id"]
        message = self._user_message(room_id, text, "", "", speaker_name="You (via Discord)")
        self.bus.publish({"type": "message", "room_id": room_id, "message": message})
        import sys

        safe_id = str(room_id).replace("\n", " ").replace("\r", " ")[:80]
        sys.stderr.write(f"Discord message routed to chat_id={safe_id} via=host\n")
        out = {"message": message, "run_id": ""}
        if ok.get("run"):
            started = self._start_run(room, text, "", Run(
                id=new_id(), room_id=room_id, origin="owner", source="eche",
                discord_channel_id=str(ok.get("discord_channel_id") or ""),
                discord_message_id=str(ok.get("discord_message_id") or ""),
            ))
            out["run_id"] = started.id
        return out

    def post_as_agent(self, room: dict, agent_id: str, text: str, *, run: bool = True,
                      origin: str = "agent", source: str = "bridge",
                      discord_channel_id: str = "", discord_message_id: str = "",
                      run_id: str = "", bridge_track: bool = False) -> dict:
        """The agent's own message in the room (no prompt), then, unless run is False, a run that treats it as a new
        room message: others answer, the posting agent sits out round one (no reply to itself)."""
        row = self.store.get_agent(agent_id) or {}
        message = self.engine._message(
            room["id"], role="agent", speaker_id=agent_id, speaker_name=str(row.get("name") or "agent"),
            color=str(row.get("avatar_color") or ACCENT), text=text, kind="chat", extra={"unprompted": True},
        )
        out = {"message": message, "run_id": ""}
        if run:
            run_obj = Run(
                id=run_id or new_id(), room_id=room["id"], posted_by=agent_id, post_text=text,
                origin=origin, source=source,
                discord_channel_id=str(discord_channel_id or ""),
                discord_message_id=str(discord_message_id or ""),
            )
            if bridge_track:
                self._bridge_runs.add(run_obj)
            started = self._start_run(room, "", "", run_obj)
            out["run_id"] = started.id
        return out

    def _watch_posts(self) -> None:
        while not self.stopped:
            try:
                self.process_posts()
            except Exception:
                pass
            time.sleep(self.POSTS_POLL_S)

    def _text_reply_fields(self, room_id: str, message_id: str) -> dict:
        """Name, preview and id of a text message being replied to, only if it belongs to this room."""
        src = self.store.get_message(room_id, message_id)
        if src is None:
            return {}
        preview = " ".join(str(src.get("text") or "").split())
        if len(preview) > 140:
            preview = preview[:137] + "..."
        return {
            "reply_message_id": str(src.get("id") or message_id),
            "reply_to_name": str(src.get("speaker_name") or ""),
            "reply_preview": preview,
        }

    def _user_message(self, room_id: str, text: str, media_id: str, reply_to: str = "", extra: dict | None = None,
                      *, speaker_name: str = "You") -> dict:
        row = {
            "id": new_id(),
            "room_id": room_id,
            "role": "user",
            "speaker_id": "user",
            "speaker_name": speaker_name or "You",
            "color": "#E4E4EA",
            "text": text or "",
            "kind": "chat",
            "media_id": media_id,
            "run_id": "",
            "reply_to": reply_to,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(extra or {}),
        }
        return self.store.append_message(row)

    def cancel(self, room_id: str, run_id: str = "") -> int:
        count = 0
        for run in list(self.runs.values()):
            if run.room_id == room_id and (not run_id or run.id == run_id):
                run.cancel.set()
                count += 1
                try:
                    from waerhouse.gpu_scheduler import get_scheduler

                    get_scheduler().cancel_run(run.id)  # its queued GPU jobs go with it
                except Exception:
                    pass
        if count:
            self._cancel_room_generation(room_id)
        return count

    def _cancel_room_generation(self, room_id: str) -> None:
        """Stop: also end a generation of this room's agents that is queued or running on the GPU (its tool is
        told the user cancelled it)."""
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            room = self.store.get_room(room_id) or {}
            names = set()
            for agent_id in room.get("member_ids") or []:
                row = self.store.get_agent(agent_id)
                if row and row.get("name"):
                    names.add(str(row["name"]))
            snap = get_scheduler().snapshot()
            jobs = ([snap["running"]] if snap.get("running") else []) + list(snap.get("waiting") or [])
            for job in jobs:
                if job.get("agent") in names and job.get("step") in ("generate", "audio", "music", "listen", "voice", "lipsync"):
                    get_scheduler().cancel(str(job.get("id") or ""))
        except Exception:
            pass

    def test_agent(self, agent_id: str) -> dict:
        row = self.store.get_agent(agent_id)
        if row is None:
            raise KeyError(agent_id)
        agent = agent_from_dict(row)
        try:
            provider = self.engine._provider(agent)
            turn = provider.chat(
                [{"role": "user", "content": "hello"}],
                model=agent.model,
                temperature=agent.temperature,
                max_tokens=min(agent.max_tokens, 64),
            )
        except Exception as exc:
            # say why (bad key, HTTP status, network) instead of a bare HTTP 500 "error"
            from waerhouse.providers.base import log_provider_failure
            from waerhouse.rooms import short_reason

            log_provider_failure("agent-test", exc, agent=agent.name)
            return {"ok": False, "text": f"Test failed: {short_reason(exc)}"}
        return {"ok": True, "text": turn.text}

    def agent_model_list(self, provider_id: str, agent_id: str = "", typed_key: str = "") -> dict:
        """The model list for an agent's editor: the typed key if there is one, else the agent's stored own key, else
        the provider's global key. Not cached. {"models", "error"} (the key is never part of the result)."""
        from waerhouse import agent_keys
        from waerhouse.providers.base import describe_exception, log_provider_failure
        from waerhouse.providers.cloud_slots import SLOTS, models_for_key

        row = self.store.get_provider(provider_id)
        if row is None:
            raise KeyError(provider_id)
        from waerhouse.secrets import is_masked_placeholder, normalize_api_key

        kind = str(row.get("kind") or "")
        key = normalize_api_key(typed_key)
        if is_masked_placeholder(key):
            key = ""
        agent = self.store.get_agent(agent_id) if agent_id else None
        if not key and agent is not None and str(agent.get("provider_id") or "") == provider_id:
            key = agent_keys.effective_key(agent, row, self.secrets)
        if not key and kind != "ollama":
            key = self.secrets.get_key(provider_id)
        if kind in SLOTS:
            data = models_for_key(kind, key, self.session, base_url=str(row.get("base_url") or ""))
            return {"models": data["models"], "error": data["error"]}
        provider = self.provider_factory(row, key, self.session)
        try:
            return {"models": list(provider.list_models()), "error": ""}
        except Exception as exc:
            log_provider_failure("model-list", exc, provider=provider_id)
            return {"models": [], "error": describe_exception(exc)}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def handle(self) -> None:
        try:
            super().handle()
        except _CLIENT_GONE:
            self.close_connection = True

    @property
    def host(self) -> Host:
        return self.server.host  # type: ignore[attr-defined]

    def _send(self, code: int, payload, content_type: str = "application/json") -> None:
        if isinstance(payload, (dict, list)):
            body = json.dumps(payload).encode("utf-8")
        elif isinstance(payload, bytes):
            body = payload
        else:
            body = str(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except _CLIENT_GONE:
            self.close_connection = True

    def _error(self, code: int, message: str) -> None:
        self._send(code, {"error": message})

    def _permission(self, exc: PermissionError) -> None:
        text = str(exc)
        if text == "rate":
            self._error(429, "too many pairing attempts")
        elif text == "not_available":
            self._error(403, "not_available")
        else:
            self._error(403, "forbidden")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def _auth(self) -> str | None:
        header = self.headers.get("Authorization") or ""
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        return self.host.identify(token)

    def _route(self):
        parts = urlsplit(self.path)
        path = parts.path.rstrip("/") or "/"
        query = parse_qs(parts.query)
        return path, query

    def _onboarded(self) -> bool:
        return load_profile(self.host.store.home) is not None

    def _bridge_send(self, code: int, payload: dict) -> None:
        self._send(code, payload, content_type="application/json; charset=utf-8")

    def _bridge_error(self, code: int, error: str, detail: str, **extra) -> None:
        body = {"error": error, "detail": detail}
        body.update(extra)
        self._bridge_send(code, body)

    def _bridge_body(self) -> dict | None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _guard(self, path: str) -> bool:
        if path.startswith("/api/v1/eche-bridge/"):
            client_ip = str((getattr(self, "client_address", None) or ("",))[0])
            if client_ip not in {"127.0.0.1", "::1"}:
                self._bridge_error(403, "forbidden", "loopback only")
                return False
            who = self._auth()
            if who is None:
                self._bridge_error(401, "unauthorized", "invalid bridge token")
                return False
            self._who = who
            if who not in {"eche_bridge", "host"}:
                self._bridge_error(403, "forbidden", "forbidden")
                return False
            if not self._onboarded():
                self._bridge_error(409, "onboarding_required", "profile not onboarded")
                return False
            return True
        if path == "/api/v1/pair":
            return True
        who = self._auth()
        if who is None:
            self._error(401, "unauthorized")
            return False
        self._who = who
        if who == "eche_bridge":
            self._bridge_error(403, "forbidden", "bridge token is scoped to /api/v1/eche-bridge/")
            return False
        if path in {"/api/v1/profile", "/api/v1/openapi.json"}:
            return True
        if not self._onboarded():
            self._error(409, "onboarding_required")
            return False
        if path.startswith("/api/v1/eche/") and who != "host":
            self._error(403, "forbidden")
            return False
        return True

    def do_GET(self):
        path, query = self._route()
        if path == "/api/v1/events":
            self._events()
            return
        if not self._guard(path):
            return
        try:
            self._get(path, query)
        except KeyError:
            self._error(404, "not found")
        except Exception:
            self._error(500, "error")

    def do_POST(self):
        path, _query = self._route()
        if not self._guard(path):
            return
        try:
            self._post(path)
        except KeyError:
            self._error(404, "not found")
        except json.JSONDecodeError:
            self._error(400, "bad json")
        except PermissionError as exc:
            self._permission(exc)
        except ValueError as exc:
            self._error(400, str(exc) or "bad request")
        except AuditError:
            self._error(500, "audit")
        except Exception:
            self._error(500, "error")

    def do_PUT(self):
        path, _query = self._route()
        if not self._guard(path):
            return
        try:
            self._put(path)
        except KeyError:
            self._error(404, "not found")
        except json.JSONDecodeError:
            self._error(400, "bad json")
        except PermissionError as exc:
            self._permission(exc)
        except ValueError as exc:
            self._error(400, str(exc) or "bad request")
        except AuditError:
            self._error(500, "audit")
        except Exception:
            self._error(500, "error")

    def do_PATCH(self):
        path, _query = self._route()
        if not self._guard(path):
            return
        try:
            self._patch(path)
        except KeyError:
            self._error(404, "not found")
        except json.JSONDecodeError:
            self._error(400, "bad json")
        except PermissionError as exc:
            self._permission(exc)
        except ValueError as exc:
            self._error(400, str(exc) or "bad request")
        except AuditError:
            self._error(500, "audit")
        except Exception:
            self._error(500, "error")

    def do_DELETE(self):
        path, _query = self._route()
        if not self._guard(path):
            return
        try:
            self._delete(path)
        except KeyError:
            self._error(404, "not found")
        except PermissionError as exc:
            self._permission(exc)
        except Exception:
            self._error(500, "error")

    def _get(self, path: str, query: dict) -> None:
        if path.startswith("/api/v1/eche-bridge/"):
            self._get_eche_bridge(path, query)
            return
        host = self.host
        if path == "/api/v1/openapi.json":
            self._send(200, openapi())
            return
        if path == "/api/v1/profile":
            self._send(200, host.profile_view())
            return
        if path == "/api/v1/agents":
            self._send(200, {"agents": host.store.list_agents()})
            return
        if path == "/api/v1/providers":
            self._send(200, {"providers": [host.public_provider(row) for row in host.store.list_providers()]})
            return
        if path == "/api/v1/rooms":
            self._send(200, {"rooms": host.store.list_rooms()})
            return
        if path == "/api/v1/settings":
            self._send(200, host.public_settings(host=getattr(self, "_who", "") == "host"))
            return
        if path == "/api/v1/eche/status":
            self._send(200, host.eche_status())
            return
        if path == "/api/v1/eche/events":
            self._send(200, {"events": host.eche_events()})
            return
        if path == "/api/v1/eche/voice":
            self._send(200, host.eche_voice("get"))
            return
        if path == "/api/v1/eche/install":
            self._send(200, host.eche_install_status())
            return
        if path == "/api/v1/update":
            from waerhouse.update.service import banner_state

            self._send(200, banner_state(host))
            return
        if path == "/api/v1/eche/settings":
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            self._send(200, host.eche_read())
            return
        if path.startswith("/api/v1/runtime/download/"):
            from waerhouse.features import gguf_download_enabled

            if not gguf_download_enabled(host.store.settings()):
                self._error(404, "not found")
                return
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            job_id = path.split("/")[5] if len(path.split("/")) > 5 else ""
            self._send(200, host.gguf_job(job_id))
            return
        if path == "/api/v1/lab/jobs" or path.startswith("/api/v1/lab/"):
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            self._lab_get(path)
            return
        if path == "/api/v1/queue":
            self._send(200, host.queue_snapshot())
            return
        if path == "/api/v1/status":
            self._send(200, host.status_snapshot())
            return
        if path == "/api/v1/bridge/bots":
            from waerhouse.bridge import bots

            self._send(200, {"bots": bots.list_bots(host.store.home)})  # names and URLs; never a key
            return
        if path == "/api/v1/local-media/status":
            self._send(200, host.local_media_status())
            return
        if path.startswith("/api/v1/local-media/jobs/"):
            job_id = path.split("/")[5]
            self._send(200, host.local_media_job(job_id))
            return
        if path == "/api/v1/devices":
            devices = [
                {"id": row.get("id"), "name": row.get("name"), "created": row.get("created")}
                for row in host.store.list_devices()
            ]
            self._send(200, {"devices": devices})
            return
        if path.startswith("/api/v1/agents/"):
            parts = path.split("/")
            agent_id = parts[4] if len(parts) > 4 else ""
            if len(parts) == 6 and parts[5] == "avatar":
                if getattr(self, "_who", "") != "host":
                    self._error(403, "forbidden")
                    return
                from waerhouse.avatars import avatar_path, valid_agent_id

                if not valid_agent_id(agent_id):
                    self._error(400, "bad agent id")
                    return
                if host.store.get_agent(agent_id) is None:
                    self._error(404, "not found")
                    return
                file = avatar_path(host.store.home, agent_id)
                if not file.is_file():
                    self._error(404, "not found")
                    return
                self._send(200, file.read_bytes(), content_type="image/png")
                return
            if path.endswith("/test"):
                self._error(405, "use POST")
                return
            if len(parts) >= 6 and parts[5] == "tools":
                row = host.store.get_agent(agent_id)
                if row is None:
                    raise KeyError(agent_id)
                try:
                    limit = int((query.get("limit") or ["50"])[0])
                except (TypeError, ValueError):
                    limit = 50
                from waerhouse.safety.audit import list_tool_calls

                self._send(200, {"tools": list_tool_calls(agent_id, limit=limit)})
                return
            row = host.store.get_agent(agent_id)
            if row is None:
                raise KeyError(agent_id)
            self._send(200, row)
            return
        if path.startswith("/api/v1/cloud/") and path.endswith("/models"):
            slot = path.split("/")[4] if len(path.split("/")) > 4 else ""
            refresh = str((query.get("refresh") or ["0"])[0] or "0").strip() == "1"
            self._send(200, host.cloud_model_list(slot, refresh=refresh))
            return
        if path.startswith("/api/v1/providers/") and path.endswith("/models"):
            provider_id = path.split("/")[4]
            self._send(200, self._models_status(provider_id))
            return
        if path.startswith("/api/v1/providers/"):
            provider_id = path.split("/")[4]
            row = host.store.get_provider(provider_id)
            if row is None:
                raise KeyError(provider_id)
            self._send(200, host.public_provider(row))
            return
        parts = path.split("/")
        if path.startswith("/api/v1/rooms/") and len(parts) in (6, 7) and parts[5] == "media":
            # This chat's media only: the list comes from this room's messages and so does the check
            # on a single item, so another chat's media id is a 404 here.
            room_id = parts[4]
            if host.store.get_room(room_id) is None:
                raise KeyError(room_id)
            if not media_allowed(load_profile(host.store.home)):
                self._error(403, "not_available")
                return
            ids = host.store.message_media_ids(room_id)
            if len(parts) == 6:
                self._send(200, {"media": host.store.room_media(room_id)})
                return
            if parts[6] not in ids:
                self._error(404, "not found")
                return
            data, mime = host.store.read_media(parts[6])
            self._send(200, data, content_type=mime)
            return
        if path.startswith("/api/v1/rooms/") and path.endswith("/messages"):
            room_id = path.split("/")[4]
            if host.store.get_room(room_id) is None:
                raise KeyError(room_id)
            limit = int((query.get("limit") or ["50"])[0])
            before = (query.get("before") or [None])[0]
            self._send(200, {"messages": host.store.list_messages(room_id, limit=limit, before=before)})
            return
        if path.startswith("/api/v1/rooms/"):
            room_id = path.split("/")[4]
            row = host.store.get_room(room_id)
            if row is None:
                raise KeyError(room_id)
            self._send(200, row)
            return
        if path.startswith("/api/v1/media/"):
            if not media_allowed(load_profile(host.store.home)):
                self._error(403, "not_available")
                return
            media_id = path.split("/")[4]
            data, mime = host.store.read_media(media_id)
            self._send(200, data, content_type=mime)
            return
        self._error(404, "not found")

    def _models(self, provider_id: str) -> list[str]:
        return self._models_status(provider_id)["models"]

    def _models_status(self, provider_id: str) -> dict:
        """{"models": [...], "error": plain reason or ''}: an empty list says why (a local server not running)."""
        row = self.host.store.get_provider(provider_id)
        if row is None:
            raise KeyError(provider_id)
        key = "" if row.get("kind") == "ollama" else self.host.secrets.get_key(provider_id)
        provider = self.host.provider_factory(row, key, self.host.session)
        try:
            return {"models": list(provider.list_models()), "error": ""}
        except Exception as exc:
            from waerhouse.providers.base import describe_exception, log_provider_failure

            if type(exc).__name__ == "LlamaCppDown":
                reason = str(exc)
            else:
                reason = describe_exception(exc)
                log_provider_failure("model-list", exc, provider=provider_id)
            return {"models": [], "error": reason}

    def _post(self, path: str) -> None:
        if path.startswith("/api/v1/eche-bridge/"):
            self._post_eche_bridge(path)
            return
        host = self.host
        body = self._body()
        if path == "/api/v1/pair":
            self._pair(body)
            return
        if path == "/api/v1/agents":
            self._send(201, self._save_agent(body, new=True))
            return
        if path == "/api/v1/providers":
            self._error(400, "Providers are built in")
            return
        if path == "/api/v1/rooms":
            self._send(201, create_room(host, body))
            return
        if path == "/api/v1/eche/start":
            self._send(200, host.start_eche())
            return
        if path == "/api/v1/eche/stop":
            self._send(200, host.stop_eche())
            return
        if path == "/api/v1/eche/command":
            self._send(200, host.eche_command(str(body.get("command") or "")))
            return
        if path == "/api/v1/eche/voice":
            # body was already read at the top of _post. Reading again waits for bytes the
            # client will never send, so Apply hung until the desktop's 30 s read timeout.
            from waerhouse.eche.voice_control import timing_log

            started = time.monotonic()
            action = str(body.get("action") or "set")
            timing_log(f"route POST /api/v1/eche/voice enter action={action}")
            try:
                result = self.host.eche_voice(str(body.get("action") or "set"), body)
            except ValueError as exc:
                self._error(400, str(exc) or "bad request")
                return
            self._send(200, result)
            timing_log(
                f"route POST /api/v1/eche/voice done action={action} ok={bool(result.get('ok'))} "
                f"elapsed={time.monotonic() - started:.2f}s"
            )
            return
        if path == "/api/v1/eche/install":
            self._send(200, host.eche_install())
            return
        if path == "/api/v1/eche/rollback":
            self._send(200, host.eche_rollback())
            return
        if path == "/api/v1/update":
            from waerhouse.update.apply import UpdateError
            from waerhouse.update.service import start_update

            try:
                self._send(200, start_update(host, confirm=body.get("confirm") is True))
            except UpdateError as exc:
                self._error(exc.status, exc.line)
            return
        if path == "/api/v1/update/rollback":
            from waerhouse.update.apply import UpdateError
            from waerhouse.update.service import rollback_now

            try:
                self._send(200, rollback_now(host, confirm=body.get("confirm") is True))
            except UpdateError as exc:
                self._error(exc.status, exc.line)
            return
        if path == "/api/v1/update/dismiss":
            from waerhouse.update.service import dismiss

            self._send(200, dismiss(host))
            return
        if path == "/api/v1/eche/models":
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            slot = str(body.get("slot") or "")
            refresh = bool(body.get("refresh"))
            key = str(body.get("key") or "")
            self._send(200, host.eche_models(slot, refresh=refresh, key=key))
            return
        if path == "/api/v1/settings":
            self._patch_settings(body)
            return
        if path == "/api/v1/local-media/install":
            self._send(200, host.start_local_install())
            return
        if path == "/api/v1/local-media/download":
            repo = body.get("repo")
            self._send(200, host.start_local_download(
                str(body.get("kind") or ""), str(body.get("preset") or ""), None if repo is None else str(repo)))
            return
        if path == "/api/v1/runtime/download" or path.startswith("/api/v1/runtime/download/"):
            from waerhouse.features import gguf_download_enabled

            if not gguf_download_enabled(host.store.settings()):
                self._error(404, "not found")
                return
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            parts = [part for part in path.split("/") if part]
            if parts[-1:] == ["cancel"] and len(parts) >= 2:
                self._send(200, host.cancel_gguf_download(parts[-2]))
                return
            if path == "/api/v1/runtime/download":
                self._send(200, host.start_gguf_download(body))
                return
            raise KeyError(path)
        if path == "/api/v1/lab/jobs" or path.startswith("/api/v1/lab/"):
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            self._lab_post(path, body)
            return
        if path == "/api/v1/pairing-codes":
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            code = host.mint_code()
            self._send(200, {"code": code, "expires_in": PAIR_TTL})
            return
        parts = path.split("/")
        if len(parts) >= 6 and parts[3] == "agents" and parts[5] == "test":
            self._send(200, host.test_agent(parts[4]))
            return
        if len(parts) >= 6 and parts[3] == "providers" and parts[5] == "key":
            self._set_key(parts[4], body)
            return
        if len(parts) >= 6 and parts[3] == "agents" and parts[5] == "key":
            self._set_agent_key(parts[4], body)
            return
        if len(parts) >= 6 and parts[3] == "providers" and parts[5] == "models":
            # the agent editor's Refresh: the key typed there (not saved yet), or the agent's own, or the global one
            self._send(200, host.agent_model_list(parts[4], str(body.get("agent_id") or ""), str(body.get("key") or "")))
            return
        if len(parts) >= 6 and parts[3] == "providers" and parts[5] == "test":
            self._test_provider(parts[4], body)
            return
        if len(parts) >= 6 and parts[3] == "rooms" and parts[5] == "members":
            self._add_member(parts[4], body)
            return
        if len(parts) >= 6 and parts[3] == "rooms" and parts[5] == "guide":
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            self._send(200, host.post_guide(parts[4], str(body.get("tab") or "")))
            return
        if len(parts) == 8 and parts[3] == "rooms" and parts[5] == "messages" and parts[7] == "rating":
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")  # a thumb is the owner's, from the desktop app
                return
            self._send(200, host.rate_message(parts[4], parts[6], str(body.get("rating") or "")))
            return
        if len(parts) >= 6 and parts[3] == "rooms" and parts[5] == "messages":
            source = "desktop" if getattr(self, "_who", "") == "host" else "remote"
            result = host.post_message(parts[4], str(body.get("text") or ""), body.get("images") or [],
                                       reply_to=str(body.get("reply_to") or ""),
                                       reply_media_id=str(body.get("reply_media_id") or ""),
                                       reply_message_id=str(body.get("reply_message_id") or ""),
                                       target_agent_id=str(body.get("target_agent_id") or ""),
                                       source=source, ui_tab=str(body.get("ui_tab") or ""))
            self._send(201, result)
            return
        if len(parts) >= 6 and parts[3] == "queue" and parts[5] == "cancel":
            self._send(200, {"cancelled": bool(host.cancel_queue_job(parts[4]))})
            return
        if len(parts) >= 6 and parts[3] == "rooms" and parts[5] == "cancel":
            count = host.cancel(parts[4], str(body.get("run_id") or ""))
            self._send(200, {"cancelled": count})
            return
        self._error(404, "not found")

    def _pair(self, body: dict) -> None:
        ip = self.client_address[0] if self.client_address else ""
        try:
            result = self.host.pair(str(body.get("code") or ""), ip)
        except PermissionError:
            self._error(429, "too many pairing attempts")
            return
        except ValueError as exc:
            self._error(400, str(exc))
            return
        self._send(200, result)

    def _put(self, path: str) -> None:
        if path.startswith("/api/v1/eche-bridge/"):
            self._put_eche_bridge(path)
            return
        parts = path.split("/")
        if len(parts) == 6 and parts[3] == "agents" and parts[5] == "avatar":
            import base64

            from waerhouse.avatars import save_avatar

            body = self._body()
            if getattr(self, "_who", "") != "host":
                raise PermissionError("host only")
            agent_id = parts[4]
            if self.host.store.get_agent(agent_id) is None:
                raise KeyError(agent_id)
            try:
                raw = base64.b64decode(body.get("b64") or "", validate=False)
            except Exception as exc:
                raise ValueError("the picture could not be read") from exc
            digest = save_avatar(self.host.store.home, agent_id, raw)
            row = self.host.store.get_agent(agent_id) or {}
            row["avatar"] = digest
            self.host.store.upsert_agent(row)
            self._send(200, {"avatar": digest})
            return
        if path == "/api/v1/eche/settings":
            body = self._body()
            if getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            try:
                result = self.host.eche_apply(body.get("set") if isinstance(body.get("set"), dict) else body)
            except ValueError as exc:
                self._error(400, str(exc) or "bad request")
                return
            self._send(200, result)
            return
        if path != "/api/v1/profile":
            self._error(404, "not found")
            return
        if getattr(self, "_who", "") != "host":
            raise PermissionError("forbidden")
        body = self._body()
        self._send(200, self.host.save_user_profile(body.get("name"), body.get("dob")))

    def _patch(self, path: str) -> None:
        host = self.host
        body = self._body()
        parts = path.split("/")
        if path == "/api/v1/settings":
            self._patch_settings(body)
            return
        if len(parts) == 5 and parts[3] == "agents":
            current = host.store.get_agent(parts[4])
            if current is None:
                raise KeyError(parts[4])
            current.update(body)
            if body.get("media_backends"):
                current["media_backends_v"] = 2
            if "media_backend" in body and "media_backends" not in body:
                # An old client set the single value: it replaces the stored list.
                current.pop("media_backends", None)
            current["id"] = parts[4]
            self._send(200, self._save_agent(current, new=False))
            return
        if len(parts) == 5 and parts[3] == "providers":
            current = host.store.get_provider(parts[4])
            if current is None:
                raise KeyError(parts[4])
            if current.get("builtin") and str(current.get("kind") or "") == "llamacpp" and "name" in body:
                wanted = str(body.get("name") or "").strip()
                if wanted.lower() != str(current.get("name") or "").strip().lower():
                    raise ValueError("Local runtime can't be renamed.")
            if current.get("builtin") and "kind" in body and str(body.get("kind") or "") != str(current.get("kind") or ""):
                raise ValueError("Built-in providers can't change kind.")
            if "name" in body:
                _unique_name(host.store.list_providers(), str(body["name"] or "").strip(), skip=parts[4])
            for key in ("name", "kind", "base_url", "default_model"):
                if key in body:
                    current[key] = body[key]
            if current.get("kind") == "llamacpp":
                current.update(_llamacpp_fields(body, current))
            if current.get("kind") == "bridge":
                current["base_url"] = _webhook_url(current.get("base_url") or "")
                current["reply_timeout_s"] = _reply_timeout(body.get("reply_timeout_s", current.get("reply_timeout_s")))
            current.pop("key", None)
            current.pop("api_key", None)
            host.store.upsert_provider(current)
            self._send(200, host.public_provider(current))
            return
        if len(parts) == 5 and parts[3] == "rooms":
            current = host.store.get_room(parts[4])
            if current is None:
                raise KeyError(parts[4])
            original_mode = str(current.get("mode") or "")
            original_reply = str(current.get("default_reply") or "")
            if ("mode" in body or "delegation" in body) and getattr(self, "_who", "") != "host":
                self._error(403, "forbidden")
                return
            if "name" in body:
                current["name"] = str(body["name"])
            if "member_ids" in body:
                current["member_ids"] = list(body["member_ids"])
            if "default_reply" in body:
                current["default_reply"] = self._room_default_reply(body["default_reply"])
            if "max_hops" in body:
                current["max_hops"] = max(0, int(body["max_hops"]))
            mode_error = self._set_room_mode(current, body)
            if mode_error:
                self._error(400, mode_error)
                return
            now_mode = str(current.get("mode") or "")
            now_reply = str(current.get("default_reply") or "")
            left = original_mode == "delegation" and now_mode != "delegation"
            reply_changed = (original_mode == "delegation" and "default_reply" in body
                             and now_reply != original_reply)
            if left or reply_changed:
                host.halt_delegation(current)
            guarded = "workspace" in body or "sandbox_locked" in body
            other = any(key in body for key in ("name", "member_ids", "default_reply", "max_hops", "delegation", "mode"))
            if guarded and getattr(self, "_who", "") != "host":
                raise PermissionError("host only")
            # Name and members are stored before the workspace write, which reloads the room.
            if other and guarded:
                host.store.upsert_room(current)
            if "workspace" in body:
                saved = host.set_room_workspace(parts[4], str(body.get("workspace") or ""), by="desktop")
                current = saved["room"]
            if "sandbox_locked" in body:
                current = host.set_room_sandbox(parts[4], bool(body.get("sandbox_locked")), by="desktop")
            if not guarded:
                host.store.upsert_room(current)
            if not (left or reply_changed) and ("mode" in body or "delegation" in body):
                host.engine_ask_task(current)
            if "name" in body or "member_ids" in body:
                publish_change(host, {"type": "rooms_changed", "action": "updated", "room_id": str(parts[4])})
            self._send(200, current)
            return
        self._error(404, "not found")

    def _store_delegation(self, current: dict, raw) -> str | None:
        from waerhouse import delegation

        try:
            cfg = delegation.normalize_config(raw if isinstance(raw, dict) else {})
        except ValueError as exc:
            return str(exc)
        for agent_id in (cfg["worker_id"], cfg["delegator_id"]):
            if self.host.store.get_agent(agent_id) is None:
                return "The Worker or the Delegator is not an agent."
        members = [str(item) for item in (current.get("member_ids") or [])]
        for agent_id in (cfg["worker_id"], cfg["delegator_id"]):
            if agent_id not in members:
                members.append(agent_id)
        current["member_ids"] = members
        current["delegation"] = cfg
        return None

    def _set_room_mode(self, current: dict, body: dict) -> str | None:
        """Apply mode and delegation on a room PATCH. A plain message is the error, or None."""
        from waerhouse import delegation

        current_mode = str(current.get("mode") or "").strip().lower()
        if "mode" in body:
            wanted = str(body.get("mode") or "").strip().lower()
            if wanted != current_mode:
                if current_mode == "eval" or wanted == "eval":
                    return "A chat's mode is set when it is made."
                if wanted not in ("", "delegation"):
                    return "Unknown chat mode."
                if current_mode not in ("", "delegation"):
                    return "A chat's mode is set when it is made."
                if wanted == "delegation":
                    if str(current.get("kind") or "") == "dm":
                        return "Delegation is not available in a direct message."
                    raw = body.get("delegation") if "delegation" in body else current.get("delegation")
                    error = self._store_delegation(current, raw)
                    if error:
                        return error
                    current["mode"] = "delegation"
                else:
                    current["mode"] = ""
            elif wanted == "delegation" and "delegation" in body:
                error = self._store_delegation(current, body.get("delegation"))
                if error:
                    return error
        elif "delegation" in body:
            if current_mode not in delegation.MODES:
                return "This chat is not a delegation chat."
            error = self._store_delegation(current, body.get("delegation"))
            if error:
                return error
        return None

    def _lab_get(self, path: str) -> None:
        host = self.host
        parts = [part for part in path.split("/") if part]
        if parts == ["api", "v1", "lab", "jobs"]:
            self._send(200, host.lab_jobs())
            return
        if len(parts) == 5 and parts[:4] == ["api", "v1", "lab", "jobs"]:
            self._send(200, host.lab_job(parts[4]))
            return
        if len(parts) == 6 and parts[:4] == ["api", "v1", "lab", "jobs"] and parts[5] == "log":
            self._send(200, host.lab_log(parts[4]))
            return
        raise KeyError(path)

    def _lab_post(self, path: str, body: dict) -> None:
        host = self.host
        parts = [part for part in path.split("/") if part]
        if parts == ["api", "v1", "lab", "jobs"]:
            self._send(200, host.lab_start(body))
            return
        if len(parts) == 6 and parts[:4] == ["api", "v1", "lab", "jobs"] and parts[5] == "cancel":
            self._send(200, host.lab_cancel(parts[4]))
            return
        if len(parts) == 6 and parts[:4] == ["api", "v1", "lab", "jobs"] and parts[5] == "resume":
            self._send(200, host.lab_resume(parts[4], body))
            return
        if len(parts) == 6 and parts[:4] == ["api", "v1", "lab", "evals"] and parts[5] == "vote":
            self._send(200, host.lab_vote(parts[4], body))
            return
        if parts == ["api", "v1", "lab", "training", "start"]:
            # host-only (the /api/v1/lab/ guard above): only the owner pressing Start in the desktop app
            self._send(201, host.start_training(
                str(body.get("worker_id") or ""), str(body.get("evaluator_id") or ""), body.get("max_rounds"),
                str(body.get("goal") or ""), str(body.get("dataset") or ""),
                workspace=str(body.get("workspace") or "")))
            return
        raise KeyError(path)

    def _patch_settings(self, body: dict) -> None:
        if "eche_owner_uid" in body and getattr(self, "_who", "") != "host":
            raise PermissionError("host only")
        before = bool(self.host.remote)
        old_uid = str(self.host.store.settings().get("eche_owner_uid") or "")
        if "eche_owner_uid" in body:
            uid = str(body.get("eche_owner_uid") or "").strip()
            if uid and not (uid.isdigit() and 17 <= len(uid) <= 20):
                raise ValueError("Owner UID must be 17 to 20 digits.")
            from waerhouse.eche.runtime_file import mask_uid

            record("settings_change", required=True, key="eche_owner_uid", old=mask_uid(old_uid), new=mask_uid(uid),
                   by="desktop", outcome="applied")
            if uid:
                register_secret(uid)
            body = dict(body)
            body["eche_owner_uid"] = uid
        saved = self.host.store.save_settings(body)
        self.host.remote = bool(saved.get("allow_remote"))
        if self.host.remote != before:
            self.host.schedule_rebind()
        if "eche_owner_uid" in body:
            from waerhouse.eche.runtime_file import log_owner_change, write_for_home

            new_uid = str(saved.get("eche_owner_uid") or "")
            write_for_home(self.host.store.home, new_uid)
            try:
                from waerhouse.eche.settings_client import SettingsClient

                if new_uid:
                    SettingsClient(self.host.store.home).apply({}, owner_uid=new_uid, ensure_owner=True)
            except Exception:
                pass
            try:
                from waerhouse.worker_log import log

                log("eche-owner", log_owner_change(old_uid, new_uid))
            except Exception:
                pass
        self._send(200, self.host.public_settings(host=getattr(self, "_who", "") == "host"))

    def _delete(self, path: str) -> None:
        host = self.host
        parts = path.split("/")
        if len(parts) == 6 and parts[3] == "agents" and parts[5] == "avatar":
            if getattr(self, "_who", "") != "host":
                raise PermissionError("host only")
            from waerhouse.avatars import delete_avatar

            agent_id = parts[4]
            if host.store.get_agent(agent_id) is None:
                raise KeyError(agent_id)
            delete_avatar(host.store.home, agent_id)
            row = host.store.get_agent(agent_id) or {}
            row["avatar"] = ""
            host.store.upsert_agent(row)
            self._send(200, {"avatar": ""})
            return
        if len(parts) == 5 and parts[3] == "agents":
            host.remove_agent(parts[4])
            self._send(200, {"ok": True})
            return
        if len(parts) == 5 and parts[3] == "providers":
            row = host.store.get_provider(parts[4])
            if row and row.get("builtin") and str(row.get("kind") or "") == "llamacpp":
                self._error(400, "Local runtime can't be removed.")
                return
            if row and row.get("builtin") and str(row.get("kind") or "") in {"xai", "meta", "groq", "openrouter"}:
                from waerhouse.providers.cloud_slots import SLOTS

                label = SLOTS[str(row.get("kind"))].label
                self._error(400, f"{label} can't be removed.")
                return
            host.store.delete_provider(parts[4])
            self._send(200, {"ok": True})
            return
        if len(parts) == 5 and parts[3] == "rooms":
            host.remove_room(parts[4])
            self._send(200, {"ok": True})
            return
        if len(parts) == 7 and parts[3] == "rooms" and parts[5] == "media":
            self._send(200, host.delete_room_media(parts[4], parts[6]))
            return
        if len(parts) == 7 and parts[3] == "rooms" and parts[5] == "members":
            self._send(200, remove_room_member(host, parts[4], parts[6]))
            return
        if len(parts) == 5 and parts[3] == "devices":
            if getattr(self, "_who", "") != "host":
                raise PermissionError("host only")
            if not host.revoke(parts[4]):
                raise KeyError(parts[4])
            self._send(200, {"ok": True})
            return
        self._error(404, "not found")

    def _save_agent(self, body: dict, *, new: bool) -> dict:
        return save_agent(self.host, body, new=new)

    def _room_default_reply(self, value) -> str:
        return room_default_reply(value)

    def _save_provider(self, body: dict, *, new: bool) -> dict:
        kind = body.get("kind") or "xai"
        existing = self.host.store.list_providers()
        name = (body.get("name") or kind).strip() or kind
        _unique_name(existing, name)
        if new and (not body.get("id") or any(r.get("id") == body.get("id") for r in existing)):
            body = dict(body, id=new_id())  # a new provider never takes an existing id (it would overwrite it)
        defaults = {
            "xai": "https://api.x.ai/v1",
            "openai": "https://api.openai.com/v1",
            "ollama": "http://localhost:11434",
            "llamacpp": "http://127.0.0.1:8081/v1",
        }
        row = {
            "id": body.get("id") or new_id(),
            "name": (body.get("name") or kind).strip() or kind,
            "kind": kind,
            "base_url": (body.get("base_url") or defaults.get(kind) or "").rstrip("/"),
            "default_model": body.get("default_model") or ("grok-4" if kind == "xai" else ""),
        }
        if kind == "llamacpp":
            row.update(_llamacpp_fields(body, {}))
        if kind == "bridge":
            row["base_url"] = _webhook_url(row["base_url"])
            row["default_model"] = row["default_model"] or "grok-bot"
            row["reply_timeout_s"] = _reply_timeout(body.get("reply_timeout_s"))
        self.host.store.upsert_provider(row)
        return row

    def _set_key(self, provider_id: str, body: dict) -> None:
        if self.host.store.get_provider(provider_id) is None:
            raise KeyError(provider_id)
        if body.get("clear"):
            self.host.secrets.delete_key(provider_id)
            self._send(200, {"key_set": False, "key_status": "not set"})
            return
        key = str(body.get("key") or "")
        from waerhouse.secrets import SecretsError

        try:
            self.host.secrets.set_key(provider_id, key)
        except SecretsError as exc:
            self._error(400, str(exc))
            return
        self._send(200, {"key_set": True, "key_status": "set"})
        self.host.refresh_cloud_slot(provider_id)

    def _set_agent_key(self, agent_id: str, body: dict) -> None:
        """An agent's own key (Unique key). Same keyring as the global keys; the agent row keeps only a masked hint."""
        from waerhouse import agent_keys
        from waerhouse.secrets import SecretsError

        row = self.host.store.get_agent(agent_id)
        if row is None:
            raise KeyError(agent_id)
        if body.get("clear"):
            agent_keys.clear_key(agent_id, self.host.secrets)
            row["unique_key"], row["unique_key_hint"] = False, ""
            self.host.store.upsert_agent(row)
            self._send(200, {"unique_key": False, "unique_key_hint": ""})
            return
        key = str(body.get("key") or "").strip()
        try:
            hint = agent_keys.set_key(agent_id, key, self.host.secrets)
        except SecretsError as exc:
            self._error(400, str(exc))
            return
        row["unique_key"], row["unique_key_hint"] = True, hint
        self.host.store.upsert_agent(row)
        self._send(200, {"unique_key": True, "unique_key_hint": hint})

    def _test_provider(self, provider_id: str, body: dict | None = None) -> None:
        row = self.host.store.get_provider(provider_id)
        if row is None:
            raise KeyError(provider_id)
        from waerhouse.safety.audit import register_secret
        from waerhouse.secrets import is_masked_placeholder, normalize_api_key

        raw = str((body or {}).get("key") or "")
        typed = normalize_api_key(raw)
        # A typed placeholder is refused here. It is not saved and it is not sent.
        if raw.strip() and (not typed or is_masked_placeholder(typed)):
            self._send(200, {"ok": False, "detail": "The key was refused. Check it and try again."})
            return
        if str(row.get("kind") or "") == "ollama":
            key = ""
        elif typed:
            register_secret(typed)
            if raw != typed:
                register_secret(raw)
            key = typed
        else:
            key = self.host.secrets.get_key(provider_id)
        provider = self.host.provider_factory(row, key, self.host.session)
        ok, detail = provider.test_connection()
        if not ok and detail != "not set":
            from waerhouse.providers.base import log_provider_failure

            log_provider_failure("provider-test", detail, provider=provider_id)
        self._send(200, {"ok": bool(ok), "detail": detail})

    def _add_member(self, room_id: str, body: dict) -> None:
        self._send(200, add_room_member(self.host, room_id, str(body.get("agent_id") or "")))

    def _get_eche_bridge(self, path: str, query: dict) -> None:
        from waerhouse.eche.bridge_api import (
            eligible_rooms,
            format_bridge_message,
            resolve_designated_agent,
            room_is_eligible,
        )

        host = self.host
        ok_rate, retry_after = host._bridge_rate.check_get()
        if not ok_rate:
            self._bridge_error(429, "rate_limited", "Too many bridge requests; wait a moment.", retry_after_s=retry_after)
            return
        agent, err = resolve_designated_agent(host.store)
        if agent is None:
            self._bridge_error(409, "no_eche_agent", err)
            return
        agent_id = str(agent.get("id") or "")
        agent_name = str(agent.get("name") or "")

        parts = path.split("/")
        if path == "/api/v1/eche-bridge/discord/outbox":
            if getattr(self, "_who", "") != "eche_bridge":
                self._bridge_error(403, "forbidden", "eche bridge token required")
                return
            items = host._discord_bridge.pending_items()
            self._bridge_send(200, {"items": items})
            return

        if path == "/api/v1/eche-bridge/rooms":
            rooms = eligible_rooms(host.store, agent_id)
            try:
                record("eche_bridge_rooms", required=True, room_id="", agent_id=agent_id, run_id="", chars=0, outcome="ok")
            except AuditError:
                self._bridge_error(500, "audit", "audit write failed")
                return
            self._bridge_send(200, {"agent": {"id": agent_id, "name": agent_name}, "rooms": rooms})
            return

        if len(parts) == 6 and parts[4] == "runs" and parts[5]:
            run_id = parts[5]
            run = host.runs.get(run_id) or host._bridge_runs.get(run_id)
            if run is None:
                self._bridge_error(404, "not_found", "unknown run")
                return
            room = host.store.get_room(run.room_id)
            if room is None or not room_is_eligible(host.store, room, agent_id):
                self._bridge_error(404, "not_found", "unknown run")
                return
            after = (query.get("after") or [""])[0]
            include_tools = str((query.get("include_tools") or [""])[0]).lower() in {"1", "true", "yes"}
            allowed_kinds = {"chat", "error", "tool"} if include_tools else {"chat", "error"}
            all_rows = host.store._read_messages(run.room_id)
            if after:
                idx = next((i for i, m in enumerate(all_rows) if str(m.get("id") or "") == after), None)
                if idx is not None:
                    all_rows = all_rows[idx + 1:]
            msgs = [
                format_bridge_message(m)
                for m in all_rows
                if str(m.get("run_id") or "") == run_id and str(m.get("kind") or "") in allowed_kinds
            ]
            finished = run.finished.is_set()
            cancelled = run.cancel.is_set()
            superseded = run.superseded.is_set()
            if not finished:
                status = "running"
            elif cancelled:
                status = "cancelled"
            elif superseded:
                status = "superseded"
            else:
                status = "completed"
            try:
                record("eche_bridge_run", required=True, room_id=run.room_id, agent_id=agent_id, run_id=run.id, chars=0, outcome=status)
            except AuditError:
                self._bridge_error(500, "audit", "audit write failed")
                return
            self._bridge_send(200, {
                "run_id": run.id,
                "room_id": run.room_id,
                "status": status,
                "hop": int(getattr(run, "hop", 0) or 0),
                "cancelled": cancelled,
                "superseded": superseded,
                "finished": finished,
                "messages": msgs,
            })
            return

        if len(parts) == 7 and parts[4] == "rooms" and parts[6] == "messages" and parts[5]:
            room_id = parts[5]
            room = host.store.get_room(room_id)
            if room is None:
                self._bridge_error(404, "not_found", "unknown room")
                return
            if not room_is_eligible(host.store, room, agent_id):
                self._bridge_error(403, "forbidden", "room not eligible")
                return
            after = (query.get("after") or [""])[0]
            try:
                limit = max(1, min(50, int((query.get("limit") or ["25"])[0])))
            except ValueError:
                limit = 25
            rows = [
                m for m in host.store._read_messages(room_id)
                if str(m.get("kind") or "") in {"chat", "error"}
            ]
            if after:
                idx = next((i for i, m in enumerate(rows) if str(m.get("id") or "") == after), None)
                rows = rows[idx + 1:idx + 1 + limit] if idx is not None else rows[-limit:]
            else:
                rows = rows[-limit:]
            try:
                record("eche_bridge_messages", required=True, room_id=room_id, agent_id=agent_id, run_id="", chars=0, outcome="ok")
            except AuditError:
                self._bridge_error(500, "audit", "audit write failed")
                return
            self._bridge_send(200, {
                "room": {"id": room_id, "name": str(room.get("name") or "")},
                "messages": [format_bridge_message(m) for m in rows],
            })
            return

        self._bridge_error(404, "not_found", "unknown endpoint")

    def _put_eche_bridge(self, path: str) -> None:
        if getattr(self, "_who", "") != "eche_bridge":
            self._bridge_error(403, "forbidden", "eche bridge token required")
            return
        if path != "/api/v1/eche-bridge/discord/catalog":
            self._bridge_error(404, "not_found", "unknown endpoint")
            return
        body = self._bridge_body()
        if body is None:
            self._bridge_error(400, "bad_request", "malformed json")
            return
        guilds = body.get("guilds")
        if not isinstance(guilds, list):
            self._bridge_error(400, "bad_request", "guilds must be a list")
            return
        summary = self.host._discord_bridge.update_catalog(guilds)
        try:
            record(
                "eche_bridge_discord_catalog",
                required=True,
                guild_count=summary["guild_count"],
                channel_count=summary["channel_count"],
                outcome="ok",
            )
        except AuditError:
            self._bridge_error(500, "audit", "audit write failed")
            return
        self._bridge_send(200, summary)

    def _post_eche_bridge(self, path: str) -> None:
        from waerhouse.eche.bridge_api import (
            MAX_TEXT_CHARS,
            format_bridge_message,
            parse_snowflake,
            resolve_designated_agent,
            room_is_eligible,
            validate_client_request_id,
        )

        host = self.host
        parts = path.split("/")
        if len(parts) == 8 and parts[4] == "discord" and parts[5] == "outbox" and parts[7] == "ack" and parts[6]:
            if getattr(self, "_who", "") != "eche_bridge":
                self._bridge_error(403, "forbidden", "eche bridge token required")
                return
            item_id = parts[6]
            body = self._bridge_body()
            if body is None:
                self._bridge_error(400, "bad_request", "malformed json")
                return
            ack = host._discord_bridge.ack_item(
                item_id,
                status=str(body.get("status") or "failed"),
                detail=str(body.get("detail") or ""),
                discord_message_id=str(body.get("discord_message_id") or ""),
            )
            if ack is None:
                self._bridge_error(404, "not_found", "unknown outbox item")
                return
            try:
                record(
                    "eche_bridge_discord_ack",
                    required=True,
                    item_id=ack["id"],
                    agent_id=ack["agent_id"],
                    channel_id=ack["channel_id"],
                    guild_id=ack["guild_id"],
                    outcome=ack["status"],
                )
            except AuditError:
                self._bridge_error(500, "audit", "audit write failed")
                return
            self._bridge_send(200, ack)
            return

        if not (len(parts) == 7 and parts[4] == "rooms" and parts[6] == "messages" and parts[5]):
            self._bridge_error(404, "not_found", "unknown endpoint")
            return
        room_id = parts[5]

        agent, err = resolve_designated_agent(host.store)
        if agent is None:
            self._bridge_error(409, "no_eche_agent", err)
            return
        agent_id = str(agent.get("id") or "")
        agent_name = str(agent.get("name") or "")

        body = self._bridge_body()
        if body is None:
            self._bridge_error(400, "bad_request", "malformed json")
            return

        raw_text = body.get("text")
        if raw_text is None or not isinstance(raw_text, str):
            self._bridge_error(400, "bad_request", "text is required")
            return
        text = raw_text.strip()
        if not text:
            self._bridge_error(400, "bad_request", "text is required")
            return
        if len(text) > MAX_TEXT_CHARS:
            self._bridge_error(413, "payload_too_large", f"text exceeds {MAX_TEXT_CHARS} chars")
            return

        req_ok, req_id = validate_client_request_id(body.get("client_request_id"))
        if not req_ok:
            self._bridge_error(400, "bad_request", "invalid client_request_id")
            return

        want_run_raw = body.get("run", True)
        if not isinstance(want_run_raw, bool):
            self._bridge_error(400, "bad_request", "run must be a boolean")
            return
        want_run = want_run_raw

        dc_id = parse_snowflake(body.get("discord_channel_id"))
        dm_id = parse_snowflake(body.get("discord_message_id"))

        room = host.store.get_room(room_id)
        if room is None:
            self._bridge_error(404, "not_found", "unknown room")
            return
        if not room_is_eligible(host.store, room, agent_id):
            self._bridge_error(403, "forbidden", "room not eligible")
            return

        if req_id:
            cached = host._bridge_idem.get(room_id, req_id)
            if cached is not None:
                self._bridge_send(cached[0], cached[1])
                return

        ok_rate, retry_after = host._bridge_rate.check_send(room_id)
        if not ok_rate:
            try:
                record("eche_bridge_send", required=False, room_id=room_id, agent_id=agent_id, run_id="", chars=len(text), outcome="rate_limited")
            except Exception:
                pass
            self._bridge_error(429, "rate_limited", "Too many Waerhouse sends; wait a moment.", retry_after_s=retry_after)
            return

        others = []
        for mid in (room.get("member_ids") or []):
            sid = str(mid or "")
            if not sid or sid == agent_id:
                continue
            other = host.store.get_agent(sid)
            if other is not None and bool(other.get("enabled", True)):
                others.append(other)

        should_run = bool(want_run and others)
        if not want_run:
            status, http_code = "posted", 200
        elif not others:
            status, http_code = "posted_no_other_members", 200
        else:
            status, http_code = "run_started", 202

        planned_run_id = new_id() if should_run else ""
        try:
            record("eche_bridge_send", required=True, room_id=room_id, agent_id=agent_id, run_id=planned_run_id, chars=len(text), outcome=status)
        except AuditError:
            self._bridge_error(500, "audit", "audit write failed")
            return

        res = host.post_as_agent(
            room,
            agent_id,
            text,
            run=should_run,
            origin="owner",
            source="eche",
            discord_channel_id=dc_id,
            discord_message_id=dm_id,
            run_id=planned_run_id,
            bridge_track=should_run,
        )
        msg = format_bridge_message(res["message"])
        payload = {
            "status": status,
            "room": {"id": room_id, "name": str(room.get("name") or "")},
            "agent": {"id": agent_id, "name": agent_name},
            "message": msg,
            "run_id": res["run_id"],
            "after_message_id": msg["id"],
        }
        if req_id:
            host._bridge_idem.put(room_id, req_id, http_code, payload)
        self._bridge_send(http_code, payload)

    def _events(self) -> None:
        who = self._auth()
        if who is None:
            self._error(401, "unauthorized")
            return
        if who == "eche_bridge":
            self._bridge_error(403, "forbidden", "bridge token is scoped to /api/v1/eche-bridge/")
            return
        if not self._onboarded():
            self._error(409, "onboarding_required")
            return
        key = self.headers.get("Sec-WebSocket-Key") or ""
        if not key or (self.headers.get("Upgrade") or "").lower() != "websocket":
            self._error(400, "websocket required")
            return
        accept = accept_value(key)
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        sock = self.connection
        try:
            sock.settimeout(0.5)
        except Exception:
            pass
        sub = self.host.bus.subscribe()
        try:
            import select

            while not self.host.stopped:
                ready, _, _ = select.select([sock], [], [], 0.2)
                if ready:
                    chunk = sock.recv(64)
                    if not chunk:
                        break
                while True:
                    try:
                        event = sub.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        sock.sendall(encode_frame(json.dumps(event)))
                    except Exception:
                        return
        finally:
            self.host.bus.unsubscribe(sub)
            self.close_connection = True


def _webhook_url(value: str) -> str:
    """A bridge webhook must be http(s); anything else is dropped (the bridge then only writes files)."""
    url = str(value or "").strip()
    return url if url.lower().startswith(("http://", "https://")) else ""


def _reply_timeout(value) -> int:
    try:
        return max(30, min(86400, int(float(value))))
    except (TypeError, ValueError):
        return 600


LLAMACPP_DEFAULTS = {"models_dir": "", "server_path": "", "auto_start": True, "idle_min": 5, "ctx": 32768,
                     "parallel": 1}


def _llamacpp_fields(body: dict, current: dict) -> dict:
    """The managed llama-server settings of a llama.cpp provider, checked (kept from `current` when not sent)."""
    out = {}
    for key, default in LLAMACPP_DEFAULTS.items():
        value = body[key] if key in body else current.get(key, default)
        if isinstance(default, bool):
            out[key] = value if isinstance(value, bool) else str(value).strip().lower() not in {"0", "false", "no", "off"}
        elif isinstance(default, int):
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number.")
            limits = {"idle_min": (0, 1440), "ctx": (512, 1048576), "parallel": (1, 16)}[key]
            if not limits[0] <= number <= limits[1]:
                raise ValueError(f"{key} must be between {limits[0]} and {limits[1]}.")
            out[key] = number if key == "idle_min" and number != int(number) else int(number)
        else:
            out[key] = str(value or "").strip()
    return out


def _llamacpp_public(row: dict) -> dict:
    try:
        return _llamacpp_fields({}, row)
    except ValueError:
        return dict(LLAMACPP_DEFAULTS)


def _unique_name(rows: list[dict], name: str, skip: str = "") -> None:
    """Provider names are unique (case-insensitive): a clash is refused in plain words."""
    wanted = str(name or "").strip().lower()
    for row in rows:
        if row.get("id") != skip and str(row.get("name") or "").strip().lower() == wanted and wanted:
            raise ValueError(f"A provider named '{name}' already exists. Pick another name.")
