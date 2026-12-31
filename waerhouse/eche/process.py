"""Run the pinned Eche backend as a hidden child. The process belongs to the host, not the window."""

from __future__ import annotations

import json
from collections import deque
import os
import queue
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path

from waerhouse.eche.lock import DataLock
from waerhouse.eche.runtime_file import account_name
from waerhouse.eche.paths import active_backend, active_python, child_may_not_touch, pointer_file, user_data_root
from waerhouse.safety.audit import redact
from waerhouse.winproc import KillOnCloseJob, hidden_kwargs

PANEL_EVENTS = {
    "chat", "ready", "fatal", "error", "status", "memory_reset", "memory_access",
    "tool", "reasoning", "cog_list", "gpu_queue", "unifier_update",
}
PANEL_LOG_CHANNELS = {"bridge", "memory", "cogs"}
FEED_LIMIT = 500
_COMMANDS = {"PING", "STATUS", "RESET_MEMORY", "UNLOCK_MEMORY"}
_COG_HEADS = {"TOGGLE_COG", "LOAD_COG", "UNLOAD_COG"}
_COG_LISTS = {"LIST_COGS", "COG_LIST"}
COG_MODULE = re.compile(r"^(cogs|core)\.[A-Za-z0-9_.]+$")
# Voice settings control (Eche voice/control.py). Answered by a "voice_control" event, kept apart from the panel queue.
_VOICE_REQ = r"[A-Za-z0-9_-]{1,40}"
VOICE_COMMAND = re.compile(
    r"^(?:VOICE_GET " + _VOICE_REQ
    + r"|VOICE_LEAVE " + _VOICE_REQ + r" [0-9]{1,25}"
    + r"|VOICE_SET " + _VOICE_REQ + r" [0-9]{1,25} (?:-|[a-z]{2}_[a-z0-9]{1,40})"
    + r" (?:-|name|auto|always) (?:-|addressed_clear|never|always))$")
VOICE_REPLY_LIMIT = 32
_KEEP_ENV = {
    "SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP",
    "LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
    "SYSTEMDRIVE", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "PYTHONIOENCODING", "PYTHONUTF8", "PYTHONUNBUFFERED", "LANG", "LC_ALL",
}


def _managed_gguf_dir(data: Path):
    """<home>/models/gguf when data is <home>/eche/data."""
    root = Path(data)
    if root.name.lower() != "data" or root.parent.name.lower() != "eche":
        return None
    return root.parent.parent / "models" / "gguf"


HOSTED_XAI_ENV = "ECHE_HOSTED_XAI_KEY"
HOSTED_NO_KEY = "none"


def _child_env(
    data: Path,
    pointer: Path,
    xai_key: str | None = None,
    bridge_url: str | None = None,
) -> dict:
    """The ECHE_* launch variables, plus the Windows essentials. No token, key, or secret.

    One exception, only when the host passes xai_key (a string): ECHE_HOSTED_XAI_KEY carries the xAI provider key,
    already cleaned, or "none" when there is no real key. Eche reads it once and removes it from its environment.
    It is never an argument, never on stdin, never logged. xai_key=None leaves the environment as it was."""
    env = {}
    for name, value in os.environ.items():
        upper = name.upper()
        if upper.startswith("ECHE_"):
            continue
        if any(word in upper for word in ("TOKEN", "KEY", "SECRET", "PASSWORD")):
            continue
        if upper in _KEEP_ENV or not upper.startswith("ECHE"):
            if upper in _KEEP_ENV:
                env[name] = value
    env["ECHE_USER_ROOT"] = str(data)
    env["ECHE_POINTER_FILE"] = str(pointer)
    env["ECHE_GUI_BRIDGE"] = "1"
    env["ECHE_RUNNING"] = "BOT"
    # getpass.getuser() only reads USERNAME, USER, LOGNAME, and LNAME. The keep-list
    # has USERPROFILE and drops USERNAME, so a scheduled task raised
    # "No username set in the environment" inside Eche's audit and the reply stopped.
    named = account_name()
    if named:
        env["USERNAME"] = named
        env["USER"] = named
        env["LOGNAME"] = named
    extra = _managed_gguf_dir(data)
    if extra is not None:
        env["ECHE_EXTRA_MODEL_DIRS"] = str(extra)
    eche = [name for name in env if name.upper().startswith("ECHE_")]
    wanted = ["ECHE_GUI_BRIDGE", "ECHE_POINTER_FILE", "ECHE_RUNNING", "ECHE_USER_ROOT"]
    if extra is not None:
        wanted.append("ECHE_EXTRA_MODEL_DIRS")
    if xai_key is not None:
        from waerhouse.secrets import is_masked_placeholder, normalize_api_key

        cleaned = normalize_api_key(xai_key)
        env[HOSTED_XAI_ENV] = HOSTED_NO_KEY if not cleaned or is_masked_placeholder(cleaned) else cleaned
        eche.append(HOSTED_XAI_ENV)
        wanted.append(HOSTED_XAI_ENV)
    if bridge_url is not None:
        from waerhouse.eche.bridge_api import BRIDGE_URL_ENV, validate_bridge_url

        valid_bridge = validate_bridge_url(bridge_url)
        if valid_bridge:
            env[BRIDGE_URL_ENV] = valid_bridge
            eche.append(BRIDGE_URL_ENV)
            wanted.append(BRIDGE_URL_ENV)
    if sorted(eche) != sorted(wanted):
        raise RuntimeError("the child environment is wrong")
    try:
        from waerhouse.runtime.api import RuntimeClient
        from waerhouse.store import Store

        settings = Store().settings()
        if settings.get("eche_use_runtime"):
            env["OLLAMA_API_URL"] = RuntimeClient(settings).endpoint()
    except Exception:
        pass
    return env


class EcheProcess:
    def __init__(self, home: Path, *, popen=None, job_factory=None, lock_factory=None, xai_key=None, bridge_url=None):
        self.home = Path(home)
        # A callable returning the xAI provider key, or None for a launch that hands Eche no key information.
        self._xai_key = xai_key
        # A callable (or string) returning the loopback Host base URL for the Eche channel bridge.
        self._bridge_url = bridge_url
        self._popen = popen or subprocess.Popen
        self._job_factory = job_factory or KillOnCloseJob
        self._lock_factory = lock_factory or DataLock
        self.proc = None
        self.key = ""
        self._lock = None
        self._job = None
        self._reader = None
        self._queue: queue.Queue = queue.Queue()
        # Read-only copy of panel events for the phone feed. The queue itself is drained by the desktop tab.
        self._feed = deque(maxlen=FEED_LIMIT)
        self._feed_seq = 0
        self._feed_epoch = secrets.token_hex(4)
        self._feed_lock = threading.Lock()
        self._log_path = self.home / "logs" / "eche.log"
        self._voice_replies: dict[str, dict] = {}
        self._voice_lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def events(self) -> queue.Queue:
        return self._queue

    def _keep_for_feed(self, event: dict) -> None:
        # Only events that can become a feed row are kept. The desktop tab polls STATUS every 10 s,
        # and each reply is a "status" panel event that the feed never shows. Keeping those filled
        # the 500-event ring in about 83 minutes and pushed every chat and tool line out, so the
        # phone feed went empty. ready, cog_list and gpu_queue are not feed rows either.
        try:
            from waerhouse.eche.feed import chip_for

            if not chip_for(str((event or {}).get("event") or "")):
                return
        except Exception:
            pass
        try:
            with self._feed_lock:
                self._feed_seq += 1
                self._feed.append((self._feed_seq, time.time(), event))
        except Exception:
            pass

    def feed_snapshot(self) -> tuple[str, int, list]:
        """(epoch, latest seq, [(seq, time, event), ...]) of the last FEED_LIMIT panel events. Does not drain."""
        with self._feed_lock:
            return self._feed_epoch, self._feed_seq, list(self._feed)

    def _resolved_bridge_url(self) -> str | None:
        raw = self._bridge_url
        if raw is None:
            return None
        try:
            value = raw() if callable(raw) else raw
        except Exception:
            return None
        return str(value) if value else None

    def _hosted_xai_key(self) -> str | None:
        """The key to hand over: the provider key, "" when there is none, None when no source is wired.
        A failed lookup is "" (Eche then has no xAI key and its checker fails closed), never an old key."""
        if self._xai_key is None:
            return None
        try:
            return str(self._xai_key() or "")
        except Exception:
            return ""

    def start(self) -> None:
        if self.running:
            return
        data = user_data_root(self.home)
        pointer = pointer_file(self.home)
        child_may_not_touch(data)
        child_may_not_touch(pointer)
        data.mkdir(parents=True, exist_ok=True)
        if not pointer.is_file():
            pointer.write_text(str(data), encoding="utf-8")
        lock = self._lock_factory(data)
        if not lock.acquire():
            raise RuntimeError("Eche's data folder is already in use.")
        backend = active_backend(self.home)
        python = active_python(self.home)
        if backend is None or python is None:
            lock.release()
            raise RuntimeError("Eche is not installed. Install it from Settings.")
        child_may_not_touch(backend)
        key = secrets.token_hex(32)
        if len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
            lock.release()
            raise RuntimeError("could not make a relay key")
        env = _child_env(data, pointer, self._hosted_xai_key(), bridge_url=self._resolved_bridge_url())
        argv = [str(python), "-u", "-m", "waerhouse_eche_launcher"]
        try:
            proc = self._popen(
                argv,
                cwd=str(backend),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                **hidden_kwargs(),
            )
        except Exception:
            lock.release()
            raise
        proc.stdin.write((key + "\n").encode("ascii"))
        proc.stdin.flush()
        try:
            from waerhouse.proc_children import note_child

            note_child(getattr(proc, "pid", 0), "eche")
        except Exception:
            pass
        job = self._job_factory()
        try:
            job.assign(proc)
        except Exception:
            pass
        self.proc = proc
        self.key = key
        self._lock = lock
        self._job = job
        self._reader = threading.Thread(target=self._read, name="waerhouse-eche", daemon=True)
        self._reader.start()

    def send(self, cmd: str) -> None:
        raw = str(cmd or "")
        if not self.running or self.proc is None or self.proc.stdin is None:
            raise RuntimeError("Eche isn't running.")
        if "\n" in raw or "\r" in raw:
            raise ValueError("bad command")
        text = raw.strip()
        head, _, rest = text.partition(" ")
        if head == "ANNOUNCE":
            if not text.startswith("ANNOUNCE ") or not rest.strip():
                raise ValueError("bad command")
        elif head in _COG_HEADS:
            if rest != rest.strip() or " " in rest or not COG_MODULE.fullmatch(rest):
                raise ValueError("bad command")
        elif head in _COG_LISTS:
            if rest:
                raise ValueError("bad command")
        elif head in {"VOICE_GET", "VOICE_SET", "VOICE_LEAVE"}:
            if not VOICE_COMMAND.fullmatch(text):
                raise ValueError("bad command")
        elif text not in _COMMANDS:
            raise ValueError("bad command")
        voice = head in {"VOICE_GET", "VOICE_SET", "VOICE_LEAVE"}
        if voice:
            from waerhouse.eche.voice_control import timing_log

            timing_log(f"stdin write start {head}")
        write_started = time.monotonic()
        self.proc.stdin.write((text + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        if voice:
            timing_log(f"stdin write done {head} in {time.monotonic() - write_started:.3f}s")

    def stop(self, timeout: float = 10) -> None:
        proc = self.proc
        self.proc = None
        self.key = ""
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    from waerhouse.proc_children import kill_tree

                    kill_tree(getattr(proc, "pid", 0))
                except Exception:
                    pass
        if proc is not None:
            try:
                from waerhouse.proc_children import forget_child

                forget_child(getattr(proc, "pid", 0))
            except Exception:
                pass
        if self._job is not None:
            try:
                self._job.close()
            except Exception:
                pass
            self._job = None
        if self._lock is not None:
            self._lock.release()
            self._lock = None

    def _read(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            event = _parse_event(line)
            if event is not None and str(event.get("event") or "") == "voice_control":
                self._keep_voice_reply(event)
            elif event is not None and _for_panel(event):
                self._queue.put(event)
                self._keep_for_feed(event)
            else:
                self._log(line)

    def _keep_voice_reply(self, event: dict) -> None:
        data = event.get("data")
        if not isinstance(data, dict):
            return
        req = str(data.get("req") or "")
        if not req:
            return
        try:
            from waerhouse.eche.voice_control import timing_log

            timing_log(f"reply received req={req} action={data.get('action') or ''} ok={bool(data.get('ok'))}")
        except Exception:
            pass
        with self._voice_lock:
            self._voice_replies[req] = dict(data)
            while len(self._voice_replies) > VOICE_REPLY_LIMIT:
                self._voice_replies.pop(next(iter(self._voice_replies)))

    def take_voice_reply(self, req: str) -> dict | None:
        """The voice_control reply for one request id, once. None while it has not arrived."""
        with self._voice_lock:
            return self._voice_replies.pop(str(req or ""), None)

    def _log(self, line: str) -> None:
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(redact(line) + "\n")
        except OSError:
            pass


def _parse_event(line: str) -> dict | None:
    try:
        payload = json.loads(line)
    except ValueError:
        return None
    if not isinstance(payload, dict) or "event" not in payload:
        return None
    return payload


def _for_panel(event: dict) -> bool:
    name = str(event.get("event") or "")
    if name in PANEL_EVENTS:
        return True
    if name == "log":
        data = event.get("data")
        channel = ""
        if isinstance(data, dict):
            channel = str(data.get("channel") or "")
        return channel in PANEL_LOG_CHANNELS
    return False
