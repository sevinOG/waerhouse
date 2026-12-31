"""Voice settings for the Eche tab: ask the running Eche over its stdin pipe and wait for its reply.

Eche answers each VOICE_* line with a ``voice_control`` event; EcheProcess keeps those
apart from the panel event queue, so this works the same from the desktop window and
from the phone server.
"""

from __future__ import annotations

import re
import secrets
import threading
import time

ADDRESSING = ("name", "auto", "always")
BARGE_IN = ("addressed_clear", "never", "always")
_GID = re.compile(r"^[0-9]{1,25}$")
_VOICE = re.compile(r"^[a-z]{2}_[a-z0-9]{1,40}$")

NOT_RUNNING = "Eche isn't running. Press Run, then refresh."
NO_REPLY = "Eche didn't answer. Update Eche if its version is older than the voice settings support."


def build_command(action: str, body: dict | None = None) -> str:
    """Validate a request and return the stdin line (without the request id)."""
    body = dict(body or {})
    action = str(action or "").strip().lower()
    if action == "get":
        return "VOICE_GET"
    if action not in {"set", "leave"}:
        raise ValueError("Unknown voice action.")
    gid = str(body.get("guild_id") or "").strip()
    if not _GID.match(gid):
        raise ValueError("Pick a server.")
    if action == "leave":
        return "VOICE_LEAVE " + gid
    fields = []
    voice_id = str(body.get("voice_id") or "-").strip()
    if voice_id != "-" and not _VOICE.match(voice_id):
        raise ValueError("Unknown voice.")
    fields.append(voice_id)
    addressing = str(body.get("addressing") or "-").strip()
    if addressing != "-" and addressing not in ADDRESSING:
        raise ValueError("Addressing must be name, auto or always.")
    fields.append(addressing)
    barge_in = str(body.get("barge_in") or "-").strip()
    if barge_in != "-" and barge_in not in BARGE_IN:
        raise ValueError("Barge-in must be addressed_clear, never or always.")
    fields.append(barge_in)
    if all(f == "-" for f in fields):
        raise ValueError("Nothing to change.")
    return "VOICE_SET " + gid + " " + " ".join(fields)


SEND_TIMEOUT_S = 10.0
REPLY_TIMEOUT_S = 10.0
SEND_STUCK = "Waerhouse could not send the request to Eche within 10 s (its input pipe is not accepting data)."


def timing_log(message: str) -> None:
    """Append one timing line to logs/voice_control.log. Never raises, never logs settings values."""
    try:
        from waerhouse.paths import data_dir

        path = data_dir() / "logs" / "voice_control.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} [{threading.current_thread().name}] {message}\n")
    except Exception:
        pass


def _send_with_timeout(eche, command: str, timeout: float) -> None:
    """Write one stdin line, but never block the caller longer than timeout."""
    outcome: dict = {}

    def write() -> None:
        try:
            eche.send(command)
            outcome["ok"] = True
        except BaseException as exc:  # reported to the caller below
            outcome["error"] = exc

    thread = threading.Thread(target=write, name="waerhouse-voice-send", daemon=True)
    thread.start()
    thread.join(max(0.1, float(timeout)))
    if thread.is_alive():
        raise TimeoutError(SEND_STUCK)
    if "error" in outcome:
        raise outcome["error"]

def request(eche, action: str, body: dict | None = None, *, timeout: float = REPLY_TIMEOUT_S, poll: float = 0.05) -> dict:
    """Send one voice control request to the running Eche and wait for its reply."""
    started = time.monotonic()
    action_name = str(action or "").strip().lower()
    timing_log(f"helper enter action={action_name}")
    line = build_command(action, body)
    if eche is None or not getattr(eche, "running", False):
        timing_log(f"helper exit action={action_name} eche not running")
        return {"ok": False, "running": False, "error": NOT_RUNNING, "guilds": [], "voices": []}
    req = secrets.token_hex(6)
    head, _, rest = line.partition(" ")
    command = head + " " + req + ((" " + rest) if rest else "")
    send_started = time.monotonic()
    try:
        _send_with_timeout(eche, command, SEND_TIMEOUT_S)
    except TimeoutError as exc:
        timing_log(f"helper send stuck req={req} action={action_name} after {time.monotonic() - send_started:.2f}s")
        return {"ok": False, "running": True, "timeout": True, "error": str(exc)}
    except (RuntimeError, ValueError) as exc:
        timing_log(f"helper send failed req={req} action={action_name} {type(exc).__name__}")
        return {"ok": False, "running": bool(getattr(eche, "running", False)), "error": str(exc) or NOT_RUNNING}
    timing_log(f"helper sent req={req} action={action_name} in {time.monotonic() - send_started:.2f}s")
    wait_started = time.monotonic()
    deadline = wait_started + max(0.1, min(float(timeout), REPLY_TIMEOUT_S))
    while time.monotonic() < deadline:
        reply = eche.take_voice_reply(req)
        if reply is not None:
            reply = dict(reply)
            reply["running"] = True
            timing_log(
                f"helper reply req={req} action={action_name} ok={bool(reply.get('ok'))} "
                f"wait={time.monotonic() - wait_started:.2f}s total={time.monotonic() - started:.2f}s"
            )
            return reply
        if not getattr(eche, "running", False):
            timing_log(f"helper req={req} action={action_name} eche stopped while waiting")
            return {"ok": False, "running": False, "error": NOT_RUNNING}
        time.sleep(poll)
    timing_log(f"helper no reply req={req} action={action_name} after {time.monotonic() - wait_started:.2f}s")
    return {"ok": False, "running": True, "timeout": True, "error": NO_REPLY}
