"""Voice settings for the Eche tab: ask the running Eche over its stdin pipe and wait for its reply.

Eche answers each VOICE_* line with a ``voice_control`` event; EcheProcess keeps those
apart from the panel event queue, so this works the same from the desktop window and
from the phone server.
"""

from __future__ import annotations

import re
import secrets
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


def request(eche, action: str, body: dict | None = None, *, timeout: float = 8.0, poll: float = 0.05) -> dict:
    """Send one voice control request to the running Eche and wait for its reply."""
    line = build_command(action, body)
    if eche is None or not getattr(eche, "running", False):
        return {"ok": False, "running": False, "error": NOT_RUNNING, "guilds": [], "voices": []}
    req = secrets.token_hex(6)
    head, _, rest = line.partition(" ")
    command = head + " " + req + ((" " + rest) if rest else "")
    try:
        eche.send(command)
    except (RuntimeError, ValueError) as exc:
        return {"ok": False, "running": bool(getattr(eche, "running", False)), "error": str(exc) or NOT_RUNNING}
    deadline = time.monotonic() + max(0.1, float(timeout))
    while time.monotonic() < deadline:
        reply = eche.take_voice_reply(req)
        if reply is not None:
            reply = dict(reply)
            reply["running"] = True
            return reply
        if not getattr(eche, "running", False):
            return {"ok": False, "running": False, "error": NOT_RUNNING}
        time.sleep(poll)
    return {"ok": False, "running": True, "timeout": True, "error": NO_REPLY}
