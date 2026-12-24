"""Read-only Eche feed: the same event stream the desktop Eche tab shows, classified the same way.

The desktop Eche tab drains the Eche process queue. This module never touches that queue. It reads a
bounded copy that EcheProcess keeps as events arrive, so the phone feed cannot steal desktop events.
Text only: media markers and links become "[attachment]", long text is cut, secrets are redacted.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

CHIPS = ("chat", "tool", "log", "reasoning", "errors")
MAX_TEXT = 400
MAX_DETAIL = 300


def chip_for(kind: str) -> str:
    """Same mapping as the desktop Eche tab chips (chat, tool, log, reasoning, errors)."""
    if kind in {"chat", "memory_reset", "memory_access"}:
        return "chat"
    if kind == "tool":
        return "tool"
    if kind in {"log", "unifier_update"}:
        return "log"
    if kind == "reasoning":
        return "reasoning"
    if kind in {"error", "fatal"}:
        return "errors"
    return ""


def line_for(kind: str, data) -> str:
    """The desktop feed line for one event (eche_panel._line)."""
    if isinstance(data, dict):
        if kind == "log":
            return str(data.get("message") or data.get("text") or "")
        if kind == "tool":
            parts = [data.get("name") or "", data.get("user") or "", data.get("detail") or ""]
            return " ".join(str(part) for part in parts if str(part).strip())
        if kind in {"reasoning", "unifier_update"}:
            return str(data.get("text") or "")
        text = data.get("text") or data.get("message") or data.get("content") or data.get("summary") or ""
        return str(text or kind)
    return str(data or kind)


_MEDIA_MARK = re.compile(
    r"\[(?:media|image|images|attachment|attachments|video|gif|file)\b[^\]]*\]", re.IGNORECASE
)
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_DATA_URL = re.compile(r"data:[a-z0-9.+-]+/[a-z0-9.+-]+[^\s]*", re.IGNORECASE)
_MEDIA_URL = re.compile(
    r"https?://\S+?\.(?:png|jpe?g|gif|webp|bmp|svg|mp4|webm|mov|mp3|ogg|wav)(?:\?\S*)?", re.IGNORECASE
)
_CDN_URL = re.compile(r"https?://(?:cdn|media)\.discord(?:app)?\.(?:com|net)/\S+", re.IGNORECASE)
_HTML_MEDIA = re.compile(r"<\s*/?\s*(?:img|video|audio|picture|source|iframe|svg|embed|object)\b[^>]*>", re.IGNORECASE)
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _redact(text: str) -> str:
    try:
        from waerhouse.safety.audit import redact

        return redact(text)
    except Exception:
        return ""


def clean_text(text, limit: int = MAX_TEXT, *, keep_lines: bool = False) -> str:
    """Plain text: no media, no control characters, redacted, cut to limit."""
    out = str(text if text is not None else "")
    out = _MD_IMAGE.sub("[attachment]", out)
    out = _HTML_MEDIA.sub("[attachment]", out)
    out = _DATA_URL.sub("[attachment]", out)
    out = _CDN_URL.sub("[attachment]", out)
    out = _MEDIA_URL.sub("[attachment]", out)
    out = _MEDIA_MARK.sub("[attachment]", out)
    out = _CTRL.sub("", out)
    if keep_lines:
        out = "\n".join(" ".join(part.split()) for part in out.splitlines()).strip()
    else:
        out = " ".join(out.split())
    out = _redact(out)
    if len(out) > limit:
        out = out[: max(0, limit - 1)].rstrip() + "…"
    return out


_PREFIX = re.compile(r"^([^:]{1,64}?):\s+(.*)$", re.DOTALL)
_BOT_NAMES = {"bot", "eche"}


def _first(data: dict, *keys) -> str:
    for key in keys:
        value = data.get(key)
        if isinstance(value, dict):
            value = value.get("name")
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _direction(value: str) -> str:
    low = str(value or "").strip().lower()
    if low in {"in", "incoming", "inbound", "received"}:
        return "in"
    if low in {"out", "outgoing", "outbound", "sent", "reply"}:
        return "out"
    return ""


def _iso(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return ""


def entry_for(seq: int, ts, event: dict) -> dict | None:
    """One phone feed entry, or None when the event is not a feed line on the desktop either."""
    if not isinstance(event, dict):
        return None
    kind = str(event.get("event") or "")
    chip = chip_for(kind)
    if not chip:
        return None
    data = event.get("data")
    line = clean_text(line_for(kind, data))
    if not line:
        return None
    row = {
        "seq": int(seq),
        "ts": _iso(ts),
        "kind": kind,
        "chip": chip,
        "line": line,
        "direction": "",
        "server": "",
        "channel": "",
        "author": "",
        "text": line,
    }
    fields = data if isinstance(data, dict) else {}
    if chip == "chat" and kind == "chat":
        text = str(fields.get("text") or "") if fields else str(data or "")
        direction = _direction(_first(fields, "direction"))
        author = _first(fields, "author", "user", "username", "display_name")
        body = text
        match = _PREFIX.match(text.strip())
        if match and not direction:
            name = match.group(1).strip()
            if name.lower() in _BOT_NAMES:
                direction, author, body = "out", "Eche", match.group(2)
            elif "\n" not in name:
                direction, author, body = "in", author or name, match.group(2)
        elif match and direction == "out" and match.group(1).strip().lower() in _BOT_NAMES:
            body = match.group(2)
        elif match and direction == "in" and not author:
            author, body = match.group(1).strip(), match.group(2)
        if direction == "out" and not author:
            author = "Eche"
        row.update(
            direction=direction,
            author=clean_text(author, 64),
            text=clean_text(body) or line,
            server=clean_text(_first(fields, "guild_name", "server", "server_name", "guild"), 80),
            channel=clean_text(_first(fields, "channel_name", "channel"), 80),
        )
        if not row["server"] and str(fields.get("scope") or "").lower() == "dm":
            row["server"] = "Direct message"
    elif chip == "chat":
        row["direction"] = ""
    elif chip == "tool":
        detail = str(fields.get("detail") or "")
        args, _, result = detail.partition("\n\n")
        if args.lower().startswith("arguments:"):
            args = args[len("arguments:"):].strip()
        else:
            args, result = "", detail
        row.update(
            tool=clean_text(fields.get("name") or "", 80),
            user=clean_text(fields.get("user") or "", 64),
            args=clean_text(args, MAX_DETAIL),
            result=clean_text(result, MAX_DETAIL),
            server=clean_text(_first(fields, "guild_name", "server", "server_name"), 80),
            channel=clean_text(_first(fields, "channel_name"), 80),
        )
    if fields:
        count = fields.get("attachments")
        if isinstance(count, list):
            count = len(count)
        try:
            count = int(count or 0)
        except (TypeError, ValueError):
            count = 0
        if count > 0 and "[attachment]" not in row["text"]:
            row["text"] = (row["text"] + " [attachment]").strip()
    return row


def parse_kinds(raw: str | None) -> set[str] | None:
    """None means the default (chat and tool). Unknown names are ignored."""
    if raw is None or not str(raw).strip():
        return {"chat", "tool"}
    wanted = {part.strip().lower() for part in str(raw).split(",") if part.strip()}
    if "all" in wanted:
        return set(CHIPS)
    if "error" in wanted:
        wanted.add("errors")
    return wanted & set(CHIPS)
