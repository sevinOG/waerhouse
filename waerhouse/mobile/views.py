"""Shape Waerhouse rooms, agents and messages into the mobile API."""

from __future__ import annotations

import re

import json
from pathlib import Path

# Rows written before this feature have no timestamp. The field stays a fixed
# ISO-8601 value so a client can sort without inventing a new one on each read.
LEGACY_TS = "1970-01-01T00:00:00Z"


def iso_ts(row: dict | None) -> str:
    raw = str((row or {}).get("ts") or (row or {}).get("created_at") or "").strip()
    return raw or LEGACY_TS


def _avatar_file(home: Path, agent_id: str) -> Path | None:
    text = str(agent_id or "")
    if not text or any(part in text for part in ("/", "\\", "..")):
        return None
    path = Path(home) / "avatars" / f"{text}.png"
    return path if path.is_file() else None


def _attachment(home: Path, media_id: str) -> dict | None:
    text = str(media_id or "").strip()
    if not text or any(part in text for part in ("/", "\\", "..")):
        return None
    blob = Path(home) / "media" / text
    if not blob.is_file():
        return None
    mime = "application/octet-stream"
    name = text
    meta = Path(home) / "media" / f"{text}.json"
    try:
        parsed = json.loads(meta.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            mime = str(parsed.get("mime") or mime)
            name = str(parsed.get("name") or name)
    except (OSError, ValueError):
        pass
    kind = "image" if mime.startswith("image/") else "file"
    return {"kind": kind, "url": f"/api/v1/media/{text}", "name": name}


def message_view(home: Path, row: dict, *, status: str = "done") -> dict:
    role = str(row.get("role") or "")
    if role == "user":
        author = {"kind": "user", "id": "user", "name": str(row.get("speaker_name") or "You")}
    elif role == "agent":
        author = {
            "kind": "agent",
            "id": str(row.get("speaker_id") or ""),
            "name": str(row.get("speaker_name") or "Agent"),
        }
    else:
        author = {
            "kind": "system",
            "id": str(row.get("speaker_id") or "system"),
            "name": str(row.get("speaker_name") or "Waerhouse"),
        }
    if str(row.get("kind") or "") == "error":
        status = "error"
    attachments = []
    if not row.get("media_deleted"):
        item = _attachment(home, str(row.get("media_id") or ""))
        if item is not None:
            attachments.append(item)
    view = {
        "id": str(row.get("id") or ""),
        "chat_id": str(row.get("room_id") or ""),
        "author": author,
        "text": str(row.get("text") or ""),
        "ts": iso_ts(row),
        "status": status if status in {"done", "streaming", "error"} else "done",
        "attachments": attachments,
    }
    tools = tools_ref(row)
    if tools is not None:
        view["tools"] = tools
    return view


_USED_TOOLS = re.compile(r"^used (\d+) tools?$")


def tools_ref(row: dict) -> dict | None:
    """For a 'used N tools' line: which run's tool calls it stands for."""
    if str(row.get("role") or "") != "system" or str(row.get("kind") or "") != "tool":
        return None
    match = _USED_TOOLS.match(str(row.get("text") or "").strip())
    run_id = str(row.get("run_id") or "")
    if not match or not run_id:
        return None
    return {"run_id": run_id, "count": int(match.group(1)), "agent_id": str(row.get("speaker_id") or "")}


def streaming_message(slot: dict, message_id: str) -> dict:
    return {
        "id": message_id,
        "chat_id": str(slot.get("chat_id") or ""),
        "author": {
            "kind": "agent",
            "id": str(slot.get("agent_id") or ""),
            "name": str(slot.get("agent_name") or "Agent"),
        },
        "text": "",
        "ts": str(slot.get("ts") or LEGACY_TS),
        "status": "streaming",
        "attachments": [],
    }


def unread_count(message_ids: list[str], seen_id: str) -> int:
    """How many messages follow the one this phone has already read.

    Pairing plants a cursor on each chat that already exists, so old history is not a
    badge. A chat with no cursor (one created later) counts every message it has.
    """
    if not message_ids:
        return 0
    if not seen_id or seen_id not in message_ids:
        return 0 if seen_id else len(message_ids)
    return len(message_ids) - message_ids.index(seen_id) - 1


def chat_view(store, room: dict, *, seen_id: str = "") -> dict:
    room_id = str(room.get("id") or "")
    try:
        rows = store.list_messages(room_id, limit=200)
    except Exception:
        rows = []
    last = rows[-1] if rows else None
    ids = [str(row.get("id") or "") for row in rows]
    kind = "dm" if str(room.get("kind") or "") == "dm" else "room"
    last_view = None
    if last is not None:
        view = message_view(store.home, last)
        text = view["text"]
        if not text and view["attachments"]:
            first = view["attachments"][0]
            text = "Image" if first.get("kind") == "image" else str(first.get("name") or "File")
        last_view = {
            "id": view["id"],
            "chat_id": view["chat_id"],
            "author": view["author"],
            "text": text,
            "ts": view["ts"],
        }
    from waerhouse.host.records import room_is_deletable

    return {
        "id": room_id,
        "kind": kind,
        "title": str(room.get("name") or "Chat"),
        "agent_ids": [str(item) for item in (room.get("member_ids") or [])],
        "last_message": last_view,
        "updated_at": iso_ts(last) if last is not None else "",
        "unread": unread_count(ids, seen_id),
        "deletable": room_is_deletable(store, room),
    }


def agent_view(home: Path, row: dict, status: str) -> dict:
    agent_id = str(row.get("id") or "")
    enabled = row.get("enabled", True) is not False
    if not enabled:
        shown = "offline"
    elif status in {"thinking", "idle", "offline"}:
        shown = status
    else:
        shown = "idle"
    avatar = f"/api/v1/media/avatar/{agent_id}" if _avatar_file(home, agent_id) else None
    return {
        "id": agent_id,
        "name": str(row.get("name") or "Agent"),
        "avatar_url": avatar,
        "model": str(row.get("model") or ""),
        "status": shown,
    }


def activity_status(state: str) -> str:
    if str(state or "") in {"thinking", "gpu_running", "gpu_wait", "typing"}:
        return "thinking"
    return "idle"
