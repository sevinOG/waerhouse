"""Dev mock of the Waerhouse Mobile API v1.

Stdlib only. Fake agents, chats, and streamed replies. No model calls and no secrets.
The demo pairing code is reusable so the phone client can be opened without the desktop app.
Tokens stay in memory and are not written to the log.

  python3 mobile_web/dev/mock_server.py
  python3 mobile_web/dev/mock_server.py --self-test
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import os
import re
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
VERSION = "mock-1"
LOCK = threading.RLock()
FAILS = {}
DEVICES = {}
DEDUPE = {}
ACTIVE = {}
HUBS = set()

CFG = {
    "code": "123456",
    "chunk_ms": 60,
}


def iso(moment):
    moment = moment.astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def new_id():
    return "m_" + uuid.uuid4().hex[:16]


def png(width, height, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib_crc(tag + data))

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * stride : (y + 1) * stride])
    import zlib

    compressed = zlib.compress(bytes(raw), 9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")


def zlib_crc(data):
    import zlib

    return zlib.crc32(data) & 0xFFFFFFFF


def make_still():
    width, height = 320, 180
    pixels = bytearray(width * height * 4)
    for y in range(height):
        for x in range(width):
            if 18 <= x < width - 18 and 16 <= y < height - 16:
                color = (28, 31, 46)
            else:
                color = (15, 17, 23)
            if 18 <= x < width - 18 and abs(y - 112) <= 1:
                color = (196, 138, 42)
            if (x - 236) ** 2 + (y - 54) ** 2 <= 16 ** 2:
                color = (124, 109, 242)
            i = (y * width + x) * 4
            pixels[i : i + 4] = bytes((*color, 255))
    return png(width, height, pixels)


STILL = make_still()

YOU = {"kind": "user", "id": "user", "name": "You"}
SYSTEM = {"kind": "system", "id": "system", "name": "Waerhouse"}


def agent_author(agent):
    return {"kind": "agent", "id": agent["id"], "name": agent["name"]}


AGENTS = {
    "ada": {"id": "ada", "name": "Ada Voss", "avatar_url": None, "model": "xai", "status": "idle"},
    "beck": {"id": "beck", "name": "Beck Ito", "avatar_url": None, "model": "local", "status": "thinking"},
    "nia": {"id": "nia", "name": "Nia Cole", "avatar_url": None, "model": "ollama", "status": "offline"},
}


def stamp(items, end):
    begin = end - timedelta(minutes=len(items))
    for index, item in enumerate(items):
        item["ts"] = iso(begin + timedelta(minutes=index))
    return items


def message(chat_id, author, text, moment, attachments=None, status="done"):
    return {
        "id": new_id(),
        "chat_id": chat_id,
        "author": copy.deepcopy(author),
        "text": text,
        "ts": iso(moment),
        "status": status,
        "attachments": attachments or [],
    }


def last_of(item):
    return {
        "id": item["id"],
        "author": copy.deepcopy(item["author"]),
        "text": item["text"],
        "ts": item["ts"],
    }


def seed():
    now = datetime.now(timezone.utc)
    ada_notes = []
    for number in range(1, 76):
        if number % 2:
            text = f"Note {number}. The pass is flat."
        else:
            text = f"Note {number}. A little more violet."
        author = YOU if number % 2 else agent_author(AGENTS["ada"])
        ada_notes.append(message("dm-ada", author, text, now))
    # Tool-viewer demo: the Dec 21 Main chat with SUPER MUSE (mock data).
    muse = {"kind": "system", "id": "muse", "name": "SUPER MUSE"}
    used48 = message("dm-ada", muse, "used 48 tools", now)
    used48["tools"] = {"run_id": "run-a", "count": 48, "agent_id": "muse"}
    used62 = message("dm-ada", muse, "used 62 tools", now)
    used62["tools"] = {"run_id": "run-b", "count": 62, "agent_id": "muse"}
    ada_tail = [
        message("dm-ada", YOU, "Could you try and figure out why the chat pane in the eche tab doesnt display anything in the apk", now),
        message("dm-ada", SYSTEM, "Earlier messages were summarized to fit the model's context.", now),
        used48,
        message("dm-ada", agent_author(AGENTS["ada"]), "Investigating the Eche chat pane in the APK - tracing how the web UI serves that tab and what the phone client loads.", now),
        message("dm-ada", YOU, "What did you find?", now),
        message("dm-ada", SYSTEM, "Earlier messages were summarized to fit the model's context.", now),
        message("dm-ada", agent_author(AGENTS["ada"]), "You asked what I found on the Eche chat pane - let me pull the actual trace from the Waerhouse checkout.", now),
        used62,
    ]
    ada_tail_unused = [
        message("dm-ada", YOU, "The night render is in.", now),
        message(
            "dm-ada",
            agent_author(AGENTS["ada"]),
            "**Night render**\n\n- slate background\n- violet accent\n- crop locked\n\n`frame 48`\n",
            now,
        ),
        message(
            "dm-ada",
            agent_author(AGENTS["ada"]),
            "Cropped still from last night.",
            now,
            attachments=[{"kind": "image", "url": "/api/v1/media/still.png", "name": "still.png"}],
        ),
        message("dm-ada", YOU, "Use this one.", now),
        message("dm-ada", agent_author(AGENTS["ada"]), "Holding the slate and the violet.", now),
    ]
    stamp(ada_notes + ada_tail, now - timedelta(minutes=4))
    night = [
        message("room-night", SYSTEM, "Beck joined Night shift.", now),
        message("room-night", agent_author(AGENTS["ada"]), "Queue the night exterior.", now),
        message("room-night", agent_author(AGENTS["beck"]), "The grade is too warm. I'm pulling it down.", now),
        message(
            "room-night",
            agent_author(AGENTS["ada"]),
            "**Night exterior checklist**\n\n- slate background\n- *violet* accent\n- crop locked\n\nUse `frame 48` for the still.\n\n```\nrender --scene night --frames 48\n```",
            now,
        ),
    ]
    stamp(night, now - timedelta(seconds=20))
    beck = [
        message("dm-beck", agent_author(AGENTS["beck"]), "Checking the local weights.", now - timedelta(minutes=20)),
    ]
    desk = [
        message("room-desk", agent_author(AGENTS["ada"]), "Filed under night exteriors.", now - timedelta(days=1, minutes=5)),
    ]
    nia = [
        message("dm-nia", agent_author(AGENTS["nia"]), "I'm away from the bench.", now - timedelta(days=3)),
    ]
    chats = [
        chat("dm-ada", "dm", "Ada Voss", ["ada"], ada_notes + ada_tail, 2),
        chat("room-night", "room", "Night shift", ["ada", "beck"], night, 3),
        chat("dm-beck", "dm", "Beck Ito", ["beck"], beck, 1),
        chat("room-desk", "room", "Reference desk", ["ada", "beck", "nia"], desk, 0),
        chat("dm-nia", "dm", "Nia Cole", ["nia"], nia, 0),
    ]
    messages = {}
    for item in chats:
        messages[item["id"]] = item.pop("_messages")
    return {item["id"]: item for item in chats}, messages


def chat(chat_id, kind, title, agent_ids, messages, unread):
    last = messages[-1]
    return {
        "id": chat_id,
        "kind": kind,
        "title": title,
        "agent_ids": agent_ids,
        "last_message": last_of(last),
        "updated_at": last["ts"],
        "unread": unread,
        "_messages": messages,
    }


CHATS, MESSAGES = seed()


def chat_payload(item):
    return {
        "id": item["id"],
        "kind": item["kind"],
        "title": item["title"],
        "agent_ids": list(item["agent_ids"]),
        "last_message": copy.deepcopy(item["last_message"]) if item["last_message"] else None,
        "updated_at": item["updated_at"],
        "unread": item["unread"],
        "deletable": True,
    }


def _public_row(row):
    """The phone never sees a key, a hint, or a token. unique_key stays a boolean."""
    hidden = {"api_key", "key", "token", "secret", "password", "unique_key_hint", "key_hint", "authorization"}
    out = {}
    for key, value in row.items():
        low = str(key).lower()
        if low in hidden or low.endswith("_hint") or "secret" in low or "password" in low or low.endswith("_token"):
            continue
        if low.endswith("_key") and low != "unique_key":
            continue
        out[key] = copy.deepcopy(value)
    return out


def agent_summary(agent):
    return {
        "id": agent["id"],
        "name": agent["name"],
        "avatar_url": agent.get("avatar_url"),
        "model": agent.get("model") or "",
        "status": agent.get("status") or "idle",
    }


def agent_rows():
    order = [key for key in ("ada", "beck", "nia") if key in AGENTS]
    order.extend(key for key in list(AGENTS) if key not in order)
    return [agent_summary(AGENTS[key]) for key in order]


_TOOLS = [
    ("tool_search", "Web search"),
    ("tool_fetch", "Web fetch"),
    ("tool_files", "Workspace files"),
    ("tool_shell", "Shell (asks every time)"),
    ("tool_media", "Make images and video"),
    ("tool_audio", "Audio tools (sound for a video, music, spoken lines, lip sync)"),
    ("auto_approve_tools", "Auto-approve tools"),
    ("tool_swarm", "Process swarm"),
    ("swarm_shell", "Swarm workers may use a sandboxed shell"),
    ("swarm_worker", "Swarm worker"),
]


def _blank_editor():
    row = {
        "personality": "",
        "provider_id": "",
        "temperature": 0.7,
        "max_tokens": 1024,
        "reply_mode": "auto",
        "enabled": True,
        "avatar_color": "#7c6df2",
        "unique_key": False,
        "bridge_bot": "",
        "toolsets_v": 1,
        "media_backends": [{"id": "local", "enabled": True}],
    }
    for key, _label in _TOOLS:
        row[key] = False
    return row


EDITOR = {key: _blank_editor() for key in AGENTS}
EDITOR["ada"]["personality"] = "Be clear and practical."
EDITOR["ada"]["provider_id"] = "xai"
EDITOR["ada"]["tool_search"] = True
# Planted so a response that forgets to strip secrets fails the self-test. Never returned.
EDITOR["ada"]["api_key"] = "should-not-leak"
EDITOR["ada"]["unique_key_hint"] = "should-not-leak"


def editor_catalog():
    return {
        "media_allowed": True,
        "presets": [{"id": "Helpful", "text": "You are a helpful teammate in a group chat. Be clear, warm, and practical."}],
        "reply_modes": [
            {"id": "always", "label": "Always"},
            {"id": "mention", "label": "When @mentioned"},
            {"id": "auto", "label": "Auto"},
        ],
        "colors": ["#7c6df2", "#3d9a78", "#c48a2a", "#c45b5b"],
        "providers": [{"id": "xai", "name": "xAI", "kind": "xai", "key_set": True}],
        "bots": [{"id": "desk", "name": "Desk", "key_set": True}],
        "tools": [{"id": key, "label": label} for key, label in _TOOLS],
        "backends": [{"id": "local", "label": "Local (built-in SDXL / Wan)"}],
    }


def editor_view(agent_id):
    agent = AGENTS.get(agent_id)
    if agent is None:
        return None
    detail = _blank_editor()
    detail.update(EDITOR.get(agent_id) or {})
    detail.update(agent_summary(agent))
    return _public_row(detail)


# Fake Eche for the phone Eche screen: status, Run / Stop, and a read-only live feed.
ECHE = {"running": True}
ECHE_MODEL_STATE = {
    "slot": "llamacpp",
    "slot_label": "llama.cpp",
    "current": "qwen2.5-27b-instruct-q4_k_m.gguf",
    "models": [
        "qwen2.5-27b-instruct-q4_k_m.gguf",
        "llama-3.3-70b-instruct-q4_k_m.gguf",
        "mistral-small-24b-q5_k_m.gguf",
        "gemma-3-12b-it-q8_0.gguf",
    ],
}
PROVIDER_MODELS = {
    "p_xai": ["grok-4", "grok-3-mini", "grok-3"],
    "p_local": ["qwen2.5-27b-instruct-q4_k_m.gguf", "llama-3.3-70b-instruct-q4_k_m.gguf", "mistral-small-24b-q5_k_m.gguf"],
    "p_bridge": ["grok-bot"],
}
AI_PICKER_STATE = {
    "enabled": True,
    "provider": "waerhouse:Scout",
    "model": "grok-4",
    "updated_ts": "2026-12-24T17:30:00",
}
AI_PICKER_MODELS = {
    "grokbot": ["grok-bot", "Trading Boss"],
    "waerhouse:Scout": ["grok-4", "grok-3-mini", "grok-3"],
    "waerhouse:Hero": ["qwen2.5-27b-instruct-q4_k_m.gguf", "mistral-small-24b-q5_k_m.gguf"],
}

ECHE_FEED: list = []
ECHE_FEED_SEQ = 0
_ECHE_SCRIPT = [
    ("chat", {"text": "Joey: hey eche, are you in the snow lodge server tonight?"}),
    ("chat", {"text": "Bot: Yep, I'm here. Want me to check the forecast?"}),
    ("tool", {"name": "web_search", "user": "joey", "detail": "arguments: {\"query\": \"snow forecast tonight\"}\n\n3 results, light snow after 9 PM"}),
    ("chat", {"text": "Bot: Light snow is coming after 9 PM. [media: 1 image]"}),
    ("chat", {"text": "Mika: nice, I'll bring the sleds"}),
    ("log", {"message": "Replied to Mika", "channel": "chat"}),
    ("tool", {"name": "reminder", "user": "mika", "detail": "arguments: {\"when\": \"21:00\", \"text\": \"sleds\"}\n\nReminder set"}),
    ("chat", {"text": "Bot: Reminder set for 9 PM, Mika."}),
    ("error", {"text": "Example error line (mock)"}),
]


def _eche_feed_add(kind, data):
    global ECHE_FEED_SEQ
    ECHE_FEED_SEQ += 1
    ECHE_FEED.append((ECHE_FEED_SEQ, time.time(), {"event": kind, "data": data}))
    del ECHE_FEED[:-500]


def eche_feed_payload(query):
    """Same shape as GET /api/v1/eche/feed on the real phone server. Uses the real classifier when importable."""
    try:
        sys.path.insert(0, str(ROOT.parent))
        from waerhouse.eche import feed as feedlib
    except Exception:
        feedlib = None
    with LOCK:
        if not ECHE_FEED:
            for kind, data in _ECHE_SCRIPT:
                _eche_feed_add(kind, data)
        elif ECHE["running"] and len(ECHE_FEED) < 60 and int(time.time()) % 6 < 2:
            kind, data = _ECHE_SCRIPT[ECHE_FEED_SEQ % 5]
            _eche_feed_add(kind, data)
        rows = list(ECHE_FEED)
        latest = ECHE_FEED_SEQ
    raw_kinds = (query.get("kinds") or [None])[0]
    if feedlib is not None:
        wanted = feedlib.parse_kinds(raw_kinds)
    elif raw_kinds:
        wanted = {k.strip() for k in raw_kinds.split(",")} & {"chat", "tool", "log", "reasoning", "errors"}
    else:
        wanted = {"chat", "tool"}
    since = (query.get("since") or [""])[0]
    since_seq, reset = 0, False
    if since:
        head, _, tail = since.rpartition(":")
        try:
            since_seq = int(tail)
        except ValueError:
            since_seq = 0
        if head != "mock" or since_seq > latest:
            reset, since_seq = True, 0
    entries = []
    for seq, ts, event in rows:
        if seq <= since_seq and not reset:
            continue
        if feedlib is not None:
            row = feedlib.entry_for(seq, ts, event)
        else:
            row = {"seq": seq, "kind": event["event"], "chip": event["event"], "text": str(event["data"].get("text") or event["data"].get("message") or ""), "line": ""}
        if row is not None and row["chip"] in wanted:
            entries.append(row)
    return {"cursor": f"mock:{latest}", "reset": reset, "entries": entries, "kinds": sorted(wanted),
            "running": bool(ECHE["running"]), "limit": 500}


def eche_status_payload():
    running = bool(ECHE["running"])
    return {"state": "running" if running else "stopped", "running": running, "installed": True,
            "commit": "4e1d580ccd31", "detail": "Eche is running." if running else "Eche is stopped.",
            "can_run": not running, "can_stop": running}


# Phone Eche versions (same shape as GET /api/v1/eche/versions on the real phone server).
VER_ROWS = [
    {"commit": "9c2e41a7d0b35f18", "short": "9c2e41a7d0b3", "date": "2026-12-22T18:10:00Z", "subject": "Feed keeps chat lines during status polls", "tags": [], "source": "main"},
    {"commit": "4e1d580ccd31aa02", "short": "4e1d580ccd31", "date": "2026-12-20T15:02:00Z", "subject": "One clean xAI key", "tags": ["v2.2.0"], "source": "main"},
    {"commit": "b71f03c9e2a64d55", "short": "b71f03c9e2a6", "date": "2026-12-17T09:40:00Z", "subject": "Don't hard-trim Discord context", "tags": [], "source": "main"},
    {"commit": "2a88d4f10c7e93b1", "short": "2a88d4f10c7e", "date": "2026-12-12T20:15:00Z", "subject": "Older build missing safety layers", "tags": [], "source": "main"},
    {"commit": "77c0e5b2d9a1384f", "short": "77c0e5b2d9a1", "date": "2026-12-08T11:30:00Z", "subject": "Startup log cleanup", "tags": ["v2.1.0"], "source": "tag"},
]
VER = {"current": "4e1d580ccd31", "previous": "b71f03c9e2a6", "job": {"phase": "idle"}}


def eche_versions_payload():
    cur, prev = VER["current"], VER["previous"]
    rows = []
    for base in VER_ROWS:
        row = dict(base)
        row["current"] = row["short"] == cur
        row["previous"] = row["short"] == prev and row["short"] != cur
        row["installed"] = row["short"] in (cur, prev)
        row["version"] = "2.2.0"
        row["blocked"] = "missing safety files" if row["short"].startswith("2a88") else ""
        rows.append(row)
    by = {r["short"]: r for r in rows}

    def info(short):
        r = by.get(short)
        return {k: r[k] for k in ("short", "commit", "version", "date", "subject")} if r else None

    previous = info(prev) if prev and prev != cur else None
    if previous is not None:
        previous["blocked"] = ""
    return {"current": info(cur), "previous": previous, "versions": rows,
            "latest": VER_ROWS[0]["commit"], "error": "", "job": dict(VER["job"])}


class Client:
    def __init__(self, sock):
        self.sock = sock
        self.lock = threading.Lock()
        self.authed = False
        self.filter = None
        self.closed = threading.Event()

    def send_json(self, payload):
        data = json.dumps(payload, separators=(",", ":")).encode()
        self.send_raw(1, data)

    def send_raw(self, opcode, payload):
        with self.lock:
            if self.closed.is_set():
                raise ConnectionError("closed")
            send_frame(self.sock, opcode, payload)

    def close(self):
        self.closed.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def publish(event, chat_id=None):
    dead = []
    with LOCK:
        clients = list(HUBS)
    for client in clients:
        if not client.authed:
            continue
        if client.filter is not None and chat_id is not None and chat_id not in client.filter:
            continue
        try:
            client.send_json(event)
        except Exception:
            dead.append(client)
    for client in dead:
        with LOCK:
            HUBS.discard(client)
        client.close()


def set_status(agent_id, status):
    with LOCK:
        AGENTS[agent_id]["status"] = status
    publish({"type": "agent.status", "agent_id": agent_id, "status": status})


def chunks_of(text, size=12):
    out = []
    buf = []
    for char in text:
        buf.append(char)
        if len(buf) >= size and char in " \n":
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return out or [text]


def reply_for(agent, user_text):
    snippet = " ".join(user_text.split())
    if len(snippet) > 160:
        snippet = snippet[:157] + "..."
    return (
        f"Got it.\n\n**{agent['name']}** logged this on the phone:\n\n"
        f"> {snippet}\n\n"
        "- slate background stays\n"
        "- violet accent stays\n"
        "- crop is locked\n\n"
        "Logged on the phone.\n"
    )


def stream_reply(chat_id, user_text, cancel):
    with LOCK:
        chat = CHATS[chat_id]
        agent = None
        for agent_id in chat["agent_ids"]:
            if AGENTS[agent_id]["status"] != "offline":
                agent = AGENTS[agent_id]
                break
    if agent is None:
        offline_name = AGENTS[chat["agent_ids"][0]]["name"] if chat["agent_ids"] else "Agent"
        with LOCK:
            item = message(chat_id, SYSTEM, f"{offline_name} is offline.", datetime.now(timezone.utc))
            MESSAGES[chat_id].append(item)
            CHATS[chat_id]["last_message"] = last_of(item)
            CHATS[chat_id]["updated_at"] = item["ts"]
            CHATS[chat_id]["unread"] += 1
            created = copy.deepcopy(item)
            updated = chat_payload(CHATS[chat_id])
        publish({"type": "message.created", "message": created}, chat_id)
        publish({"type": "chat.updated", "chat": updated}, chat_id)
        return

    full = reply_for(agent, user_text)
    with LOCK:
        item = message(chat_id, agent_author(agent), "", datetime.now(timezone.utc), status="streaming")
        MESSAGES[chat_id].append(item)
        created = copy.deepcopy(item)
        agent_id = agent["id"]
    set_status(agent_id, "thinking")
    publish({"type": "message.created", "message": created}, chat_id)
    parts = []
    stopped = False
    for chunk in chunks_of(full):
        if cancel.wait(CFG["chunk_ms"] / 1000):
            stopped = True
            break
        parts.append(chunk)
        with LOCK:
            item["text"] = "".join(parts)
        publish(
            {"type": "message.delta", "chat_id": chat_id, "message_id": item["id"], "delta": chunk},
            chat_id,
        )
    final = "".join(parts) if stopped else full
    with LOCK:
        item["text"] = final
        item["status"] = "done"
        item["ts"] = iso(datetime.now(timezone.utc))
        CHATS[chat_id]["last_message"] = last_of(item)
        CHATS[chat_id]["updated_at"] = item["ts"]
        CHATS[chat_id]["unread"] += 1
        done = copy.deepcopy(item)
        updated = chat_payload(CHATS[chat_id])
        current = ACTIVE.get(chat_id) is cancel
        if current:
            ACTIVE.pop(chat_id, None)
    publish({"type": "message.done", "chat_id": chat_id, "message_id": item["id"], "message": done}, chat_id)
    publish({"type": "chat.updated", "chat": updated}, chat_id)
    if current:
        set_status(agent_id, "idle")


def begin_stream(chat_id, user_text):
    with LOCK:
        previous = ACTIVE.get(chat_id)
        cancel = threading.Event()
        ACTIVE[chat_id] = cancel
    if previous:
        previous.set()
    threading.Thread(target=stream_reply, args=(chat_id, user_text, cancel), daemon=True).start()


def page_messages(chat_id, before, limit):
    with LOCK:
        items = MESSAGES.get(chat_id)
        if items is None:
            return None
        if before:
            index = next((i for i, item in enumerate(items) if item["id"] == before), None)
            if index is None:
                return "missing"
            window = items[:index]
        else:
            window = items
        page = window[-limit:]
        return {"messages": copy.deepcopy(page), "has_more": len(window) > limit}


def post_message(chat_id, text, client_id):
    with LOCK:
        if chat_id not in CHATS:
            return None
        seen = DEDUPE.get(client_id)
        if seen and seen[1] == chat_id:
            return {"message_id": seen[0], "client_id": client_id}
        item = message(chat_id, YOU, text, datetime.now(timezone.utc))
        MESSAGES[chat_id].append(item)
        CHATS[chat_id]["last_message"] = last_of(item)
        CHATS[chat_id]["updated_at"] = item["ts"]
        DEDUPE[client_id] = (item["id"], chat_id)
        created = copy.deepcopy(item)
        updated = chat_payload(CHATS[chat_id])
        ack = {"message_id": item["id"], "client_id": client_id}
    publish({"type": "message.created", "message": created}, chat_id)
    publish({"type": "chat.updated", "chat": updated}, chat_id)
    begin_stream(chat_id, text)
    return ack


def stop_chat(chat_id):
    with LOCK:
        if chat_id not in CHATS:
            return False
        cancel = ACTIVE.get(chat_id)
    if cancel:
        cancel.set()
    return True


def recvall(sock, count):
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def read_frame(sock):
    first, second = recvall(sock, 2)
    opcode = first & 0x0F
    masked = (second & 0x80) != 0
    length = second & 0x7F
    if length == 126:
        length = struct.unpack(">H", recvall(sock, 2))[0]
    elif length == 127:
        length = struct.unpack(">Q", recvall(sock, 8))[0]
    if length > 1_000_000:
        raise ValueError("frame too big")
    mask = recvall(sock, 4) if masked else b""
    payload = recvall(sock, length) if length else b""
    if masked:
        payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return (first & 0x80) != 0, opcode, payload


def send_frame(sock, opcode, payload, mask=False):
    first = 0x80 | (opcode & 0x0F)
    length = len(payload)
    mask_bit = 0x80 if mask else 0
    if length < 126:
        header = bytes([first, mask_bit | length])
    elif length < 65536:
        header = bytes([first, mask_bit | 126]) + struct.pack(">H", length)
    else:
        header = bytes([first, mask_bit | 127]) + struct.pack(">Q", length)
    if mask:
        key = os.urandom(4)
        payload = bytes(byte ^ key[index % 4] for index, byte in enumerate(payload))
        header += key
    sock.sendall(header + payload)


def send_close(sock, code, reason):
    payload = struct.pack(">H", code) + reason.encode()[:100]
    try:
        send_frame(sock, 8, payload)
    except OSError:
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    rbufsize = 0

    def log_message(self, fmt, *args):
        status = args[1] if len(args) > 1 else ""
        path = self.path.split("?", 1)[0]
        sys.stderr.write(f"{self.command} {path} {status}\n")

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionError, BrokenPipeError, TimeoutError, OSError):
            self.close_connection = True

    def _cors(self):
        origin = self.headers.get("Origin")
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, code, payload, cache="no-store"):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length < 0 or length > 1_000_000:
            raise ValueError("body")
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        data = json.loads(raw.decode())
        if not isinstance(data, dict):
            raise ValueError("object")
        return data

    def _device(self):
        header = self.headers.get("Authorization", "")
        token = header[7:].strip() if header.startswith("Bearer ") else ""
        device = DEVICES.get(token) if token else None
        if not device:
            self._json(401, {"error": "unauthorized", "detail": "Missing or unknown token"})
            return None
        return device

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        self.close_connection = True

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path)
        query = urllib.parse.parse_qs(parsed.query)
        if path == "/api/v1/stream":
            self._stream(query)
            return
        if path == "/api/v1/health":
            self._json(200, {"ok": True, "version": VERSION})
            return
        if path.startswith("/api/"):
            self._api_get(path, query)
            return
        self._static(path)

    def do_POST(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        try:
            body = self._read_json()
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "bad_request", "detail": "Expected a JSON object"})
            return
        if path == "/api/v1/pair":
            self._pair(body)
            return
        if path in ("/api/v1/eche/run", "/api/v1/eche/stop"):
            if not self._device():
                return
            if not isinstance(body, dict) or body.get("confirm") is not True:
                self._json(400, {"error": "confirm_required", "detail": "Confirm the action first."})
                return
            ECHE["running"] = path.endswith("/run")
            self._json(200, eche_status_payload())
            return
        if path in ("/api/v1/eche/versions/switch", "/api/v1/eche/versions/previous"):
            if not self._device():
                return
            if not isinstance(body, dict) or body.get("confirm") is not True:
                self._json(400, {"error": "confirm_required", "detail": "Confirm the action first."})
                return
            target = VER["previous"] if path.endswith("/previous") else str(body.get("commit") or "")[:12]
            match = next((r for r in VER_ROWS if target and r["commit"].startswith(target)), None)
            if match is None:
                self._json(404, {"error": "unknown_version", "detail": "Unknown Eche version."})
                return
            VER["previous"], VER["current"] = VER["current"], match["short"]
            VER["job"] = {"phase": "done", "line": "Switched to " + match["short"][:7] + "."}
            self._json(202, dict(VER["job"]))
            return
        if path == "/api/v1/eche/model":
            if not self._device():
                return
            m = str(body.get("model") or "").strip()
            if not m:
                self._json(400, {"error": "bad_request", "detail": "Choose a valid model name."})
                return
            ECHE_MODEL_STATE["current"] = m
            self._json(200, {
                "ok": True,
                "slot": ECHE_MODEL_STATE["slot"],
                "slot_label": ECHE_MODEL_STATE["slot_label"],
                "model": m,
                "current": m,
                "notice": "applies on the next Eche start",
                "running": bool(ECHE["running"]),
            })
            return
        if path == "/api/v1/trading/ai-picker":
            if not self._device():
                return
            AI_PICKER_STATE["enabled"] = bool(body.get("enabled"))
            AI_PICKER_STATE["provider"] = str(body.get("provider") or "grokbot")
            AI_PICKER_STATE["model"] = str(body.get("model") or "")
            self._json(200, {
                "settings": dict(AI_PICKER_STATE),
                "providers": [
                    {"id": "grokbot", "label": "Grok Bot"},
                    {"id": "waerhouse:Scout", "label": "Waerhouse: Scout"},
                    {"id": "waerhouse:Hero", "label": "Waerhouse: Hero"},
                ],
                "picker": {"runs_here": True, "interval_min": 15, "last_result": {}},
                "picks": {"picks": []},
            })
            return
        if path == "/api/v1/chats":
            self._create_chat(body)
            return
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)/members", path)
        if matched:
            self._add_member(urllib.parse.unquote(matched.group(1)), body)
            return
        if path == "/api/v1/agents":
            self._create_agent(body)
            return
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)/messages", path)
        if matched:
            self._post_message(urllib.parse.unquote(matched.group(1)), body)
            return
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)/stop", path)
        if matched:
            self._stop(urllib.parse.unquote(matched.group(1)))
            return
        if path.startswith("/api/"):
            self._json(404, {"error": "not_found", "detail": "No such endpoint"})
            return
        self._json(404, {"error": "not_found", "detail": "No such endpoint"})

    def do_PATCH(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        try:
            body = self._read_json()
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "bad_request", "detail": "Expected a JSON object"})
            return
        matched = re.fullmatch(r"/api/v1/agents/([^/]+)", path)
        if matched:
            self._patch_agent(urllib.parse.unquote(matched.group(1)), body)
            return
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)", path)
        if matched:
            self._rename_chat(urllib.parse.unquote(matched.group(1)), body)
            return
        self._json(404, {"error": "not_found", "detail": "No such endpoint"})

    def do_DELETE(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)/members/([^/]+)", path)
        if matched:
            self._remove_member(urllib.parse.unquote(matched.group(1)), urllib.parse.unquote(matched.group(2)))
            return
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)", path)
        if matched:
            self._delete_chat(urllib.parse.unquote(matched.group(1)))
            return
        self._json(404, {"error": "not_found", "detail": "No such endpoint"})

    def _pair(self, body):
        ip = self.client_address[0]
        now = time.monotonic()
        with LOCK:
            record = FAILS.setdefault(ip, {"n": 0, "until": 0.0})
            if record["until"] > now:
                wait = max(1, int(record["until"] - now))
                locked = wait
            else:
                locked = 0
        if locked:
            self._json(429, {"error": "rate_limited", "detail": f"Try again in {locked} seconds"})
            return
        code = body.get("code")
        name = body.get("device_name")
        if not isinstance(name, str) or not name.strip():
            name = "Phone"
        name = name.strip()[:80]
        if code == CFG["code"] and isinstance(code, str) and re.fullmatch(r"\d{6}", code):
            token = secrets_token()
            device_id = "dev_" + uuid.uuid4().hex[:12]
            with LOCK:
                DEVICES[token] = {"device_id": device_id, "device_name": name}
                FAILS.pop(ip, None)
            self._json(200, {"token": token, "device_id": device_id})
            return
        with LOCK:
            record = FAILS.setdefault(ip, {"n": 0, "until": 0.0})
            record["n"] += 1
            if record["n"] >= 5:
                record["n"] = 0
                record["until"] = time.monotonic() + 60
                limited = True
            else:
                limited = False
        if limited:
            self._json(429, {"error": "rate_limited", "detail": "Try again in 60 seconds"})
            return
        self._json(400, {"error": "bad_code", "detail": "That code is not valid"})

    def _api_get(self, path, query):
        if not self._device():
            return
        if path == "/api/v1/eche/status":
            self._json(200, eche_status_payload())
            return
        if path == "/api/v1/eche/feed":
            self._json(200, eche_feed_payload(query))
            return
        if path == "/api/v1/eche/versions":
            self._json(200, eche_versions_payload())
            return
        if path == "/api/v1/eche/models":
            self._json(200, {
                "installed": True,
                "slot": ECHE_MODEL_STATE["slot"],
                "slot_label": ECHE_MODEL_STATE["slot_label"],
                "provider_backend": ECHE_MODEL_STATE["slot"],
                "current": ECHE_MODEL_STATE["current"],
                "models": list(ECHE_MODEL_STATE["models"]),
                "error": "",
                "restart_notice": "Applies on the next Eche start.",
            })
            return
        matched_prov = re.fullmatch(r"/api/v1/providers/([^/]+)/models", path)
        if matched_prov:
            pid = urllib.parse.unquote(matched_prov.group(1))
            models = PROVIDER_MODELS.get(pid, ["grok-4", "grok-3-mini", "qwen2.5-27b-instruct-q4_k_m.gguf"])
            self._json(200, {"provider_id": pid, "models": models, "error": ""})
            return
        if path == "/api/v1/resources":
            self._json(200, {
                "gpu_pct": 18, "vram_used_mb": 14800, "vram_total_mb": 24576,
                "cpu_pct": 22, "ram_used_mb": 19200, "ram_total_mb": 65536,
            })
            return
        if path == "/api/v1/queue":
            self._json(200, {"entries": [{"id": "j1", "client": "eche", "model": ECHE_MODEL_STATE["current"], "state": "running"}]})
            return
        if path == "/api/v1/trading/status":
            self._json(200, {
                "bots": [
                    {"name": "Memecoin pilot", "state": "running", "detail": "Live · 15m cycle"},
                    {"name": "Stock desk", "state": "running", "detail": "Paper · market closed"},
                ],
                "pnl": {"today_usd": 4.20, "total_usd": 18.55},
            })
            return
        if path == "/api/v1/trading/events":
            self._json(200, {"events": [], "generation": 1, "latest": 0})
            return
        if path == "/api/v1/trading/ai-picker":
            self._json(200, {
                "settings": dict(AI_PICKER_STATE),
                "providers": [
                    {"id": "grokbot", "label": "Grok Bot"},
                    {"id": "waerhouse:Scout", "label": "Waerhouse: Scout"},
                    {"id": "waerhouse:Hero", "label": "Waerhouse: Hero"},
                ],
                "picker": {"runs_here": True, "interval_min": 15, "last_result": {}},
                "picks": {"picks": [
                    {"pick_id": "aip_1", "symbol": "BONK", "mint": "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",
                     "ts_et": "2026-12-24T17:15:00", "decision": "bought", "outcome": "open", "confidence": 0.78,
                     "source": "waerhouse:Scout", "model": "grok-4", "thesis": "Momentum breakout on volume."}
                ]},
            })
            return
        if path == "/api/v1/trading/ai-picker/models":
            prov = (query.get("provider") or ["grokbot"])[0]
            self._json(200, {
                "provider": prov,
                "models": AI_PICKER_MODELS.get(prov, ["grok-4", "grok-3-mini"]),
                "default": "",
                "kind": "xai",
                "note": "",
            })
            return
        if path == "/api/v1/eche/versions/status":
            self._json(200, dict(VER["job"]))
            return
        if path == "/api/v1/me":
            device = self._device()
            if not device:
                return
            self._json(200, {"device_id": device["device_id"], "device_name": device["device_name"], "features": {"trading": True}})
            return
        if path == "/api/v1/agent-editor":
            self._json(200, editor_catalog())
            return
        if path == "/api/v1/agents":
            with LOCK:
                payload = agent_rows()
            self._json(200, payload)
            return
        matched = re.fullmatch(r"/api/v1/agents/([^/]+)", path)
        if matched:
            agent_id = urllib.parse.unquote(matched.group(1))
            with LOCK:
                shown = editor_view(agent_id)
            if shown is None:
                self._json(404, {"error": "not_found", "detail": "No agent with that id"})
                return
            self._json(200, shown)
            return
        if path == "/api/v1/chats":
            with LOCK:
                payload = [chat_payload(CHATS[key]) for key in CHATS]
                payload.sort(key=lambda item: item["updated_at"], reverse=True)
            self._json(200, payload)
            return
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)/tools(?:/([^/]+))?", path)
        if matched:
            if not self._device():
                self._json(401, {"error": "unauthorized"})
                return
            chat_id = urllib.parse.unquote(matched.group(1))
            run_id = urllib.parse.unquote(matched.group(2) or "")
            if not run_id:
                self._json(200, {"runs": [{"run_id": "run-a", "count": 48}, {"run_id": "run-b", "count": 62}], "latest_run_id": "run-b"})
                return
            if run_id == "latest":
                run_id = "run-b"
            names = ["waerhouse_files_list", "waerhouse_grep", "waerhouse_files_read"]
            total = 48 if run_id == "run-a" else 62
            calls = []
            for i in range(total):
                name = names[i % 3]
                status = "not_allowed" if i == 37 else "ok"
                args = {"path": f"mobile_web/js/{['eche.js','screens.js','main.js'][i % 3]}"}
                if name == "waerhouse_grep":
                    args = {"pattern": "eche-feed|feed-list|chat pane", "path": "mobile_web/js"}
                body = (f"mobile_web/js/eche.js line {100+i}: feed rows render only when r.kind is set; "
                        "the APK WebView loads the same bundle but the feed container stays hidden when ... " + "detail " * 80)
                if status != "ok":
                    body = "Not allowed: that path is outside this chat's workspace (sandbox locked)."
                calls.append({"n": i + 1, "ts": f"2026-12-21T08:{24 + i // 4:02d}:{(i * 7) % 60:02d}.000Z",
                              "run_id": run_id, "agent_name": "SUPER MUSE", "name": name,
                              "arguments": json.dumps(args), "result": body, "status": status,
                              "declined": False, "duration_ms": 4 + i % 9})
            self._json(200, {"chat_id": chat_id, "run_id": run_id, "agent_name": "SUPER MUSE", "count": total,
                             "errors": 1, "source": "trace", "calls": calls})
            return
        matched = re.fullmatch(r"/api/v1/chats/([^/]+)/messages", path)
        if matched:
            self._messages(urllib.parse.unquote(matched.group(1)), query)
            return
        matched = re.fullmatch(r"/api/v1/media/([^/]+)", path)
        if matched:
            self._media(urllib.parse.unquote(matched.group(1)))
            return
        self._json(404, {"error": "not_found", "detail": "No such endpoint"})

    def _messages(self, chat_id, query):
        try:
            limit = int((query.get("limit") or ["50"])[0])
        except ValueError:
            self._json(400, {"error": "bad_request", "detail": "limit must be an integer"})
            return
        if limit < 1 or limit > 100:
            self._json(400, {"error": "bad_request", "detail": "limit must be from 1 to 100"})
            return
        before = (query.get("before") or [None])[0]
        page = page_messages(chat_id, before, limit)
        if page is None:
            self._json(404, {"error": "not_found", "detail": "No chat with that id"})
            return
        if page == "missing":
            self._json(400, {"error": "not_found", "detail": "Unknown message id"})
            return
        self._json(200, page)

    def _post_message(self, chat_id, body):
        if not self._device():
            return
        text = body.get("text")
        client_id = body.get("client_id")
        if not isinstance(text, str) or not text.strip():
            self._json(400, {"error": "bad_request", "detail": "text is required"})
            return
        if not isinstance(client_id, str) or not client_id.strip() or len(client_id) > 80:
            self._json(400, {"error": "bad_request", "detail": "client_id is required"})
            return
        text = text.strip()
        if len(text) > 16000:
            self._json(400, {"error": "bad_request", "detail": "text is too long"})
            return
        ack = post_message(chat_id, text, client_id.strip())
        if ack is None:
            self._json(404, {"error": "not_found", "detail": "No chat with that id"})
            return
        self._json(202, ack)

    def _create_chat(self, body):
        if not self._device():
            return
        kind = body.get("kind")
        if kind not in {"dm", "room"}:
            self._json(400, {"error": "bad_request", "detail": "Pick a chat or a room."})
            return
        raw_ids = body.get("agent_ids") if "agent_ids" in body else body.get("member_ids") or []
        if not isinstance(raw_ids, list) or any(not isinstance(item, str) or not item for item in raw_ids):
            self._json(400, {"error": "bad_request", "detail": "Agents have to be a list of ids."})
            return
        with LOCK:
            missing = [item for item in raw_ids if item not in AGENTS]
        if missing:
            self._json(400, {"error": "bad_request", "detail": "That agent does not exist."})
            return
        title = body.get("title") or body.get("name") or ""
        if not isinstance(title, str):
            self._json(400, {"error": "bad_request", "detail": "The name has to be text."})
            return
        title = title.strip()
        if kind == "dm":
            if len(raw_ids) != 1:
                self._json(400, {"error": "bad_request", "detail": "A chat needs one agent."})
                return
            if not title:
                title = AGENTS[raw_ids[0]]["name"]
        elif not title:
            self._json(400, {"error": "bad_request", "detail": "A room needs a name."})
            return
        chat_id = "chat" + uuid.uuid4().hex[:12]
        now = iso(datetime.now(timezone.utc))
        row = {
            "id": chat_id,
            "kind": kind,
            "title": title,
            "agent_ids": list(raw_ids),
            "last_message": None,
            "updated_at": now,
            "unread": 0,
        }
        with LOCK:
            CHATS[chat_id] = row
            MESSAGES[chat_id] = []
            payload = chat_payload(row)
        publish({"type": "chat.created", "chat": payload})
        self._json(201, {"chat": payload})

    def _chat_or_404(self, chat_id):
        row = CHATS.get(chat_id)
        if row is None:
            self._json(404, {"error": "not_found", "detail": "No chat with that id."})
            return None
        return row

    def _rename_chat(self, chat_id, body):
        if not self._device():
            return
        raw = body.get("title") if "title" in body else body.get("name")
        if "title" not in body and "name" not in body:
            self._json(400, {"error": "bad_request", "detail": "A room needs a name."})
            return
        if not isinstance(raw, str):
            self._json(400, {"error": "bad_request", "detail": "The name has to be text."})
            return
        title = raw.strip()
        if not title:
            self._json(400, {"error": "bad_request", "detail": "A room needs a name."})
            return
        if len(title) > 80:
            self._json(400, {"error": "bad_request", "detail": "That name is too long."})
            return
        with LOCK:
            row = self._chat_or_404(chat_id)
            if row is None:
                return
            row["title"] = title
            payload = chat_payload(row)
        publish({"type": "chat.updated", "chat": payload})
        self._json(200, {"chat": payload})

    def _add_member(self, chat_id, body):
        if not self._device():
            return
        agent_id = body.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id.strip():
            self._json(400, {"error": "bad_request", "detail": "Pick an agent."})
            return
        agent_id = agent_id.strip()
        with LOCK:
            row = self._chat_or_404(chat_id)
            if row is None:
                return
            if agent_id not in AGENTS:
                self._json(404, {"error": "not_found", "detail": "No chat or agent with that id."})
                return
            if row.get("kind") == "dm":
                self._json(403, {"error": "forbidden", "detail": "nobody else can join this room"})
                return
            if agent_id not in row["agent_ids"]:
                row["agent_ids"].append(agent_id)
            payload = chat_payload(row)
        publish({"type": "chat.updated", "chat": payload})
        self._json(200, {"chat": payload})

    def _remove_member(self, chat_id, agent_id):
        if not self._device():
            return
        with LOCK:
            row = self._chat_or_404(chat_id)
            if row is None:
                return
            row["agent_ids"] = [item for item in row["agent_ids"] if item != agent_id]
            payload = chat_payload(row)
        publish({"type": "chat.updated", "chat": payload})
        self._json(200, {"chat": payload})

    def _delete_chat(self, chat_id):
        if not self._device():
            return
        with LOCK:
            if chat_id not in CHATS:
                missing = True
            else:
                missing = False
                CHATS.pop(chat_id, None)
                MESSAGES.pop(chat_id, None)
        if missing:
            self._json(404, {"error": "not_found", "detail": "No chat with that id"})
            return
        publish({"type": "chat.deleted", "chat_id": chat_id})
        self._json(200, {"ok": True})

    def _check_agent_body(self, body, *, new):
        name = body.get("name")
        if new and (not isinstance(name, str) or not name.strip()):
            return "An agent needs a name."
        if "name" in body and (not isinstance(name, str) or not name.strip() or len(name.strip()) > 80):
            return "The name has to be text."
        if "personality" in body and not isinstance(body.get("personality"), str):
            return "The personality has to be text."
        if "temperature" in body:
            value = body.get("temperature")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 2:
                return "Temperature must be a number from 0 to 2."
        if "max_tokens" in body:
            value = body.get("max_tokens")
            if isinstance(value, bool) or not isinstance(value, int) or not 16 <= value <= 8192:
                return "Max tokens must be a whole number from 16 to 8192."
        return ""

    def _create_agent(self, body):
        if not self._device():
            return
        problem = self._check_agent_body(body, new=True)
        if problem:
            self._json(400, {"error": "bad_request", "detail": problem})
            return
        agent_id = "agent" + uuid.uuid4().hex[:12]
        clean = _public_row(body)
        clean.pop("id", None)
        summary = {
            "id": agent_id,
            "name": body["name"].strip(),
            "avatar_url": None,
            "model": clean.get("model") if isinstance(clean.get("model"), str) else "",
            "status": "idle",
        }
        detail = _blank_editor()
        detail.update({key: value for key, value in clean.items() if key not in summary})
        with LOCK:
            AGENTS[agent_id] = summary
            EDITOR[agent_id] = detail
            shown = editor_view(agent_id)
        publish({"type": "agent.updated", "agent": agent_summary(summary)})
        self._json(201, shown)

    def _patch_agent(self, agent_id, body):
        if not self._device():
            return
        problem = self._check_agent_body(body, new=False)
        if problem:
            self._json(400, {"error": "bad_request", "detail": problem})
            return
        clean = _public_row(body)
        with LOCK:
            if agent_id not in AGENTS:
                self._json(404, {"error": "not_found", "detail": "No agent with that id"})
                return
            if isinstance(clean.get("name"), str) and clean["name"].strip():
                AGENTS[agent_id]["name"] = clean["name"].strip()
            if isinstance(clean.get("model"), str):
                AGENTS[agent_id]["model"] = clean["model"]
            detail = EDITOR.setdefault(agent_id, _blank_editor())
            for key, value in clean.items():
                if key in {"id", "name", "model", "avatar_url", "status"}:
                    continue
                detail[key] = value
            shown = editor_view(agent_id)
            summary = agent_summary(AGENTS[agent_id])
        publish({"type": "agent.updated", "agent": summary})
        self._json(200, shown)

    def _stop(self, chat_id):
        if not self._device():
            return
        if not stop_chat(chat_id):
            self._json(404, {"error": "not_found", "detail": "No chat with that id"})
            return
        self._json(202, {"ok": True})

    def _media(self, name):
        if name != "still.png":
            self._json(404, {"error": "not_found", "detail": "No such file"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(STILL)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        self.wfile.write(STILL)
        self.close_connection = True

    def _static(self, path):
        rel = path.lstrip("/")
        if rel.startswith("dev/") or rel == "dev":
            self._json(404, {"error": "not_found", "detail": "No such file"})
            return
        if not rel:
            rel = "index.html"
        if "\x00" in rel:
            self._json(400, {"error": "bad_request", "detail": "Bad path"})
            return
        root = ROOT.resolve()
        candidate = (root / rel).resolve()
        if candidate != root and root not in candidate.parents:
            self._json(403, {"error": "forbidden", "detail": "Bad path"})
            return
        if candidate.is_dir():
            candidate = candidate / "index.html"
        if not candidate.is_file():
            name = rel.rsplit("/", 1)[-1]
            index = root / "index.html"
            if "." not in name and index.is_file():
                candidate = index
            else:
                self.send_error(404)
                return
        data = candidate.read_bytes()
        types = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".webmanifest": "application/manifest+json",
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".json": "application/json",
        }
        self.send_response(200)
        self.send_header("Content-Type", types.get(candidate.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _stream(self, query):
        token = (query.get("token") or [None])[0]
        client = Client(self.connection)
        if token:
            device = DEVICES.get(token)
            if not device:
                self._json(401, {"error": "unauthorized", "detail": "Missing or unknown token"})
                return
            client.authed = True
        if self.headers.get("Upgrade", "").lower() != "websocket":
            self._json(400, {"error": "bad_request", "detail": "Expected a WebSocket upgrade"})
            return
        key = self.headers.get("Sec-WebSocket-Key", "").strip()
        if not key:
            self._json(400, {"error": "bad_request", "detail": "Missing WebSocket key"})
            return
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        raw = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        )
        self.wfile.write(raw.encode())
        self.close_connection = True
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        with LOCK:
            HUBS.add(client)
        try:
            self.connection.settimeout(8)
            if client.authed:
                client.send_json({"type": "hello", "server_version": VERSION})
                self.connection.settimeout(None)
                threading.Thread(target=ping_loop, args=(client,), daemon=True).start()
            fragments = []
            frag_op = None
            while not client.closed.is_set():
                fin, opcode, payload = read_frame(self.connection)
                if opcode == 0:
                    fragments.append(payload)
                    if not fin:
                        continue
                    payload = b"".join(fragments)
                    opcode = frag_op or 1
                    fragments = []
                elif not fin:
                    frag_op = opcode
                    fragments = [payload]
                    continue
                if opcode == 8:
                    try:
                        client.send_raw(8, struct.pack(">H", 1000) + b"bye")
                    except OSError:
                        pass
                    break
                if opcode == 9:
                    client.send_raw(10, payload)
                    continue
                if opcode == 10:
                    continue
                if opcode != 1:
                    continue
                try:
                    incoming = json.loads(payload.decode())
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(incoming, dict):
                    continue
                if not client.authed:
                    if incoming.get("type") == "auth" and DEVICES.get(incoming.get("token")):
                        client.authed = True
                        client.send_json({"type": "hello", "server_version": VERSION})
                        self.connection.settimeout(None)
                        threading.Thread(target=ping_loop, args=(client,), daemon=True).start()
                        continue
                    send_close(self.connection, 1008, "unauthorized")
                    break
                if incoming.get("type") == "pong":
                    continue
                if incoming.get("type") == "subscribe" and isinstance(incoming.get("chat_ids"), list):
                    client.filter = {str(item) for item in incoming["chat_ids"]}
        except (ConnectionError, TimeoutError, OSError, ValueError):
            if not client.authed:
                try:
                    send_close(self.connection, 1008, "unauthorized")
                except OSError:
                    pass
        finally:
            client.closed.set()
            with LOCK:
                HUBS.discard(client)


def ping_loop(client):
    while not client.closed.wait(20):
        try:
            client.send_json({"type": "ping"})
        except Exception:
            break


def secrets_token():
    return base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip("=")


def serve(host, port):
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    print(f"Waerhouse mock http://{host}:{httpd.server_address[1]}", flush=True)
    print(f"pairing code {CFG['code']} (reusable demo code)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        httpd.server_close()


def self_test():
    CFG["chunk_ms"] = 200
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    try:
        run_checks(port)
    finally:
        httpd.shutdown()
        httpd.server_close()
    print("self-test ok")


def call(port, method, path, body=None, token=None, expect=200):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            code = response.status
            raw = response.read()
    except urllib.error.HTTPError as error:
        code = error.code
        raw = error.read()
    payload = json.loads(raw.decode()) if raw else None
    if code != expect:
        raise SystemExit(f"{method} {path} -> {code} {payload}, expected {expect}")
    return payload


def run_checks(port):
    health = call(port, "GET", "/api/v1/health")
    if health.get("ok") is not True:
        raise SystemExit("health")
    call(port, "GET", "/api/v1/chats", expect=401)
    call(port, "POST", "/api/v1/pair", {"code": "000000", "device_name": "Nope"}, expect=400)
    paired = call(port, "POST", "/api/v1/pair", {"code": CFG["code"], "device_name": "Galaxy S26"})
    token = paired["token"]
    if len(token) < 32 or not paired.get("device_id"):
        raise SystemExit("pair payload")
    me = call(port, "GET", "/api/v1/me", token=token)
    if me.get("device_name") != "Galaxy S26":
        raise SystemExit("me")
    agents = call(port, "GET", "/api/v1/agents", token=token)
    by_id = {item["id"]: item for item in agents}
    if by_id["beck"]["status"] != "thinking" or by_id["nia"]["status"] != "offline":
        raise SystemExit("agent status")
    chats = call(port, "GET", "/api/v1/chats", token=token)
    kinds = {item["kind"] for item in chats}
    if kinds != {"dm", "room"}:
        raise SystemExit("chat kinds")
    call(port, "POST", "/api/v1/chats", {"kind": "dm", "agent_ids": ["ada"]}, expect=401)
    call(port, "POST", "/api/v1/agents", {"name": "Nope"}, expect=401)
    call(port, "PATCH", "/api/v1/agents/ada", {"name": "Ada"}, expect=401)
    call(port, "DELETE", "/api/v1/chats/room-night", expect=401)
    call(port, "PATCH", "/api/v1/chats/room-night", {"title": "Late shift"}, expect=401)
    call(port, "POST", "/api/v1/chats/room-night/members", {"agent_id": "nia"}, expect=401)
    night_before = call(port, "GET", "/api/v1/chats/room-night/messages?limit=50", token=token)
    renamed = call(port, "PATCH", "/api/v1/chats/room-night", {"title": "  Late shift  "}, token=token)
    if renamed["chat"]["title"] != "Late shift" or renamed["chat"]["agent_ids"] != ["ada", "beck"]:
        raise SystemExit("rename room")
    listed = call(port, "GET", "/api/v1/chats", token=token)
    if not any(item["id"] == "room-night" and item["title"] == "Late shift" for item in listed):
        raise SystemExit("renamed room missing from the list")
    added = call(port, "POST", "/api/v1/chats/room-night/members", {"agent_id": "nia"}, token=token)
    if added["chat"]["agent_ids"] != ["ada", "beck", "nia"]:
        raise SystemExit("add member")
    again = call(port, "POST", "/api/v1/chats/room-night/members", {"agent_id": "nia"}, token=token)
    if again["chat"]["agent_ids"] != ["ada", "beck", "nia"]:
        raise SystemExit("add member twice")
    call(port, "POST", "/api/v1/chats/dm-ada/members", {"agent_id": "nia"}, token=token, expect=403)
    call(port, "POST", "/api/v1/chats/room-night/members", {"agent_id": "missing"}, token=token, expect=404)
    removed = call(port, "DELETE", "/api/v1/chats/room-night/members/nia", token=token)
    if removed["chat"]["agent_ids"] != ["ada", "beck"] or removed["chat"]["title"] != "Late shift":
        raise SystemExit("remove member")
    night_after = call(port, "GET", "/api/v1/chats/room-night/messages?limit=50", token=token)
    if [item["id"] for item in night_after["messages"]] != [item["id"] for item in night_before["messages"]]:
        raise SystemExit("member change deleted messages")
    call(port, "PATCH", "/api/v1/chats/room-night", {"title": "Night shift"}, token=token)
    call(port, "PATCH", "/api/v1/chats/room-night", {"title": "   "}, token=token, expect=400)
    made = call(port, "POST", "/api/v1/chats", {"kind": "dm", "agent_ids": ["ada"]}, token=token, expect=201)
    if made["chat"]["title"] != "Ada Voss" or made["chat"].get("deletable") is not True:
        raise SystemExit("create chat")
    call(port, "DELETE", f"/api/v1/chats/{made['chat']['id']}", token=token)
    call(port, "POST", "/api/v1/agents", {"name": ""}, token=token, expect=400)
    ada = call(port, "GET", "/api/v1/agents/ada", token=token)
    if ada.get("name") != "Ada Voss" or "should-not-leak" in json.dumps(ada):
        raise SystemExit("agent secrets")
    editor = call(port, "GET", "/api/v1/agent-editor", token=token)
    providers = editor.get("providers") or []
    if editor.get("media_allowed") is not True or any("key" in row or "key_hint" in row for row in providers):
        raise SystemExit("editor catalog")
    page = call(port, "GET", "/api/v1/chats/dm-ada/messages?limit=50", token=token)
    if len(page["messages"]) != 50 or not page["has_more"]:
        raise SystemExit("latest page")
    stamps = [item["ts"] for item in page["messages"]]
    if stamps != sorted(stamps):
        raise SystemExit("page order")
    older = call(port, "GET", f"/api/v1/chats/dm-ada/messages?before={page['messages'][0]['id']}&limit=50", token=token)
    if not any(item["text"].startswith("Note 1.") for item in older["messages"]):
        raise SystemExit("older page")
    call(port, "GET", "/api/v1/media/still.png", expect=401)
    media = urllib.request.Request(f"http://127.0.0.1:{port}/api/v1/media/still.png")
    media.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(media, timeout=5) as response:
        blob = response.read()
        if response.status != 200 or not blob.startswith(b"\x89PNG"):
            raise SystemExit("media")
    sock = open_socket(port, token)
    try:
        hello = read_json(sock)
        if hello.get("type") != "hello":
            raise SystemExit(f"hello {hello}")
        client_id = "self-test-1"
        ack = call(
            port,
            "POST",
            "/api/v1/chats/dm-ada/messages",
            {"text": "Ship the night crop", "client_id": client_id},
            token=token,
            expect=202,
        )
        again = call(
            port,
            "POST",
            "/api/v1/chats/dm-ada/messages",
            {"text": "Ship the night crop", "client_id": client_id},
            token=token,
            expect=202,
        )
        if again["message_id"] != ack["message_id"]:
            raise SystemExit("dedupe")
        events = collect(sock, lambda event: event.get("type") == "message.delta")
        if not any(event.get("type") == "message.created" for event in events):
            raise SystemExit("missing created")
        call(port, "POST", "/api/v1/chats/dm-ada/stop", token=token, expect=202)
        sock.settimeout(5)
        done = None
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline and done is None:
            event = read_json(sock)
            if event.get("type") == "message.done":
                done = event
        if not done or done["message"].get("status") != "done":
            raise SystemExit(f"stop did not finish {done}")
        if "Logged on the phone." in done["message"].get("text", ""):
            raise SystemExit("stop too late")
    finally:
        sock.close()
    for _ in range(4):
        call(port, "POST", "/api/v1/pair", {"code": "999999", "device_name": "x"}, expect=400)
    call(port, "POST", "/api/v1/pair", {"code": "999998", "device_name": "x"}, expect=429)


def open_socket(port, token):
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        f"GET /api/v1/stream HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n"
        f"\r\n"
    )
    sock.sendall(request.encode())
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise SystemExit("websocket handshake closed")
        buf += chunk
    head, _rest = buf.split(b"\r\n\r\n", 1)
    if b" 101 " not in head.split(b"\r\n", 1)[0]:
        raise SystemExit(head.decode(errors="replace"))
    send_frame(sock, 1, json.dumps({"type": "auth", "token": token}).encode(), mask=True)
    sock.settimeout(5)
    return sock


def read_json(sock):
    _fin, opcode, payload = read_frame(sock)
    if opcode != 1:
        raise SystemExit(f"opcode {opcode}")
    return json.loads(payload.decode())


def collect(sock, predicate, timeout=6):
    events = []
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        sock.settimeout(max(0.2, end - time.monotonic()))
        event = read_json(sock)
        events.append(event)
        if predicate(event):
            return events
    raise SystemExit("timed out: " + ",".join(event.get("type", "?") for event in events))


def main():
    parser = argparse.ArgumentParser(description="Waerhouse mobile API mock")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7488)
    parser.add_argument("--code", default=os.environ.get("WAERHOUSE_MOCK_CODE", "123456"))
    parser.add_argument("--chunk-ms", type=int, default=int(os.environ.get("WAERHOUSE_MOCK_CHUNK_MS", "60")))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    CFG["code"] = args.code
    CFG["chunk_ms"] = args.chunk_ms
    if args.self_test:
        self_test()
        return
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
