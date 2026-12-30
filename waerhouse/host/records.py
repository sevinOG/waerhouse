"""Saving an agent or a room. The desktop HTTP handler and the phone server both call these.

The phone must not grow a second copy of the agent record. ``save_agent`` is the body of the
desktop ``POST /api/v1/agents`` and ``PATCH /api/v1/agents/{id}`` handlers. ``create_room`` is
the body of ``POST /api/v1/rooms``. ``rename_room``, ``add_room_member``, and
``remove_room_member`` are the desktop rename and member routes. Deleting a chat stays
``Host.remove_room``, which is what ``DELETE /api/v1/rooms/{id}`` calls. Removing a member
does not delete that room's messages.
"""

from __future__ import annotations

from waerhouse.agents import (
    AGENT_COLORS,
    PRESETS,
    REPLY_LABELS,
    REPLY_MODES,
    TOOL_KEYS,
    apply_kind_limits,
)
from waerhouse.media_policy import media_allowed
from waerhouse.profile import load_profile
from waerhouse.store import new_id
from waerhouse.ui.theme import ACCENT

# Fields that must never leave the phone API, and must never be written from a phone body.
_SECRET_NAMES = {
    "key",
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "authorization",
    "unique_key_hint",
    "key_hint",
}


def publish_change(host, event: dict) -> None:
    """Tell every desktop and phone listener that a chat or an agent changed. The payload is ids only."""
    bus = getattr(host, "bus", None)
    publish = getattr(bus, "publish", None)
    if not callable(publish):
        return
    try:
        publish(dict(event))
    except Exception:
        return


def _hidden_field(name: str) -> bool:
    """True for key material. ``max_tokens`` is a generation limit, not a credential."""
    low = str(name or "").lower()
    if not low or low in _SECRET_NAMES or low.endswith("_hint"):
        return True
    if low.endswith("_key") and low != "unique_key":
        return True
    if low.endswith("_secret") or low.endswith("_password") or low.endswith("_token"):
        return True
    if "password" in low or "secret" in low:
        return True
    return False


def strip_secrets(body: dict) -> dict:
    """Drop key material before it can be merged into a stored row or echoed back."""
    return {str(key): value for key, value in (body or {}).items() if not _hidden_field(str(key))}


def public_agent(row: dict) -> dict:
    """The agent record the phone may see. Key material is left out, including a masked hint."""
    out = {}
    for key, value in (row or {}).items():
        name = str(key or "")
        if _hidden_field(name):
            continue
        if isinstance(value, dict):
            out[name] = public_agent(value)
            continue
        out[name] = value
    if "unique_key" in (row or {}):
        out["unique_key"] = bool(row.get("unique_key"))
    return out


def main_room_of(rooms, agent_id: str = "") -> dict | None:
    """The owner's DM. Same rule as the desktop chat list: ``main_agent_id`` wins, else a DM named Main or Hero."""
    rows = list(rooms or [])

    def members(room) -> list[str]:
        return [str(item) for item in ((room or {}).get("member_ids") or []) if str(item)]

    agent_id = str(agent_id or "")
    if agent_id:
        matches = [
            room for room in rows
            if str(room.get("kind") or "") == "dm" and agent_id in members(room)
        ]
        sole = [room for room in matches if members(room) == [agent_id]]
        if sole:
            return sole[0]
        return matches[0] if matches else None
    for room in rows:
        if str(room.get("kind") or "") == "dm" and str(room.get("name") or "") in {"Main", "Hero"}:
            return room
    return None


def room_is_deletable(store, room: dict) -> bool:
    """The desktop hides Delete on the main DM. Every other chat can be deleted."""
    room_id = str((room or {}).get("id") or "")
    if not room_id:
        return False
    try:
        settings = store.settings() if hasattr(store, "settings") else {}
    except Exception:
        settings = {}
    agent_id = str((settings or {}).get("main_agent_id") or "")
    try:
        rooms = store.list_rooms()
    except Exception:
        rooms = [room]
    found = main_room_of(rooms, agent_id)
    protected = str((found or {}).get("id") or "")
    return room_id != protected


def room_default_reply(value) -> str:
    text = str(value or "first").strip()
    if not text:
        return "first"
    if text in {"first", "all", "none", "collab"}:
        return text
    from waerhouse.store import COLLAB_ALIASES

    if text.lower() in COLLAB_ALIASES:
        return "collab"
    return text


def unique_agent_name(host, name: str, agent_id: str) -> str:
    """Names are unique ignoring case so an @mention always means one agent."""
    taken = {
        str(row.get("name") or "").strip().lower()
        for row in host.store.list_agents()
        if row.get("id") != agent_id
    }
    if name.lower() not in taken:
        return name
    number = 2
    while f"{name} {number}".lower() in taken:
        number += 1
    return f"{name} {number}"


def _legacy_backend(value) -> str:
    text = str(value or "auto").strip().lower()
    return text if text in {"auto", "local", "imagine"} else "auto"


def _media_backends(body: dict) -> list:
    from waerhouse.media_backends import normalize_backends

    return normalize_backends(
        body.get("media_backends"), _legacy_backend(body.get("media_backend")), body.get("media_backends_v") or 0,
    )


def save_agent(host, body: dict, *, new: bool) -> dict:
    """Write one agent the way the desktop editor's save does. Raises PermissionError for media under 18."""
    if new:
        body = dict(body)
        body["id"] = body.get("id") or new_id()
        if body.get("media_backends"):
            body["media_backends_v"] = 2
    media_ok = media_allowed(load_profile(host.store.home))
    if not media_ok:
        # the media toolset is off for under-18: asking for it (or the old media kind) is refused
        if body.get("tool_media") or body.get("tool_audio") or body.get("kind") == "media":
            raise PermissionError("not_available")
    personality = body.get("personality") or ""
    preset = body.get("preset")
    if preset and preset in PRESETS and not personality:
        personality = PRESETS[preset]
    agent_id = body.get("id") or new_id()
    from waerhouse.media_providers import normalize_choice

    previous_row = host.store.get_agent(agent_id) or {}
    row = {
        "id": agent_id,
        "name": unique_agent_name(host, (body.get("name") or "Agent").strip() or "Agent", agent_id),
        "avatar_color": body.get("avatar_color") or ACCENT,
        "avatar": str(body.get("avatar") or "") if "avatar" in body else str(previous_row.get("avatar") or ""),
        "kind": body.get("kind") or "chat",
        "toolsets_v": 1 if body.get("toolsets_v") else 0,
        "provider_id": body.get("provider_id") or "",
        "model": body.get("model") or "",
        "previous_provider": str(body["previous_provider"]).strip()[:200] if "previous_provider" in body
        else str(previous_row.get("previous_provider") or ""),
        "previous_model": str(body["previous_model"]).strip()[:200] if "previous_model" in body
        else str(previous_row.get("previous_model") or ""),
        "personality": personality,
        "temperature": body.get("temperature", 0.7),
        "max_tokens": body.get("max_tokens", 1024),
        "tool_search": bool(body.get("tool_search")),
        "tool_fetch": bool(body.get("tool_fetch")),
        "tool_files": bool(body.get("tool_files")),
        "tool_shell": bool(body.get("tool_shell")),
        "tool_media": bool(body.get("tool_media")),
        "tool_audio": bool(body.get("tool_audio")),
        "tool_phone": bool(body.get("tool_phone")),
        "tool_video_edit": bool(body.get("tool_video_edit", previous_row.get("tool_video_edit", False))),
        "media_provider": normalize_choice(body.get("media_provider", previous_row.get("media_provider"))),
        "audio_provider": normalize_choice(body.get("audio_provider", previous_row.get("audio_provider"))),
        "reply_mode": body.get("reply_mode") or "auto",
        "enabled": bool(body.get("enabled", True)),
        "auto_approve_tools": bool(body.get("auto_approve_tools", previous_row.get("auto_approve_tools", False))),
        "tool_swarm": bool(body.get("tool_swarm", previous_row.get("tool_swarm", False))),
        "swarm_shell": bool(body.get("swarm_shell", previous_row.get("swarm_shell", False))),
        "swarm_worker": bool(body.get("swarm_worker", previous_row.get("swarm_worker", False))),
        "media_backend": _legacy_backend(body.get("media_backend")),
        "bridge_bot": str(body.get("bridge_bot", previous_row.get("bridge_bot", "")) or "").strip()[:80],
        # the agent's own key lives in the keyring; the row keeps only that it is set and its masked suffix. A body
        # can switch it off (the key is deleted) but never switch it on or set the hint: that is the desktop /key route.
        "unique_key": bool(previous_row.get("unique_key", False)),
        "unique_key_hint": str(previous_row.get("unique_key_hint") or ""),
    }
    if "unique_key" in body and not body.get("unique_key") and row["unique_key"]:
        try:
            from waerhouse import agent_keys

            agent_keys.clear_key(agent_id, host.secrets)
        except Exception:
            pass
        row["unique_key"], row["unique_key_hint"] = False, ""
    from waerhouse.localgen.gen_settings import GEN_VERSION, normalize_gen
    from waerhouse.media_backends import legacy_value

    previous = host.store.get_agent(agent_id) or {}
    given = body.get("gen") if isinstance(body.get("gen"), dict) else previous.get("gen")
    row["gen"] = normalize_gen(given)
    row["gen_v"] = GEN_VERSION
    row["media_backends"] = _media_backends(body)
    row["media_backends_v"] = 2
    row["media_backend"] = legacy_value(row["media_backends"])
    apply_kind_limits(row, media_ok=media_ok)
    host.store.upsert_agent(row)
    host.store.workspace_for(row["id"])
    publish_change(host, {"type": "agents_changed", "action": "updated", "agent_id": str(row.get("id") or "")})
    return row


def create_room(host, body: dict) -> dict:
    """Make a room the way ``POST /api/v1/rooms`` does. ``kind`` ``dm`` is the phone's one-agent chat."""
    body = body if isinstance(body, dict) else {}
    raw_kind = body.get("kind", None)
    if raw_kind is None or str(raw_kind).strip().lower() in {"", "room"}:
        kind = ""
    elif str(raw_kind).strip().lower() == "dm":
        kind = "dm"
    else:
        raise ValueError("Unknown room type.")
    row = {
        "id": new_id(),
        "name": (body.get("name") or "Room").strip() or "Room",
        "member_ids": list(body.get("member_ids") or []),
        "default_reply": room_default_reply(body.get("default_reply")),
        "workspace": "",
        "sandbox_locked": True,
        "kind": "",
    }
    mode = str(body.get("mode") or "").strip().lower()
    if kind == "dm" and mode:
        raise ValueError("Delegation is not available in a direct message.")
    if mode:
        from waerhouse import delegation

        if mode == "eval":
            raise ValueError("Evaluation chats are made in the Lab, from Training.")
        if mode not in delegation.MODES:
            raise ValueError("Unknown chat mode.")
        try:
            cfg = delegation.normalize_config(body.get("delegation"))
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        for agent_id in (cfg["worker_id"], cfg["delegator_id"]):
            if host.store.get_agent(agent_id) is None:
                raise ValueError("The Worker or the Delegator is not an agent.")
            if agent_id not in row["member_ids"]:
                row["member_ids"].append(agent_id)
        row["mode"] = mode
        row["delegation"] = cfg
    if kind == "dm":
        members = [str(item) for item in row["member_ids"] if str(item)]
        if len(members) != 1 or host.store.get_agent(members[0]) is None:
            raise ValueError("A chat needs one agent.")
        row["kind"] = "dm"
        row["member_ids"] = members
        row["default_reply"] = members[0]
        if not str(body.get("name") or "").strip():
            agent = host.store.get_agent(members[0]) or {}
            row["name"] = str(agent.get("name") or "Chat") or "Chat"
    host.store.upsert_room(row)
    if row.get("mode") in ("delegation", "eval"):
        ask = getattr(host, "engine_ask_task", None)
        if callable(ask):
            ask(row)
    publish_change(host, {"type": "rooms_changed", "action": "created", "room_id": str(row.get("id") or "")})
    return row


def rename_room(host, room_id: str, name: str) -> dict:
    """The name half of desktop ``PATCH /api/v1/rooms/{id}``. The message file is not touched."""
    room = host.store.get_room(room_id)
    if room is None:
        raise KeyError(room_id)
    room["name"] = str(name)
    host.store.upsert_room(room)
    publish_change(host, {"type": "rooms_changed", "action": "updated", "room_id": str(room_id)})
    return room


def add_room_member(host, room_id: str, agent_id: str) -> dict:
    """Desktop ``POST /api/v1/rooms/{id}/members``. A direct chat stays one agent."""
    room = host.store.get_room(room_id)
    if room is None:
        raise KeyError(room_id)
    agent_id = str(agent_id or "")
    if host.store.get_agent(agent_id) is None:
        raise KeyError(agent_id)
    if str(room.get("kind") or "") == "dm":
        raise PermissionError("nobody else can join this room")
    members = list(room.get("member_ids") or [])
    if agent_id not in members:
        members.append(agent_id)
    room["member_ids"] = members
    host.store.upsert_room(room)
    publish_change(host, {"type": "rooms_changed", "action": "updated", "room_id": str(room_id)})
    return room


def remove_room_member(host, room_id: str, agent_id: str) -> dict:
    """Desktop ``DELETE /api/v1/rooms/{id}/members/{agent_id}``. Messages stay in the room."""
    room = host.store.get_room(room_id)
    if room is None:
        raise KeyError(room_id)
    agent_id = str(agent_id or "")
    room["member_ids"] = [item for item in (room.get("member_ids") or []) if item != agent_id]
    host.store.upsert_room(room)
    publish_change(host, {"type": "rooms_changed", "action": "updated", "room_id": str(room_id)})
    return room


def editor_catalog(host) -> dict:
    """Choices the desktop agent editor already shows: presets, colours, providers, tools. No keys."""
    from waerhouse.media_backends import BACKENDS

    media_ok = media_allowed(load_profile(host.store.home))
    providers = []
    public = getattr(host, "public_provider", None)
    try:
        rows = host.store.list_providers()
    except Exception:
        rows = []
    for row in rows:
        if callable(public):
            shown = public(row)
        else:
            shown = {
                "id": row.get("id"),
                "name": row.get("name") or row.get("kind") or "Provider",
                "kind": row.get("kind") or "",
                "key_set": False,
            }
        providers.append(strip_secrets(shown) if isinstance(shown, dict) else {})
    bots = []
    try:
        from waerhouse.bridge.bots import list_bots

        for bot in list_bots(host.store.home):
            if not isinstance(bot, dict):
                continue
            bots.append({
                "id": str(bot.get("id") or ""),
                "name": str(bot.get("name") or "Bot"),
                "key_set": bool(bot.get("key_set")),
            })
    except Exception:
        bots = []
    tools = [
        ("tool_search", "Web search"),
        ("tool_fetch", "Web fetch"),
        ("tool_files", "Workspace files"),
        ("tool_shell", "Shell (asks every time)"),
        ("tool_media", "Make images and video"),
        ("tool_audio", "Audio tools (sound for a video, music, spoken lines, lip sync)"),
        ("tool_phone", "Phone control"),
        ("tool_video_edit", "Video editing"),
        ("auto_approve_tools", "Auto-approve tools"),
        ("tool_swarm", "Process swarm"),
        ("swarm_shell", "Swarm workers may use a sandboxed shell"),
        ("swarm_worker", "Swarm worker"),
    ]
    return {
        "media_allowed": bool(media_ok),
        "presets": [{"id": name, "text": text} for name, text in PRESETS.items()],
        "reply_modes": [{"id": value, "label": label} for label, value in REPLY_LABELS],
        "colors": list(AGENT_COLORS),
        "providers": providers,
        "bots": bots,
        "tools": [{"id": key, "label": label} for key, label in tools],
        "backends": [{"id": key, "label": spec.get("label") or key} for key, spec in BACKENDS.items()],
        "tool_keys": list(TOOL_KEYS),
        "reply_mode_ids": list(REPLY_MODES),
    }
