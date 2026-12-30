"""Phone create, delete, and agent edit. Each one calls the desktop function, then returns.

Validation here rejects a bad phone body before that call. It does not write a second
kind of agent or room, and it does not skip the age check inside ``save_agent``.
"""

from __future__ import annotations

import re

from waerhouse.agents import REPLY_MODES
from waerhouse.host.records import (
    add_room_member,
    create_room,
    public_agent,
    remove_room_member,
    rename_room,
    room_is_deletable,
    save_agent,
    strip_secrets,
)

_NAME_LIMIT = 80
_TEXT_LIMIT = 20000
_MODEL_LIMIT = 200
_HEX = re.compile(r"#[0-9A-Fa-f]{6}")
_BOOL_FIELDS = (
    "tool_search",
    "tool_fetch",
    "tool_files",
    "tool_shell",
    "tool_media",
    "tool_audio",
    "tool_phone",
    "tool_video_edit",
    "auto_approve_tools",
    "tool_swarm",
    "swarm_shell",
    "swarm_worker",
    "enabled",
    "unique_key",
)
_REPLY_OK = set(REPLY_MODES)


def _require_object(body) -> dict:
    if not isinstance(body, dict):
        raise ValueError("Send a JSON object.")
    return body


def _agents_of(body: dict) -> list[str]:
    if "agent_ids" in body:
        raw = body.get("agent_ids")
    elif "member_ids" in body:
        raw = body.get("member_ids")
    elif "agent_id" in body:
        raw = [body.get("agent_id")]
    else:
        raw = []
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ValueError("Agents have to be a list of ids.")
    ids = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Agents have to be a list of ids.")
        ids.append(item.strip())
    return ids


def build_chat(host, body) -> dict:
    """Turn a phone body into the desktop ``POST /api/v1/rooms`` body. Raises ValueError when it is not valid."""
    body = _require_object(body)
    kind = body.get("kind")
    if kind not in {"dm", "room"}:
        raise ValueError("Pick a chat or a room.")
    ids = _agents_of(body)
    for agent_id in ids:
        if host.store.get_agent(agent_id) is None:
            raise ValueError("That agent does not exist.")
    title = body.get("title", body.get("name", ""))
    if title is None:
        title = ""
    if not isinstance(title, str):
        raise ValueError("The name has to be text.")
    title = title.strip()
    if len(title) > _NAME_LIMIT:
        raise ValueError("That name is too long.")
    if kind == "dm":
        if len(ids) != 1:
            raise ValueError("A chat needs one agent.")
        if not title:
            agent = host.store.get_agent(ids[0]) or {}
            title = str(agent.get("name") or "Chat") or "Chat"
        desktop = {"name": title, "member_ids": ids, "kind": "dm", "default_reply": ids[0]}
    else:
        if not title:
            raise ValueError("A room needs a name.")
        reply = body.get("default_reply", "first")
        if not isinstance(reply, str):
            raise ValueError("Unknown reply setting.")
        reply = reply.strip() or "first"
        from waerhouse.store import COLLAB_ALIASES

        if reply.lower() in COLLAB_ALIASES:
            reply = "collab"
        if reply not in {"first", "all", "none", "collab"} and reply not in ids:
            raise ValueError("Unknown reply setting.")
        desktop = {"name": title, "member_ids": ids, "kind": "room", "default_reply": reply}
    mode = body.get("mode", None)
    if mode not in (None, ""):
        if not isinstance(mode, str):
            raise ValueError("Unknown chat mode.")
        desktop["mode"] = mode
        if "delegation" in body:
            desktop["delegation"] = body.get("delegation")
    return desktop


def create_mobile_chat(host, body) -> dict:
    return create_room(host, build_chat(host, body))


def delete_mobile_chat(host, chat_id: str) -> None:
    """``Host.remove_room``: the desktop Delete button ends in this method (workspace, messages, media)."""
    room = host.store.get_room(chat_id)
    if room is None:
        raise KeyError(chat_id)
    if not room_is_deletable(host.store, room):
        raise PermissionError("The main chat stays on this computer.")
    remove = getattr(host, "remove_room", None)
    if not callable(remove):
        raise RuntimeError("remove_room")
    remove(chat_id)


def _check_agent_fields(host, body: dict, *, new: bool) -> None:
    if "name" in body:
        if not isinstance(body["name"], str):
            raise ValueError("The name has to be text.")
        name = body["name"].strip()
        if not name:
            raise ValueError("An agent needs a name.")
        if len(name) > _NAME_LIMIT:
            raise ValueError("That name is too long.")
        body["name"] = name
    elif new:
        raise ValueError("An agent needs a name.")
    if "personality" in body:
        if not isinstance(body["personality"], str):
            raise ValueError("The personality has to be text.")
        if len(body["personality"]) > _TEXT_LIMIT:
            raise ValueError("That personality is too long.")
    if "model" in body:
        if not isinstance(body["model"], str):
            raise ValueError("The model has to be text.")
        if len(body["model"]) > _MODEL_LIMIT:
            raise ValueError("That model name is too long.")
    if "provider_id" in body:
        if not isinstance(body["provider_id"], str):
            raise ValueError("The provider has to be text.")
        provider_id = body["provider_id"].strip()
        body["provider_id"] = provider_id
        if provider_id and host.store.get_provider(provider_id) is None:
            raise ValueError("That provider does not exist.")
    if "reply_mode" in body and body["reply_mode"] not in _REPLY_OK:
        raise ValueError("Unknown reply setting.")
    if "temperature" in body:
        value = body["temperature"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Temperature must be a number from 0 to 2.")
        if not 0 <= float(value) <= 2:
            raise ValueError("Temperature must be a number from 0 to 2.")
    if "max_tokens" in body:
        value = body["max_tokens"]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Max tokens must be a whole number from 16 to 8192.")
        if not 16 <= value <= 8192:
            raise ValueError("Max tokens must be a whole number from 16 to 8192.")
    if "avatar_color" in body:
        color = body["avatar_color"]
        if not isinstance(color, str) or not _HEX.fullmatch(color.strip()):
            raise ValueError("Colour has to be a hex colour like #7c6df2.")
        body["avatar_color"] = color.strip()
    for key in _BOOL_FIELDS:
        if key in body and not isinstance(body[key], bool):
            raise ValueError(f"{key} must be true or false.")
    if "media_backends" in body and not isinstance(body["media_backends"], list):
        raise ValueError("Media backends have to be a list.")
    if "bridge_bot" in body and not isinstance(body["bridge_bot"], str):
        raise ValueError("The Grok Bot has to be text.")
    # A phone body cannot turn a unique key on. The desktop key route is the only way a key is stored.
    if body.get("unique_key") is True:
        body.pop("unique_key", None)


def create_mobile_agent(host, body) -> dict:
    body = strip_secrets(_require_object(body))
    _check_agent_fields(host, body, new=True)
    body["toolsets_v"] = 1
    return save_agent(host, body, new=True)


def update_mobile_agent(host, agent_id: str, body) -> dict:
    current = host.store.get_agent(agent_id)
    if current is None:
        raise KeyError(agent_id)
    incoming = strip_secrets(_require_object(body))
    _check_agent_fields(host, incoming, new=False)
    merged = dict(current)
    merged.update(incoming)
    merged["id"] = agent_id
    merged["toolsets_v"] = 1
    # The hint stays in the keyring row. It is not something the phone can set.
    merged.pop("unique_key_hint", None)
    return save_agent(host, merged, new=False)


def _room_title(body: dict) -> str:
    if "title" in body:
        raw = body.get("title")
    elif "name" in body:
        raw = body.get("name")
    else:
        raise ValueError("A room needs a name.")
    if not isinstance(raw, str):
        raise ValueError("The name has to be text.")
    title = raw.strip()
    if not title:
        raise ValueError("A room needs a name.")
    if len(title) > _NAME_LIMIT:
        raise ValueError("That name is too long.")
    return title


def rename_mobile_chat(host, chat_id: str, body) -> dict:
    """Phone rename. The stored write is ``rename_room``, the desktop room rename."""
    return rename_room(host, chat_id, _room_title(_require_object(body)))


def add_mobile_member(host, chat_id: str, body) -> dict:
    """Phone add-member. ``add_room_member`` is the desktop member route, including the DM refusal."""
    body = _require_object(body)
    agent_id = body.get("agent_id")
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise ValueError("Pick an agent.")
    return add_room_member(host, chat_id, agent_id.strip())


def remove_mobile_member(host, chat_id: str, agent_id: str) -> dict:
    """Phone remove-member. Messages are left in place, the same as the desktop route."""
    return remove_room_member(host, chat_id, agent_id)


def editor_agent(row: dict) -> dict:
    shown = public_agent(row)
    shown.pop("unique_key_hint", None)
    return shown


# --- room settings: chat mode and sandbox (desktop room PATCH / workspace bar) -------------------------------

CHAT_MODE_LABELS = (
    ("first", "First agent replies"),
    ("all", "All agents reply"),
    ("none", "Nobody replies"),
    ("collab", "Collaboration"),
    ("delegation", "Delegation"),
)
_WORKSPACE_LIMIT = 1024


def _host_call(host, name: str):
    """The desktop Host method. A test host without it still runs the same Host code."""
    method = getattr(host, name, None)
    if callable(method):
        return method
    from waerhouse.host.server import Host

    return getattr(Host, name).__get__(host, type(host))


def _agent_name(host, agent_id: str) -> str:
    row = host.store.get_agent(agent_id) if agent_id else None
    return str((row or {}).get("name") or agent_id or "Agent")


def room_settings_view(host, chat_id: str) -> dict:
    """What the desktop room header shows: the chat-mode list and the workspace bar (path, Sandbox)."""
    from waerhouse import delegation
    from waerhouse.workspace import is_default_workspace

    store = host.store
    room = store.get_room(chat_id)
    if room is None:
        raise KeyError(chat_id)
    kind = "dm" if str(room.get("kind") or "") == "dm" else "room"
    members = [str(item) for item in (room.get("member_ids") or [])]
    options = [{"value": value, "label": label} for value, label in CHAT_MODE_LABELS
               if not (value == "delegation" and kind == "dm")]
    note = ""
    enabled = True
    if delegation.is_eval_room(room):
        options.append({"value": "eval", "label": "Evaluation"})
        current = "eval"
        enabled = False
    elif delegation.room_mode(room) == "delegation":
        current = "delegation"
    else:
        wanted = str(room.get("default_reply") or "first")
        current = wanted
        if wanted not in {value for value, _ in CHAT_MODE_LABELS[:4]}:
            note = f"Saved as: {_agent_name(host, wanted)} replies \u2014 pick a mode to change"
    cfg = room.get("delegation") if isinstance(room.get("delegation"), dict) else {}
    try:
        rounds = int(cfg.get("max_rounds") or delegation.DEFAULT_ROUNDS)
    except (TypeError, ValueError):
        rounds = delegation.DEFAULT_ROUNDS
    if current in ("delegation", "eval"):
        kind_text = "Evaluation chat" if current == "eval" else "Delegation chat"
        worker = _agent_name(host, str(cfg.get("worker_id") or "")) if cfg.get("worker_id") else "Worker"
        boss = _agent_name(host, str(cfg.get("delegator_id") or "")) if cfg.get("delegator_id") else "Delegator"
        note = (f"{kind_text}: {worker} works, {boss} reviews, up to {rounds} rounds. "
                + ("Describe the task and it starts." if cfg.get("auto_brief") else "Your message starts a run."))
    raw = str(room.get("workspace") or "").strip()
    agents = []
    try:
        for row in store.list_agents():
            agent_id = str(row.get("id") or "")
            agents.append({
                "id": agent_id,
                "name": str(row.get("name") or "Agent"),
                "enabled": row.get("enabled", True) is not False,
                "member": agent_id in members,
            })
    except Exception:
        agents = []
    return {
        "chat_id": str(room.get("id") or ""),
        "kind": kind,
        "title": str(room.get("name") or "Chat"),
        "member_ids": members,
        "chat_mode": current,
        "chat_mode_options": options,
        "chat_mode_note": note,
        "chat_mode_enabled": enabled,
        "default_reply": str(room.get("default_reply") or "first"),
        "mode": delegation.room_mode(room),
        "delegation": {
            "worker_id": str(cfg.get("worker_id") or ""),
            "delegator_id": str(cfg.get("delegator_id") or ""),
            "max_rounds": rounds,
            "needs_setup": not str(cfg.get("delegator_id") or "").strip(),
        },
        "agents": agents,
        "sandbox_locked": room.get("sandbox_locked") is not False,
        "workspace": raw,
        "workspace_shown": raw or f"workspaces/rooms/{room.get('id') or ''}",
        "workspace_is_default": bool(is_default_workspace(store.home, room)),
    }


def _store_delegation_like_desktop(host, room: dict, raw) -> None:
    """Same rules as the desktop room PATCH _store_delegation."""
    from waerhouse import delegation

    try:
        cfg = delegation.normalize_config(raw if isinstance(raw, dict) else {})
    except ValueError as exc:
        raise ValueError(str(exc))
    for agent_id in (cfg["worker_id"], cfg["delegator_id"]):
        if host.store.get_agent(agent_id) is None:
            raise ValueError("The Worker or the Delegator is not an agent.")
    members = [str(item) for item in (room.get("member_ids") or [])]
    for agent_id in (cfg["worker_id"], cfg["delegator_id"]):
        if agent_id not in members:
            members.append(agent_id)
    room["member_ids"] = members
    room["delegation"] = cfg


def update_room_settings(host, chat_id: str, body) -> dict:
    """Phone room settings. Mirrors the desktop chat-mode list (_save_default_reply) and the
    workspace bar (set_room_workspace / set_room_sandbox, which the desktop PATCH marks host only)."""
    from waerhouse import delegation
    from waerhouse.host.records import publish_change, room_default_reply

    body = _require_object(body)
    store = host.store
    room = store.get_room(chat_id)
    if room is None:
        raise KeyError(chat_id)
    allowed = {"chat_mode", "delegation", "sandbox_locked", "confirm_unlock", "workspace"}
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise ValueError("Unknown setting: " + ", ".join(unknown)[:80])
    if not any(key in body for key in ("chat_mode", "sandbox_locked", "workspace")):
        raise ValueError("Nothing to change.")
    kind = str(room.get("kind") or "")

    # Validate everything before writing anything.
    mode_change = None
    if "chat_mode" in body:
        value = body["chat_mode"]
        if not isinstance(value, str):
            raise ValueError("Unknown chat mode.")
        value = value.strip().lower()
        if value not in {"first", "all", "none", "collab", "delegation"}:
            raise ValueError("Unknown chat mode.")
        if delegation.is_eval_room(room):
            raise ValueError("A chat's mode is set when it is made.")
        if value == "delegation":
            if kind == "dm":
                raise ValueError("Delegation is not available in a direct message.")
            if str(room.get("mode") or "").strip().lower() not in ("", "delegation"):
                raise ValueError("A chat's mode is set when it is made.")
        mode_change = value
    elif "delegation" in body:
        raise ValueError("Send the chat mode with the delegation setup.")

    locked = None
    if "sandbox_locked" in body:
        if not isinstance(body["sandbox_locked"], bool):
            raise ValueError("sandbox_locked must be true or false.")
        locked = body["sandbox_locked"]
        if "confirm_unlock" in body and not isinstance(body["confirm_unlock"], bool):
            raise ValueError("confirm_unlock must be true or false.")
        if locked is False and room.get("sandbox_locked") is not False and body.get("confirm_unlock") is not True:
            raise ValueError("Turning the sandbox off needs a confirm tap.")

    workspace = None
    if "workspace" in body:
        workspace = body["workspace"]
        if not isinstance(workspace, str):
            raise ValueError("The workspace has to be a folder path.")
        workspace = workspace.strip()
        if len(workspace) > _WORKSPACE_LIMIT:
            raise ValueError("That workspace path is too long.")
        if any(ch in workspace for ch in ("\x00", "\n", "\r")):
            raise ValueError("That folder can't be a workspace.")

    if mode_change is not None:
        original_mode = str(room.get("mode") or "")
        original_reply = str(room.get("default_reply") or "")
        current = dict(room)
        if mode_change == "delegation":
            cfg = current.get("delegation") if isinstance(current.get("delegation"), dict) else {}
            if "delegation" in body:
                _store_delegation_like_desktop(host, current, body.get("delegation"))
            elif not str(cfg.get("delegator_id") or "").strip():
                raise ValueError("Pick a Worker and a Delegator.")
            current["mode"] = "delegation"
        else:
            current["default_reply"] = room_default_reply(mode_change)
            if original_mode == "delegation":
                current["mode"] = ""
        now_mode = str(current.get("mode") or "")
        now_reply = str(current.get("default_reply") or "")
        left = original_mode == "delegation" and now_mode != "delegation"
        reply_changed = (original_mode == "delegation" and mode_change != "delegation"
                         and now_reply != original_reply)
        if left or reply_changed:
            halt = getattr(host, "halt_delegation", None)
            if callable(halt):
                halt(current)
        store.upsert_room(current)
        if not (left or reply_changed) and mode_change == "delegation" and original_mode != "delegation":
            ask = getattr(host, "engine_ask_task", None)
            if callable(ask):
                ask(current)
        publish_change(host, {"type": "rooms_changed", "action": "updated", "room_id": str(chat_id)})

    if workspace is not None:
        _host_call(host, "set_room_workspace")(chat_id, workspace, by="phone")
    if locked is not None:
        _host_call(host, "set_room_sandbox")(chat_id, locked, by="phone")
    if workspace is not None or locked is not None:
        publish_change(host, {"type": "rooms_changed", "action": "updated", "room_id": str(chat_id)})
    return room_settings_view(host, chat_id)
