"""Tools only the main agent may call, and only on an owner-started turn."""

from __future__ import annotations

import re

from waerhouse.main_agent.allowlist import coerce, describe
from waerhouse.tools.registry import Tool, ToolResult, register
from waerhouse.workspace import mask_path, workspace_refusal

_FENCE = re.compile(r"<untrusted\b[^>]*>.*?</untrusted>", re.IGNORECASE | re.DOTALL)
_ECHE_KEYS = {
    "admin_tools", "default_tools", "tool_web_search", "tool_thread", "tool_context_raw",
    "prompt_episodic", "channel_completion_tokens", "thread_completion_tokens",
    "reasoning_cloud", "reasoning_openrouter", "reasoning_ollama", "reasoning_budget",
}


def owner_words(text: str) -> str:
    return _FENCE.sub("", text or "").strip()


def _refuse(text: str) -> ToolResult:
    return ToolResult(text=text, declined=True, status="not_allowed")


def _audit(context, event: str, *, required: bool, **fields) -> bool:
    fn = context.get("audit")
    if fn is None:
        from waerhouse.safety.audit import record as fn
    try:
        fn(event, required=required, **fields)
        return True
    except TypeError:
        try:
            fn(event, **fields)
            return True
        except Exception:
            return not required
    except Exception:
        return not required


def _gate(context, *, workspace: bool) -> ToolResult | None:
    if not context.get("main_room"):
        return _refuse("That is only available in the Hero DM.")
    if str(context.get("run_origin") or "") != "owner":
        return _refuse("That change has to come from the owner's own message.")
    try:
        hop = int(context.get("run_hop") or 0)
    except (TypeError, ValueError):
        hop = 0
    if hop > 0:
        return _refuse("That change has to come from the owner's own message.")
    source = str(context.get("run_source") or "")
    if source in {"remote", "bridge"} or source.startswith("device:"):
        return _refuse("That change has to come from the owner's own message.")
    if workspace and source != "desktop":
        return _refuse("Only the desktop owner can change a room workspace.")
    if source not in {"desktop", "eche"}:
        return _refuse("That change has to come from the owner's own message.")
    if not owner_words(str(context.get("owner_text") or "")):
        return _refuse("That change has to come from the owner's own message.")
    return None


def _room(context, ref: str) -> dict | None:
    store = context.get("store")
    if store is None:
        return None
    ref = str(ref or "").strip()
    for row in store.list_rooms():
        if row.get("id") == ref or str(row.get("name") or "").strip().lower() == ref.lower():
            return row
    return None


def tool_waerhouse_settings(context, arguments) -> ToolResult:
    denied = _gate(context, workspace=False)
    if denied is not None:
        _audit(context, "settings_change", required=False, key=str((arguments or {}).get("key") or ""),
               by="main", run_id=str(context.get("run_id") or ""), outcome="refused")
        return denied
    action = str((arguments or {}).get("action") or "list").strip().lower()
    store = context.get("store")
    if store is None:
        return _refuse("Settings are not available. Details in logs.")
    if action == "list":
        rows = []
        settings = store.settings()
        from waerhouse.main_agent.allowlist import WAERHOUSE, ECHE

        for key in list(WAERHOUSE) + list(ECHE):
            info = describe(key) or {}
            rows.append({"key": key, "value": settings.get(key, ""), "type": info.get("type"),
                         "range": info.get("range"), "description": info.get("description")})
        for agent in store.list_agents():
            for field in ("reply_mode", "enabled", "temperature"):
                key = f"agent.{agent.get('id')}.{field}"
                info = describe(key) or {}
                rows.append({"key": key, "value": agent.get(field), "type": info.get("type"),
                             "range": info.get("range"), "description": info.get("description")})
        return ToolResult(text=json_rows(rows), ran=True, status="ok")
    key = str((arguments or {}).get("key") or "")
    if action == "get":
        try:
            value = _read(store, key)
        except ValueError:
            _audit(context, "settings_change", required=False, key=key, by="main",
                   run_id=str(context.get("run_id") or ""), outcome="refused")
            return _refuse("Unknown setting.")
        return ToolResult(text=str(value), ran=True, status="ok")
    if action != "set":
        return _refuse("Unknown setting.")
    try:
        new = coerce(key, (arguments or {}).get("value"))
        old = _read(store, key)
    except ValueError:
        _audit(context, "settings_change", required=False, key=key, by="main",
               run_id=str(context.get("run_id") or ""), outcome="refused")
        return _refuse("Unknown setting.")
    if not _audit(context, "settings_change", required=True, key=key, old=old, new=new, by="main",
                  run_id=str(context.get("run_id") or ""), outcome="applied"):
        return ToolResult(text="The change was not saved. Details in logs.", declined=True, status="error")
    if key in _ECHE_KEYS:
        apply = context.get("eche_settings")
        if not callable(apply):
            return ToolResult(text="Eche settings could not be saved. Details in logs.", declined=True, status="error")
        apply({key: new})
    else:
        _write(store, key, new)
    return ToolResult(text=f"{key}: {old} -> {new}", ran=True, status="ok", meta={"old": old, "new": new})


def tool_set_room_workspace(context, arguments) -> ToolResult:
    denied = _gate(context, workspace=True)
    room_ref = str((arguments or {}).get("room") or "")
    if denied is not None:
        _audit(context, "workspace_change", required=False, room=room_ref, by="main", outcome="refused")
        return denied
    store = context.get("store")
    room = _room(context, room_ref)
    if room is None or store is None:
        return _refuse("No such room.")
    path = str((arguments or {}).get("path") or "")
    why = workspace_refusal(path, store.home, store.list_rooms(), room_id=str(room.get("id") or ""))
    if why:
        _audit(context, "workspace_change", required=False, room=str(room.get("id") or ""), by="main", outcome="refused")
        return _refuse("That folder can't be a workspace. Details in logs.")
    old = str(room.get("workspace") or "")
    if not _audit(context, "workspace_change", required=True, room=str(room.get("id") or ""),
                  old=mask_path(old), new=mask_path(path), by="main", outcome="applied"):
        return ToolResult(text="The change was not saved. Details in logs.", declined=True, status="error")
    room["workspace"] = path
    store.upsert_room(room)
    name = room.get("name") or "the room"
    return ToolResult(text=f"{name} now uses that workspace folder.", ran=True, status="ok")


def tool_set_room_sandbox(context, arguments) -> ToolResult:
    denied = _gate(context, workspace=True)
    room_ref = str((arguments or {}).get("room") or "")
    if denied is not None:
        _audit(context, "sandbox_change", required=False, room=room_ref, by="main", outcome="refused")
        return denied
    store = context.get("store")
    room = _room(context, room_ref)
    if room is None or store is None:
        return _refuse("No such room.")
    locked = (arguments or {}).get("locked")
    if isinstance(locked, str):
        locked = locked.strip().lower() not in {"0", "false", "no", "off", "unlocked"}
    locked = bool(locked)
    if not _audit(context, "sandbox_change", required=True, room=str(room.get("id") or ""),
                  locked=locked, by="main", outcome="applied"):
        return ToolResult(text="The change was not saved. Details in logs.", declined=True, status="error")
    room["sandbox_locked"] = locked
    store.upsert_room(room)
    name = str(room.get("name") or "the room")
    if locked:
        return ToolResult(text=f"Locked: {name} is sandboxed again.", ran=True, status="ok")
    return ToolResult(text=f"Unlocked: {name}'s room now has full computer access", ran=True, status="ok")


def _read(store, key: str):
    from waerhouse.main_agent.allowlist import parse_agent_key

    agent = parse_agent_key(key)
    if agent is not None:
        agent_id, field = agent
        row = store.get_agent(agent_id)
        if row is None:
            raise ValueError("unknown setting")
        return row.get(field)
    info = describe(key)
    if info is None:
        raise ValueError("unknown setting")
    if key in _ECHE_KEYS:
        return ""
    return store.settings().get(key)


def _write(store, key: str, value) -> None:
    from waerhouse.main_agent.allowlist import parse_agent_key

    agent = parse_agent_key(key)
    if agent is not None:
        agent_id, field = agent
        row = store.get_agent(agent_id)
        if row is None:
            raise ValueError("unknown setting")
        row[field] = value
        store.upsert_agent(row)
        return
    store.save_settings({key: value})


def json_rows(rows: list) -> str:
    import json

    return json.dumps(rows, ensure_ascii=False)


def install() -> None:
    register(Tool(
        name="waerhouse_settings",
        description="List, get, or set an allowlisted Waerhouse or Eche setting. Only when the owner asked.",
        handler=tool_waerhouse_settings,
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "get", "set"]},
                "key": {"type": "string"},
                "value": {},
                "reason": {"type": "string"},
            },
            "required": ["action"],
        },
    ))
    register(Tool(
        name="set_room_workspace",
        description="Point a room's file tools at a folder. Only when the desktop owner asked.",
        handler=tool_set_room_workspace,
        parameters={
            "type": "object",
            "properties": {"room": {"type": "string"}, "path": {"type": "string"}},
            "required": ["room", "path"],
        },
    ))
    register(Tool(
        name="set_room_sandbox",
        description="Lock or unlock a room's workspace. Only when the desktop owner asked.",
        handler=tool_set_room_sandbox,
        parameters={
            "type": "object",
            "properties": {"room": {"type": "string"}, "locked": {"type": "boolean"}},
            "required": ["room", "locked"],
        },
    ))
    from waerhouse.main_agent.model_tools import install as install_models
    from waerhouse.main_agent.code_tools import install as install_code

    install_models()
    install_code()
    from waerhouse.main_agent.lab_tools import install as install_lab

    install_lab()
