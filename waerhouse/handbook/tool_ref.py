"""Auto-generated live tool reference for the Waerhouse Handbook.

Builds sections directly from waerhouse.tools.registry.registered() and
waerhouse.extensions.registry() so every core and extension tool is always
documented with its current schema, example invocation, safety gate, and feature flag.
"""

from __future__ import annotations

import json
from typing import Any

from waerhouse.handbook.engine import Section
from waerhouse.tools import registry as tool_registry

_BT = chr(96)

# Metadata for core tools: (category_id, category_title, safety_gate, requires)
TOOL_META: dict[str, tuple[str, str, str, str]] = {
    "handbook": ("tools-handbook", "Handbook Tools", "None (read-only)", "Always available"),
    "handbook_search": ("tools-handbook", "Handbook Tools", "None (read-only)", "Always available"),
    "web_search": ("tools-core", "Core Web & Control Tools", "None (read-only web search)", "Agent checkbox: tool_search"),
    "web_fetch": ("tools-core", "Core Web & Control Tools", "SSRF / private-IP blocklist; read-only", "Agent checkbox: tool_fetch"),
    "done": ("tools-core", "Core Web & Control Tools", "None (ends turn silently)", "Group chat silent mode"),
    "process_swarm": ("tools-core", "Core Web & Control Tools", "Owner confirmation card; sandboxed worker dir", "Agent checkbox: tool_swarm (non-worker)"),
    "files_read": ("tools-workspace-shell", "Workspace File & Shell Tools", "Scoped to room workspace; read-only", "Agent checkbox: tool_files"),
    "files_list": ("tools-workspace-shell", "Workspace File & Shell Tools", "Scoped to room workspace; read-only", "Agent checkbox: tool_files"),
    "files_edit": ("tools-workspace-shell", "Workspace File & Shell Tools", "Scoped to room workspace; confirmation if outside auto-allow", "Agent checkbox: tool_files"),
    "files_write": ("tools-workspace-shell", "Workspace File & Shell Tools", "Scoped to room workspace; confirmation if outside auto-allow", "Agent checkbox: tool_files"),
    "shell": ("tools-workspace-shell", "Workspace File & Shell Tools", "User approval card per command; blocked when room sandbox_locked=True", "Agent checkbox: tool_shell + unlocked room"),
    "make_media": ("tools-media-audio", "Media & Audio Generation Tools", "Age/media policy + fail-closed safety checker", "Agent checkbox: tool_media + media provider"),
    "add_audio": ("tools-media-audio", "Media & Audio Generation Tools", "Explicit user audio consent (audio_consent.py)", "Agent checkbox: tool_audio + video_to_audio_enabled() (MMAudio)"),
    "make_music": ("tools-media-audio", "Media & Audio Generation Tools", "Explicit user audio consent (audio_consent.py)", "Agent checkbox: tool_audio (ACE-Step)"),
    "add_voice": ("tools-media-audio", "Media & Audio Generation Tools", "Explicit user audio consent (audio_consent.py)", "Agent checkbox: tool_audio (Kokoro TTS)"),
    "lip_sync": ("tools-media-audio", "Media & Audio Generation Tools", "Explicit user audio consent (audio_consent.py)", "Agent checkbox: tool_audio (LatentSync 1.6)"),
    "watch_video": ("tools-media-audio", "Media & Audio Generation Tools", "Read-only frame extraction + optional Whisper", "Video attachment present + vision/watch capable"),
    "waerhouse_settings": ("tools-hero", "Hero (Owner) Management & Model Tools", "Allowlisted keys; confirmation card on writes; owner-started turn only", "Hero (main=True)"),
    "set_room_workspace": ("tools-hero", "Hero (Owner) Management & Model Tools", "Confirmation card; owner-started turn only", "Hero (main=True)"),
    "set_room_sandbox": ("tools-hero", "Hero (Owner) Management & Model Tools", "Confirmation card; owner-started turn only", "Hero (main=True)"),
    "list_local_models": ("tools-hero", "Hero (Owner) Management & Model Tools", "None (read-only)", "Hero (main=True)"),
    "hf_search_gguf": ("tools-hero", "Hero (Owner) Management & Model Tools", "None (read-only Hugging Face query)", "Hero (main=True)"),
    "hf_list_gguf_files": ("tools-hero", "Hero (Owner) Management & Model Tools", "None (read-only Hugging Face query)", "Hero (main=True)"),
    "download_gguf": ("tools-hero", "Hero (Owner) Management & Model Tools", "User confirmation card + fail-closed audit log + SHA-256 check; Hugging Face only", "Hero (main=True) + gguf_download_enabled()"),
    "waerhouse_files_list": ("tools-hero", "Hero (Owner) Management & Model Tools", "Read-only within Waerhouse repo", "Hero (main=True)"),
    "waerhouse_files_read": ("tools-hero", "Hero (Owner) Management & Model Tools", "Read-only within Waerhouse repo", "Hero (main=True)"),
    "waerhouse_grep": ("tools-hero", "Hero (Owner) Management & Model Tools", "Read-only within Waerhouse repo", "Hero (main=True)"),
    "waerhouse_check": ("tools-hero", "Hero (Owner) Management & Model Tools", "Allowlisted read-only checks / pytest only", "Hero (main=True)"),
    "lab_list_jobs": ("tools-lab", "Lab Tools (Hero)", "None (read-only)", "Hero (main=True)"),
    "lab_job_status": ("tools-lab", "Lab Tools (Hero)", "None (read-only)", "Hero (main=True)"),
    "lab_propose_merge": ("tools-lab", "Lab Tools (Hero)", "Proposal only; owner must click Start in Lab tab", "Hero (main=True)"),
    "lab_propose_quantize": ("tools-lab", "Lab Tools (Hero)", "Proposal only; owner must click Start in Lab tab", "Hero (main=True)"),
    "lab_propose_train": ("tools-lab", "Lab Tools (Hero)", "Proposal only; owner must click Start in Lab tab", "Hero (main=True)"),
    "lab_propose_eval": ("tools-lab", "Lab Tools (Hero)", "Proposal only; owner must click Start in Lab tab", "Hero (main=True)"),
    "lab_propose_adapter": ("tools-lab", "Lab Tools (Hero)", "Proposal only; owner must click Start in Lab tab", "Hero (main=True)"),
    "phone_screen": ("tools-phone", "Phone Control Tools", "Requires paired Android APK + room phone bridge", "Agent checkbox: tool_phone + paired phone"),
    "phone_screenshot": ("tools-phone", "Phone Control Tools", "Requires paired Android APK + room phone bridge", "Agent checkbox: tool_phone + paired phone"),
    "phone_tap": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_type": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_swipe": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_scroll": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_global": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_open_app": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_launch_app": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_open_url": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; user stop button active", "Agent checkbox: tool_phone + paired phone"),
    "phone_wait_for": ("tools-phone", "Phone Control Tools", "Requires paired Android APK; read-only wait", "Agent checkbox: tool_phone + paired phone"),
    "discord_channels": ("tools-discord", "Discord Bridge Tools (Eche)", "Read-only channel catalog from Eche bridge", "Eche two-way bridge connected"),
    "discord_post": ("tools-discord", "Discord Bridge Tools (Eche)", "Queues Discord outbox message via Eche bridge", "Eche two-way bridge connected"),
}

_CATEGORY_ORDER = (
    "tools-handbook",
    "tools-core",
    "tools-workspace-shell",
    "tools-media-audio",
    "tools-hero",
    "tools-lab",
    "tools-phone",
    "tools-discord",
    "tools-extensions",
)


def _extension_tool_info() -> dict[str, tuple[str, str]]:
    """Map tool_name -> (ext_id, permission) for all currently loaded extensions."""
    out: dict[str, tuple[str, str]] = {}
    try:
        from waerhouse import extensions

        for ext in extensions.registry().all():
            for item in getattr(ext, "tools", ()) or ():
                name = item.name if hasattr(item, "name") else str(item)
                perm = getattr(item, "permission", "") or getattr(ext, "permission", "") or "extension"
                if name:
                    out[name] = (ext.id, perm)
    except Exception:
        pass
    return out


def _meta_for(name: str, ext_map: dict[str, tuple[str, str]]) -> tuple[str, str, str, str]:
    if name in TOOL_META:
        return TOOL_META[name]
    if name in ext_map:
        ext_id, perm = ext_map[name]
        return (
            "tools-extensions",
            "Loaded Extension Tools",
            "Extension-defined safety/approval gate",
            f"Extension '{ext_id}' (permission: {perm})",
        )
    return (
        "tools-extensions",
        "Loaded Extension Tools",
        "Check tool handler for confirmation/safety checks",
        "Dynamically registered tool",
    )


def _example_value(prop_name: str, schema: dict[str, Any]) -> Any:
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    if "default" in schema:
        return schema["default"]
    t = schema.get("type", "string")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    if t == "boolean":
        return False
    if t == "integer":
        return 1
    if t == "number":
        return 1.0
    if t == "array":
        item_schema = schema.get("items") or {"type": "string"}
        return [_example_value(prop_name, item_schema)]
    if t == "object":
        return {}
    low = prop_name.lower()
    if low == "section":
        return "startup-host"
    if low == "query":
        return "llama-server"
    if "repo" in low:
        return "Qwen/Qwen3-8B-GGUF"
    if "url" in low:
        return "https://example.com"
    if "path" in low:
        return "README.md"
    if "file" in low:
        return "model.gguf"
    if "command" in low:
        return "pytest -q"
    if "prompt" in low:
        return "A snowy mountain road at sunrise"
    if "text" in low:
        return "Hello from Waerhouse"
    return f"<{prop_name}>"


def build_example_invocation(tool: tool_registry.Tool) -> str:
    params = tool.parameters or {}
    props = params.get("properties") or {}
    required = list(params.get("required") or [])
    args: dict[str, Any] = {}
    for key in required:
        if key in props:
            args[key] = _example_value(key, props[key])
    if not args and props:
        first_key = next(iter(props))
        args[first_key] = _example_value(first_key, props[first_key])
    return f"{tool.name}({json.dumps(args, ensure_ascii=False)})"


def format_tool_entry(tool: tool_registry.Tool, ext_map: dict[str, tuple[str, str]]) -> str:
    _cat_id, _cat_title, gate, requires = _meta_for(tool.name, ext_map)
    params = tool.parameters or {}
    props = params.get("properties") or {}
    required = set(params.get("required") or [])
    lines = [
        f"## {_BT}{tool.name}{_BT}",
        tool.description.strip() or "(no description)",
        f"- **Requires:** {requires}",
        f"- **Safety / Gate:** {gate}",
    ]
    if props:
        lines.append("- **Parameters:**")
        for pname, pschema in props.items():
            ptype = pschema.get("type", "any")
            req_tag = "required" if pname in required else "optional"
            enum_note = f", enum={pschema['enum']}" if pschema.get("enum") else ""
            pdesc = str(pschema.get("description") or "").strip()
            desc_part = f" — {pdesc}" if pdesc else ""
            lines.append(f"  - {_BT}{pname}{_BT} ({ptype}, {req_tag}{enum_note}){desc_part}")
    else:
        lines.append("- **Parameters:** none")
    lines.append(f"- **Example:** {_BT}{build_example_invocation(tool)}{_BT}")
    return "\n".join(lines)


def build_tool_sections() -> list[Section]:
    """Build live tool-reference sections from all currently registered tools."""
    tools = tool_registry.registered()
    ext_map = _extension_tool_info()
    grouped: dict[str, tuple[str, list[tool_registry.Tool]]] = {}

    for name in sorted(tools):
        tool = tools[name]
        cat_id, cat_title, _gate, _req = _meta_for(name, ext_map)
        if cat_id not in grouped:
            grouped[cat_id] = (cat_title, [])
        grouped[cat_id][1].append(tool)

    sections: list[Section] = []

    overview_lines = [
        f"Live snapshot of all **{len(tools)}** registered tools in Waerhouse.",
        f'Read any single tool directly via {_BT}handbook(section="tool:<name>"){_BT} or open a category section below.',
        "",
    ]
    for cat_id in _CATEGORY_ORDER:
        if cat_id not in grouped:
            continue
        cat_title, items = grouped[cat_id]
        overview_lines.append(f"### {cat_title} ({_BT}{cat_id}{_BT})")
        for t in items:
            _cid, _ct, gate, req = _meta_for(t.name, ext_map)
            first_line = (t.description or "").strip().splitlines()[0][:100]
            overview_lines.append(f"- {_BT}{t.name}{_BT} — {first_line} *(req: {req}; gate: {gate})*")
        overview_lines.append("")

    sections.append(Section(
        id="tools-overview",
        title="All Registered Tools (Live Index)",
        summary=f"Master index of all {len(tools)} live core and extension tools with gates and requirements.",
        body="\n".join(overview_lines).strip(),
        category="Tool Reference",
        order=10,
        tags=("tools", "registry", "index", "reference", "extensions"),
    ))

    order_base = 20
    for idx, cat_id in enumerate(_CATEGORY_ORDER):
        if cat_id not in grouped:
            continue
        cat_title, items = grouped[cat_id]
        body = "\n\n".join(format_tool_entry(t, ext_map) for t in items)
        tool_names = tuple(t.name for t in items)
        sections.append(Section(
            id=cat_id,
            title=cat_title,
            summary=f"{len(items)} tool(s): {', '.join(tool_names[:6])}{'…' if len(tool_names) > 6 else ''}.",
            body=body,
            category="Tool Reference",
            order=order_base + idx,
            tags=("tools",) + tool_names,
        ))

    return sections


def resolve_tool_section(section_id: str) -> Section | None:
    """Resolve tool:<name> or a bare registered tool name to a single-tool Section."""
    key = (section_id or "").strip()
    if not key:
        return None
    name = key[5:].strip() if key.lower().startswith("tool:") else key
    tool = tool_registry.get(name)
    if tool is None:
        return None
    ext_map = _extension_tool_info()
    return Section(
        id=f"tool:{tool.name}",
        title=f"Tool: {tool.name}",
        summary=(tool.description or "").strip().splitlines()[0][:120],
        body=format_tool_entry(tool, ext_map),
        category="Tool Reference",
        order=99,
        tags=("tool", tool.name),
    )
