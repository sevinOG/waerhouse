"""Register tools and run one call."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolResult:
    text: str = ""
    ran: bool = False
    name: str = ""
    declined: bool = False
    status: str = ""
    notice: str = ""  # one plain line for the room: why it was blocked or failed (never a rule or prompt text)
    notice_label: str = ""  # 'Blocked' or 'Failed' (empty: 'Not available')
    info: str = ""    # a plain FYI line for the room (e.g. media came from the fallback backend)
    for_model: str = ""  # what the model is told about a finished tool run (instead of the bare result)
    meta: dict = field(default_factory=dict)  # facts about made media for the chat record (prompt, audio_of, ...)


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}})


_TOOLS: dict[str, Tool] = {}


def register(tool: Tool) -> None:
    _TOOLS[tool.name] = tool


def get(name: str) -> Tool | None:
    return _TOOLS.get(name)


def registered() -> dict[str, Tool]:
    return dict(_TOOLS)


def specs_for(names: list[str]) -> list[dict]:
    specs = []
    for name in names:
        tool = _TOOLS.get(name)
        if tool is None:
            continue
        specs.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        })
    return specs


def execute(name: str, arguments: dict, context: dict) -> ToolResult:
    tool = _TOOLS.get(name)
    if tool is None:
        return ToolResult(text="Unknown tool.", name=name, declined=True, status="not_allowed")
    try:
        result = tool.handler(context, arguments or {})
    except Exception as exc:
        return ToolResult(
            text=f"Tool failed: {type(exc).__name__}", name=name, ran=False, status="error",
            notice=f"the {display_name(name)} tool failed ({type(exc).__name__})",
        )
    if not isinstance(result, ToolResult):
        result = ToolResult(text=str(result), name=name, ran=True)
    result.name = result.name or name
    return result


def display_name(name: str) -> str:
    shown = {
        "web_search": "search",
        "web_fetch": "fetch",
        "files_read": "files",
        "files_edit": "files",
        "files_write": "files",
        "files_list": "files",
        "shell": "shell",
        "make_media": "media",
        "add_audio": "audio",
        "make_music": "music",
        "add_voice": "voice",
        "lip_sync": "lipsync",
        "watch_video": "watch",
        "process_swarm": "swarm",
        "phone_screen": "phone",
        "phone_tap": "phone tap",
        "phone_type": "phone type",
        "phone_swipe": "phone swipe",
        "phone_scroll": "phone scroll",
        "phone_global": "phone",
        "phone_open_app": "phone app",
        "phone_launch_app": "phone app",
        "phone_open_url": "phone link",
        "phone_wait_for": "phone",
        "phone_screenshot": "phone screenshot",
        "discord_channels": "discord",
        "discord_post": "discord",
        "media_list": "media library",
        "media_probe": "probe media",
        "video_edit": "video edit",
        "video_auto_edit": "auto edit",
        "media_job_status": "media job",
        "video_contact_sheet": "contact sheet",
        "video_plan_edit": "plan edit",
        "video_qa_check": "video qa",
        "handbook": "handbook",
        "handbook_search": "handbook search",
    }.get(name, name)
    clean = "".join(ch for ch in shown if ch.isalnum() or ch in "_-")[:32]
    return clean or "tool"


def tool_line(agent_name: str, name: str) -> str:
    who = (agent_name or "Agent").strip() or "Agent"
    return f"*{who}* used *{display_name(name)}*!"


def used_tools_line(n: int) -> str:
    """One compact chat line for a turn that ran tools. Empty when n < 1."""
    try:
        count = int(n)
    except (TypeError, ValueError):
        count = 0
    if count <= 0:
        return ""
    return f"used {count} tool" if count == 1 else f"used {count} tools"
