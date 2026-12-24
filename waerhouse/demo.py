"""Demo room used by --screenshot and an empty first launch."""

from __future__ import annotations

from waerhouse.agents import PRESETS

DEMO_AGENTS = [
    {
        "id": "ada",
        "name": "Ada",
        "avatar_color": "#8B5CF6",
        "kind": "chat",
        "provider_id": "xai",
        "model": "grok-4",
        "personality": PRESETS["Helpful"],
        "temperature": 0.7,
        "max_tokens": 1024,
        "tool_search": False,
        "tool_fetch": False,
        "tool_files": False,
        "tool_shell": False,
        "tool_media": False,
        "reply_mode": "always",
        "enabled": True,
    },
    {
        "id": "bram",
        "name": "Bram",
        "avatar_color": "#34D399",
        "kind": "tools",
        "provider_id": "ollama",
        "model": "llama3.1",
        "personality": PRESETS["Researcher"],
        "temperature": 0.3,
        "max_tokens": 1024,
        "tool_search": True,
        "tool_fetch": True,
        "tool_files": True,
        "tool_shell": False,
        "tool_media": False,
        "reply_mode": "mention",
        "enabled": True,
    },
    {
        "id": "cora",
        "name": "Cora",
        "avatar_color": "#F59E0B",
        "kind": "media",
        "provider_id": "xai",
        "model": "grok-4",
        "personality": PRESETS["Blunt"],
        "temperature": 0.8,
        "max_tokens": 512,
        "tool_search": False,
        "tool_fetch": False,
        "tool_files": False,
        "tool_shell": False,
        "tool_media": True,
        "reply_mode": "mention",
        "enabled": True,
    },
]

DEMO_ROOM = {
    "id": "studio",
    "name": "Studio",
    "member_ids": ["ada", "bram", "cora"],
}


def _line(room_id: str, mid: str, role: str, speaker_id: str, name: str, color: str, text: str, kind: str = "chat") -> dict:
    return {
        "id": mid,
        "room_id": room_id,
        "role": role,
        "speaker_id": speaker_id,
        "speaker_name": name,
        "color": color,
        "text": text,
        "kind": kind,
        "media_id": "",
        "run_id": "",
    }


DEMO_MESSAGES = [
    _line("studio", "m1", "user", "user", "You", "#E4E4EA", "Ada, what should we build first?"),
    _line("studio", "m2", "agent", "ada", "Ada", "#8B5CF6", "A shared room, then tools, then pictures."),
    _line("studio", "m3", "user", "user", "You", "#E4E4EA", "@Bram look up local model servers."),
    _line("studio", "m4", "system", "bram", "Bram", "#34D399", "used 1 tool", "tool"),
    _line("studio", "m5", "agent", "bram", "Bram", "#34D399", "Ollama listens on port 11434."),
    _line("studio", "m6", "agent", "cora", "Cora", "#F59E0B", "Ask me to draw something and I will."),
]


def seed_demo(store) -> None:
    """Write the demo room when the store has no rooms yet. No network.

    This does not write a profile. An empty first launch still asks for one.
    """
    if store.list_rooms():
        return
    for row in DEMO_AGENTS:
        store.upsert_agent(dict(row))
        store.workspace_for(row["id"])
    store.upsert_room(dict(DEMO_ROOM))
    for row in DEMO_MESSAGES:
        store.append_message(dict(row))


def ensure_demo_profile(store) -> None:
    """Adult profile for headless screenshots only. A real launch does not call this."""
    from datetime import date

    from waerhouse.profile import Profile, load_profile, save_profile

    if load_profile(store.home) is not None:
        return
    save_profile(store.home, Profile("Avery", date(1990, 6, 15)))
