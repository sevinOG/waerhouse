"""Agent records. What an agent can do is a set of toolset checkboxes (search, fetch, files, shell, media).

`kind` (chat, media, tools) is the old dropdown. It is kept in the record only as a summary of the
checkboxes (and for older readers); nothing decides behaviour from it any more. A record saved before
the dropdown went away (toolsets_v 0) is migrated once with the old rules, so nothing changes for it."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from waerhouse.media_backends import ORDER_VERSION, legacy_value, normalize_backends
from waerhouse.ui.theme import ACCENT

# The same labels the desktop agent editor shows. The phone editor reads these rather than a second list.
REPLY_LABELS = (
    ("Always", "always"),
    ("When @mentioned", "mention"),
    ("Auto", "auto"),
)
AGENT_COLORS = [ACCENT, "#34D399", "#F59E0B", "#60A5FA", "#F472B6", "#E4E4EA"]

PRESETS = {
    "Helpful": "You are a helpful teammate in a group chat. Be clear, warm, and practical.",
    "Blunt": "You are direct. Short answers, no fluff, and no flattery.",
    "Comedian": "You are funny. A light joke, then the useful point.",
    "Researcher": "You are a careful researcher. Say what you looked up and when you are unsure.",
}

KINDS = ("chat", "media", "tools")
REPLY_MODES = ("always", "mention", "auto")
TOOLSETS_V = 1  # 1 = the checkboxes are the truth; 0 = saved with the Kind dropdown
TOOL_KEYS = ("tool_search", "tool_fetch", "tool_files", "tool_shell", "tool_media", "tool_audio", "tool_phone", "tool_video_edit")


@dataclass
class Agent:
    id: str
    name: str
    avatar_color: str = ACCENT
    kind: str = "chat"
    provider_id: str = ""
    model: str = ""
    personality: str = ""
    temperature: float = 0.7
    max_tokens: int = 1024
    tool_search: bool = False
    tool_fetch: bool = False
    tool_files: bool = False
    tool_shell: bool = False
    tool_media: bool = False
    tool_audio: bool = False  # Audio tools (sound for a video, music, spoken lines): a class of its own, independent of tool_media
    tool_phone: bool = False  # Phone control: tap, type, and read the screen. Off until the user checks it.
    tool_video_edit: bool = False  # Local ffmpeg video-editing & EDL tools (private build only).
    media_provider: str = "auto"  # Media tools (image, video): auto | native | local | cloud (see media_providers)
    audio_provider: str = "auto"  # Audio tools (sound, music, voice): the same choices
    reply_mode: str = "auto"
    enabled: bool = True
    media_backend: str = "auto"
    media_backends: list = field(default_factory=list)
    media_backends_v: int = 0  # 2 = saved after local became the default order
    toolsets_v: int = 0  # 1 = saved with toolset checkboxes only (no Kind dropdown)
    gen: dict = field(default_factory=dict)  # this agent's own image/video models, resolution and quality settings
    gen_v: int = 0  # 1 = the agent owns its generation settings (copied from the old global ones once)
    auto_approve_tools: bool = False  # skip the shell confirm prompt unless always_ask says otherwise
    tool_swarm: bool = False  # Process swarm: this agent can orchestrate small local workers (process_swarm)
    swarm_shell: bool = False  # its swarm workers' checks may run allowlisted commands in a sandbox (user-only switch)
    swarm_worker: bool = False  # a swarm worker: its local model and temperature join the worker pool of any swarm
    bridge_bot: str = ""  # Grok Bot bridge provider: the registered bot (bridge/bots.json id) this agent pings
    unique_key: bool = False  # this agent has its own API key (in the keyring, see agent_keys); it overrides the provider's
    unique_key_hint: str = ""  # masked suffix of that key ("…7f3a"), never the key

    def to_dict(self) -> dict:
        row = asdict(self)
        row["kind"] = self.kind if self.kind in KINDS else "chat"
        row["toolsets_v"] = int(self.toolsets_v or 0)
        row["reply_mode"] = self.reply_mode if self.reply_mode in REPLY_MODES else "auto"
        legacy = self.media_backend if self.media_backend in {"auto", "local", "imagine"} else "auto"
        row["media_backends"] = normalize_backends(self.media_backends, legacy, self.media_backends_v)
        row["media_backends_v"] = ORDER_VERSION
        row["media_backend"] = legacy_value(row["media_backends"])
        row["temperature"] = float(self.temperature)
        row["max_tokens"] = int(self.max_tokens)
        from waerhouse.media_providers import normalize_choice

        row["media_provider"] = normalize_choice(self.media_provider)
        row["audio_provider"] = normalize_choice(self.audio_provider)
        for key in ("tool_search", "tool_fetch", "tool_files", "tool_shell", "tool_media", "tool_audio", "tool_phone", "tool_video_edit",
                    "enabled", "auto_approve_tools", "tool_swarm", "swarm_shell", "swarm_worker", "unique_key"):
            row[key] = bool(row[key])
        row["unique_key_hint"] = str(self.unique_key_hint or "")[:12] if self.unique_key else ""
        apply_kind_limits(row)
        from waerhouse.localgen.gen_settings import GEN_VERSION, normalize_gen, with_audio_defaults

        row["gen"] = normalize_gen(self.gen)
        if row["tool_audio"]:
            row["gen"] = with_audio_defaults(row["gen"])
        row["gen_v"] = GEN_VERSION
        return row


def migrate_toolsets(row: dict) -> dict:
    """Records saved with the Kind dropdown get the checkbox set that kind implied (chat: none; media:
    media only; tools: the tool boxes, no media), once. After that the checkboxes are the truth."""
    if int(row.get("toolsets_v") or 0) >= TOOLSETS_V:
        return row
    kind = row.get("kind") or "chat"
    if kind == "chat":
        for key in TOOL_KEYS:
            row[key] = False
    elif kind == "media":
        for key in TOOL_KEYS:
            row[key] = key == "tool_media"
    else:
        row["tool_media"] = False
        row["tool_shell"] = bool(row.get("tool_shell"))
    row["toolsets_v"] = TOOLSETS_V
    return row


def derive_kind(row: dict) -> str:
    """A summary word for the checkboxes: media if media or audio is on, tools if any other is, else chat."""
    if row.get("tool_media") or row.get("tool_audio"):
        return "media"
    if any(row.get(key) for key in TOOL_KEYS):
        return "tools"
    return "chat"


def apply_kind_limits(row: dict, *, media_ok: bool = True) -> dict:
    """Normalise a record: migrate an old one, apply the age gate (no media toolset for under-18), and
    set `kind` as a summary of the checkboxes. Kept under its old name for callers."""
    migrate_toolsets(row)
    for key in TOOL_KEYS:
        row[key] = bool(row.get(key))
    if not media_ok:
        row["tool_media"] = False
        row["tool_audio"] = False
    row["kind"] = derive_kind(row)
    return row


def agent_from_dict(data: dict) -> Agent:
    known = {item.name for item in fields(Agent)}
    clean = {key: value for key, value in (data or {}).items() if key in known}
    agent = Agent(**clean)
    return Agent(**agent.to_dict())
