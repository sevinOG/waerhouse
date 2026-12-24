"""Keys the main agent may read or write. Nothing outside this table is visible to it."""

from __future__ import annotations

# key -> (type, bounds, description)
# bounds is (min, max) for numbers, a set of strings for enums, or None.
WAERHOUSE = {
    "max_hops": ("int", (0, 8), "How many reply rounds a room may take."),
    "collab_max_cloud_usd": ("float", (0.0, 100.0), "Cloud spend cap for a Collaboration run, when it can be measured."),
    "local_idle_unload_s": ("int", (0, 86400), "Unload an idle local model after this many seconds."),
    "close_to_tray": ("bool", None, "Closing the window leaves Waerhouse running in the tray."),
    "check_with_chat_model": ("bool", None, "Let a vision chat model run the safety check first."),
    "local_planning": ("bool", None, "A local agent lists its tools before it acts."),
    "collab_max_tools_per_agent": ("int", (1, 100), "Tool calls one agent may make in a Collaboration run."),
    "collab_repeat_threshold": ("float", (0.0, 1.0), "How similar a repeat must be before a Collaboration run pauses."),
    "max_bot_chain": ("int", (0, 50), "Cap on agent-to-agent replies."),
    "max_agent_turns": ("int", (1, 20), "Turns one agent may take in a run outside Collaboration mode."),
    "runtime_ctx": ("int", (2048, 131072), "Context length for the local runtime."),
    "context_compact_threshold": (
        "float", (0.5, 0.95),
        "Fraction of the model context window filled before older chat messages are summarized.",
    ),
    "runtime_flash_attn": ("enum", {"on", "auto", "off"}, "Flash attention for the local runtime."),
    "runtime_kv_type": ("enum", {"f16", "q8_0", "q4_0"}, "KV cache type for the local runtime."),
    "llamacpp_keep_alive_s": ("int", (-1, 604800),
                              "Seconds a local runtime model stays loaded after its last request (-1 keep loaded, "
                              "0 unload when done)."),
    "hero_thinking": ("bool", None, "Hero shows its reasoning."),
}

AGENT = {
    "reply_mode": ("enum", {"always", "mention", "auto"}, "When this agent speaks."),
    "enabled": ("bool", None, "Whether this agent answers."),
    "temperature": ("float", (0.0, 2.0), "How varied this agent's replies are."),
}

ECHE = {
    "admin_tools": ("bool", None, "Eche admin tools on Discord."),
    "default_tools": ("bool", None, "Eche default tools on Discord."),
    "tool_web_search": ("bool", None, "Eche may search the web."),
    "tool_thread": ("bool", None, "Eche may open a thread."),
    "tool_context_raw": ("bool", None, "Eche may read raw channel context."),
    "prompt_episodic": ("bool", None, "Eche includes episodic memory in prompts."),
    "channel_completion_tokens": ("int", (16, 8192), "Reply length in a channel."),
    "thread_completion_tokens": ("int", (16, 8192), "Reply length in a thread."),
    "reasoning_cloud": ("bool", None, "Reasoning on the cloud provider."),
    "reasoning_openrouter": ("bool", None, "Reasoning on OpenRouter."),
    "reasoning_ollama": ("bool", None, "Reasoning on Ollama."),
    "reasoning_budget": ("int", (0, 100000), "Reasoning token budget."),
}

# Never readable or writable, even if a caller names them. Listed so a test can check the fence.
FORBIDDEN = {
    "eche_owner_uid",
    "owner_id",
    "discord_token",
    "inf_api_key",
    "openrouter_api_key",
    "xai_api_key",
    "gemini_api_key",
    "unique_key",
    "unique_key_hint",
    "asset_enabled",
    "asset_owner_only",
    "asset_adult_enabled",
    "asset_approval_enabled",
    "allow_remote",
    "checker_model",
    "xai_check_model",
    "local_check_model",
    "checker_base",
    "upload_style_checker",
    "models_dir",
    "server_path",
    "base_url",
    "eche_use_runtime",
    "runtime_port",
    "runtime_extra_dirs",
    "runtime_backend",
    "runtime_import_ollama",
    "hero_bootstrap_done",
    "hero_tabs_seen",
    "lab_finetune_exe",
    "lab_wsl_distro",
}


def parse_agent_key(key: str) -> tuple[str, str] | None:
    """agent.<id>.<field> or None."""
    parts = str(key or "").split(".")
    if len(parts) != 3 or parts[0] != "agent" or parts[2] not in AGENT:
        return None
    if not parts[1]:
        return None
    return parts[1], parts[2]


def describe(key: str) -> dict | None:
    agent = parse_agent_key(key)
    if agent is not None:
        _id, field = agent
        kind, bounds, text = AGENT[field]
        return {"key": key, "type": kind, "bounds": bounds, "description": text}
    if key in WAERHOUSE:
        kind, bounds, text = WAERHOUSE[key]
        return {"key": key, "type": kind, "bounds": bounds, "description": text}
    if key in ECHE:
        kind, bounds, text = ECHE[key]
        return {"key": key, "type": kind, "bounds": bounds, "description": text}
    return None


def coerce(key: str, value):
    """Return the stored value, or raise ValueError."""
    spec = describe(key)
    if spec is None or key in FORBIDDEN:
        raise ValueError("unknown setting")
    kind = spec["type"]
    bounds = spec["bounds"]
    if kind == "bool":
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"1", "true", "yes", "on"}:
                return True
            if low in {"0", "false", "no", "off"}:
                return False
            raise ValueError("expected true or false")
        return bool(value)
    if kind == "int":
        number = int(value)
        lo, hi = bounds
        if number < lo or number > hi:
            raise ValueError(f"out of range {lo}..{hi}")
        return number
    if kind == "float":
        number = float(value)
        lo, hi = bounds
        if number < lo or number > hi:
            raise ValueError(f"out of range {lo}..{hi}")
        return number
    if kind == "enum":
        text = str(value or "").strip()
        if text not in bounds:
            raise ValueError("not an allowed value")
        return text
    raise ValueError("unknown setting")
