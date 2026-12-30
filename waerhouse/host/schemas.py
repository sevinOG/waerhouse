"""JSON shapes for the host API, and the OpenAPI document served from them."""

from __future__ import annotations

REMOTE_WARNING = "LAN only, unencrypted; don't enable on public Wi-Fi"

AGENT = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "name": {"type": "string"},
        "avatar_color": {"type": "string"},
        "avatar": {"type": "string", "description": "Hash of the agent's picture, or empty. Display only."},
        "kind": {"type": "string", "enum": ["chat", "media", "tools"]},
        "provider_id": {"type": "string"},
        "model": {"type": "string"},
        "previous_provider": {"type": "string", "description": "Provider id before Move to local runtime. Empty when not moved."},
        "previous_model": {"type": "string", "description": "Model name before Move to local runtime."},
        "personality": {"type": "string"},
        "temperature": {"type": "number"},
        "max_tokens": {"type": "integer"},
        "tool_search": {"type": "boolean"},
        "tool_fetch": {"type": "boolean"},
        "tool_files": {"type": "boolean"},
        "tool_shell": {"type": "boolean"},
        "tool_media": {"type": "boolean"},
        "tool_audio": {"type": "boolean", "description": "Audio tools (sound for a video, music, spoken lines): a class of its own."},
        "tool_video_edit": {"type": "boolean", "description": "Local ffmpeg video-editing, EDL planning, and media library tools (private build)."},
        "media_provider": {"type": "string", "enum": ["auto", "native", "local", "cloud"]},
        "audio_provider": {"type": "string", "enum": ["auto", "native", "local", "cloud"]},
        "reply_mode": {"type": "string", "enum": ["always", "mention", "auto"]},
        "enabled": {"type": "boolean"},
        "tool_swarm": {"type": "boolean", "description": "Process swarm: orchestrate small local Ollama workers."},
        "swarm_shell": {"type": "boolean", "description": "Let swarm checks run allowlisted commands in a sandbox (off by default)."},
        "swarm_worker": {"type": "boolean", "description": "Swarm worker: this local agent's model joins the worker pool of swarms."},
        "auto_approve_tools": {"type": "boolean", "description": "Skip the shell confirmation prompt unless the command must always be asked (delete, network, install)."},
        "gen": {
            "type": "object",
            "description": "This agent's own generation settings: image and video model, resolution and quality "
                           "(local_image_preset, local_video_preset, local_wan22_resolution, local_music_model: \"none\" or \"acestep\", local_voice_model: \"none\" or \"kokoro\", local_lipsync_model: \"none\" or \"latentsync\", local_voice: a Kokoro voice name such as af_heart, ...).",
        },
        "gen_v": {"type": "integer"},
        "media_backend": {"type": "string", "enum": ["auto", "local", "imagine"]},
        "media_backends_v": {"type": "integer"},
        "media_backends": {
            "type": "array",
            "description": "Ordered media backend priority. Tried first to last; falls through only when a backend is unavailable, never after a safety block.",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "enum": ["imagine", "local"]},
                    "enabled": {"type": "boolean"},
                },
                "required": ["id"],
            },
        },
    },
}

PROVIDER = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "name": {"type": "string"},
        "kind": {"type": "string", "enum": [
            "xai", "meta", "groq", "openrouter", "openai", "ollama", "llamacpp", "bridge", "eche",
        ]},
        "base_url": {"type": "string", "description": "For a bridge: the optional webhook URL."},
        "reply_timeout_s": {"type": "integer", "description": "Bridge reply timeout in seconds (default 600)."},
        "models_dir": {"type": "string", "description": "llama.cpp: folder scanned for .gguf models (default ~/models)."},
        "server_path": {"type": "string", "description": "llama.cpp: llama-server executable (default: newest found)."},
        "auto_start": {"type": "boolean", "description": "llama.cpp: start llama-server on the first chat (default on)."},
        "idle_min": {"type": "number", "description": "llama.cpp: stop the started server after this many idle minutes (default 5, 0 = never)."},
        "ctx": {"type": "integer", "description": "llama.cpp: context size for a started server (default 32768)."},
        "parallel": {"type": "integer", "description": "llama.cpp: parallel slots for a started server (default 1)."},
        "default_model": {"type": "string"},
        "key_set": {"type": "boolean"},
        "key_status": {"type": "string", "enum": ["set", "not set"]},
    },
    "description": "API keys are write-only and are never included in this object.",
}

ROOM = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "name": {"type": "string"},
        "member_ids": {"type": "array", "items": {"type": "string"}},
        "default_reply": {
            "type": "string",
            "description": "Who answers a message with no @mention: first, all, none, collab (every member, with loop guards), or an agent id.",
        },
        "max_hops": {"type": "integer"},
        "workspace": {"type": "string", "description": "Empty means this room's own folder under workspaces/rooms."},
        "sandbox_locked": {"type": "boolean"},
        "kind": {"type": "string", "description": "dm for the owner's Main room."},
    },
}

PROFILE = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "is_adult": {"type": "boolean"},
        "onboarded": {"type": "boolean"},
    },
    "description": "Name and onboarding state. The date of birth is not part of this object.",
}

MESSAGE = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "room_id": {"type": "string"},
        "role": {"type": "string"},
        "speaker_id": {"type": "string"},
        "speaker_name": {"type": "string"},
        "color": {"type": "string"},
        "text": {"type": "string"},
        "kind": {"type": "string"},
        "media_id": {"type": "string"},
        "run_id": {"type": "string"},
        "speaker_deleted": {"type": "boolean"},
    },
}

SETTINGS = {
    "type": "object",
    "properties": {
        "checker_base": {"type": "string"},
        "checker_model": {"type": "string"},
        "xai_check_model": {"type": "string"},
        "local_check_model": {"type": "string"},
        "vision_helper_model": {"type": "string"},
        "upload_style_checker": {"type": "string", "enum": ["auto", "grok", "local", "chat"]},
        "max_hops": {"type": "integer"},
        "allow_remote": {"type": "boolean"},
        "models_dir": {"type": "string"},
        "local_cpu_offload": {"type": "boolean"},
        "local_gpu_safe_mode": {"type": "boolean"},
        "local_check_on_cpu": {"type": "boolean"},
        "check_with_chat_model": {"type": "boolean"},
        "ollama_num_ctx": {"type": "integer"},
        "local_attention_slicing": {"type": "boolean"},
        "local_idle_unload_s": {"type": "integer"},
        "max_bot_chain": {"type": "integer"},
        "max_agent_turns": {"type": "integer"},
        "local_planning": {"type": "boolean"},
        "collab_max_tools_per_agent": {"type": "integer"},
        "collab_max_cloud_usd": {"type": "number"},
        "collab_repeat_threshold": {"type": "number"},
        "swarm_no_progress_rounds": {"type": "integer"},
        "close_to_tray": {"type": "boolean"},
        "eche_owner_uid": {"type": "string"},
        "main_agent_id": {"type": "string"},
        "eche_agent_id": {"type": "string"},
        "eche_room_id": {"type": "string"},
        "eche_autostart": {"type": "boolean"},
        "swarm_worker_model": {"type": "string"},
        "swarm_max_rounds": {"type": "integer"},
        "swarm_max_workers": {"type": "integer"},
        "swarm_max_minutes": {"type": "integer"},
        "swarm_task_timeout_s": {"type": "integer"},
        "swarm_worker_round_cap": {"type": "integer"},
        "swarm_vram_margin_gb": {"type": "number"},
        "swarm_ram_margin_gb": {"type": "number"},
        "swarm_command_timeout_s": {"type": "integer"},
        "swarm_orchestrator_timeout_s": {"type": "integer"},
        "gpu_vram_total_gb": {"type": "number"},
        "gpu_reserve_gb": {"type": "number"},
        "gpu_max_bypass": {"type": "integer"},
        "gpu_batch_wait": {"type": "number"},
        "data_dir": {"type": "string"},
        "remote_warning": {"type": "string"},
        "pairing_code": {"type": "string"},
        "runtime_backend": {"type": "string", "enum": ["auto", "vulkan", "hip"]},
        "runtime_port": {"type": "integer"},
        "runtime_ctx": {"type": "integer"},
        "context_compact_threshold": {
            "type": "number",
            "description": "Fraction of the context window (default 0.85) at which older chat messages are summarized.",
        },
        "runtime_flash_attn": {"type": "string", "enum": ["on", "auto", "off"]},
        "runtime_kv_type": {"type": "string", "enum": ["f16", "q8_0", "q4_0"]},
        "runtime_extra_dirs": {"type": "array", "items": {"type": "string"}},
        "runtime_import_ollama": {"type": "boolean"},
        "llamacpp_keep_alive_s": {"type": "integer", "description": "Seconds a llama.cpp model stays loaded after the last request (-1 keep loaded, 0 unload when done; default 300)."},
        "hero_thinking": {"type": "boolean"},
        "hero_bootstrap_done": {"type": "boolean"},
        "hero_tabs_seen": {
            "type": "array",
            "items": {"type": "string", "enum": ["chat", "agents", "eche", "models", "lab", "settings"]},
        },
        "lab_finetune_exe": {"type": "string"},
        "lab_wsl_distro": {"type": "string"},
        "eche_use_runtime": {"type": "boolean"},
        "eche_runtime_previous": {
            "type": "object",
            "properties": {
                "provider_backend": {"type": "string"},
                "ollama_model": {"type": "string"},
            },
        },
    },
}

SCHEMAS = {
    "Agent": AGENT,
    "Provider": PROVIDER,
    "Room": ROOM,
    "Message": MESSAGE,
    "Settings": SETTINGS,
    "Profile": PROFILE,
}


def _op(summary: str, schema: str | None = None) -> dict:
    op = {"summary": summary, "security": [{"bearer": []}]}
    if schema:
        op["responses"] = {
            "200": {
                "description": summary,
                "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{schema}"}}},
            }
        }
    return op


def openapi() -> dict:
    paths = {
        "/api/v1/agents": {"get": _op("List agents", "Agent"), "post": _op("Create an agent", "Agent")},
        "/api/v1/agents/{id}": {
            "get": _op("Get an agent", "Agent"),
            "patch": _op("Update an agent", "Agent"),
            "delete": _op("Delete an agent"),
        },
        "/api/v1/agents/{id}/test": {"post": _op("One-shot hello through the agent's provider")},
        "/api/v1/agents/{id}/tools": {"get": _op("Recent tool calls for an agent")},
        "/api/v1/providers": {"get": _op("List providers", "Provider"), "post": _op("Create a provider", "Provider")},
        "/api/v1/providers/{id}": {
            "patch": _op("Update a provider", "Provider"),
            "delete": _op("Delete a provider"),
        },
        "/api/v1/providers/{id}/key": {"post": _op("Store a provider key. The key is never returned.")},
        "/api/v1/providers/{id}/test": {"post": _op("Test a provider connection")},
        "/api/v1/providers/{id}/models": {"get": _op("List models for a provider")},
        "/api/v1/rooms": {"get": _op("List rooms", "Room"), "post": _op("Create a room", "Room")},
        "/api/v1/rooms/{id}": {
            "get": _op("Get a room", "Room"),
            "patch": _op("Update a room", "Room"),
            "delete": _op("Delete a room"),
        },
        "/api/v1/rooms/{id}/members": {"post": _op("Add a member")},
        "/api/v1/rooms/{id}/members/{agent_id}": {"delete": _op("Remove a member")},
        "/api/v1/rooms/{id}/messages": {
            "get": _op("List messages", "Message"),
            "post": _op("Post a user message and start a run", "Message"),
        },
        "/api/v1/rooms/{id}/guide": {"post": _op("Post a tab guide in the Hero DM. Host token only. No model call.")},
        "/api/v1/rooms/{id}/cancel": {"post": _op("Cancel a run")},
        "/api/v1/media/{id}": {"get": _op("Fetch generated media bytes")},
        "/api/v1/rooms/{id}/media": {"get": _op("List the media in one chat")},
        "/api/v1/rooms/{id}/media/{media_id}": {
            "get": _op("Fetch one media item of this chat"),
            "delete": _op("Delete one media item of this chat (burned from disk)"),
        },
        "/api/v1/profile": {
            "get": _op("Read the local profile", "Profile"),
            "put": _op("Save the local profile. Host token only.", "Profile"),
        },
        "/api/v1/settings": {"get": _op("Get settings", "Settings"), "patch": _op("Update settings", "Settings")},
        "/api/v1/update": {
            "get": _op("App update banner state"),
            "post": _op("Start the in-app updater. Body must include confirm: true."),
        },
        "/api/v1/update/rollback": {"post": _op("Roll back to the previous app version. confirm: true.")},
        "/api/v1/update/dismiss": {"post": _op("Dismiss the update banner for the current latest version.")},
        "/api/v1/queue": {"get": _op("Local model queue")},
        "/api/v1/status": {"get": _op("What is running now: llama-server, Ollama's loaded model, GPU queue, bridge requests, outside processes")},
        "/api/v1/bridge/bots": {"get": _op("Registered Grok Bot bridge bots (names and webhook URLs, never keys)")},
        "/api/v1/queue/{id}/cancel": {"post": _op("Cancel a queued or running local model job")},
        "/api/v1/local-media/status": {"get": _op("Local media install status")},
        "/api/v1/local-media/install": {"post": _op("Install local image support")},
        "/api/v1/local-media/download": {"post": _op("Download a local image, video, audio (video-to-audio), music, voice (text-to-speech), lip-sync, listening or inpainting mask model")},

        "/api/v1/lab/jobs": {
            "get": _op("List Lab jobs. Host token only."),
            "post": _op("Start a Lab job. The body must include confirmed set to boolean true. Host token only."),
        },
        "/api/v1/lab/jobs/{id}": {"get": _op("Lab job status. Host token only.")},
        "/api/v1/lab/jobs/{id}/log": {"get": _op("Lab job log tail. Host token only.")},
        "/api/v1/lab/jobs/{id}/cancel": {"post": _op("Cancel a Lab job. Host token only.")},
        "/api/v1/lab/jobs/{id}/resume": {"post": _op("Resume a Lab job. The body must include confirmed set to boolean true. Host token only.")},
        "/api/v1/lab/evals/{id}/vote": {"post": _op("Vote on one eval prompt. Host token only.")},
        "/api/v1/local-media/jobs/{id}": {"get": _op("Local media job progress")},
        "/api/v1/pairing-codes": {"post": _op("Mint a 6-digit pairing code. Host token only.")},
        "/api/v1/pair": {"post": _op("Trade a pairing code for a device token. No bearer token yet.")},
        "/api/v1/devices": {"get": _op("List paired devices")},
        "/api/v1/devices/{id}": {"delete": _op("Revoke a paired device")},
        "/api/v1/events": {"get": _op("WebSocket stream of room events")},
        "/api/v1/openapi.json": {"get": _op("This document")},
    }
    return {
        "openapi": "3.0.3",
        "info": {"title": "Waerhouse Host", "version": "1.0.0"},
        "paths": paths,
        "components": {
            "schemas": SCHEMAS,
            "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}},
        },
        "security": [{"bearer": []}],
    }
