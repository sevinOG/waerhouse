"""Protocol v1 constants from docs/SCHEDULER_PROTOCOL.md (wh-sched-contract).

High-level job events still use the sketch names ``queued|started|done|error``.
Wire events use the contract names (``job.queued``, ``job.granted``, ...).
"""

from __future__ import annotations

PROTOCOL_VERSION = 1
PROTOCOL_ID = "scheduler-v1"

KIND_RESOURCE = {
    "chat": "gpu",
    "media": "gpu",
    "asset": "cpu",
    "summary": "cpu",
}

ERROR_CODES = (
    "idle-unload-failed",
    "model-too-big",
    "llama-does-not-fit",
    "llama-load-failed",
    "no-room",
    "residency-unknown",
    "gpu-share-timeout",
    "gpu-lock-timeout",
    "gpu-lock-path-changed",
    "chat-server-elsewhere",
    "checker-model-mismatch",
    "checker-unfit",
    "checker-partial-offload",
    "checker-health",
    "checker_unavailable",
    "unauthorized",
    "invalid-request",
    "unknown-client",
    "job-not-found",
    "command-not-found",
    "invalid-state-transition",
    "lease-expired",
    "lease-mismatch",
    "queue-timeout",
    "queue-full",
    "client-disconnected",
    "broker-shutting-down",
    "internal-error",
)

# Sketch codes kept as aliases so older callers still match.
SKETCH_ERROR_ALIASES = {
    "queue_full": "queue-full",
    "queue_wait_timeout": "queue-timeout",
    "gpu_busy": "queued",  # contract: busy is not an error; work is queued
    "no_vram": "no-room",
    "llama_server_down": "llama-load-failed",
    "model_mismatch": "checker-model-mismatch",
    "timeout": "queue-timeout",
    "checker_unavailable": "checker_unavailable",
    "safety_blocked": "invalid-request",
    "bad_signature": "unauthorized",
    "cancelled_by_user": "cancelled",
}

RETRYABLE = {
    "idle-unload-failed": True,
    "llama-load-failed": True,
    "no-room": True,
    "residency-unknown": True,
    "gpu-share-timeout": True,
    "gpu-lock-timeout": True,
    "checker-health": True,
    "checker_unavailable": True,
    "unknown-client": True,
    "lease-expired": True,
    "queue-timeout": True,
    "queue-full": True,
    "client-disconnected": True,
    "broker-shutting-down": True,
    "internal-error": True,
}

PATHS = {
    "register": "/api/v1/clients/register",
    "unregister": "/api/v1/clients/{client_id}",
    "jobs": "/api/v1/jobs",
    "job": "/api/v1/jobs/{job_id}",
    "ack": "/api/v1/jobs/{job_id}/ack",
    "heartbeat": "/api/v1/jobs/{job_id}/heartbeat",
    "release": "/api/v1/jobs/{job_id}/release",
    "cancel": "/api/v1/jobs/{job_id}/cancel",
    "events": "/api/v1/events",
    "poll": "/api/v1/events/poll",
    "clear": "/api/v1/commands/clear-idle-weights",
    "command_ack": "/api/v1/commands/{command_id}/ack",
}

DEFAULT_HEARTBEAT_S = 10.0
DEFAULT_LEASE_TTL_S = 30.0
DEFAULT_WAIT_TIMER_S = 5.0
# Bridge replies may take up to 600 s (providers/bridge.py). Job leases are
# kept alive with heartbeats; a queue wait is not bound to that deadline.
BRIDGE_REPLY_DEADLINE_S = 600.0


def canonical_error(code: str) -> str:
    text = str(code or "").strip()
    return SKETCH_ERROR_ALIASES.get(text, text)


def is_retryable(code: str, fallback: bool | None = None) -> bool:
    mapped = canonical_error(code)
    if mapped in RETRYABLE:
        return RETRYABLE[mapped]
    if fallback is not None:
        return bool(fallback)
    return False


def origin_to_channel_hint(origin: dict | None) -> dict | None:
    """Map the sketch ``origin`` object onto the contract ``channel_hint``."""
    if not isinstance(origin, dict) or not origin:
        return None
    hint: dict = {}
    channel = origin.get("discord_channel_id") or origin.get("channel_id")
    message = origin.get("discord_message_id") or origin.get("message_id")
    room = origin.get("room_id")
    if channel or message:
        hint["platform"] = "discord"
        if channel:
            hint["channel_id"] = str(channel)
        if message:
            hint["message_id"] = str(message)
        thread = origin.get("thread_id")
        if thread:
            hint["thread_id"] = str(thread)
    elif room:
        hint["platform"] = "waerhouse"
        hint["channel_id"] = str(room)
        hint["label"] = str(origin.get("label") or room)
    for key, value in origin.items():
        if key in {
            "discord_channel_id",
            "discord_message_id",
            "channel_id",
            "message_id",
            "thread_id",
            "room_id",
            "label",
        }:
            continue
        hint[str(key)] = value
    return hint or None


def vram_mb_to_bytes(est_vram_mb) -> int | None:
    if est_vram_mb is None or est_vram_mb is False:
        return None
    try:
        mb = float(est_vram_mb)
    except (TypeError, ValueError):
        return None
    if mb < 0:
        return None
    return int(mb * 1024 * 1024)
