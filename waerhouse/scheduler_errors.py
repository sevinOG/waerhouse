"""Waerhouse Scheduler Protocol v1 — error code enum and HTTP mapping.

Every failure carries a stable kebab-case (or legacy Eche) string code, an HTTP
status code, a retryability flag, and a plain user-safe message with no paths,
keys, or stack traces.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

PROTOCOL_VERSION = 1


class SchedulerErrorCode(str, Enum):
    # Existing Eche / GPU failure codes
    IDLE_UNLOAD_FAILED = "idle-unload-failed"
    MODEL_TOO_BIG = "model-too-big"
    LLAMA_DOES_NOT_FIT = "llama-does-not-fit"
    LLAMA_LOAD_FAILED = "llama-load-failed"
    NO_ROOM = "no-room"
    RESIDENCY_UNKNOWN = "residency-unknown"
    GPU_SHARE_TIMEOUT = "gpu-share-timeout"
    GPU_LOCK_TIMEOUT = "gpu-lock-timeout"
    GPU_LOCK_PATH_CHANGED = "gpu-lock-path-changed"
    CHAT_SERVER_ELSEWHERE = "chat-server-elsewhere"
    CHECKER_MODEL_MISMATCH = "checker-model-mismatch"
    CHECKER_UNFIT = "checker-unfit"
    CHECKER_PARTIAL_OFFLOAD = "checker-partial-offload"
    CHECKER_HEALTH = "checker-health"
    CHECKER_UNAVAILABLE = "checker_unavailable"

    # Scheduler / Broker protocol codes
    UNAUTHORIZED = "unauthorized"
    INVALID_REQUEST = "invalid-request"
    UNKNOWN_CLIENT = "unknown-client"
    JOB_NOT_FOUND = "job-not-found"
    COMMAND_NOT_FOUND = "command-not-found"
    INVALID_STATE_TRANSITION = "invalid-state-transition"
    LEASE_EXPIRED = "lease-expired"
    LEASE_MISMATCH = "lease-mismatch"
    QUEUE_TIMEOUT = "queue-timeout"
    QUEUE_FULL = "queue-full"
    CLIENT_DISCONNECTED = "client-disconnected"
    BROKER_SHUTTING_DOWN = "broker-shutting-down"
    INTERNAL_ERROR = "internal-error"


@dataclass(frozen=True)
class ErrorMeta:
    http_status: int
    retryable: bool
    plain_message: str


ERROR_META: dict[SchedulerErrorCode, ErrorMeta] = {
    SchedulerErrorCode.IDLE_UNLOAD_FAILED: ErrorMeta(
        503, True, "Target failed to unload idle model(s) on request."
    ),
    SchedulerErrorCode.MODEL_TOO_BIG: ErrorMeta(
        422, False, "Model VRAM requirement exceeds total GPU VRAM budget even when empty."
    ),
    SchedulerErrorCode.LLAMA_DOES_NOT_FIT: ErrorMeta(
        422, False, "Local model does not fit on the GPU with current offload/context settings."
    ),
    SchedulerErrorCode.LLAMA_LOAD_FAILED: ErrorMeta(
        502, True, "Local model server failed to start or become ready."
    ),
    SchedulerErrorCode.NO_ROOM: ErrorMeta(
        503, True, "Free GPU memory remained insufficient after unload attempt."
    ),
    SchedulerErrorCode.RESIDENCY_UNKNOWN: ErrorMeta(
        503, True, "GPU residency could not be verified, so nothing was swapped."
    ),
    SchedulerErrorCode.GPU_SHARE_TIMEOUT: ErrorMeta(
        504, True, "Peer did not yield the GPU within the deadline."
    ),
    SchedulerErrorCode.GPU_LOCK_TIMEOUT: ErrorMeta(
        504, True, "Legacy GPU lock acquisition timed out."
    ),
    SchedulerErrorCode.GPU_LOCK_PATH_CHANGED: ErrorMeta(
        409, False, "Legacy GPU lock path changed mid-request."
    ),
    SchedulerErrorCode.CHAT_SERVER_ELSEWHERE: ErrorMeta(
        409, False, "Another instance of this client already holds the local chat server."
    ),
    SchedulerErrorCode.CHECKER_MODEL_MISMATCH: ErrorMeta(
        503, False, "Safety image checker model file does not match the expected size/hash."
    ),
    SchedulerErrorCode.CHECKER_UNFIT: ErrorMeta(
        503, False, "Safety image checker does not fit on the GPU."
    ),
    SchedulerErrorCode.CHECKER_PARTIAL_OFFLOAD: ErrorMeta(
        503, False, "Safety image checker could not load fully onto the GPU."
    ),
    SchedulerErrorCode.CHECKER_HEALTH: ErrorMeta(
        503, True, "Safety image checker did not become ready."
    ),
    SchedulerErrorCode.CHECKER_UNAVAILABLE: ErrorMeta(
        503, True, "Safety checker failed or could not run (distinct from a content block)."
    ),
    SchedulerErrorCode.UNAUTHORIZED: ErrorMeta(
        401, False, "Sign in with a pairing code."
    ),
    SchedulerErrorCode.INVALID_REQUEST: ErrorMeta(
        400, False, "Malformed JSON or invalid request fields."
    ),
    SchedulerErrorCode.UNKNOWN_CLIENT: ErrorMeta(
        404, True, "Client is not registered with the scheduler broker."
    ),
    SchedulerErrorCode.JOB_NOT_FOUND: ErrorMeta(
        404, False, "No scheduler job with that id."
    ),
    SchedulerErrorCode.COMMAND_NOT_FOUND: ErrorMeta(
        404, False, "No broker command with that id."
    ),
    SchedulerErrorCode.INVALID_STATE_TRANSITION: ErrorMeta(
        409, False, "Operation is not valid for the job's current state."
    ),
    SchedulerErrorCode.LEASE_EXPIRED: ErrorMeta(
        410, True, "Job lease expired due to missed heartbeats."
    ),
    SchedulerErrorCode.LEASE_MISMATCH: ErrorMeta(
        409, False, "Supplied lease_id does not match the active lease."
    ),
    SchedulerErrorCode.QUEUE_TIMEOUT: ErrorMeta(
        504, True, "Job waited longer than its max_wait_s ceiling."
    ),
    SchedulerErrorCode.QUEUE_FULL: ErrorMeta(
        503, True, "Scheduler queue reached its safety capacity limit."
    ),
    SchedulerErrorCode.CLIENT_DISCONNECTED: ErrorMeta(
        410, True, "Client disconnected or unregistered."
    ),
    SchedulerErrorCode.BROKER_SHUTTING_DOWN: ErrorMeta(
        503, True, "Waerhouse scheduler broker is shutting down."
    ),
    SchedulerErrorCode.INTERNAL_ERROR: ErrorMeta(
        500, True, "Unexpected scheduler broker error."
    ),
}


def parse_error_code(value: str | SchedulerErrorCode | None) -> SchedulerErrorCode | None:
    if value is None or value == "":
        return None
    if isinstance(value, SchedulerErrorCode):
        return value
    try:
        return SchedulerErrorCode(str(value))
    except ValueError:
        return None


def error_meta(code: SchedulerErrorCode | str) -> ErrorMeta:
    parsed = parse_error_code(code)
    if parsed is None:
        return ERROR_META[SchedulerErrorCode.INTERNAL_ERROR]
    return ERROR_META[parsed]


class BrokerError(Exception):
    """Typed protocol error returned by the scheduler broker."""

    def __init__(self, code: SchedulerErrorCode | str, detail: str = ""):
        parsed = parse_error_code(code) or SchedulerErrorCode.INTERNAL_ERROR
        meta = ERROR_META[parsed]
        self.code: SchedulerErrorCode = parsed
        self.http_status: int = meta.http_status
        self.retryable: bool = meta.retryable
        self.detail: str = detail or meta.plain_message
        super().__init__(f"{self.code.value}: {self.detail}")

    def to_dict(self, ts: float | None = None) -> dict:
        return {
            "error": self.code.value,
            "detail": self.detail,
            "retryable": self.retryable,
            "protocol_version": PROTOCOL_VERSION,
            "ts": float(time.time() if ts is None else ts),
        }
