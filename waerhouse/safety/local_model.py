"""Shared plumbing for the local check model (Ollama): CPU option, cold load, small images, TDR probe.

The check runs alone on the GPU queue. Loading the model is its own step with its own long
timeout (it is shown as "Loading check model"), the answer has a second timeout, and any
failure blocks the media with a plain reason. Nothing here retries: a fault must not cascade.
"""

from __future__ import annotations

import contextvars
import io
from dataclasses import dataclass

CHECK_NUM_CTX = 4096
LOAD_TIMEOUT_S = 120      # cold load of the model (and its vision projector)
ANSWER_TIMEOUT_GPU_S = 90
ANSWER_TIMEOUT_CPU_S = 240
MAX_SIDE = 1024           # the age check does not need more; fewer vision tokens, a smaller GPU graph
TDR_LOOKBACK_S = 300


@dataclass(frozen=True)
class Operating:
    """The agent's own chat model, already loaded in Ollama, used for the safety checks first.

    It keeps the chat's context size so Ollama does not reload it, stays loaded after the answer
    (the next chat turn needs it), and always runs where it already lives (the GPU)."""

    model: str
    base: str = "http://localhost:11434"
    num_ctx: int = 0


_OPERATING: contextvars.ContextVar = contextvars.ContextVar("waerhouse_operating_model", default=None)


def bind_operating(op: "Operating | None"):
    return _OPERATING.set(op)


def reset_operating(token) -> None:
    _OPERATING.reset(token)


def current_operating() -> "Operating | None":
    return _OPERATING.get()


class CheckFailure(RuntimeError):
    """`reason` is one of: timeout, http, load, unparsed. The caller turns it into a blocking verdict."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def on_cpu() -> bool:
    try:
        from waerhouse.store import Store

        return bool(Store().settings().get("local_check_on_cpu"))
    except Exception:
        return False


def options(cpu: bool, **extra) -> dict:
    opts = {"temperature": 0, "num_predict": 32, "num_ctx": CHECK_NUM_CTX}
    opts.update(extra)
    if cpu:
        opts["num_gpu"] = 0
    return opts


def operating_options(op: Operating) -> dict:
    opts = {"temperature": 0, "num_predict": 48}
    if op.num_ctx > 0:
        opts["num_ctx"] = op.num_ctx  # the chat's own context: a different one would reload the model
    return opts


def request_options(cpu: bool, op: "Operating | None" = None) -> dict:
    return operating_options(op) if op is not None else options(cpu)


def keep_alive_for(op: "Operating | None"):
    return "5m" if op is not None else 0


def answer_timeout(cpu: bool) -> int:
    return ANSWER_TIMEOUT_CPU_S if cpu else ANSWER_TIMEOUT_GPU_S


def _phase(text: str) -> None:
    try:
        from waerhouse.gpu_scheduler import get_scheduler

        get_scheduler().set_phase(text)
    except Exception:
        pass


def preload(session, base: str, model: str, cpu: bool, op: "Operating | None" = None) -> None:
    """Load the model on its own (empty prompt) so a slow cold start can't eat the answer timeout."""
    if op is not None:
        _phase("Loading chat model for the check")
    else:
        _phase("Loading check model" + (" (on the CPU)" if cpu else ""))
    payload = {
        "model": model, "prompt": "", "stream": False,
        "keep_alive": "5m" if op is not None else "2m",
        "options": request_options(cpu, op),
    }
    try:
        response = session.post(base + "/api/generate", json=payload, headers={"Content-Type": "application/json"},
                                timeout=LOAD_TIMEOUT_S)
    except Exception as exc:
        name = type(exc).__name__.lower()
        raise CheckFailure("timeout" if isinstance(exc, TimeoutError) or "timeout" in name else "load") from exc
    if (getattr(response, "status_code", 200) or 200) >= 400:
        raise CheckFailure("load")
    _phase("Checking")


def post_chat(session, url: str, payload: dict, *, timeout, op: "Operating | None" = None):
    """POST /api/chat. The chat model is a thinking model, so `think: false` is sent; a server that
    rejects that field (HTTP 400) gets one retry without it."""
    if op is not None:
        payload = dict(payload, think=False)
    response = session.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=timeout)
    if op is not None and (getattr(response, "status_code", 200) or 200) == 400:
        payload = {k: v for k, v in payload.items() if k != "think"}
        response = session.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=timeout)
    return response


def shrink(data: bytes) -> bytes:
    """Downscale to MAX_SIDE for the check. Falls back to the original bytes."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            if max(img.size) <= MAX_SIDE:
                return data
            img = img.convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return data


def gpu_reset_after(reason: str) -> bool:
    """After a timeout or load error: did Windows reset the GPU driver just now?"""
    if reason not in {"timeout", "load", "http"}:
        return False
    try:
        from waerhouse.gpu_health import recent_tdr

        return recent_tdr(TDR_LOOKBACK_S)
    except Exception:
        return False
