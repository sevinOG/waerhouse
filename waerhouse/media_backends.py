"""Per-agent media backend priority list and fallback.

An agent keeps an ordered list of backends, each enabled or not. A generation tries
the enabled backends in order and moves on only when a backend is *unavailable*
(not installed, weights missing, out of memory, load timeout, network or API error).
A safety refusal (prompt check, output check, checker error, audit failure, minor
profile) always stops the whole request. It is never retried on another backend.
"""

from __future__ import annotations

import logging

log = logging.getLogger("waerhouse.media")

# id -> label, supported kinds. Output checking stays with each provider's media_source:
# imagine -> separate Grok check model, local -> small vision model through Ollama.
BACKENDS = {
    "imagine": {"label": "Imagine (xAI)", "kinds": ("image", "video")},
    "local": {"label": "Local (built-in SDXL / Wan)", "kinds": ("image", "video")},
}
# Local SDXL / Wan on the GPU first; Imagine only when the user picks it first, or as an
# explicit fallback after local could not run. (The old "auto" put Imagine first.)
DEFAULT_ORDER = ("local", "imagine")
OLD_DEFAULT_ORDER = ("imagine", "local")
ORDER_VERSION = 2  # agents saved before this had the old Imagine-first default

# SafetyRefusal categories that mean "this backend could not run", not "blocked".
FALLBACK_CATEGORIES = {"backend", "unreadable-output"}


def legacy_to_list(value) -> list[dict]:
    text = str(value or "auto").strip().lower()
    if text == "local":
        return [{"id": "local", "enabled": True}, {"id": "imagine", "enabled": False}]
    if text == "imagine":
        return [{"id": "imagine", "enabled": True}, {"id": "local", "enabled": False}]
    return [{"id": name, "enabled": True} for name in DEFAULT_ORDER]


def normalize_backends(value, legacy="auto", version: int = ORDER_VERSION) -> list[dict]:
    """Ordered [{id, enabled}] covering every known backend once.

    Unknown ids and duplicates are dropped. Known backends missing from `value` are
    appended disabled. A missing or empty value falls back to the old single setting.

    `version` below ORDER_VERSION marks a list saved before local became the default: exactly the
    old default (Imagine then Local, both on) is that default, not a choice, so Local goes first.
    """
    if not isinstance(value, (list, tuple)) or not value:
        return legacy_to_list(legacy)
    out: list[dict] = []
    seen: set[str] = set()
    for item in value:
        if isinstance(item, str):
            name, enabled = item, True
        elif isinstance(item, dict):
            name, enabled = item.get("id"), item.get("enabled", True)
        else:
            continue
        name = str(name or "").strip().lower()
        if name not in BACKENDS or name in seen:
            continue
        seen.add(name)
        out.append({"id": name, "enabled": enabled is True or str(enabled).lower() == "true"})
    if not out:
        return legacy_to_list(legacy)
    for name in BACKENDS:
        if name not in seen:
            out.append({"id": name, "enabled": False})
    if int(version or 0) < ORDER_VERSION and [(i["id"], i["enabled"]) for i in out] == [(n, True) for n in OLD_DEFAULT_ORDER]:
        out = [{"id": n, "enabled": True} for n in DEFAULT_ORDER]
    return out


def legacy_value(backends: list[dict]) -> str:
    """The old single `media_backend` value that matches a list (kept for old readers)."""
    on = [item["id"] for item in backends if item.get("enabled")]
    if len(on) == 1:
        return on[0]
    return "auto"


def agent_backends(agent) -> list[dict]:
    if isinstance(agent, dict):
        return normalize_backends(
            agent.get("media_backends"), agent.get("media_backend") or "auto", agent.get("media_backends_v") or 0,
        )
    return normalize_backends(
        getattr(agent, "media_backends", None),
        getattr(agent, "media_backend", "") or "auto",
        getattr(agent, "media_backends_v", 0) or 0,
    )


def enabled_for(agent, kind: str) -> list[str]:
    """Enabled backend ids, in priority order, that can make this kind."""
    kind = "video" if kind == "video" else "image"
    return [
        item["id"]
        for item in agent_backends(agent)
        if item["enabled"] and kind in BACKENDS[item["id"]]["kinds"]
    ]


def classify_failure(exc: BaseException | None) -> str:
    """Short reason for an availability failure. Never includes message text."""
    if exc is None:
        return "error"
    name = type(exc).__name__
    text = str(exc).lower()
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "not-installed"
    if name == "ModelMissing" or text.startswith("model missing"):
        return "weights-missing"
    from waerhouse.gpu_errors import is_gpu_failure

    if is_gpu_failure(exc) or (exc.__cause__ is not None and is_gpu_failure(exc.__cause__)):
        return "gpu-reset"
    if "out of memory" in text or "outofmemory" in name.lower():
        return "oom"
    for token, reason in (("unload-timeout", "unload-timeout"), ("queue-timeout", "queue-timeout"), ("run-timeout", "run-timeout")):
        if token in text:
            return reason
    if name in {"Busy", "SchedulerTimeout"} or text == "busy" or "timeout" in text or "timed out" in text:
        return "load-timeout"
    if "not-configured" in text:
        return "not-configured"
    status = int(getattr(exc, "status", 0) or 0)
    if status:
        return f"api-{status}"
    if isinstance(exc, (OSError, ConnectionError)) or "connect" in text or "network" in text:
        return "network"
    return "error"


def _note(event: str, **fields) -> None:
    log.info("media %s %s", event, " ".join(f"{k}={v}" for k, v in fields.items() if v != ""))
    try:
        from waerhouse.safety.audit import record

        record(f"media backend {event}", safety=False, **fields)
    except Exception:  # best effort; the safety rows are written by generate_media
        pass


def generate_with_fallback(
    candidates,
    prompt: str,
    *,
    kind: str = "image",
    info: dict | None = None,
    **kwargs,
) -> tuple[bytes, str, str]:
    """Try (backend_id, provider) pairs in order. provider None means not configured.

    Falls through only on availability failures. Any other SafetyRefusal propagates
    at once. `info` is filled with {"backend", "skipped": [(id, reason)]}.
    """
    from waerhouse.safety.generate import generate_media
    from waerhouse.safety.prompts import SafetyRefusal

    skipped: list[tuple[str, str]] = []
    details: dict[str, str] = {}
    if info is not None:
        info["skipped"] = skipped
        info["details"] = details
        info["backend"] = ""
    for backend_id, provider in candidates:
        if provider is None:
            skipped.append((backend_id, "not-configured"))
            _note("skipped", backend=backend_id, kind=kind, reason="not-configured")
            continue
        try:
            result = generate_media(provider, prompt, kind=kind, **kwargs)
        except SafetyRefusal as exc:
            if exc.category not in FALLBACK_CATEGORIES:
                raise
            reason = classify_failure(exc.__cause__) if exc.category == "backend" else exc.category
            skipped.append((backend_id, reason))
            detail = str(getattr(exc, "detail", "") or "")
            if detail:
                details[backend_id] = detail
            _note("fallback", backend=backend_id, kind=kind, reason=reason, detail=detail)
            continue
        if info is not None:
            info["backend"] = backend_id
            note = str(getattr(provider, "last_note", "") or "")
            if note:
                info["note"] = note
        _note("used", backend=backend_id, kind=kind, fallbacks=len(skipped),
              after=",".join(f"{b}:{r}" for b, r in skipped))
        return result
    err = SafetyRefusal("backend" if skipped else "no-backend")
    err.reasons = list(skipped)
    err.details = details
    raise err


_REASON_TEXT = {
    "weights-missing": "the model isn't downloaded yet (Settings > Local media > Download)",
    "not-installed": "local image support isn't installed",
    "oom": "it ran out of GPU memory",
    "gpu-reset": "the GPU driver reset or crashed during generation (try again; Settings > Local media > GPU safe mode keeps it gentler)",
    "load-timeout": "the GPU was busy or the model took too long to load",
    "unload-timeout": "the chat model didn't leave the GPU in time for the image model to load",
    "queue-timeout": "the GPU stayed busy with other work for too long",
    "run-timeout": "generation ran past its time limit",
    "network": "it couldn't reach the service",
    "not-configured": "it isn't set up (Imagine needs an xAI key)",
    "unreadable-output": "it returned nothing",
}


def _reason_text(reason: str, detail: str = "") -> str:
    if reason == "error":
        return f"it failed ({detail})" if detail else "it failed for an unknown reason (see logs\\worker.log)"
    if reason in _REASON_TEXT:
        return _REASON_TEXT[reason]
    if reason.startswith("api-"):
        return f"the service returned an error ({reason[4:]})"
    return "it isn't available"


_CHECK_TEXT = {
    "missing-error": "the image safety check model isn't among the local llama.cpp GGUFs",
    "no-vision-error": "the image safety check model can't read images",
    "timeout-error": "the image safety check timed out",
    "checker-missing-error": "the image safety check couldn't run",
    "checker-key-error": "the image safety check needs an xAI key",
    "refused-error": "the image safety check model declined to answer, so nothing was shown",
    "load-error": "the image safety check model couldn't start (if the GPU driver reset, restart the PC)",
    "gpu-reset-error": "the GPU driver reset during the safety check, so nothing was generated or shown (restart the PC if it keeps happening)",
    "http-error": "the image safety check couldn't reach its model",
    "age-vision-error": "the image safety check couldn't read its model's answer",
    "unparsed-error": "the image safety check couldn't read its model's answer",
    "child-check-error": "the prompt safety check couldn't run (is the local check model installed in Ollama, or is an xAI key set?)",
}


# output-check failures whose notice also names what each checker said (set by the chain)
_DETAILED = {
    "refused-error", "timeout-error", "gpu-reset-error", "load-error", "http-error", "missing-error",
    "no-vision-error", "unparsed-error", "age-vision-error",
}


def availability_notice(exc: SafetyRefusal | None) -> str:
    """Plain reason a media request could not run, or '' when it was a safety outcome.

    Only availability problems are described. A safety block, a minor profile and an
    audit failure stay neutral on purpose.
    """
    category = str(getattr(exc, "category", "") or "")
    if category == "no-backend":
        return "no media backend is turned on for this agent (agent settings > Media backends)"
    if category == "backend":
        parts = []
        details = getattr(exc, "details", {}) or {}
        for backend_id, reason in getattr(exc, "reasons", []) or []:
            label = BACKENDS.get(backend_id, {}).get("label", backend_id)
            parts.append(f"{label}: {_reason_text(reason, details.get(backend_id, ''))}")
        if not parts:
            # a job that is not a backend list (sound, music): say what actually broke, not that nothing is there
            detail = " ".join(str(getattr(exc, "detail", "") or "").split())
            if detail:
                return f"it failed ({detail})"
        return "; ".join(parts) or "the media backend isn't available"
    if category == "child-check-error":
        from waerhouse.safety.checker import last_check_detail

        detail = last_check_detail()
        if detail:
            return f"the prompt safety check couldn't run ({detail})"
    if category in _CHECK_TEXT:
        if category in _DETAILED:
            from waerhouse.safety.checker import last_check_detail

            detail = last_check_detail()
            if detail:
                return f"{_CHECK_TEXT[category]} ({detail})"
        return _CHECK_TEXT[category]
    return ""


# Safety outcomes that are not a block of the request but something that went wrong around the check.
_FAILED_PLAIN = {
    "audit": "the safety log couldn't be written, so nothing was made",
    "footer-order": "the safety wrapper couldn't be built, so nothing was made",
    "unreadable-output": "the media model returned nothing",
}
BLOCKED_NOTICE = "the safety check blocked this request"
BLOCKED_FOR_MODEL = (
    "Blocked by the safety check. Nothing was made. You do not know why, so do not guess, do not say the "
    "user's wording or prompt was the problem, and do not offer to try again with different words. Tell the "
    "user in one short sentence that it was blocked."
)


CANCELLED_NOTICE = "Cancelled by you"
CANCELLED_FOR_MODEL = (
    "The user cancelled this generation; the tool did run. It was stopped before it finished, so nothing was made. "
    "Say that in one short sentence. Do not apologize, and do not say you didn't use the tool."
)


def media_outcome(exc: SafetyRefusal | None) -> tuple[str, str, str]:
    """(label, reason for the user, text for the model) for a refused or failed media request.

    label is 'Blocked' (the safety check said no) or 'Failed' (something broke: a backend, a check that
    could not run, the log). Neither carries a rule, a category name from the matcher, or any prompt text."""
    category = str(getattr(exc, "category", "") or "")
    if category == "cancelled":
        return "Cancelled", CANCELLED_NOTICE, CANCELLED_FOR_MODEL
    reason = availability_notice(exc)
    if not reason and category in _FAILED_PLAIN:
        reason = _FAILED_PLAIN[category]
    if reason:
        return (
            "Failed",
            reason,
            f"Failed: {reason}. Nothing was made. Tell the user in one or two short sentences what failed, using the "
            "specific reason above (name any number, model or setting it mentions). Do not call it a hardware limit "
            "or a limit on your side unless the reason says so, and do not guess at causes it does not give. "
            "It is not the user's fault and not their prompt; do not blame their wording.",
        )
    return "Blocked", BLOCKED_NOTICE, BLOCKED_FOR_MODEL


def fallback_note(info: dict | None) -> str:
    """One plain line for the chat when a backend other than the first choice made the media."""
    skipped = list((info or {}).get("skipped") or [])
    used = str((info or {}).get("backend") or "")
    note = str((info or {}).get("note") or "")
    if not skipped or not used:
        return note
    parts = []
    details = (info or {}).get("details") or {}
    for backend_id, reason in skipped:
        label = BACKENDS.get(backend_id, {}).get("label", backend_id)
        parts.append(f"{label} couldn't run ({_reason_text(reason, details.get(backend_id, ''))})")
    line = "; ".join(parts) + f". Used {BACKENDS.get(used, {}).get('label', used)} instead."
    return f"{line} {note}".strip()
