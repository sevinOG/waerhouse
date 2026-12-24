"""Built-in cloud key slots. Model lists are cached. Keys never land in the cache or in logs."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

_LOG = logging.getLogger("waerhouse.cloud")
_LOCK = threading.Lock()
_DROP = ("whisper", "tts", "guard", "embed", "moderation", "image", "imagine", "video", "dall-e", "sora",
         "transcribe", "rerank")
_NETWORK = "The model list could not be fetched (network error)."
_REFUSED = "The key was refused. Check it and try again."
_LIST_FAILED = "The model list could not be fetched"


@dataclass(frozen=True)
class Slot:
    id: str
    label: str
    base: str
    alternates: tuple[str, ...] = ()


SLOTS: dict[str, Slot] = {
    "xai": Slot("xai", "xAI", "https://api.x.ai/v1"),
    "meta": Slot("meta", "Meta", "https://api.meta.ai/v1", ("https://api.llama.com/compat/v1",)),
    "groq": Slot("groq", "Groq", "https://api.groq.com/openai/v1"),
    "openrouter": Slot("openrouter", "OpenRouter", "https://openrouter.ai/api/v1"),
}
SLOT_ORDER = ("xai", "meta", "groq", "openrouter")


def builtin_rows() -> tuple:
    """Provider rows seeded for a new install. An existing xAI row is adopted instead of these."""
    rows = []
    for slot_id in SLOT_ORDER:
        slot = SLOTS[slot_id]
        rows.append((slot.id, slot.label, {
            "base_url": slot.base,
            "default_model": "grok-4" if slot_id == "xai" else "",
            "builtin": True,
        }))
    return tuple(rows)


def base_for(kind: str, requested: str = "") -> str:
    """The slot's base, or an alternate the slot allows. Anything else is ignored."""
    slot = SLOTS.get(str(kind or ""))
    if slot is None:
        return str(requested or "").rstrip("/")
    allowed = {slot.base, *slot.alternates}
    chosen = str(requested or "").rstrip("/")
    if chosen in allowed:
        return chosen
    return slot.base


def is_chat_id(model_id: str) -> bool:
    low = str(model_id or "").lower()
    if not low:
        return False
    return not any(part in low for part in _DROP)


def _status_error(code: int, response) -> Exception:
    from waerhouse.providers.base import describe_http

    kind, text = describe_http(response, _LIST_FAILED)
    if kind == "key":
        return PermissionError(text)
    return RuntimeError(text)


def _model_ids(payload) -> list[str]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("data")
        if not isinstance(items, list):
            items = payload.get("models")
        if not isinstance(items, list):
            items = []
    else:
        items = []
    ids = []
    for item in items:
        if isinstance(item, dict) and item.get("id"):
            ids.append(str(item["id"]))
    return ids


def fetch_models(slot, key, session) -> list[str]:
    """GET {base}/models. Ids come from data[].id or models[].id. Non-chat ids are dropped."""
    if isinstance(slot, Slot):
        spec = slot
    else:
        spec = SLOTS.get(str(slot or ""))
    if spec is None:
        raise ValueError("Unknown cloud slot.")
    from waerhouse.providers.base import USER_AGENT, bearer_header, disarm_outbound

    disarm_outbound(session)
    token = bearer_header(key)
    if not token:
        raise PermissionError("The key was refused. Check it and try again.")
    response = session.get(
        spec.base.rstrip("/") + "/models",
        headers={"Authorization": token, "Accept": "application/json", "User-Agent": USER_AGENT},
        timeout=15,
    )
    code = int(getattr(response, "status_code", 200) or 200)
    if code >= 400:
        raise _status_error(code, response)
    try:
        payload = response.json() if hasattr(response, "json") else {}
    except Exception:
        raise RuntimeError("The model list could not be fetched (invalid response).") from None
    return sorted({model_id for model_id in _model_ids(payload) if is_chat_id(model_id)})


def cache_path():
    from waerhouse.paths import data_dir

    return data_dir() / "model_cache.json"


def read_cache() -> dict:
    path = cache_path()
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def write_cache(data: dict) -> None:
    from waerhouse.bridge import write_atomic

    write_atomic(cache_path(), data if isinstance(data, dict) else {})


def _cached(slot_id: str) -> dict:
    row = read_cache().get(slot_id) or {}
    if not isinstance(row, dict):
        row = {}
    models = [str(item) for item in (row.get("models") or []) if str(item or "").strip()]
    return {"models": models, "fetched_at": str(row.get("fetched_at") or "")}


def _store(slot_id: str, models: list[str], fetched_at: str) -> None:
    with _LOCK:
        data = read_cache()
        data[slot_id] = {"fetched_at": fetched_at, "models": list(models)}
        write_cache(data)


def _plain(exc: BaseException) -> str:
    """The reason shown in Settings. Only text this module or base.py built passes through: a raw exception message
    can hold a URL or a key."""
    text = str(exc or "").strip()
    if isinstance(exc, PermissionError):
        return text if text.startswith("The key was refused") else _REFUSED
    if isinstance(exc, RuntimeError) and text.startswith(_LIST_FAILED + " ("):
        return text
    if isinstance(exc, RuntimeError) and text.startswith(("The account is out of credit", "The provider is rate",
                                                         "The provider had an error")):
        return text
    name = type(exc).__name__.lower()
    if "ssl" in name:
        return f"{_LIST_FAILED} (TLS or certificate error)."
    if "timeout" in name:
        return f"{_LIST_FAILED} (timed out)."
    return _NETWORK


def models_for_key(slot, key, session, base_url: str = "") -> dict:
    """A live list for one explicit key (an agent's own key). Not cached: the cache belongs to the slot's global key.
    {"models", "fetched_at", "error", "key_set"}"""
    slot_id = slot.id if isinstance(slot, Slot) else str(slot or "")
    if slot_id not in SLOTS:
        raise KeyError(slot_id)
    if not str(key or "").strip():
        return {"models": [], "fetched_at": "", "error": "", "key_set": False}
    chosen = base_for(slot_id, base_url)
    spec = SLOTS[slot_id]
    target = spec if chosen == spec.base else Slot(spec.id, spec.label, chosen, spec.alternates)
    try:
        models = fetch_models(target, key, session)
    except Exception as exc:
        message = _plain(exc)
        _LOG.info("cloud model list for %s (agent key) could not be fetched: %s", slot_id, message)
        try:
            from waerhouse.providers.base import log_provider_failure

            log_provider_failure("model-list", message, slot=slot_id, key="agent")
        except Exception:
            pass
        return {"models": [], "fetched_at": "", "error": message, "key_set": True}
    return {"models": models, "fetched_at": "", "error": "", "key_set": True}


def models_for(slot, key, session, *, refresh: bool = False, base_url: str = "") -> dict:
    """{"models", "fetched_at", "error", "key_set"}. No key and a failed refresh both stay on the cache."""
    slot_id = slot.id if isinstance(slot, Slot) else str(slot or "")
    if slot_id not in SLOTS:
        raise KeyError(slot_id)
    cached = _cached(slot_id)
    key_set = bool(str(key or "").strip())
    if not key_set:
        return {"models": cached["models"], "fetched_at": cached["fetched_at"], "error": "", "key_set": False}
    if not refresh:
        return {"models": cached["models"], "fetched_at": cached["fetched_at"], "error": "", "key_set": True}
    chosen = base_for(slot_id, base_url)
    spec = SLOTS[slot_id]
    target = spec if chosen == spec.base else Slot(spec.id, spec.label, chosen, spec.alternates)
    try:
        models = fetch_models(target, key, session)
    except Exception as exc:
        message = _plain(exc)
        _LOG.info("cloud model list for %s could not be fetched: %s", slot_id, message)
        try:
            from waerhouse.providers.base import log_provider_failure

            log_provider_failure("model-list", message, slot=slot_id)
        except Exception:
            pass
        return {
            "models": cached["models"],
            "fetched_at": cached["fetched_at"],
            "error": message,
            "key_set": True,
        }
    from datetime import datetime, timezone

    fetched_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    _store(slot_id, models, fetched_at)
    return {"models": models, "fetched_at": fetched_at, "error": "", "key_set": True}
