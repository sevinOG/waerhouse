"""Phone view of Eche: a status light plus Run and Stop, using the desktop host's own Eche calls.

Status comes from the host's Eche process and install pointer only. It never reads Eche's event
queue (the desktop Eche tab drains that queue, so reading it here would steal its events), never
touches Eche settings, and never installs or updates anything.
"""

from __future__ import annotations

import threading
import time


_lock = threading.Lock()
_seen: dict[int, dict] = {}


def _state(host) -> dict:
    key = id(host)
    with _lock:
        st = _seen.get(key)
        if st is None:
            st = {"proc": None, "started_at": None, "phone_started": False, "stopped_by_user": False,
                  "last_error": "", "busy": ""}
            _seen[key] = st
            if len(_seen) > 16:
                for old in list(_seen)[:-16]:
                    _seen.pop(old, None)
        return st


def _redact(text: str) -> str:
    try:
        from waerhouse.safety.audit import redact

        return redact(str(text))
    except Exception:
        return ""


def _installed(host) -> bool:
    try:
        from waerhouse.eche.paths import active_backend

        return active_backend(host.store.home) is not None
    except Exception:
        return False


def _commit(host) -> str:
    try:
        from waerhouse.eche.paths import current_file

        pointer = current_file(host.store.home)
        text = pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else ""
        return text[:12] if text.isalnum() else ""
    except Exception:
        return ""


def status(host) -> dict:
    eche = getattr(host, "eche", None)
    st = _state(host)
    proc = getattr(eche, "proc", None)
    running = bool(getattr(eche, "running", False))
    now = time.monotonic()
    with _lock:
        if proc is not None and proc is not st["proc"]:
            # A new process (started from the desktop or the phone).
            st.update(proc=proc, started_at=now, phone_started=False, stopped_by_user=False, last_error="")
        if not running and st["proc"] is not None:
            code = None
            try:
                code = st["proc"].poll()
            except Exception:
                code = None
            if not st["stopped_by_user"] and code not in (None, 0):
                st["last_error"] = f"Eche stopped unexpectedly (exit code {code})."
            st["proc"] = None
        busy = st["busy"]
        error = st["last_error"]
        started_at = st["started_at"]
    installed = _installed(host)
    if busy == "starting":
        state = "starting"
    elif busy == "stopping":
        state = "stopping"
    elif running:
        state = "starting" if started_at is not None and now - started_at < 3.0 else "running"
    elif error:
        state = "error"
    elif not installed:
        state = "not_installed"
    else:
        state = "stopped"
    commit = _commit(host)
    detail = {
        "starting": "Starting Eche…",
        "stopping": "Stopping Eche…",
        "running": "Eche is running.",
        "stopped": "Eche is stopped.",
        "not_installed": "Eche is not installed. Install it from the desktop Eche tab.",
        "error": error or "Eche had an error.",
    }[state]
    return {
        "state": state,
        "running": running,
        "installed": installed,
        "commit": commit,
        "detail": _redact(detail),
        "can_run": installed and not running and not busy,
        "can_stop": running and not busy,
    }


def is_busy(host) -> bool:
    st = _state(host)
    with _lock:
        return bool(st["busy"])


def _switching(host) -> bool:
    try:
        from waerhouse.eche import versions

        return versions.job_status(host).get("phase") == "running"
    except Exception:
        return False


def run(host) -> dict:
    st = _state(host)
    if _switching(host):
        raise Busy("Eche is switching versions. Try again in a moment.")
    with _lock:
        if st["busy"]:
            raise Busy("Eche is busy. Try again in a moment.")
        st["busy"] = "starting"
        st["last_error"] = ""
    try:
        if not _installed(host):
            raise NotInstalled("Eche is not installed. Install it from the desktop Eche tab.")
        host.start_eche()
        with _lock:
            st["phone_started"] = True
    except (NotInstalled,):
        raise
    except Exception as exc:
        with _lock:
            st["last_error"] = _redact(" ".join(str(exc).split()))[:200] or "Eche could not be started."
        raise Failed(st["last_error"]) from None
    finally:
        with _lock:
            st["busy"] = ""
    return status(host)


def stop(host) -> dict:
    st = _state(host)
    with _lock:
        if st["busy"]:
            raise Busy("Eche is busy. Try again in a moment.")
        st["busy"] = "stopping"
        st["stopped_by_user"] = True
    try:
        host.stop_eche()
        with _lock:
            st["last_error"] = ""
    except Exception as exc:
        with _lock:
            st["last_error"] = _redact(" ".join(str(exc).split()))[:200] or "Eche could not be stopped."
        raise Failed(st["last_error"]) from None
    finally:
        with _lock:
            st["busy"] = ""
    return status(host)


class Busy(RuntimeError):
    pass


class NotInstalled(RuntimeError):
    pass


class Failed(RuntimeError):
    pass


def reset_for_tests() -> None:
    with _lock:
        _seen.clear()


def feed(host, since: str = "", kinds: str | None = None) -> dict:
    """Read-only phone feed. Reads the process's bounded copy of panel events; never drains the desktop queue.

    Cursor is "<epoch>:<seq>". Pass back the returned cursor as `since` to get only newer entries.
    `reset` is true when the cursor belongs to an older Eche process object or fell out of the buffer.
    """
    from waerhouse.eche import feed as feedlib

    wanted = feedlib.parse_kinds(kinds)
    eche = getattr(host, "eche", None)
    epoch, latest, rows = "", 0, []
    snap = getattr(eche, "feed_snapshot", None)
    if callable(snap):
        try:
            epoch, latest, rows = snap()
        except Exception:
            epoch, latest, rows = "", 0, []
    since_epoch, since_seq, reset = "", 0, False
    raw = str(since or "").strip()
    if raw:
        head, _, tail = raw.rpartition(":")
        try:
            since_seq = max(0, int(tail))
        except ValueError:
            since_seq, head = 0, ""
            raw = ""
        since_epoch = head
        if raw and (since_epoch != epoch or since_seq > latest):
            reset, since_seq = True, 0
        elif rows and since_seq and since_seq < rows[0][0] - 1:
            reset = True
    entries = []
    for seq, ts, event in rows:
        if seq <= since_seq and not reset:
            continue
        row = feedlib.entry_for(seq, ts, event)
        if row is not None and row["chip"] in wanted:
            entries.append(row)
    return {
        "cursor": f"{epoch}:{latest}",
        "reset": reset,
        "entries": entries,
        "kinds": sorted(wanted),
        "running": bool(getattr(eche, "running", False)),
        "limit": 500,
    }


_MODEL_KEYS = {
    "llamacpp": "llamacpp_model",
    "ollama": "ollama_model",
    "cloud": "cloud_model",
    "openrouter": "openrouter_model",
    "xai": "xai_model",
    "meta": "meta_model",
}
_SLOT_LABELS = {
    "llamacpp": "llama.cpp",
    "ollama": "Ollama",
    "cloud": "Groq",
    "openrouter": "OpenRouter",
    "xai": "xAI",
    "meta": "Meta",
}
_REASONING_KEYS = {
    "llamacpp": "reasoning_ollama",
    "ollama": "reasoning_ollama",
    "cloud": "reasoning_cloud",
    "xai": "reasoning_cloud",
    "meta": "reasoning_cloud",
    "openrouter": "reasoning_openrouter",
}
_MODEL_SENTINELS = {"", "no model saved"}
_RESTART_NOTICE = "Applies on the next Eche start."
_REASONING_NOTICE = "Applies on the next Eche reply — no restart needed."


def _flag(value, default: bool = False) -> bool:
    text = str(value if value is not None else "").strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _clean_model_val(value) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in _MODEL_SENTINELS else text


def _resolve_slot(slot: str, provider_backend: str) -> str:
    chosen = str(slot or "").strip().lower()
    if chosen:
        if chosen not in _MODEL_KEYS:
            raise ValueError("Unknown Eche provider slot.")
        return chosen
    backend = str(provider_backend or "").strip().lower()
    return backend if backend in _MODEL_KEYS else "llamacpp"


def models(host, slot: str = "", refresh: bool = False) -> dict:
    """Read Eche's current model and available models using the host's SettingsClient path."""
    installed = _installed(host)
    if not installed:
        return {
            "installed": False,
            "slot": _resolve_slot(slot, "llamacpp"),
            "slot_label": _SLOT_LABELS[_resolve_slot(slot, "llamacpp")],
            "provider_backend": "",
            "current": "",
            "models": [],
            "error": "Eche is not installed. Install it from the desktop Eche tab.",
            "restart_notice": _RESTART_NOTICE,
        }
    values = {}
    read_error = ""
    read_fn = getattr(host, "eche_read", None)
    if callable(read_fn):
        try:
            row = dict(read_fn() or {})
            values = dict(row.get("values") or {})
        except Exception as exc:
            read_error = _redact(" ".join(str(exc).split()))[:180]
    backend = str(values.get("provider_backend") or "").strip().lower()
    target = _resolve_slot(slot, backend)
    current = _clean_model_val(values.get(_MODEL_KEYS[target]))
    model_list: list[str] = []
    list_error = ""
    list_fn = getattr(host, "eche_models", None)
    if callable(list_fn):
        try:
            res = dict(list_fn(target, refresh=bool(refresh)) or {})
            for item in res.get("models") or []:
                name = str(item or "").strip()
                if name and name not in model_list:
                    model_list.append(name)
            list_error = str(res.get("error") or "").strip()
        except Exception as exc:
            list_error = _redact(" ".join(str(exc).split()))[:180] or "Could not load Eche models."
    return {
        "installed": True,
        "slot": target,
        "slot_label": _SLOT_LABELS.get(target, target),
        "provider_backend": backend or target,
        "current": current,
        "models": model_list,
        "error": list_error or read_error,
        "restart_notice": _RESTART_NOTICE,
    }


def set_model(host, model: str, slot: str = "") -> dict:
    """Set Eche's model through the host's SettingsClient path (never writes settings JSON directly)."""
    if not _installed(host):
        raise NotInstalled("Eche is not installed. Install it from the desktop Eche tab.")
    cleaned = str(model or "").strip()
    if not cleaned or len(cleaned) > 240 or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("Choose a valid model name.")
    backend = ""
    read_fn = getattr(host, "eche_read", None)
    if callable(read_fn):
        try:
            row = dict(read_fn() or {})
            backend = str((row.get("values") or {}).get("provider_backend") or "").strip().lower()
        except Exception:
            backend = ""
    target = _resolve_slot(slot, backend)
    changes = {_MODEL_KEYS[target]: cleaned}
    if slot and target != backend:
        changes["provider_backend"] = target
    apply_fn = getattr(host, "eche_apply", None)
    if not callable(apply_fn):
        raise Failed("Eche settings cannot be updated from this host.")
    try:
        res = dict(apply_fn(changes) or {})
    except Exception as exc:
        raise Failed(_redact(" ".join(str(exc).split()))[:200] or "Eche model could not be saved.") from None
    running = bool(getattr(getattr(host, "eche", None), "running", False))
    notice = str(res.get("notice") or "").strip() or "applies on the next Eche start"
    return {
        "ok": True,
        "slot": target,
        "slot_label": _SLOT_LABELS.get(target, target),
        "model": cleaned,
        "current": cleaned,
        "notice": notice,
        "running": running,
    }


def reasoning(host, slot: str = "") -> dict:
    """Read Eche's current reasoning (thinking) setting via host.eche_read()."""
    installed = _installed(host)
    if not installed:
        target = _resolve_slot(slot, "llamacpp")
        return {
            "installed": False,
            "slot": target,
            "slot_label": _SLOT_LABELS[target],
            "provider_backend": "",
            "key": _REASONING_KEYS[target],
            "enabled": False,
            "error": "Eche is not installed. Install it from the desktop Eche tab.",
            "notice": _REASONING_NOTICE,
        }
    values = {}
    read_error = ""
    read_fn = getattr(host, "eche_read", None)
    if callable(read_fn):
        try:
            row = dict(read_fn() or {})
            values = dict(row.get("values") or {})
        except Exception as exc:
            read_error = _redact(" ".join(str(exc).split()))[:180]
    backend = str(values.get("provider_backend") or "").strip().lower()
    target = _resolve_slot(slot, backend)
    key = _REASONING_KEYS[target]
    return {
        "installed": True,
        "slot": target,
        "slot_label": _SLOT_LABELS.get(target, target),
        "provider_backend": backend or target,
        "key": key,
        "enabled": _flag(values.get(key), False),
        "error": read_error,
        "notice": _REASONING_NOTICE,
    }


def set_reasoning(host, enabled, slot: str = "") -> dict:
    """Toggle Eche's reasoning (thinking) through host.eche_apply() (live per-request in Eche)."""
    if not _installed(host):
        raise NotInstalled("Eche is not installed. Install it from the desktop Eche tab.")
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean.")
    backend = ""
    read_fn = getattr(host, "eche_read", None)
    if callable(read_fn):
        try:
            row = dict(read_fn() or {})
            backend = str((row.get("values") or {}).get("provider_backend") or "").strip().lower()
        except Exception:
            backend = ""
    target = _resolve_slot(slot, backend)
    key = _REASONING_KEYS[target]
    apply_fn = getattr(host, "eche_apply", None)
    if not callable(apply_fn):
        raise Failed("Eche settings cannot be updated from this host.")
    try:
        res = dict(apply_fn({key: "1" if enabled else "0"}) or {})
    except Exception as exc:
        raise Failed(_redact(" ".join(str(exc).split()))[:200] or "Eche reasoning setting could not be saved.") from None
    running = bool(getattr(getattr(host, "eche", None), "running", False))
    notice = str(res.get("notice") or "").strip() or _REASONING_NOTICE
    return {
        "ok": True,
        "slot": target,
        "slot_label": _SLOT_LABELS.get(target, target),
        "key": key,
        "enabled": enabled,
        "notice": notice,
        "running": running,
    }
