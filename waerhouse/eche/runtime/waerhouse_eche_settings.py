"""Merge a partial settings change onto Eche's own store. Stdin is one JSON object. Stdout is one JSON object.

Waerhouse does not reimplement the secrets file. This script runs inside the Eche venv.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


def _split_ids(value) -> list[str]:
    text = str(value or "").replace(";", ",").replace(" ", ",")
    out = []
    for part in text.split(","):
        part = part.strip()
        if part and part not in out:
            out.append(part)
    return out


def merge_owner(owner_uid: str, owner_id) -> str:
    """Admin IDs always include the Owner UID. A blank list is never written."""
    ids = _split_ids(owner_id)
    uid = str(owner_uid or "").strip()
    if uid and uid not in ids:
        ids.append(uid)
    if not ids:
        raise ValueError("Admin IDs can't be blank.")
    return ",".join(ids)


def _public_text(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if value is None:
        return ""
    return str(value)


def _read(root: str) -> int:
    """Print public settings and whether each secret is set. Never print a secret value."""
    from core.secrets import PUBLIC_KEYS, SECRET_KEYS, load_all

    current = load_all(root)
    if not isinstance(current, dict):
        current = {}
    hidden = set(SECRET_KEYS)
    values = {}
    for key in PUBLIC_KEYS:
        if key in hidden:
            continue
        values[key] = _public_text(current.get(key, ""))
    secrets_set = {}
    for key in SECRET_KEYS:
        secrets_set[key] = bool(str(current.get(key) or "").strip())
    sys.stdout.write(json.dumps({"ok": True, "values": values, "secrets_set": secrets_set}) + "\n")
    return 0



_MODEL_SLOTS = {
    "cloud": "groq",
    "groq": "groq",
    "openrouter": "openrouter",
    "xai": "xai",
    "meta": "meta",
    "gemini": "gemini",
    "llamacpp": "llamacpp",
    "ollama": "ollama",
}
_SLOT_SECRETS = {
    "groq": "inf_api_key",
    "openrouter": "openrouter_api_key",
    "meta": "meta_api_key",
    "xai": "xai_api_key",
    "gemini": "gemini_api_key",
}
_SECRET_NAMES = frozenset({
    "discord_token", "inf_api_key", "openrouter_api_key", "meta_api_key", "xai_api_key",
    "gemini_api_key", "us_access_token", "us_secret_token",
})
_MODEL_EMPTY = "No models found. Check the key, then Refresh."
_MODEL_REFUSED = "The provider refused this key."
_MODEL_FAILED = "The model list could not be fetched. Try again."
_OLLAMA_DOWN = "Ollama not running"
_UNKNOWN_SLOT = "Unknown provider."
_UPDATE = "Update Eche to load model lists"

_GGUF_SPLIT = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_GGUF_CAP = 500


def _managed_gguf_dir(root: str):
    """Waerhouse models/gguf when ECHE_USER_ROOT is <home>/eche/data."""
    data = Path(root)
    if data.name.lower() != "data" or data.parent.name.lower() != "eche":
        return None
    folder = data.parent.parent / "models" / "gguf"
    try:
        if folder.is_dir():
            return folder
    except OSError:
        return None
    return None


def _gguf_aliases(folder) -> list[str]:
    if folder is None:
        return []
    names: list[str] = []
    seen: set[str] = set()
    try:
        if not Path(folder).is_dir():
            return []
        found = sorted(
            path
            for path in Path(folder).rglob("*.gguf")
            if path.is_file() and not path.is_symlink()
        )
    except OSError:
        return []
    for path in found[:_GGUF_CAP]:
        if path.name.lower().startswith("mmproj"):
            continue
        alias = _GGUF_SPLIT.sub("", path.stem).strip()
        key = alias.lower()
        if not alias or key in seen:
            continue
        seen.add(key)
        names.append(alias)
    return names


def _add_model(names: list[str], seen: set[str], raw) -> None:
    name = str(raw or "").strip()
    key = name.lower()
    if name and key not in seen:
        seen.add(key)
        names.append(name)


def _llamacpp_models(root: str) -> list[str]:
    """Eche's usual folders, plus Waerhouse models/gguf when this is a managed install."""
    names: list[str] = []
    seen: set[str] = set()
    managed = _managed_gguf_dir(root)
    discovered = False
    try:
        from core.runtime.gguf import discover, roots

        folders = list(roots() or [])
        if managed is not None:
            folders.append(managed)
        for row in discover(scan_dirs=folders) or []:
            _add_model(names, seen, getattr(row, "alias", "") or "")
        discovered = True
    except Exception:
        pass
    if not discovered:
        try:
            from core.providers.llamacpp import list_models

            for name in list_models() or []:
                _add_model(names, seen, name)
        except Exception:
            if managed is None:
                raise
        for name in _gguf_aliases(managed):
            _add_model(names, seen, name)
    names.sort()
    return names


def _public_model_error(error: str, models: list, *, key: str = "") -> str:
    """A sentence the user can read. Never the key and never a raw body."""
    shown = str(error or "").strip()
    token = str(key or "").strip()
    if token and len(token) >= 4 and token in shown:
        shown = shown.replace(token, "")
    shown = " ".join(shown.split())
    if not shown:
        return "" if models else _MODEL_EMPTY
    low = shown.lower()
    refused = ("refused" in low and "key" in low) or "401" in shown or "403" in shown
    leaked = (
        shown[:1] in "{[<"
        or "\n" in shown
        or len(shown) > 180
        or "sk-" in low
        or "bearer " in low
        or "authorization" in low
    )
    if refused:
        return _MODEL_REFUSED
    if leaked:
        return _MODEL_FAILED
    return shown


def _strip_invisible(text: str) -> str:
    import unicodedata

    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _clean_secret(value) -> str:
    """Match waerhouse.secrets.normalize_api_key. This file runs inside Eche and cannot import Waerhouse.

    Drops whitespace, a BOM or zero-width character, wrapping quotes, and a leading ``Bearer ``.
    A status word or a masked hint is not a key.
    """
    wraps = {'"': '"', "'": "'", "`": "`", "\u201c": "\u201d", "\u2018": "\u2019"}
    text = _strip_invisible(str(value or "")).strip()
    while len(text) >= 2 and wraps.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    text = re.sub(r"^(?:bearer\s+)+", "", text, flags=re.IGNORECASE).strip()
    while len(text) >= 2 and wraps.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    compact = "".join(ch for ch in _strip_invisible(text) if not ch.isspace())
    folded = compact.casefold().strip(".")
    placeholders = {
        "set", "notset", "none", "null", "undefined",
        "leaveblanktokeepthesavedkey", "write-onlykeyforthisagent",
        "saved—typetoreplace", "saved-typetoreplace",
    }
    if not folded or folded in placeholders:
        return ""
    core = folded.lstrip(".…•*")
    if folded[:1] in ".…•*" and core.isalnum() and len(core) <= 6 and len(folded) <= 12:
        return ""
    if compact and all(ch in "•*·.…xX-–—_●○◦∙" for ch in compact):
        return ""
    return compact


def _clean_changes(changes: dict) -> dict:
    out = dict(changes)
    for name in list(out):
        if name not in _SECRET_NAMES:
            continue
        raw = out[name]
        if not str(raw or "").strip():
            continue
        cleaned = _clean_secret(raw)
        if not cleaned:
            out.pop(name, None)
        else:
            out[name] = cleaned
    return out


def _slot_request(body: dict) -> tuple:
    raw = body.get("list_models")
    if isinstance(raw, dict):
        slot = str(raw.get("slot") or "").strip().lower()
        refresh = bool(raw.get("refresh"))
        key = _clean_secret(raw.get("key") or "")
    else:
        slot = str(body.get("slot") or "").strip().lower()
        refresh = bool(body.get("refresh"))
        key = _clean_secret(body.get("key") or "")
    return _MODEL_SLOTS.get(slot, ""), refresh, key


def _ollama_models() -> tuple:
    try:
        import requests

        session = requests.Session()
        session.trust_env = False
        response = session.get("http://127.0.0.1:11434/api/tags", timeout=5)
        if int(getattr(response, "status_code", 0) or 0) != 200:
            return [], _OLLAMA_DOWN
        payload = response.json()
        rows = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return [], _MODEL_FAILED
        names = []
        seen = set()
        for row in rows:
            name = str((row or {}).get("name") or "").strip() if isinstance(row, dict) else ""
            if name and name not in seen:
                seen.add(name)
                names.append(name)
        names.sort()
        return names, ""
    except Exception:
        return [], _OLLAMA_DOWN


def _list_models(root: str, body: dict) -> int:
    """Return model ids and a public error. Never print a key."""
    slot, refresh, typed = _slot_request(body)
    if not slot:
        sys.stdout.write(json.dumps({"ok": True, "models": [], "error": _UNKNOWN_SLOT}) + "\n")
        return 0
    if slot == "ollama":
        models, error = _ollama_models()
        sys.stdout.write(
            json.dumps({"ok": True, "models": models, "error": _public_model_error(error, models)}) + "\n"
        )
        return 0
    if slot == "llamacpp":
        try:
            models = _llamacpp_models(root)
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": True,
                        "models": models,
                        "error": "" if models else "No local models found.",
                    }
                )
                + "\n"
            )
            return 0
        except Exception:
            sys.stdout.write(json.dumps({"ok": True, "models": [], "error": _UPDATE}) + "\n")
            return 0
    token = typed
    if not token:
        try:
            from core.secrets import load_all

            current = load_all(root)
            if not isinstance(current, dict):
                current = {}
            token = _clean_secret(current.get(_SLOT_SECRETS.get(slot, ""), "") or "")
        except Exception:
            token = ""
    try:
        from core.providers.registry import models_for

        try:
            import requests

            session = requests.Session()
            session.trust_env = False
        except Exception:
            session = None
        view = models_for(slot, token, session, refresh=refresh)
        if not isinstance(view, dict):
            view = {}
        models = [
            str(item).strip()
            for item in (view.get("models") or [])
            if isinstance(item, str) and str(item).strip()
        ]
        raw_error = str(view.get("error") or "")
        if models:
            error = _public_model_error(raw_error, models, key=token) if raw_error else ""
        elif raw_error:
            error = _public_model_error(raw_error, models, key=token)
        else:
            error = _MODEL_EMPTY if refresh or token else ""
    except Exception:
        models = []
        error = _UPDATE
    sys.stdout.write(json.dumps({"ok": True, "models": models, "error": error}) + "\n")
    return 0


def main() -> int:
    try:
        raw = sys.stdin.read()
        body = json.loads(raw or "{}")
    except ValueError:
        sys.stderr.write("settings input was not json\n")
        return 2
    if not isinstance(body, dict):
        sys.stderr.write("settings input needs a set object\n")
        return 2
    root = os.environ.get("ECHE_USER_ROOT") or os.getcwd()
    if body.get("get") is True:
        return _read(root)
    if "list_models" in body:
        return _list_models(root, body)
    changes = body.get("set")
    if not isinstance(changes, dict):
        sys.stderr.write("settings input needs a set object\n")
        return 2
    changes = _clean_changes(changes)
    ensure = str(body.get("ensure_owner") or "").strip()
    from core.secrets import load_all, save_all

    current = load_all(root)
    if not isinstance(current, dict):
        current = {}
    if "owner_id" in changes or ensure:
        base = changes["owner_id"] if "owner_id" in changes else current.get("owner_id", "")
        try:
            changes["owner_id"] = merge_owner(ensure, base)
        except ValueError as exc:
            sys.stderr.write(str(exc) + "\n")
            return 2
    resulting = changes["owner_id"] if "owner_id" in changes else current.get("owner_id", "")
    if not _split_ids(resulting):
        sys.stderr.write("Admin IDs can't be blank.\n")
        return 2
    current.update(changes)
    save_all(current, root)
    sys.stdout.write(json.dumps({"ok": True, "keys": sorted(str(k) for k in changes)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
