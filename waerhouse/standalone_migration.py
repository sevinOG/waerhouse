"""One-time migration prompt for existing Waerhouse installs when Media/Trade move to standalone apps.

Never deletes or moves any user data. Checks whether an existing install had Media enabled or
media library/jobs data, or used Trade, and offers a one-time prompt to install or adopt them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from waerhouse.standalone_installer import KNOWN_STANDALONE_APPS, detect_existing_install, known_spec


def _home_dir(home: Path | None = None) -> Path:
    if home is not None:
        return Path(home)
    from waerhouse.paths import data_dir

    return data_dir()


def _state_file(home: Path | None = None) -> Path:
    return _home_dir(home) / "standalone_migration.json"


def _load_state(home: Path | None = None) -> dict[str, Any]:
    p = _state_file(home)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {"dismissed": []}


def _save_state(data: dict[str, Any], home: Path | None = None) -> None:
    p = _state_file(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _dir_nonempty(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return any(path.iterdir())
    except OSError:
        return False


def _used_media(wh_home: Path, settings: Mapping[str, Any] | None) -> bool:
    if isinstance(settings, Mapping):
        if settings.get("media_editor_enabled"):
            return True
        feats = settings.get("features")
        if isinstance(feats, Mapping) and feats.get("media_editor"):
            return True
    if _dir_nonempty(wh_home / "media_library") or _dir_nonempty(wh_home / "media_jobs"):
        return True
    return False


def _used_trade(wh_home: Path) -> bool:
    if (wh_home / "ai_picker_settings.json").is_file():
        return True
    if (Path.home() / "trading_bots" / "ai_picker_settings.json").is_file():
        return True
    order_p = wh_home / "ui_tab_order.json"
    if order_p.is_file():
        try:
            raw = json.loads(order_p.read_text(encoding="utf-8"))
            order = raw.get("order") if isinstance(raw, dict) else raw
            if isinstance(order, list) and "trade" in order:
                return True
        except Exception:
            pass
    if os.environ.get("TRADE_APP_DIR", "").strip():
        return True
    return False


def check_migration(
    *,
    home: Path | None = None,
    settings: Mapping[str, Any] | None = None,
    registered_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Return one-time migration prompt details for Media/Trade if applicable."""
    wh_home = _home_dir(home)
    st = _load_state(wh_home)
    dismissed = {str(x).lower() for x in (st.get("dismissed") or [])}

    if registered_ids is None:
        try:
            from waerhouse import extensions

            extensions.discover()
            registered_ids = {e.id for e in extensions.registry().all()}
        except Exception:
            registered_ids = set()

    pending: list[dict[str, Any]] = []
    candidates = []
    if _used_media(wh_home, settings):
        candidates.append("media")
    if _used_trade(wh_home):
        candidates.append("trade")

    for app_id in candidates:
        if app_id in dismissed or app_id in registered_ids:
            continue
        meta = KNOWN_STANDALONE_APPS.get(app_id, {})
        existing = detect_existing_install(app_id, known_spec(app_id), home=wh_home)
        pending.append({
            "id": app_id,
            "label": meta.get("label", app_id.title()),
            "repo": (meta.get("standalone") or {}).get("repo", ""),
            "can_adopt": existing is not None,
            "existing_dir": existing["app_dir"] if existing else "",
        })

    if not pending:
        return {"show": False, "apps": [], "message": ""}

    names = "/".join(item["label"] for item in pending)
    verb = "now install separately" if len(pending) > 1 else "now installs separately"
    action = "Connect" if all(item["can_adopt"] for item in pending) else "Install"
    message = f"{names} {verb} — {action}"
    return {
        "show": True,
        "apps": pending,
        "message": message,
        "action_label": action,
    }


def dismiss_migration(app_ids: list[str] | None = None, *, home: Path | None = None) -> dict[str, Any]:
    """Dismiss the one-time migration prompt for the given app ids (or all known apps)."""
    wh_home = _home_dir(home)
    st = _load_state(wh_home)
    dismissed = {str(x).lower() for x in (st.get("dismissed") or [])}
    targets = [str(x).lower() for x in (app_ids or list(KNOWN_STANDALONE_APPS.keys()))]
    dismissed.update(targets)
    st["dismissed"] = sorted(dismissed)
    _save_state(st, wh_home)
    return {"dismissed": st["dismissed"]}
