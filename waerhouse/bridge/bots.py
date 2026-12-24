"""Registered Grok Bot bridge bots: bridge/bots.json holds each bot's name and webhook URL.

A bot's key is a secret: it lives in the OS keyring (service "waerhouse", user "bridge-bot:<id>"), never in the JSON,
a log or a reply. bots.json records only that a key is set and a short masked hint ("…7f3a"). An agent on the Grok
Bot bridge picks one bot (agent field `bridge_bot`); its pings go to that bot's URL with that bot's key."""

from __future__ import annotations

import json
import re
from pathlib import Path

FILE = "bots.json"
KEY_PREFIX = "bridge-bot:"
MAX_NAME = 60


def bots_path(home=None) -> Path:
    from waerhouse.bridge import bridge_dir

    return bridge_dir(home) / FILE


def _read(home=None) -> list[dict]:
    path = bots_path(home)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return []
    rows = data.get("bots") if isinstance(data, dict) else data
    return [dict(r) for r in rows or [] if isinstance(r, dict) and r.get("id") and r.get("name")]


def _write(rows: list[dict], home=None) -> None:
    from waerhouse.bridge import write_atomic

    clean = [{k: v for k, v in r.items() if k not in {"key", "api_key", "secret"}} for r in rows]
    write_atomic(bots_path(home), {"bots": clean})


def mask(key: str) -> str:
    """'…' plus the last 4 characters, only for a key long enough that 4 characters give little away."""
    key = str(key or "")
    return ("…" + key[-4:]) if len(key) >= 16 else ("set" if key else "")


def webhook_url(value: str) -> str:
    url = str(value or "").strip()
    return url if url.lower().startswith(("http://", "https://")) and " " not in url else ""


def _slug(name: str) -> str:
    return (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "bot")[:40]


def public(row: dict) -> dict:
    return {"id": row.get("id", ""), "name": row.get("name", ""), "url": row.get("url", ""),
            "key_set": bool(row.get("key_set")), "key_hint": str(row.get("key_hint") or "")}


def list_bots(home=None) -> list[dict]:
    return [public(r) for r in _read(home)]


def get_bot(ref: str, home=None) -> dict | None:
    """By id, else by name (ignoring case)."""
    ref = str(ref or "").strip()
    if not ref:
        return None
    rows = _read(home)
    for row in rows:
        if row.get("id") == ref:
            return public(row)
    for row in rows:
        if str(row.get("name") or "").strip().lower() == ref.lower():
            return public(row)
    return None


def register(name: str, url: str, key: str = "", *, home=None, secrets=None) -> dict:
    """Add or update (same name, ignoring case) a bot. The URL must be http(s). A blank key keeps the saved one.
    Raises ValueError for a bad name/URL and SecretsError when the key cannot be stored (nothing is half-saved)."""
    name = " ".join(str(name or "").split())[:MAX_NAME]
    if not name:
        raise ValueError("a bot needs a name")
    clean_url = webhook_url(url)
    if not clean_url:
        raise ValueError("the webhook URL must start with http:// or https://")
    rows = _read(home)
    row = next((r for r in rows if str(r.get("name") or "").strip().lower() == name.lower()), None)
    if row is None:
        taken = {r.get("id") for r in rows}
        bot_id, n = _slug(name), 2
        while bot_id in taken:
            bot_id, n = f"{_slug(name)}-{n}", n + 1
        row = {"id": bot_id, "name": name, "url": clean_url, "key_set": False, "key_hint": ""}
        rows.append(row)
    row["name"], row["url"] = name, clean_url
    key = str(key or "").strip()
    if key:
        if secrets is None:
            from waerhouse.secrets import Secrets

            secrets = Secrets()
        secrets.set_key(KEY_PREFIX + row["id"], key)  # raises SecretsError: nothing is written then
        row["key_set"], row["key_hint"] = True, mask(key)
    _write(rows, home)
    return public(row)


def unregister(ref: str, *, home=None, secrets=None) -> bool:
    bot = get_bot(ref, home)
    if bot is None:
        return False
    _write([r for r in _read(home) if r.get("id") != bot["id"]], home)
    if secrets is None:
        from waerhouse.secrets import Secrets

        secrets = Secrets()
    try:
        secrets.delete_key(KEY_PREFIX + bot["id"])
    except Exception:
        pass
    return True


def bot_key(bot_id: str, secrets) -> str:
    """Internal use only (the webhook header). Never log or show it."""
    try:
        return secrets.get_key(KEY_PREFIX + str(bot_id or "")) or ""
    except Exception:
        return ""


def migrate_providers(store, secrets, home=None) -> int:
    """Once: each Grok Bot bridge provider with a webhook URL becomes a registered bot (named after the provider, its
    key copied into the bot's keyring slot), so the dropdown lists it. The provider keeps its own URL and key, so
    agents saved before keep working unchanged. Returns how many bots were added."""
    try:
        marks = store._read_json("repairs.json", {})
        if not isinstance(marks, dict) or marks.get("bridge_bots_migrated"):
            return 0
    except Exception:
        return 0
    added = 0
    try:
        existing = {r.get("url") for r in _read(home)}
        for row in store.list_providers():
            if str(row.get("kind") or "") != "bridge":
                continue
            url = webhook_url(row.get("base_url") or "")
            if not url or url in existing:
                continue
            key = ""
            try:
                key = secrets.get_key(str(row.get("id") or "")) or ""
            except Exception:
                key = ""
            name = str(row.get("name") or "Grok Bot").strip() or "Grok Bot"
            if get_bot(name, home) is not None:
                name = f"{name} ({row.get('id')})"
            register(name, url, key, home=home, secrets=secrets)
            existing.add(url)
            added += 1
    except Exception:
        return added  # not marked: tried again next start
    marks["bridge_bots_migrated"] = f"{added} added"
    try:
        store._write_json("repairs.json", marks)
    except Exception:
        pass
    return added
