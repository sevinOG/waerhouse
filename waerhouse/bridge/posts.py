"""Unprompted posts: a registered bridge bot writes into a room without the user sending a message first.

  bridge/posts/<id>.json        a post: id, created, bot (registered bot id), room (name or id), text, run, sig
  bridge/posts/done/<id>.*      handled posts and their status (accepted / rejected: why)

`sig` is an HMAC-SHA256 of the other fields keyed with the bot's key from the OS keyring, so only someone who can read
that key (the bot's owner, on this PC) can post as the bot. The key is never written to the file, a log or the audit
log. The running app picks the file up, checks the bot, the signature, the room and that one of the room's members is
that bot's agent, then posts the text as that agent; unless run is false, it starts a run as a user message would
(any older run in a Collaboration room is superseded), and the posting agent does not answer its own post.

Provider-agnostic: anything that can register a bot (bridge/bots.json + keyring) can post this way."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path

MAX_TEXT = 20_000
FIELDS = ("id", "created", "bot", "room", "text", "run")
ECHE_FIELDS = (
    "id", "created", "bot", "room", "text", "run", "owner_uid", "nonce",
    "discord_channel_id", "discord_message_id",
)
FRESH_PAST_S = 120
FRESH_FUTURE_S = 30
POST_PRUNE_DAYS = 14
_SEEN: dict[str, dict[str, set]] = {}


def posts_dir(home=None) -> Path:
    from waerhouse.bridge import bridge_dir

    root = bridge_dir(home) / "posts"
    (root / "done").mkdir(parents=True, exist_ok=True)
    return root


def _payload(post: dict, fields=FIELDS) -> bytes:
    data = {k: post.get(k) for k in fields}
    for name in ("discord_channel_id", "discord_message_id"):
        if name in data:
            data[name] = str(data.get(name) or "")
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _sign(post: dict, key: str, fields=FIELDS) -> str:
    return hmac.new(str(key).encode("utf-8"), _payload(post, fields), hashlib.sha256).hexdigest()


def freshness(created, now: float | None = None) -> tuple[bool, str]:
    """A post may be up to 120s old and up to 30s in the future."""
    now = time.time() if now is None else now
    try:
        stamp = float(created)
    except (TypeError, ValueError):
        return False, "stale"
    if stamp < now - FRESH_PAST_S:
        return False, "stale"
    if stamp > now + FRESH_FUTURE_S:
        return False, "future"
    return True, ""


def _bucket(home) -> dict[str, set]:
    return _SEEN.setdefault(str(home), {"id": set(), "nonce": set()})


def note_seen(home, post_id: str, nonce: str = "") -> None:
    bucket = _bucket(home)
    if post_id:
        bucket["id"].add(str(post_id))
    if nonce:
        bucket["nonce"].add(str(nonce))


def _accepted_seen(home) -> tuple[set, set]:
    ids, nonces = set(), set()
    done = posts_dir(home) / "done"
    if not done.is_dir():
        return ids, nonces
    for path in done.glob("*.status.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not str(row.get("status") or "").startswith("accepted"):
            continue
        if row.get("id"):
            ids.add(str(row["id"]))
        if row.get("nonce"):
            nonces.add(str(row["nonce"]))
    return ids, nonces


def replay_reason(home, post: dict) -> str:
    post_id = str((post or {}).get("id") or "")
    nonce = str((post or {}).get("nonce") or "")
    bucket = _bucket(home)
    done_ids, done_nonces = _accepted_seen(home)
    if post_id and (post_id in bucket["id"] or post_id in done_ids):
        return "replay"
    if nonce and (nonce in bucket["nonce"] or nonce in done_nonces):
        return "replay"
    return ""


def sign(post: dict, key: str) -> str:
    return _sign(post, key, FIELDS)


def _sig_ok(got, expected) -> bool:
    """Constant-time check. A different length is a bad signature, never an exception."""
    left = str(got or "")
    right = str(expected or "")
    if not left or len(left) != len(right):
        return False
    try:
        return hmac.compare_digest(left, right)
    except Exception:
        return False


def _secrets(secrets):
    if secrets is None:
        from waerhouse.secrets import Secrets

        secrets = Secrets()
    return secrets


def write_post(bot_ref: str, room_ref: str, text: str, *, run: bool = True, home=None, secrets=None) -> dict:
    """Sign and drop a post for the running app. Raises ValueError for an unknown bot, a bot with no key, or no
    text. Returns {id, bot, room} (never the key)."""
    from waerhouse.bridge import bots, new_id, write_atomic

    bot = bots.get_bot(bot_ref, home)
    if bot is None:
        raise ValueError(f"no registered bot {str(bot_ref)[:60]!r} (register it with: python -m waerhouse.bridge register)")
    key = bots.bot_key(bot["id"], _secrets(secrets)) if bot.get("key_set") else ""
    if not key:
        raise ValueError(f"bot {bot['name']!r} has no key stored; register it again with --key-stdin")
    text = str(text or "").strip()
    if not text:
        raise ValueError("the post is empty")
    if len(text) > MAX_TEXT:
        raise ValueError(f"the post is longer than {MAX_TEXT} characters")
    room = str(room_ref or "").strip()
    if not room:
        raise ValueError("a room name or id is needed")
    post = {"id": new_id(), "created": time.time(), "bot": bot["id"], "room": room, "text": text, "run": bool(run)}
    post["sig"] = sign(post, key)
    write_atomic(posts_dir(home) / f"{post['id']}.json", post)
    return {"id": post["id"], "bot": bot["name"], "room": room}


def resolve_room(store, ref: str) -> tuple[dict | None, str]:
    ref = str(ref or "").strip()
    rooms = store.list_rooms()
    for row in rooms:
        if row.get("id") == ref:
            return row, ""
    named = [r for r in rooms if str(r.get("name") or "").strip().lower() == ref.lower()]
    if len(named) > 1:
        return None, "more than one room has that name; use its id"
    return (named[0], "") if named else (None, "no such room")


def check(post, store, secrets, home=None) -> tuple[dict | None, str]:
    """(accepted {room, agent_id, text, run}, "") or (None, why). Never raises."""
    from waerhouse.bridge import bots

    if not isinstance(post, dict):
        return None, "not a post"
    bot = bots.get_bot(str(post.get("bot") or ""), home)
    if bot is None or bot["id"] != post.get("bot"):
        return None, "unknown bot"
    key = bots.bot_key(bot["id"], secrets) if bot.get("key_set") else ""
    if not key:
        return None, "the bot has no key stored"
    if not _sig_ok(post.get("sig"), sign(post, key)):
        return None, "bad signature"
    fresh, why = freshness(post.get("created"))
    if not fresh:
        return None, why
    replay = replay_reason(home, post)
    if replay:
        return None, replay
    text = str(post.get("text") or "").strip()
    if not text or len(text) > MAX_TEXT:
        return None, "empty or too long"
    room, why = resolve_room(store, str(post.get("room") or ""))
    if room is None:
        return None, why
    agent_id = ""
    for member in room.get("member_ids") or []:
        row = store.get_agent(member) or {}
        provider = store.get_provider(str(row.get("provider_id") or "")) or {}
        if row and provider.get("kind") == "bridge" and str(row.get("bridge_bot") or "") == bot["id"]:
            agent_id = str(row.get("id"))
            break
    if not agent_id:
        return None, "no member of that room is this bot's agent"
    return {"room": room, "agent_id": agent_id, "text": text, "run": post.get("run") is not False,
            "bot": bot["id"], "origin": "agent", "source": "bridge"}, ""


def _ids(row) -> list[str]:
    return [str(item) for item in ((row or {}).get("member_ids") or []) if str(item)]


def _eche_agent_row(row, providers: dict) -> bool:
    provider = providers.get(str((row or {}).get("provider_id") or "")) or {}
    return str(provider.get("kind") or "") == "eche" or str((row or {}).get("kind") or "") == "eche"


def _hero_room_id(store, main_id: str) -> str:
    sole = []
    named = []
    for row in store.list_rooms():
        room_id = str(row.get("id") or "")
        if not room_id:
            continue
        members = _ids(row)
        kind = str(row.get("kind") or "")
        name = str(row.get("name") or "")
        if kind == "dm" and name in {"Main", "Hero"}:
            named.append(room_id)
        if main_id and kind == "dm" and members == [main_id]:
            sole.append((name, room_id))
    if sole:
        for name, room_id in sole:
            if name in {"Main", "Hero"}:
                return room_id
        return sole[0][1]
    if not main_id and named:
        return named[0]
    return ""


def _room_is_hero(row, hero_id: str) -> bool:
    if hero_id and str((row or {}).get("id") or "") == hero_id:
        return True
    return str((row or {}).get("name") or "") in {"Main", "Hero"}


def ensure_eche_dm(store, agent_id: str = "") -> tuple[dict | None, str]:
    """The DM bound to the Eche agent. Creates the agent and the DM when they are missing.

    ``eche_agent_id`` and ``eche_room_id`` are the stable binding, re-checked on every call.
    The hero DM (Main / Orca) is never returned. (None, reason) when the binding cannot be made.
    """
    from waerhouse.agents import Agent
    from waerhouse.store import new_id

    try:
        settings = store.settings()
        providers = {str(row.get("id") or ""): row for row in store.list_providers() if str(row.get("id") or "")}
        agents = [row for row in store.list_agents() if isinstance(row, dict)]
    except Exception:
        return None, "could not read settings"
    main_id = str(settings.get("main_agent_id") or "")
    hero_id = _hero_room_id(store, main_id)
    by_id = {str(row.get("id") or ""): row for row in agents if str(row.get("id") or "")}
    preferred = str(agent_id or settings.get("eche_agent_id") or "")
    bound = by_id.get(preferred) if preferred and preferred != main_id else None
    chosen_id = preferred if bound is not None and _eche_agent_row(bound, providers) else ""
    if not chosen_id:
        matches = [
            row for row in agents
            if str(row.get("id") or "") and str(row.get("id") or "") != main_id and _eche_agent_row(row, providers)
        ]
        named = [row for row in matches if str(row.get("name") or "") == "Eche"]
        picked = (named or matches or [None])[0]
        if picked is not None:
            chosen_id = str(picked.get("id") or "")
    if not chosen_id:
        provider = next((row for row in providers.values() if str(row.get("kind") or "") == "eche"), None)
        if provider is None:
            return None, "Eche provider is missing."
        taken = {str(row.get("name") or "").strip().lower() for row in agents}
        name = "Eche"
        number = 2
        while name.lower() in taken:
            name = f"Eche {number}"
            number += 1
        chosen_id = new_id()
        record = Agent(
            id=chosen_id,
            name=name,
            provider_id=str(provider.get("id") or ""),
            model="eche",
            personality="",
            reply_mode="always",
            enabled=True,
            toolsets_v=1,
        )
        store.upsert_agent(record.to_dict())
    if not chosen_id or chosen_id == main_id:
        return None, "Eche agent is the main agent"

    def usable(row) -> bool:
        return not _room_is_hero(row, hero_id) and _ids(row) == [chosen_id]

    room = None
    stored = str(settings.get("eche_room_id") or "")
    rooms = list(store.list_rooms())
    if stored:
        for row in rooms:
            if str(row.get("id") or "") == stored and usable(row):
                room = row
                break
    if room is None:
        sole = [row for row in rooms if usable(row)]
        for row in sole:
            if str(row.get("kind") or "") == "dm" and str(row.get("name") or "") == "Eche":
                room = row
                break
        if room is None:
            for row in sole:
                if str(row.get("kind") or "") == "dm":
                    room = row
                    break
        if room is None and sole:
            room = sole[0]
    if room is None:
        room = {
            "id": new_id(),
            "name": "Eche",
            "kind": "dm",
            "member_ids": [chosen_id],
            "default_reply": chosen_id,
            "workspace": "",
            "sandbox_locked": True,
        }
        room = store.upsert_room(room)
    room_id = str((room or {}).get("id") or "")
    if not room_id or _room_is_hero(room, hero_id):
        return None, "refusing the main DM"
    updates = {}
    if str(settings.get("eche_agent_id") or "") != chosen_id:
        updates["eche_agent_id"] = chosen_id
    if str(settings.get("eche_room_id") or "") != room_id:
        updates["eche_room_id"] = room_id
    if updates:
        try:
            store.save_settings(updates)
        except Exception:
            return None, "could not store the Eche DM binding"
    fresh = store.get_room(room_id) or room
    return fresh, ""


def check_eche(post, store, key: str, owner_uid: str, home=None, *, main_agent_id: str = "") -> tuple[dict | None, str]:
    """An Eche owner post. The signature is the in-memory relay key, not a keyring bot key.

    The post is filed in the Eche DM. A room name of Main, or any other agent's chat, is not used.
    """
    if not isinstance(post, dict) or str(post.get("bot") or "") != "eche":
        return None, "not a post"
    if not key or not _sig_ok(post.get("sig"), _sign(post, key, ECHE_FIELDS)):
        return None, "bad signature"
    uid = str(owner_uid or "").strip()
    if not uid:
        return None, "no owner"
    if str(post.get("owner_uid") or "") != uid:
        return None, "wrong owner"
    fresh, why = freshness(post.get("created"))
    if not fresh:
        return None, why
    replay = replay_reason(home, post)
    if replay:
        return None, replay
    text = str(post.get("text") or "").strip()
    if not text or len(text) > MAX_TEXT:
        return None, "empty or too long"
    room, why = ensure_eche_dm(store)
    if room is None:
        return None, why or "no Eche DM"
    main_id = str(main_agent_id or "")
    if not main_id:
        try:
            main_id = str(store.settings().get("main_agent_id") or "")
        except Exception:
            main_id = ""
    if _room_is_hero(room, _hero_room_id(store, main_id)):
        return None, "refusing the main DM"
    agent_id = ""
    providers = {}
    try:
        providers = {str(row.get("id") or ""): row for row in store.list_providers()}
    except Exception:
        providers = {}
    for member in _ids(room):
        row = store.get_agent(member) or {}
        if row and _eche_agent_row(row, providers):
            agent_id = str(row.get("id"))
            break
    if not agent_id:
        members = _ids(room)
        agent_id = members[0] if len(members) == 1 else ""
    if not agent_id or (main_id and agent_id == main_id):
        return None, "no Eche DM"
    return {
        "room": room,
        "agent_id": agent_id,
        "text": text,
        "run": post.get("run") is not False,
        "bot": "eche",
        "origin": "owner",
        "source": "eche",
        "nonce": str(post.get("nonce") or ""),
        "discord_channel_id": str(post.get("discord_channel_id") or ""),
        "discord_message_id": str(post.get("discord_message_id") or ""),
    }, ""


def pending(home=None) -> list[Path]:
    root = posts_dir(home)
    files = [p for p in root.glob("*.json") if not p.name.startswith(".")]
    return sorted(files, key=lambda p: p.stat().st_mtime)


def file_done(path: Path, status: str, home=None) -> None:
    from waerhouse.bridge import now_iso, write_atomic

    done = posts_dir(home) / "done"
    nonce = ""
    created = None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            nonce = str(raw.get("nonce") or "")
            created = raw.get("created")
    except (OSError, ValueError):
        pass
    try:
        os.replace(path, done / path.name)
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass
    body = {"id": path.stem, "status": status, "finished": now_iso()}
    if nonce:
        body["nonce"] = nonce
    if created is not None:
        body["created"] = created
    try:
        write_atomic(done / f"{path.stem}.status.json", body)
    except OSError:
        pass


def prune_done(home=None, days: float = POST_PRUNE_DAYS, now: float | None = None) -> int:
    """Delete handled post files older than 14 days."""
    root = posts_dir(home) / "done"
    cutoff = (time.time() if now is None else now) - days * 86400
    removed = 0
    if not root.is_dir():
        return 0
    for path in root.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed
