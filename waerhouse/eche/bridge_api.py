"""Waerhouse <-> Eche channel bridge (Contract v1).

Pure helpers for token derivation, designated-agent and eligible-room resolution,
message formatting, sliding-window rate limiting, idempotency caching, and
bounded recent-run retention.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import threading
import time
from collections import OrderedDict

from waerhouse.bridge.posts import _eche_agent_row, _hero_room_id, _room_is_hero
from waerhouse.delegation import is_delegation_room

BRIDGE_KEY_DOMAIN = b"waerhouse-eche-bridge-v1"
BRIDGE_URL_ENV = "ECHE_WAERHOUSE_BRIDGE_URL"
BRIDGE_URL_RE = re.compile(r"^http://127\.0\.0\.1:[1-9][0-9]{0,4}$")
CLIENT_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SNOWFLAKE_RE = re.compile(r"^\d{17,20}$")

MAX_TEXT_CHARS = 4000
PER_ROOM_LIMIT = 6
GLOBAL_LIMIT = 15
GET_SOFT_LIMIT = 120
RATE_WINDOW_S = 60.0
IDEMPOTENCY_TTL_S = 120.0
IDEMPOTENCY_MAX = 512
BRIDGE_RUNS_MAX = 64
BRIDGE_RUNS_TTL_S = 600.0


def validate_bridge_url(url: str | None) -> str:
    """Return a validated loopback http://127.0.0.1:<port> URL, or '' if invalid."""
    raw = str(url or "").strip()
    if not raw or not BRIDGE_URL_RE.fullmatch(raw):
        return ""
    try:
        port = int(raw.rsplit(":", 1)[1])
    except ValueError:
        return ""
    if not (1 <= port <= 65535):
        return ""
    return raw


def derive_bridge_token(relay_key: str) -> str:
    """Derive the 64-lowercase-hex scoped bridge bearer token from the stdin relay key."""
    return hmac.new(
        str(relay_key).encode("ascii"),
        BRIDGE_KEY_DOMAIN,
        hashlib.sha256,
    ).hexdigest()


def parse_snowflake(value: object) -> str:
    """Return a validated 17-20 digit Discord snowflake string, or ''."""
    if value is None or isinstance(value, bool):
        return ""
    raw = str(value).strip()
    return raw if SNOWFLAKE_RE.fullmatch(raw) else ""


def validate_client_request_id(value: object) -> tuple[bool, str]:
    """Validate optional client_request_id (max 64 chars [A-Za-z0-9_-])."""
    if value is None or value == "":
        return True, ""
    if not isinstance(value, str):
        return False, ""
    raw = value.strip()
    if not raw:
        return True, ""
    if not CLIENT_REQUEST_ID_RE.fullmatch(raw):
        return False, ""
    return True, raw


def resolve_designated_agent(store) -> tuple[dict | None, str]:
    """Resolve Eche's designated Waerhouse agent fresh from the store.

    Never creates an agent and never falls back to main_agent_id.
    """
    settings = store.settings()
    main_id = str(settings.get("main_agent_id") or "")
    providers = {
        str(row.get("id") or ""): row
        for row in store.list_providers()
        if isinstance(row, dict) and str(row.get("id") or "")
    }
    agents = [row for row in store.list_agents() if isinstance(row, dict)]

    # Candidate 1: settings["eche_agent_id"]
    stored = str(settings.get("eche_agent_id") or "")
    if stored and stored != main_id:
        for row in agents:
            if (
                str(row.get("id") or "") == stored
                and _eche_agent_row(row, providers)
                and bool(row.get("enabled", True))
            ):
                return row, ""

    # Candidate 2: fallback to enabled non-main Eche agent, preferring name == "Eche"
    matches = [
        row
        for row in agents
        if str(row.get("id") or "")
        and str(row.get("id") or "") != main_id
        and _eche_agent_row(row, providers)
        and bool(row.get("enabled", True))
    ]
    if matches:
        for row in matches:
            if str(row.get("name") or "") == "Eche":
                return row, ""
        return matches[0], ""

    return None, "No enabled Eche agent is configured in Waerhouse."


def _member_ids(room: dict | None) -> list[str]:
    return [str(m) for m in ((room or {}).get("member_ids") or []) if str(m)]


def room_is_eligible(store, room: dict | None, agent_id: str, *, hero_id: str | None = None) -> bool:
    """Return True iff room is eligible for Eche bridge access."""
    if not isinstance(room, dict) or not agent_id:
        return False
    if agent_id not in _member_ids(room):
        return False
    if hero_id is None:
        main_id = str(store.settings().get("main_agent_id") or "")
        hero_id = _hero_room_id(store, main_id)
    if _room_is_hero(room, hero_id):
        return False
    if is_delegation_room(room):
        return False
    return True


def eligible_rooms(store, agent_id: str) -> list[dict]:
    """List all eligible Waerhouse rooms that agent_id is a member of, formatted per Contract v1."""
    settings = store.settings()
    main_id = str(settings.get("main_agent_id") or "")
    hero_id = _hero_room_id(store, main_id)
    agents_by_id = {
        str(a.get("id") or ""): a
        for a in store.list_agents()
        if isinstance(a, dict) and str(a.get("id") or "")
    }
    out: list[dict] = []
    for room in store.list_rooms():
        if not room_is_eligible(store, room, agent_id, hero_id=hero_id):
            continue
        mids = _member_ids(room)
        is_eche_dm = str(room.get("kind") or "") == "dm" and mids == [agent_id]
        members: list[dict] = []
        for mid in mids:
            agent = agents_by_id.get(mid)
            if agent is not None:
                members.append({
                    "id": mid,
                    "name": str(agent.get("name") or mid),
                    "enabled": bool(agent.get("enabled", True)),
                    "is_self": mid == agent_id,
                })
            else:
                members.append({
                    "id": mid,
                    "name": mid,
                    "enabled": False,
                    "is_self": mid == agent_id,
                })
        out.append({
            "id": str(room.get("id") or ""),
            "name": str(room.get("name") or ""),
            "kind": str(room.get("kind") or ""),
            "default_reply": str(room.get("default_reply") or ""),
            "is_eche_dm": is_eche_dm,
            "members": members,
        })
    out.sort(key=lambda r: (bool(r["is_eche_dm"]), str(r["name"]).lower(), str(r["id"])))
    return out


def format_bridge_message(row: dict) -> dict:
    """Project a stored Waerhouse message row into the Contract v1 message schema."""
    return {
        "id": str(row.get("id") or ""),
        "room_id": str(row.get("room_id") or ""),
        "role": str(row.get("role") or ""),
        "speaker_id": str(row.get("speaker_id") or ""),
        "speaker_name": str(row.get("speaker_name") or ""),
        "text": str(row.get("text") or ""),
        "kind": str(row.get("kind") or ""),
        "run_id": str(row.get("run_id") or ""),
        "ts": str(row.get("ts") or row.get("created_at") or ""),
    }


class BridgeRateLimiter:
    """Sliding-window rate limiter for /api/v1/eche-bridge/*."""

    def __init__(
        self,
        *,
        per_room_limit: int = PER_ROOM_LIMIT,
        global_limit: int = GLOBAL_LIMIT,
        get_limit: int = GET_SOFT_LIMIT,
        window_s: float = RATE_WINDOW_S,
        clock=time.monotonic,
    ) -> None:
        self._per_room_limit = int(per_room_limit)
        self._global_limit = int(global_limit)
        self._get_limit = int(get_limit)
        self._window_s = float(window_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._room_hits: dict[str, list[float]] = {}
        self._global_hits: list[float] = []
        self._get_hits: list[float] = []

    def check_send(self, room_id: str) -> tuple[bool, int]:
        now = float(self._clock())
        with self._lock:
            self._global_hits = [t for t in self._global_hits if now - t < self._window_s]
            room_hits = [t for t in self._room_hits.get(room_id, []) if now - t < self._window_s]
            if room_hits:
                self._room_hits[room_id] = room_hits
            else:
                self._room_hits.pop(room_id, None)

            retry_candidates: list[float] = []
            if len(room_hits) >= self._per_room_limit:
                retry_candidates.append(self._window_s - (now - room_hits[0]))
            if len(self._global_hits) >= self._global_limit:
                retry_candidates.append(self._window_s - (now - self._global_hits[0]))
            if retry_candidates:
                retry_after = max(1, int(math.ceil(max(retry_candidates))))
                return False, retry_after

            self._global_hits.append(now)
            room_hits.append(now)
            self._room_hits[room_id] = room_hits
            return True, 0

    def check_get(self) -> tuple[bool, int]:
        now = float(self._clock())
        with self._lock:
            self._get_hits = [t for t in self._get_hits if now - t < self._window_s]
            if len(self._get_hits) >= self._get_limit:
                retry_after = max(1, int(math.ceil(self._window_s - (now - self._get_hits[0]))))
                return False, retry_after
            self._get_hits.append(now)
            return True, 0


class IdempotencyCache:
    """In-memory 120s TTL idempotency cache keyed by (room_id, client_request_id)."""

    def __init__(
        self,
        *,
        ttl_s: float = IDEMPOTENCY_TTL_S,
        max_entries: int = IDEMPOTENCY_MAX,
        clock=time.monotonic,
    ) -> None:
        self._ttl_s = float(ttl_s)
        self._max_entries = int(max_entries)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], tuple[float, int, dict]] = OrderedDict()

    def _prune(self, now: float) -> None:
        expired = [k for k, (ts, _, _) in self._entries.items() if now - ts >= self._ttl_s]
        for k in expired:
            self._entries.pop(k, None)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def get(self, room_id: str, client_request_id: str) -> tuple[int, dict] | None:
        if not client_request_id:
            return None
        now = float(self._clock())
        with self._lock:
            self._prune(now)
            hit = self._entries.get((room_id, client_request_id))
            if hit is None:
                return None
            return hit[1], hit[2]

    def put(self, room_id: str, client_request_id: str, status_code: int, payload: dict) -> None:
        if not client_request_id:
            return
        now = float(self._clock())
        with self._lock:
            self._prune(now)
            key = (room_id, client_request_id)
            self._entries[key] = (now, int(status_code), payload)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


class BridgeRunBuffer:
    """Bounded recent-runs ring buffer (max 64 entries, 10 min TTL) for bridge run polling."""

    def __init__(
        self,
        *,
        max_entries: int = BRIDGE_RUNS_MAX,
        ttl_s: float = BRIDGE_RUNS_TTL_S,
        clock=time.monotonic,
    ) -> None:
        self._max_entries = int(max_entries)
        self._ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, tuple[float, object]] = OrderedDict()

    def _prune(self, now: float) -> None:
        expired = [k for k, (ts, _) in self._runs.items() if now - ts >= self._ttl_s]
        for k in expired:
            self._runs.pop(k, None)
        while len(self._runs) > self._max_entries:
            self._runs.popitem(last=False)

    def add(self, run) -> None:
        run_id = str(getattr(run, "id", "") or "")
        if not run_id:
            return
        now = float(self._clock())
        with self._lock:
            self._prune(now)
            self._runs[run_id] = (now, run)
            self._runs.move_to_end(run_id)
            while len(self._runs) > self._max_entries:
                self._runs.popitem(last=False)

    def get(self, run_id: str):
        if not run_id:
            return None
        now = float(self._clock())
        with self._lock:
            self._prune(now)
            hit = self._runs.get(run_id)
            return hit[1] if hit is not None else None


# ---------------------------------------------------------------------------
# Reverse direction: Waerhouse agent -> Discord (catalog + outbox)
# ---------------------------------------------------------------------------

DISCORD_MAX_TEXT_CHARS = 1900
DISCORD_CATALOG_TTL_S = 300.0
DISCORD_OUTBOX_TTL_S = 120.0
DISCORD_OUTBOX_MAX = 128
DISCORD_PER_AGENT_LIMIT = 4
DISCORD_GLOBAL_LIMIT = 10
DISCORD_RATE_WINDOW_S = 60.0
DISCORD_VALID_ACK_STATUSES = frozenset({"sent", "blocked", "denied", "rate_limited", "failed"})
OUTBOX_ITEM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _clean_discord_label(value: object, max_len: int = 100) -> str:
    raw = " ".join(str(value or "").split())
    return raw[:max_len]


class DiscordOutboxItem:
    """One pending or resolved Waerhouse-agent -> Discord post request."""

    __slots__ = (
        "id",
        "agent_id",
        "agent_name",
        "room_id",
        "room_name",
        "guild_id",
        "guild_name",
        "channel_id",
        "channel_name",
        "text",
        "created_at",
        "status",
        "detail",
        "discord_message_id",
        "event",
    )

    def __init__(
        self,
        *,
        item_id: str,
        agent_id: str,
        agent_name: str,
        room_id: str,
        room_name: str,
        guild_id: str,
        guild_name: str,
        channel_id: str,
        channel_name: str,
        text: str,
        created_at: float,
    ) -> None:
        self.id = item_id
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.room_id = room_id
        self.room_name = room_name
        self.guild_id = guild_id
        self.guild_name = guild_name
        self.channel_id = channel_id
        self.channel_name = channel_name
        self.text = text
        self.created_at = created_at
        self.status = "pending"
        self.detail = ""
        self.discord_message_id = ""
        self.event = threading.Event()

    def to_outbox_dict(self) -> dict:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "room_id": self.room_id,
            "room_name": self.room_name,
            "guild_id": self.guild_id,
            "guild_name": self.guild_name,
            "channel_id": self.channel_id,
            "channel_name": self.channel_name,
            "text": self.text,
            "created_at": self.created_at,
        }


class DiscordOutboxBridge:
    """In-memory catalog of owner-eligible Discord channels + bounded outbound post queue.

    Hosted Eche syncs the eligible guild/channel catalog via PUT /api/v1/eche-bridge/discord/catalog
    and polls/acks pending posts via GET .../outbox and POST .../outbox/{id}/ack.
    Fail closed: when no fresh catalog has been synced, no channels are offered and posts are rejected.
    """

    def __init__(
        self,
        *,
        catalog_ttl_s: float = DISCORD_CATALOG_TTL_S,
        outbox_ttl_s: float = DISCORD_OUTBOX_TTL_S,
        max_items: int = DISCORD_OUTBOX_MAX,
        per_agent_limit: int = DISCORD_PER_AGENT_LIMIT,
        global_limit: int = DISCORD_GLOBAL_LIMIT,
        window_s: float = DISCORD_RATE_WINDOW_S,
        clock=time.monotonic,
    ) -> None:
        self._catalog_ttl_s = float(catalog_ttl_s)
        self._outbox_ttl_s = float(outbox_ttl_s)
        self._max_items = int(max_items)
        self._per_agent_limit = int(per_agent_limit)
        self._global_limit = int(global_limit)
        self._window_s = float(window_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._guilds: list[dict] = []
        self._channels_by_id: dict[str, dict] = {}
        self._catalog_updated_at: float = 0.0
        self._items: OrderedDict[str, DiscordOutboxItem] = OrderedDict()
        self._agent_hits: dict[str, list[float]] = {}
        self._global_hits: list[float] = []
        self._seq: int = 0

    def _catalog_fresh_locked(self, now: float) -> bool:
        return self._catalog_updated_at > 0.0 and (now - self._catalog_updated_at) < self._catalog_ttl_s

    def update_catalog(self, guilds: list) -> dict:
        """Replace the cached eligible Discord guild/channel catalog from Eche."""
        cleaned_guilds: list[dict] = []
        by_id: dict[str, dict] = {}
        if isinstance(guilds, list):
            for g in guilds[:50]:
                if not isinstance(g, dict):
                    continue
                gid = parse_snowflake(g.get("id"))
                if not gid:
                    continue
                gname = _clean_discord_label(g.get("name") or gid, 100)
                raw_chans = g.get("channels")
                if not isinstance(raw_chans, list):
                    continue
                chans: list[dict] = []
                for c in raw_chans[:200]:
                    if not isinstance(c, dict):
                        continue
                    cid = parse_snowflake(c.get("id"))
                    if not cid or cid in by_id:
                        continue
                    cname = _clean_discord_label(c.get("name") or cid, 100)
                    cat = _clean_discord_label(c.get("category") or "", 100)
                    entry = {
                        "id": cid,
                        "name": cname,
                        "category": cat,
                        "guild_id": gid,
                        "guild_name": gname,
                    }
                    chans.append({"id": cid, "name": cname, "category": cat})
                    by_id[cid] = entry
                if chans:
                    cleaned_guilds.append({"id": gid, "name": gname, "channels": chans})
        now = float(self._clock())
        with self._lock:
            self._guilds = cleaned_guilds
            self._channels_by_id = by_id
            self._catalog_updated_at = now
        return {
            "ok": True,
            "guild_count": len(cleaned_guilds),
            "channel_count": len(by_id),
        }

    def get_catalog(self) -> dict:
        now = float(self._clock())
        with self._lock:
            if not self._catalog_fresh_locked(now):
                return {"connected": False, "guilds": [], "channel_count": 0}
            guilds = [
                {
                    "id": g["id"],
                    "name": g["name"],
                    "channels": [dict(c) for c in g["channels"]],
                }
                for g in self._guilds
            ]
            return {
                "connected": True,
                "guilds": guilds,
                "channel_count": len(self._channels_by_id),
            }

    def has_channels(self) -> bool:
        now = float(self._clock())
        with self._lock:
            return self._catalog_fresh_locked(now) and bool(self._channels_by_id)

    def resolve_channel(
        self,
        *,
        channel_id: str = "",
        channel_name: str = "",
        guild_name: str = "",
    ) -> tuple[dict | None, list[dict], str]:
        """Resolve a target Discord channel strictly against the synced catalog."""
        now = float(self._clock())
        with self._lock:
            if not self._catalog_fresh_locked(now) or not self._channels_by_id:
                return None, [], "Eche Discord bridge is not connected or has no allowed channels."
            all_chans = [dict(v) for v in self._channels_by_id.values()]

        cid = parse_snowflake(channel_id)
        if channel_id and not cid:
            # Caller may have passed a channel name in channel_id
            if not channel_name:
                channel_name = str(channel_id).strip()
        if cid:
            hit = next((c for c in all_chans if c["id"] == cid), None)
            if hit is None:
                return None, [], f"Channel id {cid} is not in the allowed Discord channel catalog."
            return hit, [hit], ""

        want_chan = str(channel_name or "").strip().lstrip("#").casefold()
        want_guild = str(guild_name or "").strip().casefold()
        if not want_chan:
            return None, all_chans, "Specify a Discord channel_id or channel name (use discord_channels to list them)."

        pool = all_chans
        if want_guild:
            guild_exact = [c for c in pool if c["guild_name"].casefold() == want_guild or c["guild_id"] == want_guild]
            guild_sub = guild_exact or [c for c in pool if want_guild in c["guild_name"].casefold()]
            if not guild_sub:
                return None, [], f'No allowed Discord server matched "{guild_name}".'
            pool = guild_sub

        exact = [c for c in pool if c["name"].casefold() == want_chan]
        if len(exact) == 1:
            return exact[0], exact, ""
        if len(exact) > 1:
            return None, exact, f'Channel "#{channel_name}" matches multiple servers; pass channel_id or guild.'

        sub = [c for c in pool if want_chan in c["name"].casefold()]
        if len(sub) == 1:
            return sub[0], sub, ""
        if len(sub) > 1:
            return None, sub, f'Channel "{channel_name}" matches multiple channels; pass channel_id.'
        return None, [], f'No allowed Discord channel matched "{channel_name}".'

    def _prune_outbox_locked(self, now: float) -> None:
        expired = [k for k, item in self._items.items() if now - item.created_at >= self._outbox_ttl_s]
        for k in expired:
            item = self._items.pop(k, None)
            if item is not None and item.status == "pending":
                item.status = "failed"
                item.detail = "outbox item expired"
                item.event.set()
        while len(self._items) > self._max_items:
            _k, item = self._items.popitem(last=False)
            if item.status == "pending":
                item.status = "failed"
                item.detail = "outbox full"
                item.event.set()

    def _check_rate_locked(self, agent_id: str, now: float) -> tuple[bool, int]:
        cutoff = now - self._window_s
        self._global_hits = [t for t in self._global_hits if t > cutoff]
        ahits = [t for t in self._agent_hits.get(agent_id, []) if t > cutoff]
        if ahits:
            self._agent_hits[agent_id] = ahits
        else:
            self._agent_hits.pop(agent_id, None)

        if len(self._global_hits) >= self._global_limit:
            wait = max(1, int(math.ceil(self._window_s - (now - self._global_hits[0]))))
            return False, wait
        if len(ahits) >= self._per_agent_limit:
            wait = max(1, int(math.ceil(self._window_s - (now - ahits[0]))))
            return False, wait

        self._global_hits.append(now)
        self._agent_hits.setdefault(agent_id, []).append(now)
        return True, 0

    def enqueue_post(
        self,
        *,
        agent_id: str,
        agent_name: str,
        room_id: str,
        room_name: str,
        channel: dict,
        text: str,
    ) -> tuple[DiscordOutboxItem | None, str, int]:
        """Validate, rate-limit, and enqueue a Waerhouse-agent -> Discord post."""
        cleaned_text = str(text or "").strip()
        if not cleaned_text:
            return None, "text is required", 0
        if len(cleaned_text) > DISCORD_MAX_TEXT_CHARS:
            return None, f"text exceeds {DISCORD_MAX_TEXT_CHARS} characters", 0
        cid = parse_snowflake(channel.get("id"))
        gid = parse_snowflake(channel.get("guild_id"))
        if not cid or not gid:
            return None, "invalid Discord channel target", 0

        now = float(self._clock())
        with self._lock:
            if not self._catalog_fresh_locked(now) or cid not in self._channels_by_id:
                return None, "target Discord channel is not currently allowed or Eche is disconnected", 0
            self._prune_outbox_locked(now)
            ok, retry_after = self._check_rate_locked(agent_id or "unknown", now)
            if not ok:
                return None, f"Discord post rate limit reached; try again in {retry_after}s.", retry_after
            self._seq += 1
            item_id = f"dp_{int(time.time() * 1000)}_{self._seq}"
            item = DiscordOutboxItem(
                item_id=item_id,
                agent_id=str(agent_id or ""),
                agent_name=_clean_discord_label(agent_name or "Agent", 80),
                room_id=str(room_id or ""),
                room_name=_clean_discord_label(room_name or "", 80),
                guild_id=gid,
                guild_name=_clean_discord_label(channel.get("guild_name") or gid, 100),
                channel_id=cid,
                channel_name=_clean_discord_label(channel.get("name") or cid, 100),
                text=cleaned_text,
                created_at=now,
            )
            self._items[item_id] = item
            return item, "", 0

    def pending_items(self) -> list[dict]:
        """Return all currently pending outbox items for Eche to deliver."""
        now = float(self._clock())
        with self._lock:
            self._prune_outbox_locked(now)
            return [item.to_outbox_dict() for item in self._items.values() if item.status == "pending"]

    def ack_item(
        self,
        item_id: str,
        *,
        status: str,
        detail: str = "",
        discord_message_id: str = "",
    ) -> dict | None:
        if not item_id or not OUTBOX_ITEM_ID_RE.fullmatch(item_id):
            return None
        clean_status = str(status or "").strip().lower()
        if clean_status not in DISCORD_VALID_ACK_STATUSES:
            clean_status = "failed"
        now = float(self._clock())
        with self._lock:
            self._prune_outbox_locked(now)
            item = self._items.get(item_id)
            if item is None:
                return None
            if item.status == "pending":
                item.status = clean_status
                item.detail = _clean_discord_label(detail, 300)
                item.discord_message_id = parse_snowflake(discord_message_id)
                item.event.set()
            return {
                "id": item.id,
                "status": item.status,
                "detail": item.detail,
                "discord_message_id": item.discord_message_id,
                "agent_id": item.agent_id,
                "channel_id": item.channel_id,
                "guild_id": item.guild_id,
            }

    def wait_for_ack(self, item: DiscordOutboxItem, *, timeout_s: float = 15.0) -> dict:
        item.event.wait(max(0.05, float(timeout_s)))
        with self._lock:
            if item.status == "pending":
                item.status = "failed"
                item.detail = "Timed out waiting for Eche to deliver the Discord message."
                item.event.set()
            return {
                "id": item.id,
                "status": item.status,
                "detail": item.detail,
                "discord_message_id": item.discord_message_id,
            }
