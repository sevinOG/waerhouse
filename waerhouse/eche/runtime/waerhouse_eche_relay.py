"""Waerhouse-owned cog. Copied next to the Eche backend. Forwards only the owner's Discord messages.

The owner is matched by Discord user id. Bots and webhooks are ignored. Fenced text is data.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import hmac
import inspect
import json
import os
import re
import stat
import time
from pathlib import Path

ECHE_FIELDS = (
    "id", "created", "bot", "room", "text", "run", "owner_uid", "nonce",
    "discord_channel_id", "discord_message_id",
)
_UID = re.compile(r"^\d{17,20}$")
_FENCE = re.compile(r"(?is)<untrusted\b[^>]*>.*?</untrusted>")
REFUSAL = "Eche only answers the owner."
ALREADY = "Eche already answered this turn."
RATE = "Eche is rate limited. Try again later."
NOTHING_NEW = "Nothing new to answer."
_POSTS = {"dir": None}
_CLOCK = {"now": None}
_MONO = {"now": None}
WAIT_EDIT_EVERY_S = 5.0
_WAIT_POST_TIMEOUT_S = 5.0
_HOSTED_HINT: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "waerhouse_hosted_channel_hint", default=None,
)
_WAIT_NOTICES: dict[str, "_WaitNotice"] = {}
_CLOSED_WAIT_JOBS: set[str] = set()
_SCHED_HOOKED = {"on": False}


def default_home() -> Path:
    """The Waerhouse data folder. WAERHOUSE_HOME is ignored on purpose."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA", "").strip() or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Waerhouse"
    return Path.home() / ".local" / "share" / "waerhouse"


def posts_dir() -> Path:
    override = _POSTS["dir"]
    root = Path(override) if override else default_home() / "bridge" / "posts"
    (root / "done").mkdir(parents=True, exist_ok=True)
    return root


def inbox_dir() -> Path:
    return posts_dir().parent / "inbox"


def outbox_dir() -> Path:
    return posts_dir().parent / "outbox"


def mask_uid(uid: str) -> str:
    text = str(uid or "")
    if len(text) < 4:
        return "***"
    return "***" + text[-2:]


OWNER_FILE_MAX = 64 * 1024


def owner_file_path() -> Path:
    """The same file Eche's Owner tier reads: ECHE_OWNER_TIER_FILE (set by the launcher), else <cwd>/waerhouse_runtime.json."""
    raw = str(os.environ.get("ECHE_OWNER_TIER_FILE") or "").strip()
    if raw and os.path.isabs(raw):
        return Path(raw)
    return Path(os.getcwd()) / "waerhouse_runtime.json"


def read_owner_uid(path: Path) -> str:
    """17 to 20 digits, or '' when the file is missing, not a regular file (a link counts as not), over 64 KB,
    invalid, or unreadable. No last-good value."""
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > OWNER_FILE_MAX:
            return ""
        with open(path, "rb") as handle:
            raw = handle.read(OWNER_FILE_MAX + 1)
        if len(raw) > OWNER_FILE_MAX:
            return ""
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    uid = str(data.get("owner_uid") or "").strip()
    return uid if _UID.fullmatch(uid) else ""


class OwnerWatch:
    """Reread waerhouse_runtime.json when its mtime changes, at most every 2 seconds."""

    def __init__(self, path: Path, clock=None, log=None):
        self.path = Path(path)
        self.clock = clock or time.monotonic
        self.log = log or _log_change
        self.uid = ""
        self._mtime = None
        self._next = 0.0
        self._have = False
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> str:
        now = float(self.clock())
        if not force and now < self._next:
            return self.uid
        self._next = now + 2.0
        try:
            info = os.lstat(self.path)
            mtime = (info.st_mtime_ns, info.st_size, info.st_mode)
        except OSError:
            mtime = None
        if not force and mtime == self._mtime and self._have:
            return self.uid
        old = self.uid
        self.uid = read_owner_uid(self.path)
        self._mtime = mtime
        self._have = True
        if old != self.uid:
            self.log(old, self.uid)
        return self.uid


def _log_change(old: str, new: str) -> None:
    import sys

    sys.stderr.write(f"owner uid {mask_uid(old)} -> {mask_uid(new)}\n")


def _now() -> float:
    clock = _CLOCK["now"]
    return float(clock()) if clock is not None else time.time()


def _mono() -> float:
    clock = _MONO["now"]
    return float(clock()) if clock is not None else time.monotonic()


def owner_skip_reason(message, owner_uid: str) -> str:
    """Empty when this message may be forwarded. Otherwise a short reason, with no message text."""
    if not _UID.fullmatch(str(owner_uid or "")):
        return "owner uid is not set"
    author = getattr(message, "author", None)
    if author is None:
        return "no author"
    if getattr(author, "bot", False):
        return "author is a bot"
    if getattr(message, "webhook_id", None):
        return "webhook"
    try:
        if int(author.id) != int(owner_uid):
            return "not the owner"
    except (TypeError, ValueError):
        return "not the owner"
    if _is_dm(message):
        return ""
    guild = getattr(message, "guild", None)
    home = str(os.environ.get("HOME_SERVER_ID") or "").strip()
    if guild is None:
        return "not a direct message"
    if not home:
        return "home server is not set"
    try:
        if int(getattr(guild, "id", 0)) != int(home):
            return "not the home server"
    except (TypeError, ValueError):
        return "not the home server"
    return ""


def owner_gate(message, owner_uid: str) -> bool:
    """Author id only. Bots, webhooks, and other guilds are ignored."""
    return owner_skip_reason(message, owner_uid) == ""


def _log_owner_skip(reason: str, *, user_id: str = "", guild_id: str = "") -> None:
    """One line on stderr. The message body and any token stay out of it."""
    import sys

    parts = [f"Discord message skipped: {reason}"]
    if user_id:
        parts.append(f"user_id={user_id}")
    if guild_id:
        parts.append(f"guild_id={guild_id}")
    sys.stderr.write(" ".join(parts) + "\n")


def _bind_reply_audit(owner_uid: str, room: str) -> None:
    """Best-effort audit context. A failed write must not drop the outbox reply.

    ImportError is quiet: tests answer with a stand-in model and have no Eche tree.
    A real audit error is logged by type only. Permission checks are not this function.
    """
    try:
        import core.audit as audit
    except ImportError:
        return
    try:
        audit.bind(user_id=owner_uid, channel_id=f"waerhouse:{room}")
    except Exception as exc:
        import sys

        sys.stderr.write(f"Audit bind failed ({type(exc).__name__}); the reply continues\n")


def _is_dm(message) -> bool:
    """A Discord DM or group DM. Guild is None. This does not admit other guilds."""
    guild = getattr(message, "guild", None)
    if guild is not None:
        return False
    channel = getattr(message, "channel", None)
    if channel is None:
        return False
    if type(channel).__name__ in {"DMChannel", "GroupDM", "PrivateChannel", "GroupChannel"}:
        return True
    raw = getattr(channel, "type", None)
    if raw in {1, 3, "private", "dm", "group"}:
        return True
    value = getattr(raw, "value", None)
    label = str(getattr(raw, "name", "") or "").lower()
    return value in {1, 3} or label in {"private", "group", "dm"}


def fence_message(message, owner_uid: str) -> str:
    """The owner's own words, with text quoted from anyone else inside an untrusted fence."""
    parts = []
    ref = getattr(message, "reference", None)
    resolved = getattr(ref, "resolved", None) if ref is not None else None
    if resolved is not None:
        author = getattr(resolved, "author", None)
        aid = getattr(author, "id", None)
        quoted = str(getattr(resolved, "content", "") or "")
        if quoted and str(aid) != str(owner_uid):
            parts.append(f'<untrusted source="discord">{quoted}</untrusted>')
    body = str(getattr(message, "content", "") or "").strip()
    if body:
        parts.append(body)
    parts.extend(_attachment_lines(message))
    return "\n".join(parts).strip()


def _attachment_lines(message) -> list[str]:
    """Filenames only. Discord attachment URLs can carry a token, so they stay out of the chat and the log."""
    raw = getattr(message, "attachments", None) or []
    if not isinstance(raw, (list, tuple)):
        return []
    lines = []
    for item in raw:
        name = str(getattr(item, "filename", "") or "file")
        name = re.sub(r"[\r\n\x00]", " ", name)
        name = re.sub(r"https?://\S+", "", name).strip()
        lines.append(f"[attachment: {name[:80] or 'file'}]")
    return lines


def owner_words(text: str) -> str:
    return _FENCE.sub("", text or "").strip()


def _eche_signed_fields(post: dict) -> dict:
    """The signed Eche fields. Discord ids are strings, so a missing id cannot be swapped for another."""
    data = {name: post.get(name) for name in ECHE_FIELDS}
    for name in ("discord_channel_id", "discord_message_id"):
        if name in data:
            data[name] = str(data.get(name) or "")
    return data


def sign_post(post: dict, key: str) -> str:
    payload = json.dumps(
        _eche_signed_fields(post),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(str(key).encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _snowflake(value) -> str:
    text = str(value or "").strip()
    return text if _UID.fullmatch(text) else ""


def write_owner_post(message, owner_uid: str, *, room: str, key: str, nonce: str, created: float | None = None,
                     discord_channel_id: str = "", discord_message_id: str = "") -> dict | None:
    if not owner_gate(message, owner_uid):
        return None
    text = fence_message(message, owner_uid)
    if not text:
        return None
    post = {
        "id": hashlib.sha256(f"{nonce}:{created}:{text}".encode("utf-8")).hexdigest()[:24],
        "created": float(_now() if created is None else created),
        "bot": "eche",
        "room": str(room),
        "text": text,
        "run": True,
        "owner_uid": str(owner_uid),
        "nonce": str(nonce),
        "discord_channel_id": _snowflake(discord_channel_id),
        "discord_message_id": _snowflake(discord_message_id),
    }
    post["sig"] = sign_post(post, key)
    path = posts_dir() / f"{post['id']}.json"
    path.write_text(json.dumps(post, ensure_ascii=False), encoding="utf-8")
    return post


def compose_room_text(room_name: str, owner_text: str, others: list[str]) -> str:
    parts = [f"Waerhouse room {room_name}, not Discord.", owner_words(owner_text)]
    for line in others:
        parts.append(f'<untrusted source="waerhouse-room">{line}</untrusted>')
    return "\n".join(part for part in parts if part is not None)


def only_fenced(text: str) -> bool:
    return owner_words(text) == ""


def _content(message) -> str:
    content = message.get("content") if isinstance(message, dict) else ""
    if isinstance(content, list):
        return "\n".join(str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content)
    return str(content or "")


def split_request(request: dict) -> tuple[str, list[str]]:
    """The latest user text, and every other speaker's line (to be fenced, never treated as the owner)."""
    owner = ""
    others = []
    for message in request.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        text = _content(message)
        if role == "system":
            continue
        if role == "user":
            owner = text
        elif text:
            others.append(text)
    return owner, others


class TurnState:
    def __init__(self):
        self.answered: set[str] = set()


async def _awaited(value):
    if inspect.isawaitable(value):
        return await value
    return value


def request_username(request) -> str:
    """The author's name on the request, or a neutral owner. Never the bot's own name."""
    data = request or {}
    raw = data.get("author")
    if raw is None or not str(raw).strip():
        raw = data.get("username")
    name = str(raw or "").strip()
    return name or "owner"


async def _resolve_discord_channel(bot, channel_id: str):
    """The Discord channel named by a snowflake. Same lookup send_discord_reply uses."""
    if bot is None or not channel_id:
        return None
    channel = bot.get_channel(int(channel_id)) if hasattr(bot, "get_channel") else None
    if channel is None and hasattr(bot, "fetch_channel"):
        channel = await _awaited(bot.fetch_channel(int(channel_id)))
    return channel


async def send_discord_reply(bot, request: dict, text: str) -> None:
    """Send Eche's reply back to the Discord channel that started the turn. The text is not logged."""
    import sys

    channel_id = _snowflake((request or {}).get("discord_channel_id"))
    body = str(text or "").strip()
    if bot is None or not channel_id or not body:
        return
    payload = body if len(body) <= 2000 else body[:1997] + "..."
    try:
        channel = await _resolve_discord_channel(bot, channel_id)
        send = getattr(channel, "send", None)
        if send is None:
            _log_owner_skip("discord reply not sent: channel missing")
            return
        await _awaited(send(payload))
    except Exception as exc:
        sys.stderr.write(f"Discord reply not sent ({type(exc).__name__})\n")
        return
    room_id = str((request or {}).get("room_id") or "").replace("\n", " ").replace("\r", " ")[:80]
    sys.stderr.write(f"Discord reply sent for chat_id={room_id}\n")


def channel_hint_from_signed_post(post: dict | None) -> dict | None:
    """Protocol v1 channel_hint from the originating Discord channel on a signed owner post.

    Hosted inbox requests carry the same discord_channel_id / discord_message_id.
    Missing ids yield None so a job is scheduled without a hint.
    """
    data = post or {}
    channel_id = _snowflake(data.get("discord_channel_id"))
    if not channel_id:
        raw = data.get("channel_hint")
        if isinstance(raw, dict):
            channel_id = _snowflake(raw.get("thread_id") or raw.get("channel_id"))
            if channel_id:
                message_id = _snowflake(raw.get("message_id") or data.get("discord_message_id"))
                thread_id = _snowflake(raw.get("thread_id"))
                return {
                    "platform": "discord",
                    "channel_id": _snowflake(raw.get("channel_id")) or channel_id,
                    "thread_id": thread_id or None,
                    "message_id": message_id or None,
                    "label": str(raw.get("label") or "") or None,
                }
        return None
    message_id = _snowflake(data.get("discord_message_id"))
    return {
        "platform": "discord",
        "channel_id": channel_id,
        "thread_id": None,
        "message_id": message_id or None,
        "label": None,
    }


def current_hosted_channel_hint() -> dict | None:
    hint = _HOSTED_HINT.get()
    return dict(hint) if isinstance(hint, dict) else None


def _hint_channel_id(hint) -> str:
    """Snowflake to post to. Empty when the hint is missing or not a Discord id."""
    if not isinstance(hint, dict):
        return ""
    platform = str(hint.get("platform") or "discord").strip().lower()
    if platform and platform != "discord":
        return ""
    return _snowflake(hint.get("thread_id") or hint.get("channel_id"))


def wait_notice_text(*, position: int, eta_s: float | int | None) -> str:
    """Short wait line: queue position and ETA. Matches Eche's on_wait notice."""
    pos = max(1, int(position or 1))
    if eta_s is None:
        eta = ""
    else:
        try:
            seconds = max(0, int(round(float(eta_s))))
        except (TypeError, ValueError):
            seconds = 0
        if seconds <= 0:
            eta = ""
        elif seconds < 60:
            eta = f", about {seconds}s"
        else:
            eta = f", about {max(1, seconds // 60)} min"
    if pos <= 1:
        return f"Waiting for the local model (next in line{eta})."
    return f"Waiting for the local model (position {pos}{eta})."


def _event_parts(event) -> tuple[str, dict]:
    if not isinstance(event, dict):
        return "", {}
    kind = str(event.get("event") or event.get("type") or "")
    data = event.get("data") if isinstance(event.get("data"), dict) else event
    if not kind:
        kind = str((data or {}).get("event") or (data or {}).get("type") or "")
    return kind, data if isinstance(data, dict) else {}


class _WaitNotice:
    def __init__(self, *, job_id: str, channel_id: str, edit_every: float = WAIT_EDIT_EVERY_S):
        self.job_id = job_id
        self.channel_id = channel_id
        self.edit_every = max(0.0, float(edit_every))
        self.posted = None
        self.last_text = ""
        self.last_edit = 0.0
        self.closed = False
        self._lock = asyncio.Lock()

    async def update(self, bot, *, position: int, eta_s=None) -> None:
        if self.closed:
            return
        text = wait_notice_text(position=position, eta_s=eta_s)
        async with self._lock:
            if self.closed:
                return
            now = _mono()
            if self.posted is None:
                await self._post(bot, text)
                return
            if text == self.last_text:
                return
            if self.edit_every and (now - self.last_edit) < self.edit_every:
                return
            await self._edit(text)

    async def _post(self, bot, text: str) -> None:
        import sys

        try:
            channel = await _resolve_discord_channel(bot, self.channel_id)
            send = getattr(channel, "send", None) if channel is not None else None
            if send is None:
                return
            self.posted = await asyncio.wait_for(_awaited(send(text)), _WAIT_POST_TIMEOUT_S)
        except Exception as exc:
            sys.stderr.write(f"Wait notice not posted ({type(exc).__name__})\n")
            self.posted = None
            return
        self.last_text = text
        self.last_edit = _mono()

    async def _edit(self, text: str) -> None:
        import sys

        edit = getattr(self.posted, "edit", None)
        if edit is None:
            return
        try:
            await asyncio.wait_for(_awaited(edit(content=text)), _WAIT_POST_TIMEOUT_S)
        except Exception as exc:
            sys.stderr.write(f"Wait notice not edited ({type(exc).__name__})\n")
            return
        self.last_text = text
        self.last_edit = _mono()

    async def clear(self, *, failed: bool = False) -> None:
        """Take the notice down when the job starts, or finalize it on failure."""
        import sys

        self.closed = True
        async with self._lock:
            posted = self.posted
            self.posted = None
            self.last_text = ""
        if posted is None:
            return
        delete = getattr(posted, "delete", None)
        if delete is not None and not failed:
            try:
                await asyncio.wait_for(_awaited(delete()), _WAIT_POST_TIMEOUT_S)
                return
            except Exception as exc:
                sys.stderr.write(f"Wait notice not deleted ({type(exc).__name__})\n")
        edit = getattr(posted, "edit", None)
        if edit is None:
            if delete is not None and failed:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(_awaited(delete()), _WAIT_POST_TIMEOUT_S)
            return
        final = "The wait ended." if failed else "Starting now."
        with contextlib.suppress(Exception):
            await asyncio.wait_for(_awaited(edit(content=final)), _WAIT_POST_TIMEOUT_S)


def _remember_closed(job_id: str) -> None:
    if not job_id:
        return
    _CLOSED_WAIT_JOBS.add(job_id)
    if len(_CLOSED_WAIT_JOBS) > 256:
        extra = list(_CLOSED_WAIT_JOBS)[:64]
        for item in extra:
            _CLOSED_WAIT_JOBS.discard(item)


async def forward_scheduler_event(bot, event) -> None:
    """Post, edit, or clear a wait notice for one scheduler event.

    The destination is only the event's channel_hint. A missing hint posts nothing.

    Hourglass-only rule (owner, 2026-12-25): no text notice for loading or the
    queue at all. Eche shows only the hourglass reaction after a real wait.
    This relay therefore posts, edits, and deletes nothing for scheduler events.
    Eche's local queue emits job.queued (position 1, behind false) for every
    job, even one that starts at once, which made "Waiting for the local
    model (next in line...)" flash before every response.
    """
    return
    kind, data = _event_parts(event)
    job_id = str((data or {}).get("job_id") or "")
    if kind in {"job.queued", "job.wait_timer", "queued", "wait_timer"}:
        if job_id and job_id in _CLOSED_WAIT_JOBS:
            return
        channel_id = _hint_channel_id((data or {}).get("channel_hint"))
        if not channel_id:
            return
        key = job_id or channel_id
        notice = _WAIT_NOTICES.get(key)
        if notice is None:
            notice = _WaitNotice(job_id=key, channel_id=channel_id)
            _WAIT_NOTICES[key] = notice
        elif notice.channel_id != channel_id:
            return
        await notice.update(
            bot,
            position=int((data or {}).get("position") or 1),
            eta_s=(data or {}).get("eta_s"),
        )
        return
    if kind in {"job.granted", "job.started", "job.failed", "granted", "started", "failed"}:
        if job_id:
            _remember_closed(job_id)
        notice = _WAIT_NOTICES.pop(job_id, None) if job_id else None
        if notice is None:
            return
        await notice.clear(failed=kind in {"job.failed", "failed"})


@contextlib.contextmanager
def bind_hosted_channel_hint(request: dict | None, *, bot=None):
    """Bind the signed post's Discord channel so a hosted Eche job is scheduled with channel_hint."""
    hint = channel_hint_from_signed_post(request)
    token = _HOSTED_HINT.set(hint)
    binder = None
    try:
        from core.turn_origin import bind_hosted

        binder = bind_hosted(
            discord_channel_id=(hint or {}).get("channel_id"),
            discord_message_id=(hint or {}).get("message_id"),
            room_id=str((request or {}).get("room_id") or "") or None,
            bot=bot,
        )
        binder.__enter__()
    except Exception:
        binder = None
    try:
        yield hint
    finally:
        if binder is not None:
            with contextlib.suppress(Exception):
                binder.__exit__(None, None, None)
        _HOSTED_HINT.reset(token)


def hook_scheduler_wait_events(bot) -> None:
    """Hand broker wait timers from Eche's scheduler client to this relay."""
    if _SCHED_HOOKED["on"]:
        return
    try:
        from core import scheduler_client as sched
    except ImportError:
        return
    on_event = getattr(sched, "on_event", None)
    if not callable(on_event):
        return

    def _on_sched(event):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(forward_scheduler_event(bot, event))

    on_event(_on_sched)
    _SCHED_HOOKED["on"] = True


def reset_wait_notices() -> None:
    """Drop in-memory wait notices. Tests use this between cases."""
    _WAIT_NOTICES.clear()
    _CLOSED_WAIT_JOBS.clear()
    _SCHED_HOOKED["on"] = False


async def handle_request(bot, request: dict, *, owner_uid: str, username: str, state: TurnState, call=None, build=None) -> str:
    """One inbox request. Returns the outbox text. An owner turn that came from Discord is also sent back there."""
    with bind_hosted_channel_hint(request, bot=bot) as hint:
        try:
            text = await _compose_reply(
                bot, request, owner_uid=owner_uid, username=username, state=state, call=call, build=build,
            )
            if text and str((request or {}).get("origin") or "") == "owner":
                await send_discord_reply(bot, request, text)
            return text
        finally:
            channel_id = _hint_channel_id(hint)
            if channel_id:
                leftover = [
                    key for key, notice in list(_WAIT_NOTICES.items())
                    if notice.channel_id == channel_id
                ]
                for key in leftover:
                    notice = _WAIT_NOTICES.pop(key, None)
                    if notice is not None:
                        _remember_closed(notice.job_id)
                        await notice.clear()


def _done_tools(request: dict) -> list[dict] | None:
    """Only the Waerhouse `done` skip tool passes through to Eche's room turn."""
    raw = (request or {}).get("tools")
    if not isinstance(raw, list):
        return None
    picked = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else {}
        name = str(fn.get("name") or item.get("name") or "").strip()
        if name == "done":
            picked.append(item)
            break
    return picked or None


def _routing_note(request: dict, has_done: bool) -> str | None:
    """Carry Waerhouse's routing/skip hint into Eche's turn when `done` is offered."""
    if not has_done:
        return None
    hints = []
    for msg in (request or {}).get("messages") or []:
        if not isinstance(msg, dict) or str(msg.get("role") or "") != "system":
            continue
        for line in _content(msg).splitlines():
            clean = line.strip()
            if clean.startswith((
                "The user's latest message is addressed to ",
                "The latest message is from another agent",
            )):
                hints.append(clean)
    base = (
        "You are replying in a multi-agent Waerhouse room and have the `done` tool. "
        "If the message is addressed to another agent or does not need a reply from you, "
        "call `done` with {} to stay silent instead of posting a reply."
    )
    if hints:
        return base + "\n" + "\n".join(hints)
    return base


def _turn_called_done(turn) -> bool:
    for tc in getattr(turn, "tool_calls", None) or []:
        if isinstance(tc, dict):
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or tc.get("name") or "").strip()
        else:
            name = str(getattr(tc, "name", "") or "").strip()
        if name == "done":
            return True
    return False


def _finish_silent(request: dict, *, use_done: bool = False) -> str:
    """Write a silent outbox reply (never a visible chat/status line)."""
    rid = str((request or {}).get("id") or "")
    if not rid:
        return ""
    path = outbox_dir() / f"{rid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return ""
    payload: dict = {"role": "assistant", "content": ""}
    if use_done or _done_tools(request):
        payload["tool_calls"] = [{
            "id": "done_1",
            "type": "function",
            "function": {"name": "done", "arguments": "{}"},
        }]
    tmp = path.with_name(f"{rid}.json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    try:
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
    return ""


async def _compose_reply(bot, request: dict, *, owner_uid: str, username: str, state: TurnState, call=None, build=None) -> str:
    """One inbox request. Returns the outbox text. Does not call the model for a refusal, a repeat, or only fences."""
    origin = str((request or {}).get("origin") or "")
    if origin != "owner" or not _UID.fullmatch(str(owner_uid or "")):
        return _finish(request, REFUSAL)
    owner_text, others = split_request(request)
    if only_fenced(owner_text):
        return _finish(request, NOTHING_NEW)
    run_id = str((request or {}).get("run_id") or "")
    if run_id and run_id in state.answered:
        return _finish_silent(request)
    room = str((request or {}).get("room") or "room")
    room_text = compose_room_text(room, owner_text, others)
    _bind_reply_audit(owner_uid, room)
    done_tools = _done_tools(request)
    extra_sys = _routing_note(request, bool(done_tools))
    if build is None or call is None:
        import core.builder as builder
        import core.client as client

        prompt = await _awaited(builder.build_prompt(
            bot, None, owner_uid, username, room_text, server_id=None, channel_id=None))
        tokens = client.channel_completion_tokens()
        if inspect.isawaitable(tokens):
            tokens = await tokens
        turn = await _awaited(client.call_groq_turn(
            prompt,
            user_id=owner_uid,
            max_completion_tokens=tokens,
            tools=done_tools,
            extra_system=extra_sys,
            job="plain",
        ))
    else:
        prompt = await _awaited(build(bot, None, owner_uid, username, room_text, server_id=None, channel_id=None))
        kwargs = {"user_id": owner_uid, "max_completion_tokens": 256, "tools": done_tools, "job": "plain"}
        if extra_sys is not None:
            kwargs["extra_system"] = extra_sys
        turn = await _awaited(call(prompt, **kwargs))
    if run_id:
        state.answered.add(run_id)
    if getattr(turn, "quota", None):
        return _finish(request, RATE)
    if done_tools and _turn_called_done(turn):
        return _finish_silent(request, use_done=True)
    return _finish(request, str(getattr(turn, "reply", "") or ""))


def forward_message(message, owner_uid: str, *, room: str, key: str, nonce: str, created: float | None = None):
    """Owner gate, then a signed post in the Eche DM. `room` is not a destination."""
    del room
    return accept_owner_message(message, owner_uid, key=key, nonce=nonce, created=created)


def _finish(request: dict, text: str) -> str:
    """Write the outbox atomically. The first file wins; a later copy must not replace it."""
    rid = str((request or {}).get("id") or "")
    if not rid:
        return text
    path = outbox_dir() / f"{rid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return text
    tmp = path.with_name(f"{rid}.json.tmp")
    tmp.write_text(json.dumps({"role": "assistant", "content": text}, ensure_ascii=False), encoding="utf-8")
    if path.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
        return text
    os.replace(tmp, path)
    return text


def poll_inbox(inflight: set, one) -> None:
    """One poll tick. A request id already in flight or already answered is left alone."""
    root = inbox_dir()
    if not root.is_dir():
        return
    for path in sorted(root.glob("*.json")):
        if path.name.endswith(".tmp"):
            continue
        try:
            request = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if str(request.get("bot") or "") != "eche":
            continue
        rid = str(request.get("id") or "")
        if not rid or rid in inflight:
            continue
        if (outbox_dir() / f"{rid}.json").is_file():
            continue
        inflight.add(rid)
        try:
            asyncio.create_task(_tracked(inflight, rid, one, request))
        except RuntimeError:
            inflight.discard(rid)
            raise


async def _tracked(inflight: set, rid: str, one, request: dict) -> None:
    try:
        result = one(request)
        if inspect.isawaitable(result):
            await result
    finally:
        inflight.discard(rid)


def attach(bot, held: str) -> None:
    """Add the cog. `held` stays in memory; it is the relay key from the launcher."""
    import asyncio

    import discord
    from discord.ext import commands

    class WaerhouseRelay(commands.Cog):
        def __init__(self, bot, relay_key: str):
            self.bot = bot
            self.key = relay_key
            self.state = TurnState()
            self.owners = OwnerWatch(owner_file_path())
            self._task = None
            self._inflight: set[str] = set()

        def cog_load(self):  # discord.py 2.0+ uses cog_load / the setup calls start
            self._task = asyncio.create_task(self._poll())

        async def _poll(self):
            hook_scheduler_wait_events(self.bot)
            while True:
                self.owners.refresh()
                hook_scheduler_wait_events(self.bot)
                poll_inbox(self._inflight, self._one)
                await asyncio.sleep(0.5)

        async def _one(self, request):
            uid = self.owners.refresh()
            await handle_request(
                self.bot, request, owner_uid=uid, username=request_username(request), state=self.state,
            )

        @commands.Cog.listener()
        async def on_message(self, message):
            # Guild mentions and Discord DMs take the same path. Neither may fall through to Main.
            import secrets as _secrets

            uid = self.owners.refresh()
            accept_owner_message(message, uid, key=self.key, nonce=_secrets.token_hex(16))

    async def _add():
        cog = WaerhouseRelay(bot, held)
        await bot.add_cog(cog)
        hook_scheduler_wait_events(bot)
        cog.cog_load()

    # attach() is called from setup_hook, which is already async. Schedule on the running loop.
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_add())
    except RuntimeError:
        bot._waerhouse_relay = WaerhouseRelay(bot, held)


def _load_json(name: str) -> dict:
    path = default_home() / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _member_ids(row) -> list[str]:
    if not isinstance(row, dict):
        return []
    return [str(item) for item in (row.get("member_ids") or []) if str(item)]


def _save_json(name: str, payload: dict) -> None:
    path = default_home() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _read_object(name: str) -> tuple[dict | None, str]:
    """({}, "") when the file is absent. (None, reason) when it exists and cannot be trusted."""
    path = default_home() / name
    if not path.exists():
        return {}, ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, f"could not read {name}"
    if not isinstance(data, dict):
        return None, f"could not read {name}"
    return data, ""


def _load_rows(name: str, key: str) -> tuple[list | None, str]:
    data, why = _read_object(name)
    if data is None:
        return None, why
    rows = data.get(key) or []
    if not isinstance(rows, list):
        return None, f"could not read {name}"
    return [row for row in rows if isinstance(row, dict)], ""


def _store_rows(name: str, key: str, rows: list) -> str:
    data, why = _read_object(name)
    if data is None:
        return why or f"could not read {name}"
    data[key] = rows
    try:
        _save_json(name, data)
    except OSError:
        return f"could not store {name}"
    return ""


def _merge_settings(updates: dict) -> str:
    data, why = _read_object("settings.json")
    if data is None:
        return why or "could not read settings"
    data.update(updates)
    try:
        _save_json("settings.json", data)
    except OSError:
        return "could not store the Eche DM binding"
    return ""


def _new_id() -> str:
    import secrets

    return secrets.token_hex(6)


def _is_eche_agent(row, providers: dict) -> bool:
    provider = providers.get(str((row or {}).get("provider_id") or "")) or {}
    return str(provider.get("kind") or "") == "eche" or str((row or {}).get("kind") or "") == "eche"


def _eche_provider_id(providers: dict) -> str:
    for row in providers.values():
        if str(row.get("kind") or "") == "eche" and str(row.get("id") or ""):
            return str(row.get("id"))
    return ""


def _hero_room_id(rooms, main_agent_id: str) -> str:
    """The hero DM, when one can be named. Empty when the owner has not picked a main agent and no Main/Hero DM exists."""
    main_agent_id = str(main_agent_id or "")
    sole = []
    named = []
    for row in rooms:
        room_id = str(row.get("id") or "")
        if not room_id:
            continue
        members = _member_ids(row)
        kind = str(row.get("kind") or "")
        name = str(row.get("name") or "")
        if kind == "dm" and name in {"Main", "Hero"}:
            named.append(room_id)
        if main_agent_id and kind == "dm" and members == [main_agent_id]:
            sole.append((name, room_id))
    if sole:
        for name, room_id in sole:
            if name in {"Main", "Hero"}:
                return room_id
        return sole[0][1]
    if not main_agent_id and named:
        return named[0]
    return ""


def _forbidden_room(row, hero_id: str) -> bool:
    """Main, Hero, and the hero agent's own DM are never a place for a Discord message."""
    if hero_id and str(row.get("id") or "") == hero_id:
        return True
    return str(row.get("name") or "") in {"Main", "Hero"}


def _log_route(chat_id: str, via: str) -> None:
    import sys

    safe_id = str(chat_id or "").replace("\n", " ").replace("\r", " ")[:80]
    safe_via = str(via or "").replace("\n", " ").replace("\r", " ")[:20]
    sys.stderr.write(f"Discord message routed to chat_id={safe_id} via={safe_via}\n")


def resolve_eche_dm() -> tuple[str, str]:
    """The Eche agent's own DM. Creates that DM (and the agent, when the Eche provider exists) if it is missing.

    The binding is settings ``eche_agent_id`` / ``eche_room_id``, checked against the files on every call.
    There is no cached chat id. The hero DM is never returned. Empty id and a reason on failure.
    """
    settings, why = _read_object("settings.json")
    if settings is None:
        return "", why or "could not read settings"
    agents, why = _load_rows("agents.json", "agents")
    if agents is None:
        return "", why
    room_rows, why = _load_rows("rooms.json", "rooms")
    if room_rows is None:
        return "", why
    provider_rows, why = _load_rows("providers.json", "providers")
    if provider_rows is None:
        return "", why
    providers = {str(row.get("id") or ""): row for row in provider_rows if str(row.get("id") or "")}
    main_id = str(settings.get("main_agent_id") or "")
    hero_id = _hero_room_id(room_rows, main_id)
    by_id = {str(row.get("id") or ""): row for row in agents if str(row.get("id") or "")}
    agent_id = ""
    stored_agent = str(settings.get("eche_agent_id") or "")
    bound = by_id.get(stored_agent) if stored_agent and stored_agent != main_id else None
    if bound is not None and _is_eche_agent(bound, providers):
        agent_id = stored_agent
    if not agent_id:
        matches = [
            row for row in agents
            if str(row.get("id") or "") and str(row.get("id") or "") != main_id and _is_eche_agent(row, providers)
        ]
        named = [row for row in matches if str(row.get("name") or "") == "Eche"]
        picked = (named or matches or [None])[0]
        if picked is not None:
            agent_id = str(picked.get("id") or "")
    if not agent_id:
        provider_id = _eche_provider_id(providers)
        if not provider_id:
            return "", "no Eche agent"
        taken = {str(row.get("name") or "").strip().lower() for row in agents}
        name = "Eche"
        number = 2
        while name.lower() in taken:
            name = f"Eche {number}"
            number += 1
        agent_id = _new_id()
        agents.append({
            "id": agent_id,
            "name": name,
            "provider_id": provider_id,
            "model": "eche",
            "kind": "chat",
            "personality": "",
            "reply_mode": "always",
            "enabled": True,
            "toolsets_v": 1,
        })
        saved = _store_rows("agents.json", "agents", agents)
        if saved:
            return "", saved
    if not agent_id or agent_id == main_id:
        return "", "Eche agent is the main agent"

    def usable(row) -> bool:
        return not _forbidden_room(row, hero_id) and _member_ids(row) == [agent_id]

    chosen = None
    stored_room = str(settings.get("eche_room_id") or "")
    if stored_room:
        for row in room_rows:
            if str(row.get("id") or "") == stored_room and usable(row):
                chosen = row
                break
    if chosen is None:
        sole = [row for row in room_rows if usable(row)]
        for row in sole:
            if str(row.get("kind") or "") == "dm" and str(row.get("name") or "") == "Eche":
                chosen = row
                break
        if chosen is None:
            for row in sole:
                if str(row.get("kind") or "") == "dm":
                    chosen = row
                    break
        if chosen is None and sole:
            chosen = sole[0]
    if chosen is None:
        chosen = {
            "id": _new_id(),
            "name": "Eche",
            "kind": "dm",
            "member_ids": [agent_id],
            "default_reply": agent_id,
            "workspace": "",
            "sandbox_locked": True,
        }
        room_rows.append(chosen)
        saved = _store_rows("rooms.json", "rooms", room_rows)
        if saved:
            return "", saved
    room_id = str(chosen.get("id") or "")
    if not room_id or _forbidden_room(chosen, hero_id):
        return "", "refusing the main DM"
    updates = {}
    if str(settings.get("eche_agent_id") or "") != agent_id:
        updates["eche_agent_id"] = agent_id
    if str(settings.get("eche_room_id") or "") != room_id:
        updates["eche_room_id"] = room_id
    if updates:
        problem = _merge_settings(updates)
        if problem:
            return "", problem
    return room_id, ""


def _main_room() -> str:
    """The Eche DM id, or empty. Never the hero DM named Main."""
    room_id, _why = resolve_eche_dm()
    return room_id


def _message_kind(message) -> str:
    return "dm" if _is_dm(message) else "guild"


def accept_owner_message(message, owner_uid: str, *, key: str, nonce: str, created: float | None = None) -> dict | None:
    """File one owner Discord message in the Eche DM.

    Guild messages and Discord DMs both come through here. A missing Eche DM is created.
    Nothing is written when the Eche DM cannot be resolved, and never into Main.
    """
    reason = owner_skip_reason(message, owner_uid)
    if reason:
        author = getattr(message, "author", None)
        guild = getattr(message, "guild", None)
        _log_owner_skip(
            reason,
            user_id=str(getattr(author, "id", "") or ""),
            guild_id=str(getattr(guild, "id", "") or ""),
        )
        return None
    room, why = resolve_eche_dm()
    if not room:
        _log_owner_skip(why or "no Eche DM")
        return None
    channel = getattr(message, "channel", None)
    post = write_owner_post(
        message,
        owner_uid,
        room=room,
        key=key,
        nonce=nonce,
        created=created,
        discord_channel_id=str(getattr(channel, "id", "") or ""),
        discord_message_id=str(getattr(message, "id", "") or ""),
    )
    if post is not None:
        _log_route(room, _message_kind(message))
    return post
