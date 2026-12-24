"""The 'Grok Bot bridge' provider: an agent's reply comes from an outside assistant through files on this PC.

A chat call writes bridge/inbox/<id>.json (the messages and tool schemas the agent would send to any model, after
the same filtering), optionally pings a webhook with {id, agent, room}, then waits for bridge/outbox/<id>.json.
The reply is one OpenAI-style assistant message; its tool calls go back through the normal agent loop (every safety
check, auto-approve and always-ask apply as for any agent). Stop withdraws the request (bridge/cancel/<id>)."""

from __future__ import annotations

import time

from waerhouse import bridge
from waerhouse.providers.base import USER_AGENT, ProviderError, Turn, public_error
from waerhouse.providers.xai import turn_from_openai

DEFAULT_REPLY_TIMEOUT_S = 600
KEY_HEADER = "X-Waerhouse-Bridge-Key"
WAITING_STATE = "bridge_wait"  # the member-list icon state: "waiting for Grok Bot"


class BridgeTimeout(ProviderError):
    """No reply in time. Its text is the chat line (plain, no paths or keys)."""


class BridgeCancelled(ProviderError):
    pass


def _no_images(messages) -> list:
    """Images never go into a bridge file: an image part becomes a short text note."""
    out = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            parts, dropped = [], 0
            for part in content:
                if isinstance(part, dict) and part.get("type") not in {None, "text"}:
                    dropped += 1
                    continue
                parts.append(part.get("text", "") if isinstance(part, dict) else str(part))
            text = "\n".join(p for p in parts if p)
            if dropped:
                text = (text + f"\n[{dropped} image{'s' if dropped != 1 else ''} omitted]").strip()
            msg = dict(msg, content=text)
        msg = {k: v for k, v in msg.items() if k != "images"}
        out.append(msg)
    return out


class BridgeProvider:
    kind = "bridge"
    media_source = "bridge"

    def __init__(self, session, api_key: str = "", base_url: str = "", *, reply_timeout_s: float | None = None,
                 home=None, poll_s: float = 0.5, clock=time.monotonic, sleep=time.sleep):
        self.session = session
        self._key = api_key or ""  # the webhook key: only ever sent as a header, never written or logged
        if self._key:
            try:
                from waerhouse.safety.audit import register_secret

                register_secret(self._key)  # any log line or error that would hold it shows [redacted]
            except Exception:
                pass
        self.webhook_url = (base_url or "").strip()
        self.reply_timeout_s = float(reply_timeout_s or DEFAULT_REPLY_TIMEOUT_S)
        self.home = home
        self.poll_s = float(poll_s)
        self.clock = clock
        self.sleep = sleep
        self.agent_name = ""
        self.agent_id = ""
        self.room_id = ""
        self.room_name = ""
        self.run_id = ""
        self.cancelled = lambda: False
        self.waiting = lambda on: None
        self.last_request_id = ""
        self.origin = "agent"
        self.bridge_bot = ""

    def __repr__(self) -> str:
        return f"BridgeProvider(webhook={'set' if self.webhook_url else 'not set'})"

    def bind_run(self, *, agent_name: str = "", agent_id: str = "", room_id: str = "", room_name: str = "",
                 run_id: str = "", cancelled=None, waiting=None, origin: str = "", bridge_bot: str = "") -> None:
        """Who is asking and how to see Stop; set by the room engine before the agent's turn."""
        self.agent_name, self.agent_id, self.room_id, self.room_name, self.run_id = (
            agent_name, agent_id, room_id, room_name, run_id)
        if cancelled is not None:
            self.cancelled = cancelled
        if waiting is not None:
            self.waiting = waiting
        if origin:
            self.origin = str(origin)
        if bridge_bot:
            self.bridge_bot = str(bridge_bot)

    # --- what the app asks of a provider ------------------------------------------------------------------------------------

    def lacks_tools(self, model: str = "") -> bool:
        return False

    def list_models(self) -> list[str]:
        return ["grok-bot"]

    def test_connection(self) -> tuple[bool, str]:
        try:
            root = bridge.bridge_dir(self.home)
        except Exception as exc:
            return False, f"bridge folder not writable ({type(exc).__name__})"
        return True, f"bridge folder ready ({root}); webhook {'set' if self.webhook_url else 'not set'}"

    def chat(self, messages, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model: str = "",
             timeout: float | None = None) -> Turn:
        """`timeout` (a swarm orchestrator's) can only lengthen the wait, never cut it below the bridge setting."""
        from waerhouse.media_policy import strip_message_images

        del images, temperature  # images never go to the bridge; the assistant picks its own style
        rid = bridge.new_id()
        self.last_request_id = rid
        wait_s = max(self.reply_timeout_s, float(timeout or 0))
        created = time.time()
        request = {
            "id": rid,
            "created": bridge.now_iso(created),
            "deadline": bridge.now_iso(created + wait_s),
            "agent": self.agent_name,
            "agent_id": self.agent_id,
            "room": self.room_name or self.room_id,
            "room_id": self.room_id,
            "run_id": self.run_id,
            "bot": str(getattr(self, "bridge_bot", "") or ""),
            "origin": str(getattr(self, "origin", "") or "agent"),
            "model": model or "grok-bot",
            "max_tokens": int(max_tokens or 0),
            "messages": _no_images(strip_message_images(messages)),
            "tools": list(tools or []),
            "reply_format": "One OpenAI-style assistant message: {\"role\": \"assistant\", \"content\": \"...\", "
                            "\"tool_calls\": [{\"id\", \"type\": \"function\", \"function\": {\"name\", "
                            "\"arguments\": \"{json}\"}}]}. Write it with: python -m waerhouse.bridge reply "
                            f"{rid} --stdin",
        }
        # Kept until the next bind, so a later round of the same Discord turn still replies in that channel.
        channel_id = str(getattr(self, "discord_channel_id", "") or "")
        message_id = str(getattr(self, "discord_message_id", "") or "")
        if channel_id:
            request["discord_channel_id"] = channel_id
            request["discord_message_id"] = message_id
        root = bridge.bridge_dir(self.home)
        try:
            bridge.prune(self.home)
        except Exception:
            pass
        bridge.write_atomic(root / "inbox" / f"{rid}.json", request)
        self._ping(rid)
        outbox = root / "outbox" / f"{rid}.json"
        cancel = root / "cancel" / rid
        deadline = self.clock() + wait_s
        self.waiting(True)
        try:
            while True:
                if self.cancelled():
                    bridge.write_cancel(rid, self.home, reason="stopped by the user")
                    bridge.finish(rid, self.home, status="cancelled")
                    raise BridgeCancelled("cancelled")
                if cancel.exists():
                    bridge.finish(rid, self.home, status="cancelled")
                    raise BridgeCancelled(f"the Grok Bot bridge request {rid} was cancelled")
                if outbox.is_file() and not outbox.name.endswith(".tmp"):
                    try:
                        raw = outbox.read_text(encoding="utf-8")
                    except OSError:
                        raw = None
                    if raw is not None:
                        message, problems = bridge.validate_reply(raw, request)
                        if message is None:
                            bridge.finish(rid, self.home, status="rejected: " + "; ".join(problems)[:300])
                            raise ProviderError("Grok Bot's reply was not valid (" + "; ".join(problems)[:200]
                                                + "); nothing was done")
                        bridge.finish(rid, self.home, status="answered")
                        return turn_from_openai({"choices": [{"message": message}]})
                if self.clock() >= deadline:
                    bridge.finish(rid, self.home, status="timeout")
                    raise BridgeTimeout(f"Grok Bot did not reply within {int(wait_s)} s (bridge request {rid}); "
                                        "nothing was done")
                self.sleep(self.poll_s)
        finally:
            self.waiting(False)

    def _ping(self, rid: str) -> None:
        """POST {id, agent, room} as JSON to the webhook when one is set. The key goes only in headers: as
        `Authorization: Bearer <key>` (what Grok Bot routine webhooks accept) and as the older X-Waerhouse-Bridge-Key.
        A failed ping or a non-2xx answer is logged (status code or error type only, never the key or headers) and
        never stops the request: the file is there to be picked up."""
        if not self.webhook_url:
            return
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
            headers[KEY_HEADER] = self._key
        body = {"id": rid, "agent": self.agent_name, "room": self.room_name or self.room_id}
        try:
            response = self.session.post(self.webhook_url, json=body, headers=headers, timeout=10)
        except Exception as exc:
            _log_ping("bridge-webhook-failed", public_error(type(exc).__name__), rid)
            return
        status = getattr(response, "status_code", 0)
        try:
            status = int(status or 0)
        except (TypeError, ValueError):
            status = 0
        if not 200 <= status < 300:
            _log_ping("bridge-webhook-rejected", f"HTTP {status or '?'}", rid)


def _log_ping(event: str, text: str, rid: str) -> None:
    try:
        from waerhouse.worker_log import log

        log(event, text, id=rid)
    except Exception:
        pass
