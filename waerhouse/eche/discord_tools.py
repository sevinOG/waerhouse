"""Waerhouse agent tools for posting to Discord via hosted Eche (reverse bridge).

Fail closed:
- Only available when hosted Eche has synced an owner-eligible guild/channel catalog.
- Text-only (no attachments or images in this version).
- Every post is audited, rate-limited on both Waerhouse and Eche, labeled with the
  Waerhouse agent's name, and checked by Eche's safety/content filters with
  AllowedMentions.none().
"""

from __future__ import annotations

from waerhouse.safety.audit import AuditError, record, register_secret
from waerhouse.tools.registry import Tool, ToolResult, register

DISCORD_TOOLS = ("discord_channels", "discord_post")

_CHANNELS_DESC = (
    "List the Discord servers and text channels you are allowed to post in via Eche. "
    "Call this first when asked to post to Discord if you do not already know the exact channel_id."
)

_POST_DESC = (
    "Post a plain-text message to an allowed Discord server channel via Eche. "
    "Your message will be labeled with your agent name and sent without pings. "
    "Text only — no attachments or images."
)

_POST_PARAMS = {
    "type": "object",
    "properties": {
        "channel_id": {
            "type": "string",
            "description": "Exact Discord channel snowflake ID from discord_channels (preferred).",
        },
        "channel": {
            "type": "string",
            "description": "Channel name (e.g. 'general') when channel_id is not given.",
        },
        "guild": {
            "type": "string",
            "description": "Optional Discord server name to disambiguate channel names.",
        },
        "text": {
            "type": "string",
            "description": "Plain-text message to post (max 1900 chars, no attachments/images).",
        },
    },
    "required": ["text"],
}


def tool_discord_channels(context: dict, arguments: dict) -> ToolResult:
    bridge = context.get("discord_bridge")
    if bridge is None:
        return ToolResult(
            text="Discord posting is not available (Eche bridge is not connected).",
            ran=False,
            status="not_available",
        )
    cat = bridge.get_catalog()
    if not cat.get("connected") or not cat.get("guilds"):
        return ToolResult(
            text="No Discord channels are currently available (Eche is not connected or no channels are allowed).",
            ran=True,
            status="empty",
        )
    lines = ["Allowed Discord servers and channels:"]
    for g in cat["guilds"]:
        lines.append(f"- Server: {g['name']} (id: {g['id']})")
        for c in g.get("channels") or []:
            cat_note = f" [{c['category']}]" if c.get("category") else ""
            lines.append(f"  - #{c['name']}{cat_note} (channel_id: {c['id']})")
    return ToolResult(text="\n".join(lines), ran=True, status="ok")


def tool_discord_post(context: dict, arguments: dict) -> ToolResult:
    args = arguments if isinstance(arguments, dict) else {}
    # Strictly text-only in this version: reject attachments/images if passed.
    for forbidden_key in ("attachment", "attachments", "image", "images", "file", "files", "media_id"):
        if args.get(forbidden_key):
            return ToolResult(
                text="Attachments and images are not supported for Discord posts; send plain text only.",
                ran=False,
                declined=True,
                status="not_allowed",
            )

    bridge = context.get("discord_bridge")
    if bridge is None:
        return ToolResult(
            text="Discord posting is not available (Eche bridge is not connected).",
            ran=False,
            status="not_available",
        )

    channel_id = str(args.get("channel_id") or "").strip()
    channel_name = str(args.get("channel") or "").strip()
    guild_name = str(args.get("guild") or "").strip()
    text = str(args.get("text") or "").strip()

    target, candidates, err = bridge.resolve_channel(
        channel_id=channel_id,
        channel_name=channel_name,
        guild_name=guild_name,
    )
    if target is None:
        extra = ""
        if candidates and len(candidates) <= 10:
            opts = ", ".join(f"#{c['name']} in {c['guild_name']} ({c['id']})" for c in candidates)
            extra = f" Candidates: {opts}"
        return ToolResult(text=f"{err}{extra}", ran=True, status="needs_channel")

    agent_id = str(context.get("agent_id") or "")
    agent_name = str(context.get("agent_name") or "Agent")
    room_id = str(context.get("room_id") or "")
    room_name = str(context.get("room_name") or "")

    item, enq_err, retry_after = bridge.enqueue_post(
        agent_id=agent_id,
        agent_name=agent_name,
        room_id=room_id,
        room_name=room_name,
        channel=target,
        text=text,
    )
    if item is None:
        status = "rate_limited" if retry_after else "bad_request"
        try:
            record(
                "eche_bridge_discord_post",
                required=False,
                room_id=room_id,
                agent_id=agent_id,
                channel_id=target["id"],
                guild_id=target["guild_id"],
                chars=len(text),
                outcome=status,
            )
        except Exception:
            pass
        return ToolResult(text=enq_err, ran=True, status=status)

    try:
        record(
            "eche_bridge_discord_post",
            required=True,
            room_id=room_id,
            agent_id=agent_id,
            item_id=item.id,
            channel_id=target["id"],
            guild_id=target["guild_id"],
            chars=len(text),
            outcome="queued",
        )
    except AuditError:
        bridge.ack_item(item.id, status="failed", detail="audit write failed")
        return ToolResult(text="Audit log failed; Discord post aborted.", ran=False, status="error")

    timeout_s = float(context.get("discord_post_timeout_s") or 15.0)
    res = bridge.wait_for_ack(item, timeout_s=timeout_s)
    st = str(res.get("status") or "failed")
    detail = str(res.get("detail") or "")
    where = f"#{target['name']} in {target['guild_name']}"

    if st == "sent":
        return ToolResult(
            text=f"Posted to Discord ({where}).",
            ran=True,
            status="sent",
            meta={"channel_id": target["id"], "guild_id": target["guild_id"], "discord_message_id": res.get("discord_message_id") or ""},
        )
    if st == "blocked":
        return ToolResult(
            text=f"Discord post to {where} was blocked by Eche's safety filter.",
            ran=True,
            declined=True,
            status="blocked",
            notice="Discord post blocked by safety filter",
            notice_label="Blocked",
        )
    if st == "denied":
        return ToolResult(
            text=f"Discord post to {where} was denied ({detail or 'channel not allowed'}).",
            ran=True,
            declined=True,
            status="denied",
        )
    if st == "rate_limited":
        return ToolResult(
            text=f"Discord post to {where} was rate-limited ({detail or 'try again shortly'}).",
            ran=True,
            status="rate_limited",
        )
    return ToolResult(
        text=f"Could not post to Discord ({where}): {detail or 'delivery failed'}.",
        ran=True,
        status="failed",
    )


def install_discord_bridge_tools() -> None:
    register(Tool(
        name="discord_channels",
        description=_CHANNELS_DESC,
        handler=tool_discord_channels,
        parameters={"type": "object", "properties": {}},
    ))
    register(Tool(
        name="discord_post",
        description=_POST_DESC,
        handler=tool_discord_post,
        parameters=_POST_PARAMS,
    ))
