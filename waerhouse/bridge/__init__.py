"""The Grok Bot bridge: an agent answered by an outside assistant through files on this PC.

Layout (under the data folder, e.g. %LOCALAPPDATA%\\Waerhouse\\bridge):
  inbox/<id>.json    a request: id, created, deadline, agent, room, messages (OpenAI chat format), tools
  outbox/<id>.json   the reply: one OpenAI-style assistant message (content and/or tool_calls)
  cancel/<id>        written when the user presses Stop (the request is withdrawn)
  done/              handled requests and replies (pruned after 7 days)

Replies are only data: tool calls in them run through the app's normal agent loop, with every safety check,
auto-approve rule and always-ask prompt, exactly like any other agent's. No key or secret is ever written here."""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

PRUNE_DAYS = 7
MAX_REPLY_BYTES = 400_000
SUBDIRS = ("inbox", "outbox", "cancel", "done")


def bridge_dir(home: str | Path | None = None) -> Path:
    if home is None:
        from waerhouse.paths import data_dir

        home = data_dir()
    root = Path(home) / "bridge"
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def safe_id(request_id: str) -> str:
    """Request ids are hex from new_id(); anything else (a path, '..') is refused."""
    rid = str(request_id or "").strip()
    if not rid or len(rid) > 64 or not all(c.isalnum() or c in "-_" for c in rid):
        raise ValueError(f"not a bridge request id: {rid[:40]!r}")
    return rid


def now_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).isoformat(timespec="seconds")


def write_atomic(path: Path, data) -> None:
    """Write via a temp file and a rename, so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    text = data if isinstance(data, str) else json.dumps(data, indent=2, ensure_ascii=False)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tool_names(request: dict) -> set[str]:
    names = set()
    for spec in (request or {}).get("tools") or []:
        fn = (spec or {}).get("function") if isinstance(spec, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]))
    return names


def validate_reply(raw, request: dict | None = None) -> tuple[dict | None, list[str]]:
    """(assistant message, problems). Accepts the message itself, {"message": {...}} or a chat-completions body
    {"choices": [{"message": {...}}]}. Content must be text; each tool call needs a function name the request offered
    and arguments that are a JSON object. A reply with neither text nor tool calls is refused."""
    problems: list[str] = []
    data = raw
    if isinstance(raw, (str, bytes)):
        if len(raw) > MAX_REPLY_BYTES:
            return None, [f"the reply is larger than {MAX_REPLY_BYTES} bytes"]
        try:
            data = json.loads(raw)
        except ValueError as exc:
            return None, [f"the reply is not JSON ({exc})"]
    if isinstance(data, dict) and isinstance(data.get("choices"), list) and data["choices"]:
        data = (data["choices"][0] or {}).get("message")
    elif isinstance(data, dict) and isinstance(data.get("message"), dict):
        data = data["message"]
    if not isinstance(data, dict):
        return None, ["the reply must be a JSON object: an assistant message with content and/or tool_calls"]
    role = data.get("role", "assistant")
    if role != "assistant":
        problems.append(f"role must be 'assistant', not {str(role)[:20]!r}")
    content = data.get("content")
    if content is not None and not isinstance(content, str):
        problems.append("content must be a string (or null)")
        content = None
    offered = tool_names(request or {})
    calls_out = []
    calls = data.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        problems.append("tool_calls must be a list")
        calls = []
    for index, call in enumerate(calls or []):
        where = f"tool_calls[{index}]"
        if not isinstance(call, dict):
            problems.append(f"{where} must be an object")
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else None
        if fn is None:
            problems.append(f"{where} needs a function: {{name, arguments}}")
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            problems.append(f"{where} has no function name")
            continue
        if request is not None and name not in offered:
            problems.append(f"{where}: tool {name!r} was not offered in this request"
                            + (f" (offered: {', '.join(sorted(offered))})" if offered else " (no tools were offered)"))
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                problems.append(f"{where}: arguments are not valid JSON")
                continue
        if not isinstance(args, dict):
            problems.append(f"{where}: arguments must be a JSON object")
            continue
        calls_out.append({"id": str(call.get("id") or f"bridge_{index + 1}"), "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    if not (content or "").strip() and not calls_out and not problems:
        problems.append("the reply has neither text content nor tool calls")
    if problems:
        return None, problems
    return {"role": "assistant", "content": content or "", "tool_calls": calls_out}, []


def list_requests(home=None, bot=None) -> list[dict]:
    """Pending requests (inbox), oldest first. `bot` keeps each consumer to its own requests."""
    root = bridge_dir(home)
    out = []
    for path in sorted((root / "inbox").glob("*.json"), key=lambda p: p.stat().st_mtime):
        try:
            req = read_json(path)
        except Exception:
            if bot is None:
                out.append({"id": path.stem, "error": "unreadable"})
            continue
        if bot is not None and str(req.get("bot") or "") != str(bot):
            continue
        out.append({"id": req.get("id", path.stem), "created": req.get("created", ""),
                    "deadline": req.get("deadline", ""), "agent": req.get("agent", ""),
                    "room": req.get("room", ""), "messages": len(req.get("messages") or []),
                    "tools": sorted(tool_names(req)),
                    "bot": str(req.get("bot") or ""),
                    "origin": str(req.get("origin") or "agent"),
                    "replied": (root / "outbox" / f"{path.stem}.json").exists()})
    return out


def load_request(request_id: str, home=None) -> dict:
    rid = safe_id(request_id)
    path = bridge_dir(home) / "inbox" / f"{rid}.json"
    if not path.exists():
        raise FileNotFoundError(f"no pending bridge request {rid}")
    return read_json(path)


def write_reply(request_id: str, raw, home=None) -> dict:
    """Validate a reply against its pending request, then write it atomically to outbox/. Raises ValueError with the
    problems when it is not valid (nothing is written)."""
    rid = safe_id(request_id)
    request = load_request(rid, home)
    message, problems = validate_reply(raw, request)
    if message is None:
        raise ValueError("; ".join(problems))
    write_atomic(bridge_dir(home) / "outbox" / f"{rid}.json", message)
    return message


def write_cancel(request_id: str, home=None, reason: str = "stopped") -> Path:
    rid = safe_id(request_id)
    path = bridge_dir(home) / "cancel" / rid
    write_atomic(path, {"id": rid, "cancelled": now_iso(), "reason": reason})
    return path


def finish(request_id: str, home=None, status: str = "done") -> None:
    """Move a handled request, its reply and its cancel marker to done/ (status recorded in the names)."""
    rid = safe_id(request_id)
    root = bridge_dir(home)
    moves = [(root / "inbox" / f"{rid}.json", f"{rid}.request.json"),
             (root / "outbox" / f"{rid}.json", f"{rid}.reply.json"),
             (root / "cancel" / rid, f"{rid}.cancel.json")]
    for src, name in moves:
        if src.exists():
            try:
                os.replace(src, root / "done" / name)
            except OSError:
                pass
    try:
        write_atomic(root / "done" / f"{rid}.status.json", {"id": rid, "status": status, "finished": now_iso()})
    except OSError:
        pass


def prune(home=None, days: float = PRUNE_DAYS, now: float | None = None) -> int:
    """Delete handled files in done/ older than `days` (only the bridge's own done folder). Returns how many."""
    root = bridge_dir(home) / "done"
    cutoff = (time.time() if now is None else now) - days * 86400
    removed = 0
    for path in root.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def abandon_pending(home=None, reason: str = "abandoned") -> int:
    """File every request still in the inbox as cancelled (a cancel marker, then moved to done/ with any reply
    written to it). Only for when nothing can be waiting on them, e.g. at app start. Returns how many."""
    root = bridge_dir(home)
    count = 0
    for path in list((root / "inbox").glob("*.json")):
        try:
            rid = safe_id(path.stem)
        except ValueError:
            continue
        try:
            write_cancel(rid, home, reason=reason)
            finish(rid, home, status="cancelled: " + reason[:120])
            count += 1
        except OSError:
            continue
    return count

