"""python -m waerhouse.bridge list | show <id> | reply <id> --stdin | cancel <id> | bots | register | unregister <name>

list    pending requests (id, agent, room, created, deadline, tools)
show    print one request's JSON (messages and tool schemas)
reply   read an assistant message (JSON) from stdin, validate it against the request, write it atomically
cancel  withdraw a request (the waiting agent stops with a plain note)
bots        registered bots (name, webhook URL, whether a key is set; never the key)
register    add or update a bot: --name NAME --url URL [--key-stdin] (the key is read from stdin, stored in the OS
            keyring, never printed); agents on the Grok Bot bridge then pick it from a dropdown
unregister  remove a registered bot (and its stored key)
post        post into a room unprompted as a registered bot's agent: --room NAME_OR_ID --agent BOT --stdin [--no-run]
            (the text is read from stdin and signed with the bot's stored key; the running app posts it and, unless
            --no-run, starts a run as a user message would)

WAERHOUSE_HOME overrides the data folder, as for the app."""

from __future__ import annotations

import argparse
import json
import sys

from waerhouse import bridge


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m waerhouse.bridge", description="Grok Bot bridge requests")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="pending requests")
    show = sub.add_parser("show", help="print a request's JSON")
    show.add_argument("id")
    reply = sub.add_parser("reply", help="write a reply (validated) from stdin")
    reply.add_argument("id")
    reply.add_argument("--stdin", action="store_true", required=True, help="read the reply JSON from stdin")
    cancel = sub.add_parser("cancel", help="withdraw a request")
    cancel.add_argument("id")
    sub.add_parser("bots", help="registered bots")
    reg = sub.add_parser("register", help="add or update a bot")
    reg.add_argument("--name", required=True)
    reg.add_argument("--url", required=True)
    reg.add_argument("--key-stdin", action="store_true", help="read the webhook key from stdin (never echoed)")
    unreg = sub.add_parser("unregister", help="remove a bot")
    unreg.add_argument("name")
    post = sub.add_parser("post", help="post into a room unprompted as a registered bot")
    post.add_argument("--room", required=True, help="room name or id")
    post.add_argument("--agent", required=True, help="registered bot name (its agent in the room posts)")
    post.add_argument("--stdin", action="store_true", required=True, help="read the message from stdin")
    post.add_argument("--no-run", action="store_true", help="post without waking the other agents")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "list":
            rows = bridge.list_requests()
            if not rows:
                print("No pending requests.")
            for row in rows:
                print(json.dumps(row, ensure_ascii=False))
        elif args.cmd == "show":
            print(json.dumps(bridge.load_request(args.id), indent=2, ensure_ascii=False))
        elif args.cmd == "reply":
            message = bridge.write_reply(args.id, sys.stdin.read())
            calls = [c["function"]["name"] for c in message.get("tool_calls") or []]
            print(f"Reply written for {args.id}" + (f" (tool calls: {', '.join(calls)})" if calls else "") + ".")
        elif args.cmd == "cancel":
            bridge.load_request(args.id)
            bridge.write_cancel(args.id, reason="cancelled from the bridge CLI")
            print(f"Cancelled {args.id}.")
        elif args.cmd == "bots":
            from waerhouse.bridge import bots

            rows = bots.list_bots()
            if not rows:
                print("No registered bots.")
            for row in rows:
                print(json.dumps(row, ensure_ascii=False))
        elif args.cmd == "register":
            from waerhouse.bridge import bots

            key = sys.stdin.readline().strip() if args.key_stdin else ""
            row = bots.register(args.name, args.url, key)
            print(f"Registered {row['name']} ({row['id']}): {row['url']}, key "
                  + (f"set {row['key_hint']}".strip() if row["key_set"] else "not set") + ".")
        elif args.cmd == "post":
            from waerhouse.bridge import posts
            from waerhouse.store import Store

            room, why = posts.resolve_room(Store(), args.room)
            if room is None:
                raise ValueError(f"{why}: {args.room[:80]!r}")
            row = posts.write_post(args.agent, room["id"], sys.stdin.read(), run=not args.no_run)
            print(f"Post {row['id']} queued for room {room.get('name') or room['id']} as {row['bot']}"
                  + (" (no run)" if args.no_run else "") + "; the running app posts it within a few seconds.")
        elif args.cmd == "unregister":
            from waerhouse.bridge import bots

            if not bots.unregister(args.name):
                raise ValueError(f"no registered bot {args.name!r}")
            print(f"Removed {args.name}.")
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # e.g. no keyring backend: the key was not stored
        print(f"error: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
