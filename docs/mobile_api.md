# Waerhouse Mobile API v1

Base URL: `http://<tailscale-ip-or-magicdns>:7488` (port 7488 unless Settings changes it).
When TLS is configured the scheme is `https`.

The server is off until Settings > Mobile is turned on. It binds only to this PC's Tailscale addresses (`100.64.0.0/10` and `fd7a:115c:a1e0::/48`). It never binds `0.0.0.0` or `::`. If Tailscale has no address, it does not start. An advanced switch can also bind `127.0.0.1` for tests on this PC; `::1` is not included.

`GET /` serves the phone app from the repo folder `mobile_web/` when that folder contains `index.html`. Otherwise it serves a short placeholder page. Paths with no file extension fall back to `index.html` so the app can use client-side routes.

## Auth

Settings > Mobile shows a 6-digit pairing code and a QR code. The QR is the page URL plus the code:

`http://<host>:7488/?code=123456`

The host is this node's MagicDNS name when `tailscale status --json` reports one, otherwise the first Tailscale IPv4 address, otherwise the first Tailscale IPv6 address (written in brackets). The code lasts 5 minutes and works once. Five wrong codes from the same address lock that address out for 60 seconds. A wrong, expired, or already-used code all return the same error, so the response does not say which it was.

`POST /api/v1/pair`

```json
{"code": "123456", "device_name": "Galaxy S26"}
```

`200`

```json
{"token": "<opaque>", "device_id": "<id>"}
```

`400` `{"error":"invalid_code","detail":"..."}` — the code is not valid.
`429` `{"error":"rate_limited","detail":"..."}` — too many attempts.

The token is `secrets.token_urlsafe(32)` (more than 32 bytes of randomness). Only its SHA-256 is stored, in `mobile_devices.json` in the Waerhouse data directory (mode `0600`). Revoking the device in Settings drops the hash; the next request with that token is `401`. Tokens, pairing codes, and message bodies are not written to the log.

Every other HTTP endpoint needs `Authorization: Bearer <token>` and returns `401` `{"error":"unauthorized","detail":"..."}` without it. `GET /api/v1/health` and `POST /api/v1/pair` do not.

The WebSocket does not use that header. It takes `?token=` on the URL, or a first text frame `{"type":"auth","token":"..."}`. The phone uses the first frame so the token stays out of the URL. A bad token is `{"error":"unauthorized","detail":"..."}` and the socket then closes with code `1008`. Revoking the device closes its open sockets with `1008` as well. `hello` is sent after that check succeeds, not before. Unpair on the phone deletes the token locally; it does not call the server. Revoke on the desktop is what makes the token dead.

## REST

`GET /api/v1/health` (no auth)

```json
{"ok": true, "version": "1.0.0"}
```

`GET /api/v1/me`

```json
{"device_id": "...", "device_name": "Galaxy S26"}
```

`GET /api/v1/agents`

```json
[{"id": "ada", "name": "Ada", "avatar_url": "/api/v1/media/avatar/ada", "model": "grok-4", "status": "idle"}]
```

`avatar_url` is `null` when this PC has no PNG for that agent. `status` is `offline` when the agent is disabled, `thinking` while a turn is in progress, otherwise `idle`.

`GET /api/v1/agent-editor`

The choices the desktop agent editor already shows. Providers use the desktop public provider shape (`key_set`, never the key). Bots are id, name, and `key_set` only.

```json
{
  "media_allowed": true,
  "presets": [{"id": "Helpful", "text": "You are a helpful teammate in a group chat. Be clear, warm, and practical."}],
  "reply_modes": [{"id": "auto", "label": "Auto"}],
  "colors": ["#7c6df2"],
  "providers": [{"id": "xai", "name": "xAI", "kind": "xai", "key_set": true}],
  "bots": [{"id": "bot1", "name": "Desk", "key_set": true}],
  "tools": [{"id": "tool_search", "label": "Web search"}],
  "backends": [{"id": "local", "label": "Local (built-in SDXL / Wan)"}]
}
```

`media_allowed` is false for a missing or under-18 profile. The same check `save_agent` uses then refuses `tool_media`, `tool_audio`, and `kind: "media"`.

`GET /api/v1/agents/{agent_id}`

The stored agent, for the editor. This is the desktop record after secret fields are removed. `unique_key` is a boolean. `unique_key_hint`, `key`, `api_key`, tokens, and passwords are not included. Unknown agent: `404`.

`POST /api/v1/agents`

Creates an agent through `save_agent`, the same function as desktop `POST /api/v1/agents`. `201` is that record with secrets removed.

```json
{"name": "Ada", "personality": "Be brief.", "model": "grok-4", "provider_id": "xai", "reply_mode": "auto", "tool_search": true, "toolsets_v": 1}
```

`name` is required text, at most 80 characters. `personality` is text. `temperature` is a number from 0 to 2. `max_tokens` is a whole number from 16 to 8192. `reply_mode` is `always`, `mention`, or `auto`. Tool flags are booleans. An unknown `provider_id` is `400`. A non-object, a bad type, or a value outside those ranges is `400` `{"error":"bad_request",...}`. Asking for media tools when this profile cannot use them is `403` `{"error":"forbidden","detail":"Not available."}`.

A body cannot set a key. `key`, `api_key`, and `unique_key_hint` are dropped. `unique_key: true` does not store a key. `unique_key: false` clears one that is already stored, which is the desktop editor's uncheck.

`PATCH /api/v1/agents/{agent_id}`

Same save. The body is merged onto the stored agent first, the way the desktop `PATCH` does, so a field you leave out is kept (including generation settings). `toolsets_v` is set to 1 because the phone sends the tool checkboxes. `200` is the saved record with secrets removed. Unknown agent: `404`.

`POST /api/v1/chats`

Creates a chat through `create_room`, the same function as desktop `POST /api/v1/rooms`, and returns the new chat.

```json
{"kind": "dm", "agent_ids": ["ada"], "title": ""}
```

`201`

```json
{"chat": {"id": "room9", "kind": "dm", "title": "Ada", "agent_ids": ["ada"], "deletable": true, "last_message": null, "updated_at": "", "unread": 0}}
```

`kind` is `dm` or `room`. A direct chat needs exactly one agent id that exists. The title defaults to that agent's name. A room needs a title. `default_reply` is `first`, `all`, `none`, `collab` (or the older "Collaboration" spelling), or the id of a member. `agent_ids` is a list of agent ids. Every id has to exist.

`mode` is passed through to the desktop create. `eval` is `400` with "Evaluation chats are made in the Lab, from Training." Delegation in a direct chat is refused. An unknown kind, a missing room name, an unknown agent, or a bad reply setting is `400`.

`DELETE /api/v1/chats/{chat_id}`

`200` `{"ok": true}`. This calls `Host.remove_room`, which is what the desktop Delete button calls (`DELETE /api/v1/rooms/{id}`): the room row, its message file, its default workspace, and media that no other chat uses. The main DM (the one `main_agent_id` points at, or a DM named Main or Hero when that id is unset) is `403`. The desktop hides Delete on that chat. Unknown chat: `404`.

`deletable` on a chat is false for that main DM and true otherwise.

`PATCH /api/v1/chats/{chat_id}`

Renames a chat. This calls `rename_room`, the same store write as desktop `PATCH /api/v1/rooms/{id}` when the body sets `name`. The phone body uses `title` (or `name`). The title is text, stripped, required, and at most 80 characters. `200` is `{"chat": <chat>}`. A missing chat is `404`. A blank or non-text title is `400`. The message file is not rewritten.

The saved room is published as `rooms_changed`, so every paired phone gets `chat.updated` and the desktop room list refreshes. The same publish happens when the desktop renames a room.

`POST /api/v1/chats/{chat_id}/members`

```json
{"agent_id": "ada"}
```

Adds an agent. This calls `add_room_member`, the desktop `POST /api/v1/rooms/{id}/members` path: the agent has to exist, a direct chat stays one agent (`403` `nobody else can join this room`), and adding someone who is already in the room changes nothing. `200` is `{"chat": <chat>}`. Unknown chat or agent: `404`. Messages already in the room are left as they are.

`DELETE /api/v1/chats/{chat_id}/members/{agent_id}`

Removes that agent. This calls `remove_room_member`, the desktop `DELETE /api/v1/rooms/{id}/members/{agent_id}` path. It rewrites `member_ids` only. The message file, including that agent's earlier lines, stays. `200` is `{"chat": <chat>}`. Unknown chat: `404`. Removing an id that is not a member is `200` and the member list is unchanged.

`GET /api/v1/chats`

```json
[{
  "id": "room1",
  "kind": "dm",
  "title": "Lab",
  "agent_ids": ["ada"],
  "last_message": {"id": "m4", "author": {"kind": "user", "id": "user", "name": "You"}, "text": "hi", "ts": "2026-12-15T00:00:00Z"},
  "updated_at": "2026-12-15T00:00:00Z",
  "unread": 0
}]
```

`kind` is `dm` when the room's kind is `dm`, otherwise `room`. `last_message` is `null` when the chat is empty, and `updated_at` is `""`.

`unread` counts messages after this phone's read cursor. Pairing sets that cursor to the newest message already in each chat, so old history is not a badge. A chat created later has no cursor and counts every message it has. Fetching the latest page (`GET .../messages` with no `before`) moves the cursor to the newest message on that page. The phone also clears the badge locally when the chat is opened; there is no separate mark-read call.

`GET /api/v1/chats/{chat_id}/messages?before=<message_id>&limit=50`

```json
{"messages": ["<Message>"], "has_more": false}
```

`limit` defaults to 50 and is clamped to 1..200. The page is oldest-first. `before` drops that message and everything after it, then returns the last `limit` of what remains. `has_more` is true when older messages still exist. Unknown chat: `404` `{"error":"not_found",...}`.

Fetching without `before` marks the newest message on the page as read for this device.

`POST /api/v1/chats/{chat_id}/messages`

JSON, for text and for small files:

```json
{"text": "hello", "client_id": "uuid", "attachments": [{"name": "pic.png", "b64": "<base64>"}]}
```

`attachments` may be omitted. `images` is accepted as the same list (the desktop composer field). Each item is `{"b64": "<base64>", "name": "pic.png"}`. `mime` is ignored. The bytes are what count.

Multipart, which is what the phone sends when a file is attached. `Content-Type` is `multipart/form-data`.

| field | |
| --- | --- |
| `text` | the message, may be empty when a file is present |
| `client_id` | optional, same as JSON |
| `file` | one part per file, repeated. The filename is the chip label |

`202`

```json
{"message_id": "...", "client_id": "uuid"}
```

`text` must be a string. Empty or whitespace-only text with no file is `400` `{"error":"empty",...}`. A file with no text is allowed. The text is stripped, then sent through `Host.post_message(..., images, source="desktop")`. That is the method the desktop composer reaches (`MainWindow._send` → `HostClient.post_message` → the host HTTP handler → `Host.post_message`). The phone does not get a second send path. `attachments.clean` sniffs the bytes (not the claimed type or the filename), enforces the desktop size and count limits, and the adult-profile gate in `post_message` still applies. A file the desktop composer would refuse (anything that is not a png, jpeg, gif, webp, mp4, webm, or mov, or a file past those limits) refuses the whole message with `400` `{"error":"bad_request",...}` and nothing is saved. Safety, moderation, and delegation then run exactly as they do for a message typed on the desktop, and each new message is published on the same event bus, so it shows up in the desktop window and on `message.created`.

Several files are stored the way the desktop stores them: the first message carries the text and the first file, and each other file is the next message with empty text. Each of those is a `message.created` frame. File bytes and filenames are not written to the log.

Limits, the same constants as `waerhouse/attachments.py`: at most 6 files, 8_000_000 bytes for a picture, 100_000_000 bytes for a clip. A single part past the clip ceiling is `400` `{"error":"bad_request","detail":"an attachment is too large"}`. The whole request past six clips plus multipart overhead is `413`.

`client_id` is echoed. The same `client_id` for the same chat, during this run of the app, returns the original `message_id` and does not send again. It is not stored on disk. A missing `client_id` is returned as `""` and is not reused.

`POST /api/v1/chats/{chat_id}/stop`

`202` `{"stopped": true}` or `{"stopped": false}` when this build can cancel a generation (`Host.cancel`). `501` `{"error":"not_supported",...}` only when that method is absent. Stop does not post the unfinished reply into the desktop transcript. The phone is sent `message.done` with the text already streamed, so the bubble leaves the streaming state. If nothing had been streamed yet, it is `message.error`.

### Message

```json
{
  "id": "m1",
  "chat_id": "room1",
  "author": {"kind": "user", "id": "user", "name": "You"},
  "text": "hello",
  "ts": "2026-12-15T00:00:00Z",
  "status": "done",
  "attachments": [{"kind": "image", "url": "/api/v1/media/<id>", "name": "pic.png"}]
}
```

`author.kind` is `user`, `agent`, or `system`. `status` is `done`, `streaming`, or `error`. `ts` is UTC ISO-8601. Messages saved before this feature have no timestamp and are reported as `1970-01-01T00:00:00Z`.

An image MIME type is `kind: "image"`. Everything else, including video, is `kind: "file"` (the contract's two kinds). `name` is the filename when the sender gave one, otherwise the media id. Attachment URLs need the same bearer token. `GET /api/v1/media/{id}` returns the bytes. `GET /api/v1/media/avatar/{agent_id}` returns the agent's PNG. The phone draws an image attachment as a thumbnail and any other attachment as a filename chip. A chat's `last_message.text` is `Image` or that filename when the newest message has no text of its own.

A message sent with files is `message.created` (status `done`) for each stored row, the same event a desktop attachment already produces. There is no separate attachment event.

## WebSocket

`GET /api/v1/stream`

Server → client, after auth:

| type | body |
| --- | --- |
| `hello` | `server_version` |
| `message.created` | `message` (a Message) |
| `message.delta` | `chat_id`, `message_id`, `delta` |
| `message.done` | `chat_id`, `message_id`, `message` |
| `message.error` | `chat_id`, `message_id`, `error` |
| `agent.status` | `agent_id`, `status` (`idle`, `thinking`, or `offline`) |
| `agent.updated` | `agent` (the list shape: id, name, avatar, model, status) |
| `agent.deleted` | `agent_id` |
| `chat.updated` | `chat` (a chat object, including this device's `unread` and `deletable`) |
| `chat.created` | `chat` |
| `chat.deleted` | `chat_id` |
| `ping` | every 20 seconds, only after auth |

Client → server: `{"type":"auth","token":"..."}`, `{"type":"pong"}`, `{"type":"subscribe","chat_ids":["room1"]}`. Omit `subscribe` to receive every chat. `agent.status`, `agent.updated`, `agent.deleted`, `chat.created`, `chat.deleted`, and `ping` are not filtered by `chat_ids`.

A chat or agent saved on the phone is written by the desktop function, which publishes on the same event bus the desktop window reads. The desktop reloads its lists. The phone is sent `chat.created`, `chat.deleted`, `agent.updated`, or `agent.deleted`. The same frames are sent when the desktop creates, deletes, or edits, so both sides stay in step. The frames carry ids and the public chat or agent summary, not keys.

A streamed agent reply uses the same provider call the desktop turn already makes. The first event is `message.created` with `text: ""` and `status: "streaming"`. Every chunk, including the first, is then a `message.delta`. `message.done` carries the message that was stored. That text is the one to keep: a later cleanup can differ slightly from the raw tokens. A provider that does not stream still produces one `message.delta` of the full reply, then `message.done`, with the same id. If the turn is dropped after deltas were sent, the socket gets `message.error`.

A message typed on the desktop is `message.created` (status `done`) on the phone, because both sides read the same event bus. A message sent from the phone is stored by the desktop send path, so the desktop window shows it too.

## Phone control

Phone control is an agent tool checkbox, off by default. The normal chat offers the phone tools only when that box is checked and the message came from the Android APK (`X-Waerhouse-Phone: 1` or a `WaerhouseAndroid/` user agent). The APK claims each action and posts the result. The older model-list and chat routes stay for the copied CTRL client.

`GET /api/v1/phone/job` returns `{"job": null}` or one claimed action `{id, name, arguments, room_id, agent_id}`.

`POST /api/v1/phone/result` takes `{"id": "...", "result": "..."}`.

`POST /api/v1/phone/stop` ends the waiting action.

The Android APK's phone-control agent talks to the same Mobile server the shell already uses. Both routes need the pairing token. Provider keys stay on the PC.

`GET /api/v1/phone-control/models`

```json
{"object": "list", "data": [{"id": "xai/grok-4", "object": "model", "name": "grok-4 (xAI)", "owned_by": "xai"}]}
```

`id` is `provider_id/model`. The catalog lists models from this PC's providers. It never includes a key.

`POST /api/v1/phone-control/chat`

OpenAI-style body: `model`, `messages`, optional `tools`, `temperature`, `max_tokens`. `model` is an id from the list above. The PC runs that provider and returns an OpenAI chat completion, including `tool_calls` when the model asked for a phone action.

```json
{"model": "xai/grok-4", "messages": [{"role": "user", "content": "Open Settings"}], "tools": []}
```

A missing model or empty `messages` is `400`. An unknown provider is `404`. A provider failure is `502`.

## Errors

Failures are JSON `{"error":"<code>","detail":"..."}` with the HTTP status. Codes used here: `unauthorized`, `invalid_code`, `rate_limited`, `bad_request`, `empty`, `not_found`, `forbidden`, `not_supported`, `error`. A body past the upload cap is `413` `bad_request`. An attachment the desktop pipeline refuses is `400` `bad_request`. A file sent for a profile that is not allowed to use media is `403` `forbidden`, the same gate as desktop.

## TLS

Leave both certificate fields empty and the server speaks plain HTTP. Set both to the certificate and key from `tailscale cert <magicdns>` and it speaks HTTPS on the same port and the same addresses. One file without the other, or a missing file, refuses to start and the status line says why. See `docs/mobile_setup.md` for `tailscale serve`, which can terminate HTTPS in front of the plain HTTP port instead.

## Room settings (phone room screen)

`GET /api/v1/chats/{chat_id}/settings` returns the desktop room header's settings: the chat-mode list
(First agent replies, All agents reply, Nobody replies, Collaboration, Delegation for rooms; Evaluation shown
and locked on an evaluation chat), `sandbox_locked`, and the workspace path.

`PATCH /api/v1/chats/{chat_id}/settings` takes any of `chat_mode`, `delegation` (Worker, Delegator, round cap,
needed the first time a room switches to Delegation), `sandbox_locked`, `confirm_unlock`, `workspace`.
Chat mode follows the desktop chat-mode list. Sandbox and workspace go through `Host.set_room_sandbox` and
`Host.set_room_workspace` (the desktop PATCH only lets the host change them). Turning the sandbox off needs
`confirm_unlock: true`, which the phone sends after a confirm tap. Unknown keys are refused. Pairing token required.
