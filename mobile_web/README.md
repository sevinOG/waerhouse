# Waerhouse phone client

A progressive web app for the Waerhouse mobile API. The desktop app serves this folder at `/`. There is no build step: the files are HTML, CSS, and ES modules, and the browser loads them as they are.

The client is dark and sized for a phone. It pairs with a 6-digit code, lists DMs and rooms, shows agents, shows host GPU/CPU/RAM and the scheduler queue, and streams replies over the WebSocket.

## How it is served

Waerhouse's mobile server serves `mobile_web/` at the site root and the API under `/api/v1`. Open the server's origin on the phone. The page and the API are the same origin, so the token stays in `localStorage` and is sent as `Authorization: Bearer`.

The service worker caches the app shell only (HTML, CSS, JS, manifest, icons). It does not intercept `/api/`. On plain HTTP it is not a secure context, so the worker is not registered and install is unavailable, but the app still loads and talks to the API.

## Dev mock

`dev/mock_server.py` is a stdlib stand-in for the API. It has fake agents, chats, an image attachment, and word-by-word replies. It does not call a model and it does not store secrets. The demo pairing code is `123456` and it can be used more than once. Real Waerhouse codes are single-use.

```bash
python3 mobile_web/dev/mock_server.py
```

Open `http://127.0.0.1:7488`. `--host` and `--port` change the bind address. `--chunk-ms` slows the fake stream. `--self-test` checks pairing, paging, media auth, streaming, and stop.

The browser check uses Playwright (Apache-2.0, dev-only, not part of the shipped client):

```bash
cd mobile_web/dev
npm install
npx playwright install chromium
npm test
```

`ARTIFACT_DIR` sets where screenshots are written. The default is `mobile_web/dev/screenshots/`.

`npm run test:wrap` checks that a long assistant message stays inside 360px and 412px viewports: text and inline code wrap, and the code block and table scroll inside the bubble.

## Install on a phone

Chrome only offers "Install app" / "Add to Home screen" on HTTPS.

1. Turn on Mobile in the desktop app. It binds the machine's Tailscale address, not the public internet, and shows a URL plus a 6-digit code.
2. Give that origin a Tailscale HTTPS name. `tailscale serve` has to target the address Waerhouse actually bound (the Tailscale IP and port), because the mobile server does not listen on `127.0.0.1`.
3. On the phone, join the tailnet, open that `https://` URL in Chrome, and pair.
4. Chrome menu → **Install app** or **Add to Home screen**.

`http://<tailscale-host>:7488` still works for pairing and chat. It just will not install, and it will not use the service worker.

## Assumptions

These are the spots the v1 contract leaves open, and the choices this client makes:

- `GET /messages` without `before` is the newest page, oldest-first inside the page. `has_more` means older messages exist.
- `last_message.author` is the same `{kind,id,name}` object as a full message. A plain string is shown as-is.
- Message objects do not include `client_id`. The optimistic bubble is matched to `message_id` from the 202, or to a pending user bubble with the same text if `message.created` arrives first. Retries reuse the same `client_id`.
- `ts` is ISO-8601 and may be second-precision. Bubbles sort by `ts`, and a tie keeps arrival order so a reply stays under the message that triggered it. Optimistic stamps drop milliseconds so they tie with a same-second server stamp instead of jumping past it.
- There is no mark-read call. Opening a chat clears its badge on this phone. The badge comes back only when a newer last message arrives, and the number is the increase since the chat was opened.
- There is no unpair call. Unpair deletes the local token. Revocation stays on the desktop.
- New chat is `POST /api/v1/chats`. Chat picks one agent (a DM). Room asks for a name, members, and who replies (`first`, `all`, `none`, `collab`), which is the desktop room's "No @mention" list. The new chat opens as soon as the `201` returns.
- Delete asks first, with the desktop wording "Delete chat {name} and its messages?", then `DELETE /api/v1/chats/{id}`. The main DM (`deletable: false`) has no delete button.
- A room has a Room button. Rename is `PATCH /api/v1/chats/{id}` with `title`. Add is `POST /api/v1/chats/{id}/members`. Remove is `DELETE /api/v1/chats/{id}/members/{agent_id}`. Those are the desktop room routes. Removing an agent leaves the messages. The chat list updates from the response and from `chat.updated`.
- Agent edit loads `GET /api/v1/agent-editor` and `GET /api/v1/agents/{id}`. Save is `POST` for a new agent and `PATCH` for an existing one. The form does not ask for an API key. A unique key that is already set can only be turned off.
- Image URLs under `/api/` are fetched with the bearer token and shown as blob URLs, because an `<img>` tag cannot send `Authorization`.
- The socket authenticates with a first frame `{"type":"auth","token"}` rather than `?token=`, so the token is not in the URL. The client does not send `subscribe` and receives every chat.
- After a drop, the client refetches chats, agents, and the open transcript, walking older pages until it overlaps a message it already has (at most five pages).
- `POST /stop` may be `501`. The client shows the error text and leaves the transcript as it is. A `202` is followed by `message.done` carrying the text already streamed (the desktop does not store that unfinished reply). If nothing was streamed, the event is `message.error`.
- The pairing page reads `?code=` from the address, which is what the desktop QR encodes.
- The Resources tab polls `GET /api/v1/resources` and `GET /api/v1/queue` (Scheduler Protocol v1) while it is open, with the same pairing bearer token as the other tabs. Numeric probe fields may be `null`; gauges then show `--` and an empty ring. A missing or unreachable endpoint greys the gauges and shows a message. `?mock=resources` (optional `load=high`, `queue=empty`, and `gpu=null`) or `localStorage.waerhouse.mock = "resources"` feeds client-side mock data for screenshots and tests. Gauge rings and the Queue usage bars follow the Interface window look from [sevinOG/interface](https://github.com/sevinOG/interface) (MIT, Copyright (c) 2026 sevinOG): 8px rounded bars, 12px captions, and green / amber / red at 75% and 90%.
- A `401` on an authenticated call, or a socket closed with `1008`, `4001`, or `4401`, clears the token and returns to pairing. Pair failures stay on the pairing screen (`400` or `429`).
