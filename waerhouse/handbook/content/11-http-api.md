---
id: http-api
title: HTTP & SSE API Endpoints (Host, Mobile & Scheduler)
summary: Complete reference of all Host (/api/v1/*), Mobile (/api/v1/* & /ext/*), and Scheduler Protocol v1 (/api/v1/* & /v1/*) routes.
category: Architecture
order: 110
tags: api, http, sse, routes, endpoints, host, mobile, scheduler, openapi
---
## Host Loopback API (`waerhouse/host/server.py`)
Authenticated via Bearer host token (except `/api/v1/profile`, `/api/v1/openapi.json`, and `POST /api/v1/pair`). Bridge tokens are strictly scoped to `/api/v1/eche-bridge/`.
- **Core & Metadata:** `GET /api/v1/openapi.json`, `GET/PUT /api/v1/profile`, `GET/POST/PUT /api/v1/settings`, `GET /api/v1/status`, `GET /api/v1/queue`, `GET /api/v1/events` (SSE), `GET /api/v1/devices`, `POST /api/v1/pair`, `POST /api/v1/pairing-codes`.
- **Agents & Providers:** `GET/POST /api/v1/agents`, `GET/PATCH/DELETE /api/v1/agents/` (`{id}`, avatar, keys), `GET/POST /api/v1/providers`, `GET/PATCH/DELETE /api/v1/providers/` (`{id}`, `{id}/models`), `GET /api/v1/cloud/` (`{kind}/models`).
- **Rooms & Media:** `GET/POST /api/v1/rooms`, `GET/PATCH/DELETE /api/v1/rooms/` (`{id}`, `{id}/messages`, `{id}/media`, stop, workspace, sandbox), `GET /api/v1/media/` (`{media_id}`).
- **Local Runtime & Media Downloads:** `GET/POST /api/v1/runtime/download`, `GET/POST /api/v1/runtime/download/` (`{job_id}`, cancel), `GET /api/v1/local-media/status`, `POST /api/v1/local-media/install`, `POST /api/v1/local-media/download`, `GET /api/v1/local-media/jobs/` (`{job_id}`).
- **Lab (Host-Only):** `GET/POST /api/v1/lab/jobs`, `GET/POST /api/v1/lab/` (`{job_id}`, start, cancel, log, eval).
- **Eche & Bridge:** `GET /api/v1/eche/status`, `GET /api/v1/eche/events`, `GET/POST /api/v1/eche/install`, `GET/PUT /api/v1/eche/settings`, `POST /api/v1/eche/start`, `POST /api/v1/eche/stop`, `POST /api/v1/eche/command`, `POST /api/v1/eche/rollback`, `POST /api/v1/eche/models`, `GET/POST /api/v1/eche/voice`, `GET/POST /api/v1/eche/`, `GET /api/v1/bridge/bots`, `/api/v1/eche-bridge/` (`/api/v1/eche-bridge/rooms`, `/api/v1/eche-bridge/discord/catalog`, `/api/v1/eche-bridge/discord/outbox`).
- **Updater:** `GET/POST /api/v1/update`, `POST /api/v1/update/rollback`, `POST /api/v1/update/dismiss`.

## Mobile Tailscale API (`waerhouse/mobile/runtime.py`)
- **Health, Auth & Discovery:** `GET /api/v1/health`, `POST /api/v1/pair`, `GET /api/v1/me`, `GET /api/v1/stream` (SSE), `GET /api/v1/agent-editor`, `GET /api/v1/providers/{provider_id}/models`.
- **Agents & Chats:** `GET/POST /api/v1/agents`, `GET/PATCH /api/v1/agents/{agent_id}`, `GET/POST /api/v1/chats`, `PATCH/DELETE /api/v1/chats/{chat_id}`, `POST /api/v1/chats/{chat_id}/members`, `DELETE /api/v1/chats/{chat_id}/members/{agent_id}`, `GET/PATCH /api/v1/chats/{chat_id}/settings`, `GET/POST /api/v1/chats/{chat_id}/messages`, `POST /api/v1/chats/{chat_id}/stop`, `GET /api/v1/chats/{chat_id}/tools`, `GET /api/v1/chats/{chat_id}/tools/{run_id}`, `/api/v1/chats/{chat_id}/media`, `GET /api/v1/media/avatar/{agent_id}`, `GET /api/v1/media/{media_id}`.
- **Phone Control Bridge:** `GET /api/v1/phone-control/models`, `POST /api/v1/phone-control/chat`, `GET /api/v1/phone/job`, `POST /api/v1/phone/result`, `POST /api/v1/phone/stop`.
- **Extensions & Standalone Installs:** `GET /api/v1/extensions`, `GET /api/v1/extensions/{ext_id}/health`, `GET /ext/{ext_id}/{tail:.*}`, `GET /api/v1/standalone/migration`, `POST /api/v1/standalone/migration/dismiss`, `GET/POST /api/v1/standalone/install/{app_id}`.
- **Mobile Eche & Updater:** `GET /api/v1/eche/status`, `POST /api/v1/eche/run`, `POST /api/v1/eche/stop`, `GET /api/v1/eche/feed`, `GET /api/v1/eche/versions`, `GET /api/v1/eche/versions/status`, `POST /api/v1/eche/versions/switch`, `POST /api/v1/eche/versions/previous`, `GET /api/v1/eche/models`, `POST /api/v1/eche/model`, `GET /api/v1/eche/reasoning`, `POST /api/v1/eche/reasoning`, `GET/POST /api/v1/eche/voice`, `GET/POST /api/v1/update`, `POST /api/v1/update/rollback`, `POST /api/v1/update/dismiss`, plus PWA static `GET /` and `GET /{tail:.*}`.

## Scheduler Protocol v1 (`waerhouse/mobile/scheduler_routes.py`)
Mounted under both `/api/v1/...` and 1:1 `/v1/...` aliases:
- `GET /api/v1/resources`, `GET /api/v1/queue`
- `POST /api/v1/clients/register`, `GET /api/v1/clients`, `DELETE /api/v1/clients/{client_id}`
- `POST /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, `POST /api/v1/jobs/{job_id}/ack`, `POST /api/v1/jobs/{job_id}/heartbeat`, `POST /api/v1/jobs/{job_id}/release`, `POST /api/v1/jobs/{job_id}/cancel`
- `POST /api/v1/commands/clear-idle-weights`, `POST /api/v1/commands/{command_id}/ack`
- `GET /api/v1/events` (SSE), `GET /api/v1/events/poll` (long poll).
