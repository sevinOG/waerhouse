# Waerhouse Scheduler & Broker Protocol (v1)

- **Protocol Version:** `1` (`v1`)
- **Status:** Draft v1 (Phase 1 contract — Team 1A)
- **Transport:** HTTP/1.1 + Server-Sent Events (SSE) on Waerhouse's existing `aiohttp` server (default port `7488`, Tailscale-bound; optional loopback when `mobile_allow_loopback` is enabled)
- **Machine-Readable Schema:** [`docs/scheduler_protocol_v1.json`](./scheduler_protocol_v1.json)
- **Scope:** Two-way GPU/CPU work scheduling, wait-timer delivery, idle-weight unloading, and live resource/queue telemetry between Waerhouse and its clients (`eche`, `trade`, desktop/mobile UI).
- **Trade Read-Only Rule:** The `trade` client and Trading tab remain strictly read-only for trading. This protocol carries **no** trading API keys and **no** buy/sell endpoints or commands.

---

## 1. Design Principles

1. **Queue, Never Cancel on Busy:** When a GPU or CPU resource is busy, concurrent work requests are **queued** and scheduled in the requesting software. The broker never rejects a valid job with a "busy" error.
2. **Wait Timers to Text Channels:** Clients pass an opaque `channel_hint` (e.g., Discord channel/thread ID for Eche, status feed ID for Trade). The broker emits `job.queued` and periodic `job.wait_timer` events carrying `position`, `wait_s`, `eta_s`, and the echoed `channel_hint` so clients can post/update wait notices in the right channel.
3. **Specific Error Codes:** Every failure uses a stable kebab-case error code from the v1 Error Code Enum (§10), mapped to a deterministic HTTP status and client action. Existing Eche codes (`idle-unload-failed`, `model-too-big`, etc.) are preserved verbatim.
4. **Two-Way Idle Weight Clearing:** Waerhouse can instruct a registered client (`eche`, `trade`) to clear idle weights/models via `command.clear_idle_weights`, and clients can ask Waerhouse to unload its own idle llama-server/Ollama models via the same command contract. Neither side ever kills an in-flight request or stream.
5. **Single Transport, UI-Compatible Payloads:** Served on Waerhouse's existing `aiohttp` mobile/API runtime (`waerhouse/mobile/runtime.py`). Canonical paths live under `/api/v1/...`, with exact 1:1 aliases under `/v1/...` for clients/stubs using short paths.

---

## 2. Transport, Routes & Authentication

### 2.1 Base URL & Route Table

Default listener: `http://<tailscale-ip>:7488` (or `https://` when TLS is configured; `http://127.0.0.1:7488` when loopback is enabled).

All endpoints below are mounted at `/api/v1/...` (canonical, matching existing mobile/desktop routes) **and** aliased at `/v1/...` with identical request/response schemas:

| Method | Canonical Path | Short Alias | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/resources` | `/v1/resources` | Live GPU/VRAM, CPU, and RAM telemetry (UI Resources tab) |
| `GET` | `/api/v1/queue` | `/v1/queue` | Current active + queued jobs snapshot (UI Resources tab & clients) |
| `POST` | `/api/v1/clients/register` | `/v1/clients/register` | Register or refresh a client (`eche`, `trade`, `ui`, etc.) |
| `GET` | `/api/v1/clients` | `/v1/clients` | List registered clients and their reported resident models |
| `DELETE` | `/api/v1/clients/{client_id}` | `/v1/clients/{client_id}` | Unregister a client cleanly on shutdown |
| `POST` | `/api/v1/jobs` | `/v1/jobs` | Request a GPU or CPU work slot (grants immediately or queues) |
| `GET` | `/api/v1/jobs/{job_id}` | `/v1/jobs/{job_id}` | Fetch a single job's current state |
| `POST` | `/api/v1/jobs/{job_id}/ack` | `/v1/jobs/{job_id}/ack` | Acknowledge a `granted` slot and transition to `running` |
| `POST` | `/api/v1/jobs/{job_id}/heartbeat` | `/v1/jobs/{job_id}/heartbeat` | Renew active job lease and optionally report progress/VRAM |
| `POST` | `/api/v1/jobs/{job_id}/release` | `/v1/jobs/{job_id}/release` | Release a slot upon completion or failure |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | `/v1/jobs/{job_id}/cancel` | Client-initiated voluntary cancellation |
| `GET` | `/api/v1/events` | `/v1/events` | SSE event stream (slot grants, wait timers, commands, telemetry) |
| `GET` | `/api/v1/events/poll` | `/v1/events/poll` | Long-poll fallback for HTTP-only clients |
| `POST` | `/api/v1/commands/clear-idle-weights` | `/v1/commands/clear-idle-weights` | Request a client (or `waerhouse`) to unload idle models |
| `POST` | `/api/v1/commands/{command_id}/ack` | `/v1/commands/{command_id}/ack` | Client acknowledgement / failure report for an outbound command |

### 2.2 Authentication

Matches Waerhouse's existing `PairingStore` authentication (`waerhouse/mobile/auth.py`):

- **HTTP requests:** `Authorization: Bearer <token>` header.
- **SSE stream (`/api/v1/events`):** `Authorization: Bearer <token>` header, or `?token=<token>` query parameter for browser/APK `EventSource` clients (tokens are never written to access logs).
- **Missing/invalid token:** HTTP `401` with `{"error": "unauthorized", "detail": "Sign in with a pairing code."}`.
- **Content-Type:** `application/json; charset=utf-8` for all request/response bodies; `text/event-stream; charset=utf-8` for SSE.

### 2.3 Common Error Response Envelope

Every non-2xx response uses:

```json
{
  "error": "model-too-big",
  "detail": "Model atomic_qwen4 requires 34.7 GB VRAM, exceeding total GPU VRAM budget (24.0 GB).",
  "retryable": false,
  "protocol_version": 1,
  "ts": 1798146000.12
}
```

---

## 3. Client Registration

Clients register once on startup and re-register if Waerhouse restarts.

### `POST /api/v1/clients/register`

Request:

```json
{
  "client_id": "eche",
  "kind": "eche",
  "protocol_version": 1,
  "capabilities": ["gpu", "cpu", "clear-idle-weights", "wait-timers"],
  "pid": 14820,
  "host": "SJLR-H2",
  "resident_models": [
    {
      "model": "inkling-2-mini.gguf",
      "vram_bytes": 21045339750,
      "busy": false,
      "last_active": 1798145940.0
    }
  ]
}
```

- `client_id`: Stable slug (`^[a-z0-9][a-z0-9._-]{0,63}$`), e.g. `"eche"`, `"trade"`, `"waerhouse-ui"`.
- `kind`: One of `"eche"`, `"trade"`, `"ui"`, `"worker"`, `"other"`.
- `capabilities`: Subset of `["gpu", "cpu", "clear-idle-weights", "wait-timers", "partial-offload"]`.
- `resident_models`: Optional list of models currently held in VRAM by this client.

Response (`200 OK`):

```json
{
  "client_id": "eche",
  "kind": "eche",
  "session_id": "sess_01j9k8m2x4a7",
  "protocol_version": 1,
  "heartbeat_interval_s": 10.0,
  "lease_ttl_s": 30.0,
  "wait_timer_interval_s": 5.0,
  "server_time": 1798146000.12
}
```

---

## 4. Requesting Work & Queue Semantics

### `POST /api/v1/jobs`

Request:

```json
{
  "client_id": "eche",
  "resource": "gpu",
  "model": "atomic_qwen4",
  "estimated_vram_bytes": 18253611008,
  "priority": 0,
  "label": "Discord chat reply",
  "max_wait_s": 300.0,
  "channel_hint": {
    "platform": "discord",
    "channel_id": "123456789012345678",
    "thread_id": null,
    "message_id": "987654321098765432",
    "label": "#general"
  },
  "idempotency_key": "eche-msg-987654321098765432"
}
```

- `resource`: `"gpu"` or `"cpu"`.
- `model`: Optional model identifier (string, empty for non-model CPU work).
- `estimated_vram_bytes`: Optional non-negative integer. If `resource == "gpu"` and `estimated_vram_bytes` exceeds the GPU's total usable VRAM budget (and the client does not declare `partial-offload` or explicitly sets `allow_partial_offload: false`), the broker rejects immediately with `422` `model-too-big`.
- `priority`: Integer `-10` to `10` (default `0`, higher runs sooner).
- `max_wait_s`: Optional float >= 0. `0` or omitted defaults to broker policy (`600.0` seconds; `0` means wait indefinitely if allowed).
- `channel_hint`: Optional opaque routing object echoed verbatim on every wait-timer, grant, and failure event.
- `idempotency_key`: Optional client key; if a non-terminal job with the same `(client_id, idempotency_key)` already exists, the broker returns that existing job without duplicating it.

Response:
- **`201 Created`** if the slot is immediately granted (`state: "granted"`, includes `lease_id` and `lease_expires_at`).
- **`202 Accepted`** if the resource is busy and the job is queued (`state: "queued"`, `position >= 1`, `eta_s`). **Never** returns a busy error.

Example `202 Accepted` response:

```json
{
  "job_id": "job_01j9k8n9p3q1",
  "client_id": "eche",
  "model": "atomic_qwen4",
  "resource": "gpu",
  "state": "queued",
  "priority": 0,
  "position": 2,
  "wait_s": 0.0,
  "eta_s": 34.5,
  "enqueued_at": 1798146001.0,
  "granted_at": null,
  "started_at": null,
  "lease_id": null,
  "lease_expires_at": null,
  "channel_hint": {
    "platform": "discord",
    "channel_id": "123456789012345678",
    "thread_id": null,
    "message_id": "987654321098765432",
    "label": "#general"
  },
  "error_code": null
}
```

### 4.1 Queue Semantics

- **Resource Pools:**
  - `gpu`: Default capacity `1` active exclusive slot (configurable; when `vram_budget_bytes` packing is enabled and both active and queued jobs declare `estimated_vram_bytes`, multiple GPU jobs may co-run only if `sum(vram) + reserve_bytes <= vram_budget_bytes`).
  - `cpu`: Default capacity `2` concurrent slots (configurable).
- **Ordering (Priority + FIFO):** Pending jobs in each pool are ordered by `(effective_priority DESC, enqueued_seq ASC)`.
- **Anti-Starvation Fairness:** Once a queued job has waited at least `fair_wait_s` (default `30.0` s, matching `gpu_share.py`), its `effective_priority` gains `+1` for every `fair_wait_s` elapsed (capped above normal priority). A steady stream of high-priority jobs from one client cannot starve another client.
- **Max Wait Timeout:** If `max_wait_s > 0` and `now - enqueued_at >= max_wait_s` while still `queued`, the broker transitions the job to `expired` with `error_code: "queue-timeout"` and emits `job.failed`.
- **Client Disconnect Handling:**
  - Dropping the SSE stream does **not** immediately cancel jobs (tolerates Tailscale/Wi-Fi blips).
  - For `granted` / `running` jobs, the lease protects execution until `lease_expires_at` (`lease_ttl_s = 30s` default). If no heartbeat arrives before `lease_expires_at`, the broker expires the job (`error_code: "lease-expired"`), reclaims the slot, and grants the next queued job.
  - For `queued` jobs whose client explicitly unregisters (`DELETE /api/v1/clients/{id}`), those queued jobs are cancelled (`client-disconnected`). If a client vanishes silently without unregistering, queued jobs remain until `max_wait_s` or until granted and their grant lease expires without ack.

---

## 5. Slot Grant, Lease, Heartbeat & Release

### State Machine

```
queued ──▶ granted ──▶ running ──▶ completed
  │           │           │
  ├──▶ cancelled          ├──▶ failed
  └──▶ expired            ├──▶ cancelled
                          └──▶ expired (lease-expired)
```

### 5.1 Grant & Ack (`POST /api/v1/jobs/{job_id}/ack`)

When a slot is granted, the broker sets `state = "granted"`, assigns a unique `lease_id`, sets `lease_expires_at = now + lease_ttl_s`, and emits `job.granted`.

The client acknowledges before starting work (or sends a heartbeat with `state: "running"`):

```json
{
  "client_id": "eche",
  "lease_id": "lease_8f2a1c90",
  "vram_used_bytes": 18253611008
}
```

Response (`200 OK`): updated `JobRecord` with `state: "running"`, `started_at`, and refreshed `lease_expires_at`.

### 5.2 Heartbeat (`POST /api/v1/jobs/{job_id}/heartbeat`)

Clients send heartbeats every `heartbeat_interval_s` (default `10s`) while holding a slot:

```json
{
  "client_id": "eche",
  "lease_id": "lease_8f2a1c90",
  "state": "running",
  "progress_pct": 45.0,
  "eta_remaining_s": 12.0,
  "vram_used_bytes": 18253611008
}
```

Response (`200 OK`): `{"job_id": "...", "lease_id": "...", "lease_expires_at": 1798146045.0, "state": "running"}`.
If the lease already expired: `410 Gone` with `error: "lease-expired"`.
If `lease_id` does not match: `409 Conflict` with `error: "lease-mismatch"`.

### 5.3 Release (`POST /api/v1/jobs/{job_id}/release`)

Called as soon as work finishes (or fails):

```json
{
  "client_id": "eche",
  "lease_id": "lease_8f2a1c90",
  "outcome": "completed",
  "error_code": null,
  "detail": "",
  "duration_s": 18.4
}
```

- `outcome`: `"completed"` or `"failed"`.
- If `outcome == "failed"`, `error_code` should be a code from §10 (e.g. `"llama-load-failed"`).
- The broker immediately frees the slot, records duration stats for ETA estimation, emits `job.released` (or `job.failed`), and grants the next eligible queued job.

---

## 6. Event Delivery: Wait Timers, Queue Updates & Commands

### 6.1 Primary: Server-Sent Events (`GET /api/v1/events`)

Query parameters:
- `client_id` (optional): If set, filters job/command events to this client (UI clients omit `client_id` to receive global `queue.updated` and `resources.updated`).
- `topics` (optional comma-separated): subset of `jobs,commands,queue,resources` (default: all relevant to `client_id`).
- `since` (optional int) or `Last-Event-ID` header: replay missed events from the broker's in-memory ring buffer (last 500 events).

Wire format (standard SSE):

```text
id: 42
event: job.wait_timer
data: {"seq":42,"event":"job.wait_timer","ts":1798146010.0,"data":{"job_id":"job_01j9k8n9p3q1","client_id":"eche","model":"atomic_qwen4","resource":"gpu","position":1,"ahead_count":1,"wait_s":9.0,"eta_s":21.5,"holder_client_id":"waerhouse","channel_hint":{"platform":"discord","channel_id":"123456789012345678","thread_id":null,"message_id":"987654321098765432","label":"#general"},"message":"GPU is busy (position #1, ~22s remaining)."}}

```

### 6.2 Fallback: Long-Poll (`GET /api/v1/events/poll`)

Query parameters: `client_id`, `since` (default `0`), `timeout_s` (default `25`, max `60`), `topics`.
Returns `200 OK`:

```json
{
  "events": [ ... ],
  "last_seq": 42,
  "ts": 1798146010.0
}
```

### 6.3 Event Types

| Event | Audience | Payload Fields |
| :--- | :--- | :--- |
| `job.queued` | Owning client + UI | `job_id, client_id, model, resource, state, position, wait_s, eta_s, channel_hint` |
| `job.wait_timer` | Owning client | `job_id, client_id, model, resource, position, ahead_count, wait_s, eta_s, holder_client_id, channel_hint, message` |
| `job.granted` | Owning client + UI | `job_id, client_id, model, resource, lease_id, lease_expires_at, wait_s, channel_hint` |
| `job.started` | Owning client + UI | `job_id, client_id, model, resource, lease_id` |
| `job.released` | Owning client + UI | `job_id, client_id, model, resource, outcome, duration_s` |
| `job.failed` | Owning client + UI | `job_id, client_id, model, resource, error_code, detail, channel_hint` |
| `queue.updated` | UI + subscribers | Same payload as `GET /api/v1/queue` |
| `resources.updated` | UI + subscribers | Same payload as `GET /api/v1/resources` |
| `command.clear_idle_weights` | Target client | `command_id, target_client_id, requested_by, reason, needed_vram_bytes, min_residency_s, grace_s, deadline_at` |
| `command.ack` | Requester + UI | `command_id, client_id, status, freed_vram_bytes, unloaded_models, error_code, detail` |

Wait timers are emitted when a job enters the queue, whenever its `position` changes, and every `wait_timer_interval_s` (default `5.0` s) while queued.

---

## 7. Two-Way `clear-idle-weights` Command

### 7.1 Requesting an Idle Unload (`POST /api/v1/commands/clear-idle-weights`)

Used in **both directions**:
- **Waerhouse -> Client:** The broker (automatically when VRAM is needed for a queued GPU job, or manually from the UI) creates a command targeting `"eche"` or `"trade"` and pushes `command.clear_idle_weights` over `/api/v1/events`.
- **Client -> Waerhouse:** A client calls `POST /api/v1/commands/clear-idle-weights` with `target_client_id: "waerhouse"` (or `"all"`) to ask Waerhouse to unload its own idle llama-server / Ollama (`keep_alive: 0`) models.

Request:

```json
{
  "target_client_id": "eche",
  "requested_by": "waerhouse",
  "reason": "Queued GPU job job_01j9k8n9p3q1 needs 18.2 GB VRAM",
  "needed_vram_bytes": 18253611008,
  "min_residency_s": 45.0,
  "grace_s": 5.0,
  "timeout_s": 30.0
}
```

Response (`202 Accepted` for async client target; `200 OK` when targeting `waerhouse` synchronously):

```json
{
  "command_id": "cmd_01j9k8q4r2s8",
  "type": "clear_idle_weights",
  "target_client_id": "eche",
  "status": "pending",
  "deadline_at": 1798146040.0,
  "ts": 1798146010.0
}
```

### 7.2 Client Acknowledgement (`POST /api/v1/commands/{command_id}/ack`)

Target client executes the unload only if no inference/stream is currently in flight, honoring `min_residency_s` and `grace_s` (unless the waiting job has exceeded `fair_wait_s`), then replies:

```json
{
  "client_id": "eche",
  "status": "ok",
  "freed_vram_bytes": 21045339750,
  "unloaded_models": ["inkling-2-mini.gguf"],
  "error_code": null,
  "detail": "Unloaded idle llama-server."
}
```

Allowed `status` values:
- `"ok"`: Idle weights unloaded (or none were loaded).
- `"busy"`: Client has active in-flight work and cannot unload safely right now (may include `retry_after_s`).
- `"deferred"`: Model is still within `min_residency_s` / `grace_s` (includes `retry_after_s`).
- `"failed"`: Unload was attempted and failed; **must** set `error_code: "idle-unload-failed"` and a safe plain `detail`.

---

## 8. UI Resources & Queue Endpoints

These exact shapes are consumed by the Windows desktop Resources tab and the Android APK (`mobile_web/`).

### 8.1 `GET /api/v1/resources` (alias: `GET /v1/resources`)

```json
{
  "gpu": {
    "util_pct": 64.5,
    "vram_used_bytes": 19327352832,
    "vram_total_bytes": 25769803776,
    "name": "AMD Radeon RX 7900 XTX"
  },
  "cpu": {
    "util_pct": 22.4
  },
  "ram": {
    "used_bytes": 21474836480,
    "total_bytes": 68719476736
  },
  "ts": 1798146010.25
}
```

Notes:
- Numeric fields may be `null` only if a platform probe is temporarily unavailable; UI gauges should render `--` when `null`.
- `ts` is Unix epoch seconds (float).

### 8.2 `GET /api/v1/queue` (alias: `GET /v1/queue`)

```json
{
  "entries": [
    {
      "job_id": "job_01j9k8m8a1b2",
      "client_id": "waerhouse",
      "model": "qwen2.5-27b",
      "resource": "gpu",
      "state": "running",
      "position": 0,
      "wait_s": 0.0,
      "eta_s": 12.0,
      "enqueued_at": 1798145980.0
    },
    {
      "job_id": "job_01j9k8n9p3q1",
      "client_id": "eche",
      "model": "atomic_qwen4",
      "resource": "gpu",
      "state": "queued",
      "position": 1,
      "wait_s": 9.0,
      "eta_s": 21.5,
      "enqueued_at": 1798146001.0
    }
  ],
  "ts": 1798146010.25
}
```

- Active jobs (`state: "running"` or `"granted"`) have `position: 0`.
- Queued jobs (`state: "queued"`) are 1-indexed (`position: 1, 2, ...`) in scheduled order within their resource pool.

---

## 9. Compatibility & Migration from `waerhouse/gpu_share.py`

Waerhouse and Eche currently coordinate GPU turns via JSON files next to `gpu.lock` (`%LOCALAPPDATA%\EcheGpu` on Windows) implemented in `waerhouse/gpu_share.py` and Eche's `core/gpu_share.py`:

| Legacy `gpu_share.py` Concept | Protocol v1 Equivalent |
| :--- | :--- |
| `gpu.resident.<app>.json` (`models`, `busy`, `last_active`) | `POST /api/v1/clients/register` + `heartbeat` `resident_models` |
| `gpu.yield.<target>.<from>-<pid>.json` | `command.clear_idle_weights` + `POST /api/v1/commands/{id}/ack` |
| `WAERHOUSE_GPU_SHARE_MIN_RESIDENCY_S` (`45s`) | `min_residency_s: 45.0` on `clear_idle_weights` |
| `WAERHOUSE_GPU_SHARE_GRACE_S` (`5s`) | `grace_s: 5.0` on `clear_idle_weights` |
| `WAERHOUSE_GPU_SHARE_FAIR_WAIT_S` (`30s`) | Queue anti-starvation `fair_wait_s: 30.0` |
| `WAERHOUSE_GPU_SHARE_WAIT_S` (`180s`) | Job `max_wait_s` (default `600s`, configurable per job) |
| `WAERHOUSE_GPU_SHARE_RESERVE_GB` (`1.5 GB`) | Broker GPU VRAM reserve (`1.5 GiB`) |

### Coexistence & Migration Path

1. **Old Clients (No v1 Support):** Continue using `gpu_share.py` file handshakes unchanged. The Waerhouse broker remains compatible: when no v1 client is registered for a resident holder seen in `gpu.resident.<app>.json`, Waerhouse can still issue a legacy `gpu.yield` file and surface that holder in `GET /api/v1/resources` / `GET /api/v1/queue`.
2. **Upgraded Clients (Eche Phase 1 / Trade):** Register on `/api/v1/clients/register`, submit jobs via `POST /api/v1/jobs`, listen to `GET /api/v1/events`, and answer `command.clear_idle_weights`. While registered with the v1 broker, they do **not** need to write `gpu.yield` files. If the HTTP broker is unreachable (e.g., Waerhouse is stopped), Eche may fall back to its local queue / legacy `gpu_share.py` behavior.
3. **Deprecation:** Once Eche and Trade both run v1 reliably in production, `gpu_share.py` file polling can be retired behind `WAERHOUSE_GPU_SHARE=off`.

---

## 10. Error Code Enum (v1)

Every error code is a stable lowercase kebab-case string. **Note:** "GPU is busy" is **not** an error code; busy resources always enqueue work (§4).

| Error Code | HTTP | Retryable | Meaning | Recommended Client Action |
| :--- | :---: | :---: | :--- | :--- |
| `idle-unload-failed` | 503 | Yes | Target failed to unload idle model(s) on request. | Report to user/channel with plain message; retry after backoff or alert operator. |
| `model-too-big` | 422 | No | Model VRAM requirement exceeds total GPU VRAM budget even when empty. | Do not retry with same config; surface model name & size, suggest smaller model/context or partial offload. |
| `llama-does-not-fit` | 422 | No | Local model could not fit on GPU with current offload/context settings. | Do not blindly retry; lower context/layers or pick smaller model. |
| `llama-load-failed` | 502 | Yes | Local model server failed to start or become healthy. | Release slot with this code; retry once or surface failure to channel. |
| `no-room` | 503 | Yes | Free VRAM remained insufficient even after unload attempt. | Re-queue or wait for another job to finish; do not spin tightly. |
| `residency-unknown` | 503 | Yes | GPU residency telemetry could not be verified (fail-closed). | Do not force-swap; retry after short backoff. |
| `gpu-share-timeout` | 504 | Yes | Peer did not yield GPU within deadline. | Inform channel; retry or re-enqueue. |
| `gpu-lock-timeout` | 504 | Yes | Legacy file `gpu.lock` acquisition timed out. | Retry after backoff; prefer v1 broker. |
| `gpu-lock-path-changed` | 409 | No | Legacy `gpu.lock` path changed mid-request. | Abort current attempt and re-initialize lock/broker client. |
| `chat-server-elsewhere` | 409 | No | Another instance of the same client already holds the local chat server. | Do not start a second copy; notify user to stop the other instance. |
| `checker-model-mismatch` | 503 | No | Safety image checker model hash/size mismatch (fail-closed). | Block image output; instruct operator to refresh checker model. |
| `checker-unfit` | 503 | No | Safety image checker does not fit on GPU (fail-closed). | Block image output; free GPU memory before retrying. |
| `checker-partial-offload` | 503 | No | Safety image checker could not load fully onto GPU (fail-closed). | Block image output; free GPU memory before retrying. |
| `checker-health` | 503 | Yes | Safety image checker failed health readiness check (fail-closed). | Block image output; retry health check / restart checker. |
| `checker_unavailable` | 503 | Yes | Safety checker failed or could not run (distinct from a real content block; fail-closed). | Block/hold output and inform user the safety checker is unavailable rather than reporting a content block; retry after recovery. |
| `unauthorized` | 401 | No | Missing, revoked, or invalid Bearer token. | Re-pair device/client with Waerhouse. |
| `invalid-request` | 400 | No | Malformed JSON or schema validation error. | Fix request payload; do not retry unchanged. |
| `unknown-client` | 404 | Yes | `client_id` is not registered with the broker. | Call `POST /api/v1/clients/register` then retry. |
| `job-not-found` | 404 | No | `job_id` does not exist (or was pruned after terminal retention). | Stop polling/heartbeating this job. |
| `command-not-found` | 404 | No | `command_id` does not exist or already expired. | Ignore duplicate ack. |
| `invalid-state-transition` | 409 | No | Operation invalid for job's current state (e.g., acking a completed job). | Fetch `GET /api/v1/jobs/{id}` to reconcile state. |
| `lease-expired` | 410 | Yes | Job lease expired due to missed heartbeats; slot was reclaimed. | Abort local work if not started; re-submit via `POST /api/v1/jobs`. |
| `lease-mismatch` | 409 | No | Supplied `lease_id` does not match the active lease. | Reconcile via `GET /api/v1/jobs/{id}`. |
| `queue-timeout` | 504 | Yes | Job waited longer than its `max_wait_s` ceiling. | Notify channel that the wait timed out; user may re-try. |
| `queue-full` | 503 | Yes | Broker reached hard safety cap on queued jobs. | Back off and retry. |
| `client-disconnected` | 410 | Yes | Client unregistered or disconnected beyond grace period. | Re-register on reconnect and re-submit if still needed. |
| `broker-shutting-down` | 503 | Yes | Waerhouse is shutting down or restarting. | Pause submissions; reconnect when `/api/v1/health` returns `ok: true`. |
| `internal-error` | 500 | Yes | Unexpected broker error. | Log and retry with exponential backoff. |

---

## 11. Eche & Waerhouse Integration Notes (Phase 1)

1. **Replacing Legacy Eche Local Queue Limits:** Today Eche runs local jobs one at a time and errors after `240 s` in the queue, when its local queue hits `32`, and on `30–45 s` GPU/VRAM waits. Under protocol v1, all of these become broker-managed waits: the default is **waiting** (`max_wait_s: 0` = wait until granted, or a client-specified ceiling), with `queue-full` reserved only for the broker's hard safety cap (default `256` pending entries) and `queue-timeout` only if a caller explicitly sets a finite `max_wait_s`.
2. **Discord Channel Wait Notices:** Eche passes the originating Discord channel/thread/message identifiers (which travel with each signed post) inside `channel_hint`. The broker echoes `channel_hint` verbatim on `job.queued`, `job.wait_timer`, `job.granted`, and `job.failed` so Eche posts wait timers to the originating Discord channel.
3. **`clear_idle_weights` Mapping in Eche:** On the Eche client, receiving `command.clear_idle_weights` maps directly to `ServerManager.yield_idle`, returning `status: "ok" | "busy" | "deferred" | "failed"` via `POST /api/v1/commands/{command_id}/ack`.
4. **Bridge Reply Deadline (`waerhouse/providers/bridge.py:16` — `600 s`):** Long queued waits must not trip the 600 s bridge reply deadline. While a job is `queued`, the broker emits periodic `job.wait_timer` events (default every `5 s`), and while `running` the client sends `heartbeat` updates. Bridge callers must treat `job.wait_timer` / active lease heartbeats as liveness keepalives—starting (or extending) the 600 s execution deadline upon `job.granted` / `job.started` rather than counting queue wait time against the reply timeout.
5. **Collaboration / Delegation Runs:** Waerhouse's host previously marked older collaboration/delegation runs as `"superseded"`. Under Phase 1, concurrent collaboration/delegation runs are queued in the scheduler broker instead of being superseded or cancelled.
6. **Safety Checker Availability vs. Content Block:** `checker_unavailable` is a dedicated error code indicating the safety checker failed or could not execute (fail-closed), kept distinct from an actual content-policy block.
7. **Eche Pin Bump:** Waerhouse's `waerhouse/eche/pin.json` is currently pinned at `4e1d580` (7 commits behind Eche `main` `0a8ed26`). Phase 1 integration will bump `pin.json` to the Eche commit that implements protocol v1 once Team 2A lands (not bumped by the contract or broker PRs).
