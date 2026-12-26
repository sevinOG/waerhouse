# Scheduling client (Phase 1)

Reusable client for the two-way GPU/CPU scheduler. The Windows Trade exe
imports the Python package. An Android APK or WebView loads
`js/schedule_client.mjs`.

This library is read-only for trading. It does not take trading API keys and
it has no buy, sell, or order calls. Tests talk only to an in-process fake
broker on `127.0.0.1` or to signed files in a temp folder. Nothing here talks
to a live Waerhouse PC.

## Contract used

The published contract is `docs/SCHEDULER_PROTOCOL.md` and
`docs/scheduler_protocol_v1.json` on branch `wh-sched-contract` at
`3a3eed5` (draft PR #24). A reference broker is on `wh-sched-broker` at
`5c2076d` (PR #25). This library follows that contract, not the earlier
sketch. Differences:

| Sketch | Contract v1 (this library) |
| :--- | :--- |
| Messages `{v, type, sig}` over an undecided transport | HTTP/1.1 + SSE on the existing aiohttp runtime (port 7488). Short `/v1/...` aliases match `/api/v1/...`. |
| HMAC `sig` on every message | `Authorization: Bearer <pairing token>`. Tokens never go on the URL in this client. |
| `schedule {kind, origin, priority, client_req_id}` | `POST /api/v1/jobs` with `resource` (`gpu`/`cpu`), `channel_hint`, `idempotency_key`, `estimated_vram_bytes`. |
| Events `queued`, `started`, `done`, `error` | Wire events `job.queued`, `job.wait_timer`, `job.granted`, `job.started`, `job.released`, `job.failed`. `Job.events()` still yields the sketch names. |
| `cancel {job_id}` | `POST /api/v1/jobs/{job_id}/cancel`. Still sent only on explicit user Stop. |
| `clear_idle_weights {reason, deadline_s}` and ack `{unloaded, freed_mb}` | `command.clear_idle_weights` plus `POST /api/v1/commands/{id}/ack` with `status` and `freed_vram_bytes`. The handler may still return the sketch ack; the client maps it. |
| Error codes `queue_full`, `gpu_busy`, `no_vram`, `checker_unavailable`, ... | Mostly kebab-case (`queue-full`, `no-room`, `queue-timeout`). `checker_unavailable` keeps the underscore. Busy is not an error: work is queued. Sketch `safety_blocked` and `bad_signature` are not v1 codes. |
| No register / lease / heartbeat | Clients register, ack a grant, heartbeat while holding a slot, then release. |

The sketch asked for a pluggable transport and signed messages. HTTP+SSE is
the default. `FileHmacTransport` signs JSON files with HMAC-SHA256 and applies
the same freshness/replay window as `bridge/posts.py` (120 s past, 30 s
future). Swap the transport without changing `SchedulerClient`.

The bridge reply deadline in `providers/bridge.py` is 600 s. Queue waits and
SSE reads are not cut to that deadline. A granted or running job is kept
alive with heartbeats (`heartbeat_interval_s` from register, default 10 s;
lease TTL default 30 s).

## High-level API

```python
from waerhouse.schedule_client import SchedulerClient, run_when_started

client = SchedulerClient("http://127.0.0.1:7488", pairing_token, client_id="trade")
await client.start()
client.on_wait(print)
client.on_clear_idle_weights(lambda cmd: {"unloaded": True, "freed_mb": 0})
job = await client.schedule("chat", {"discord_channel_id": "123"}, priority=0)
async for event in job.events():
    ...  # queued | started | done | error
await run_when_started(job, do_work)
await client.close()
```

`run_when_started` never sends cancel. A local wait timeout leaves the job
queued.

## Sketch vs contract (for the Eche client)

The Eche teammate built against the provisional sketch. Every difference:

1. Transport is decided: HTTP/1.1 + SSE on port 7488, not HMAC bridge files.
2. Auth is `Authorization: Bearer <pairing token>`, not a per-message `sig`.
3. There is no `{v:1, type:'schedule'|...}` envelope. Calls are REST routes under `/api/v1/...` with `/v1/...` aliases.
4. Clients must `POST /api/v1/clients/register` before submitting jobs.
5. Sketch `schedule {kind, origin, priority, client_req_id, est_vram_mb}` maps to `POST /api/v1/jobs` with `resource` (`gpu`/`cpu`), `channel_hint`, `idempotency_key`, `estimated_vram_bytes`, `priority` in `-10..10`.
6. Sketch `kind` values `chat|asset|media|summary` are not protocol fields. This client maps chat/media to `gpu` and asset/summary to `cpu`.
7. Sketch `origin.discord_*` / `room_id` maps to `channel_hint`.
8. Busy GPU/CPU queues the job (`202`) and never returns `gpu_busy`.
9. Wire events are `job.queued`, `job.wait_timer`, `job.granted`, `job.started`, `job.released`, `job.failed`, plus queue/resources/command events. `Job.events()` still yields sketch names `queued|started|done|error`.
10. A grant must be acked (`POST .../ack`) before the slot is `running`. The sketch had no ack.
11. Running jobs must heartbeat (default every 10 s; lease TTL 30 s). The sketch had no lease.
12. Completion is `POST .../release`, not a server-side `done` with `result_ref`.
13. Cancel is `POST .../cancel`, still only on explicit user Stop. Sketch cancel was a signed message.
14. Wait timers are first-class `job.wait_timer` events (default every 5 s) and re-sends of queue position. Sketch only re-sent `queued`.
15. `clear_idle_weights` is a command with `command_id`, `deadline_at`, `min_residency_s`, `grace_s`. Ack uses `status` (`ok|busy|deferred|failed`) and `freed_vram_bytes`, not `{unloaded, freed_mb}`.
16. Error codes are the v1 enum. Sketch snake_case names map as: `queue_full`→`queue-full`, `queue_wait_timeout`→`queue-timeout`, `no_vram`→`no-room`, `llama_server_down`→`llama-load-failed`, `model_mismatch`→`checker-model-mismatch`, `timeout`→`queue-timeout`, `cancelled_by_user`→ cancel route. `gpu_busy` is not an error. `safety_blocked` and `bad_signature` are not in v1. `checker_unavailable` exists in v1 with an underscore.
17. Default queue wait is indefinite (`max_wait_s: 0`) unless the caller sets a ceiling. Sketch implied a wait timeout error.
18. SSE may authenticate with `?token=` for EventSource; this client uses the header only.
19. Queue wait time must not count against the 600 s bridge reply deadline; heartbeats and `job.wait_timer` are the keepalives. The execution deadline starts at grant/start.

This PR targets `main`, which does not yet contain the contract docs. Tests validate against a fixture copy of `scheduler_protocol_v1.json` from `3a3eed5`. The reference-broker test runs only when `WAERHOUSE_SCHED_BROKER_ROOT` points at a `wh-sched-broker` checkout.

`PROTOCOL_ID` is `scheduler-v1`.

## Tests

```bash
python -m pytest -q tests/test_schedule_client.py
# optional, against the reference broker checkout:
WAERHOUSE_SCHED_BROKER_ROOT=/path/to/wh-sched-broker python -m pytest -q tests/test_schedule_client.py::test_reference_broker_if_available
```
