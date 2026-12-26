"""Tests for Waerhouse Scheduler Protocol v1 broker, error enum, and HTTP/SSE routes."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from waerhouse.host.server import EventBus
from waerhouse.mobile.runtime import MobileRuntime
from waerhouse.scheduler_broker import SchedulerBroker
from waerhouse.scheduler_errors import (
    ERROR_META,
    BrokerError,
    SchedulerErrorCode,
    error_meta,
    parse_error_code,
)
from waerhouse.scheduler_resources import GIB
from waerhouse.store import Store


class FakeClock:
    def __init__(self, start: float = 1_798_146_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


# --- 1. Error code enum & schema parity ------------------------------------------------------------


def test_error_enum_matches_json_schema():
    schema_path = Path(__file__).resolve().parents[1] / "docs" / "scheduler_protocol_v1.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_codes = set(schema["$defs"]["ErrorCode"]["enum"])
    enum_codes = {c.value for c in SchedulerErrorCode}
    assert enum_codes == schema_codes
    for code in SchedulerErrorCode:
        meta = ERROR_META[code]
        assert 400 <= meta.http_status < 600
        assert isinstance(meta.retryable, bool)
        assert meta.plain_message

    assert SchedulerErrorCode.IDLE_UNLOAD_FAILED.value == "idle-unload-failed"
    assert SchedulerErrorCode.MODEL_TOO_BIG.value == "model-too-big"
    assert SchedulerErrorCode.CHECKER_UNAVAILABLE.value == "checker_unavailable"
    assert parse_error_code("checker_unavailable") is SchedulerErrorCode.CHECKER_UNAVAILABLE
    assert error_meta("model-too-big").http_status == 422
    assert error_meta("model-too-big").retryable is False


# --- 2. Queueing instead of cancelling & FIFO/priority/fairness ------------------------------------


def test_busy_gpu_queues_never_cancels_and_promotes_on_release():
    clock = FakeClock()
    broker = SchedulerBroker(clock=clock, gpu_slots=1, auto_clear_idle=False)
    broker.register_client(client_id="eche", kind="eche")
    broker.register_client(client_id="trade", kind="trade")

    j1, s1 = broker.submit_job(client_id="eche", resource="gpu", model="atomic_qwen4")
    assert s1 == 201
    assert j1["state"] == "granted"
    assert j1["lease_id"] is not None
    assert j1["position"] == 0

    hint = {"platform": "discord", "channel_id": "111222", "label": "#general"}
    j2, s2 = broker.submit_job(
        client_id="trade", resource="gpu", model="qwen-7b", channel_hint=hint
    )
    assert s2 == 202
    assert j2["state"] == "queued"
    assert j2["position"] == 1
    assert j2["channel_hint"] == hint
    assert j2["error_code"] is None

    # Ack & release j1 -> j2 automatically promoted to granted
    broker.ack_job(j1["job_id"], client_id="eche", lease_id=j1["lease_id"])
    clock.advance(8.0)
    broker.release_job(j1["job_id"], client_id="eche", lease_id=j1["lease_id"], outcome="completed")

    j2_now = broker.get_job(j2["job_id"])
    assert j2_now["state"] == "granted"
    assert j2_now["lease_id"] is not None
    assert j2_now["position"] == 0


def test_priority_fifo_and_fairness_anti_starvation():
    clock = FakeClock()
    broker = SchedulerBroker(clock=clock, gpu_slots=1, fair_wait_s=30.0, auto_clear_idle=False)
    broker.register_client(client_id="eche", kind="eche")
    broker.register_client(client_id="trade", kind="trade")

    # Occupy the single GPU slot
    holder, _ = broker.submit_job(client_id="eche", resource="gpu", model="holder")
    broker.ack_job(holder["job_id"], client_id="eche", lease_id=holder["lease_id"])

    # Enqueue low-prio first, then two normal-prio, then high-prio
    low, _ = broker.submit_job(client_id="trade", resource="gpu", model="low", priority=0)
    clock.advance(1.0)
    norm_a, _ = broker.submit_job(client_id="eche", resource="gpu", model="norm_a", priority=1)
    norm_b, _ = broker.submit_job(client_id="eche", resource="gpu", model="norm_b", priority=1)
    high, _ = broker.submit_job(client_id="eche", resource="gpu", model="high", priority=3)

    snap = broker.queue_snapshot()
    queued_models = [e["model"] for e in snap["entries"] if e["state"] == "queued"]
    assert queued_models == ["high", "norm_a", "norm_b", "low"]

    # Advance 125s (keeping holder alive via heartbeat) so 'low' ages +4 priority -> beats 'high' (prio 3)
    for _ in range(5):
        clock.advance(25.0)
        broker.heartbeat_job(holder["job_id"], client_id="eche", lease_id=holder["lease_id"])

    broker.release_job(holder["job_id"], client_id="eche", lease_id=holder["lease_id"], outcome="completed")
    # 'low' waited 126s (+4 boost -> eff 4), 'high' waited 125s (+4 -> eff 7), so high still wins here.
    # Now submit a brand-new high-priority job (priority 3, wait 0 -> eff 3) while 'low' has eff 4!
    fresh_high, _ = broker.submit_job(client_id="eche", resource="gpu", model="fresh_high", priority=3)
    high_now = broker.get_job(high["job_id"])
    assert high_now["state"] == "granted"
    broker.release_job(high["job_id"], client_id="eche", lease_id=high_now["lease_id"], outcome="completed")

    # 'norm_a' (prio 1 + 4 = 5) goes next, then 'norm_b' (5), then 'low' (0 + 4 = 4) BEFORE 'fresh_high' (3)!
    na = broker.get_job(norm_a["job_id"])
    assert na["state"] == "granted"
    broker.release_job(na["job_id"], client_id="eche", lease_id=na["lease_id"])
    nb = broker.get_job(norm_b["job_id"])
    assert nb["state"] == "granted"
    broker.release_job(nb["job_id"], client_id="eche", lease_id=nb["lease_id"])

    low_now = broker.get_job(low["job_id"])
    fresh_now = broker.get_job(fresh_high["job_id"])
    assert low_now["state"] == "granted"
    assert fresh_now["state"] == "queued"


# --- 3. Timeouts, lease expiry, and wait-timer events ----------------------------------------------


def test_lease_expiry_reclaims_slot_and_promotes_next():
    clock = FakeClock()
    broker = SchedulerBroker(clock=clock, gpu_slots=1, lease_ttl_s=30.0, auto_clear_idle=False)
    broker.register_client(client_id="eche", kind="eche")

    j1, _ = broker.submit_job(client_id="eche", resource="gpu", model="m1")
    j2, _ = broker.submit_job(client_id="eche", resource="gpu", model="m2")
    assert j2["state"] == "queued"

    # Miss heartbeats past lease_ttl_s
    clock.advance(31.0)
    res = broker.tick()
    assert res["expired_leases"] == 1

    j1_after = broker.get_job(j1["job_id"])
    j2_after = broker.get_job(j2["job_id"])
    assert j1_after["state"] == "expired"
    assert j1_after["error_code"] == "lease-expired"
    assert j2_after["state"] == "granted"

    # Late heartbeat on expired job raises LEASE_EXPIRED
    with pytest.raises(BrokerError) as exc_info:
        broker.heartbeat_job(j1["job_id"], client_id="eche", lease_id=j1["lease_id"])
    assert exc_info.value.code is SchedulerErrorCode.LEASE_EXPIRED
    assert exc_info.value.http_status == 410


def test_queue_timeout_and_wait_timer_events():
    clock = FakeClock()
    broker = SchedulerBroker(
        clock=clock,
        gpu_slots=1,
        lease_ttl_s=60.0,
        wait_timer_interval_s=5.0,
        auto_clear_idle=False,
    )
    broker.register_client(client_id="eche", kind="eche")

    j1, _ = broker.submit_job(client_id="eche", resource="gpu", model="m1")
    hint = {"platform": "discord", "channel_id": "999", "thread_id": "888"}
    j2, _ = broker.submit_job(
        client_id="eche", resource="gpu", model="m2", max_wait_s=12.0, channel_hint=hint
    )

    # Initial wait timer emitted on enqueue
    wt_events = [e for e in broker.events_since(0) if e["event"] == "job.wait_timer"]
    assert len(wt_events) == 1
    assert wt_events[0]["data"]["channel_hint"] == hint
    assert wt_events[0]["data"]["position"] == 1

    # Advance 6s -> another wait timer
    clock.advance(6.0)
    broker.tick()
    wt_events = [e for e in broker.events_since(0) if e["event"] == "job.wait_timer"]
    assert len(wt_events) == 2
    assert wt_events[1]["data"]["wait_s"] == 6.0

    # Advance past max_wait_s (12s) -> queue-timeout
    clock.advance(7.0)
    tick_res = broker.tick()
    assert tick_res["expired_waits"] == 1
    j2_after = broker.get_job(j2["job_id"])
    assert j2_after["state"] == "expired"
    assert j2_after["error_code"] == "queue-timeout"


def test_model_too_big_and_partial_offload_and_idempotency():
    clock = FakeClock()
    broker = SchedulerBroker(
        clock=clock,
        gpu_vram_total_bytes=24 * GIB,
        gpu_vram_reserve_bytes=2 * GIB,
        max_queue_size=2,
        auto_clear_idle=False,
    )
    broker.register_client(client_id="eche", kind="eche")

    # 30 GB > 22 GB usable budget -> model-too-big
    with pytest.raises(BrokerError) as exc_info:
        broker.submit_job(
            client_id="eche",
            resource="gpu",
            model="atomic_qwen4",
            estimated_vram_bytes=30 * GIB,
        )
    assert exc_info.value.code is SchedulerErrorCode.MODEL_TOO_BIG
    assert exc_info.value.http_status == 422

    # Same model with allow_partial_offload=True is accepted
    j1, s1 = broker.submit_job(
        client_id="eche",
        resource="gpu",
        model="atomic_qwen4",
        estimated_vram_bytes=30 * GIB,
        allow_partial_offload=True,
        idempotency_key="req-1",
    )
    assert s1 == 201
    # Duplicate idempotency_key returns same job
    j1_dup, s1_dup = broker.submit_job(
        client_id="eche",
        resource="gpu",
        model="atomic_qwen4",
        estimated_vram_bytes=30 * GIB,
        allow_partial_offload=True,
        idempotency_key="req-1",
    )
    assert j1_dup["job_id"] == j1["job_id"]
    assert s1_dup == 201

    # Hard queue cap (2 pending)
    broker.submit_job(client_id="eche", resource="gpu", model="q1")
    broker.submit_job(client_id="eche", resource="gpu", model="q2")
    with pytest.raises(BrokerError) as cap_exc:
        broker.submit_job(client_id="eche", resource="gpu", model="q3")
    assert cap_exc.value.code is SchedulerErrorCode.QUEUE_FULL


# --- 4. Two-way clear-idle-weights -----------------------------------------------------------------


def test_clear_idle_weights_outbound_and_inbound_and_auto():
    clock = FakeClock()
    unload_calls: list[tuple] = []

    def fake_local_unload(needed: int, min_res: float, grace: float) -> dict:
        unload_calls.append((needed, min_res, grace))
        return {
            "status": "ok",
            "freed_vram_bytes": 16 * GIB,
            "unloaded_models": ["qwen2.5-27b"],
            "error_code": None,
            "detail": "Unloaded Waerhouse idle model.",
        }

    broker = SchedulerBroker(
        clock=clock,
        gpu_slots=1,
        auto_clear_idle=True,
        local_unload_fn=fake_local_unload,
    )
    broker.register_client(
        client_id="eche",
        kind="eche",
        capabilities=["gpu", "clear-idle-weights"],
        resident_models=[{"model": "inkling-2-mini.gguf", "vram_bytes": 19 * GIB, "busy": False}],
    )
    broker.register_client(client_id="trade", kind="trade", capabilities=["gpu"])

    # Inbound: trade asks Waerhouse to clear its own idle weights
    in_res, in_status = broker.request_clear_idle_weights(
        target_client_id="waerhouse",
        requested_by="trade",
        needed_vram_bytes=12 * GIB,
    )
    assert in_status == 200
    assert in_res["status"] == "ok"
    assert in_res["freed_vram_bytes"] == 16 * GIB
    assert len(unload_calls) == 1

    # Outbound: Waerhouse asks Eche to clear idle weights, Eche acks ok
    out_cmd, out_status = broker.request_clear_idle_weights(
        target_client_id="eche",
        requested_by="waerhouse",
        reason="Need VRAM",
        needed_vram_bytes=18 * GIB,
    )
    assert out_status == 202
    assert out_cmd["status"] == "pending"

    cmd_events = [e for e in broker.events_since(0, client_id="eche") if e["event"] == "command.clear_idle_weights"]
    assert len(cmd_events) == 1
    assert cmd_events[0]["data"]["command_id"] == out_cmd["command_id"]

    ack = broker.ack_command(
        out_cmd["command_id"],
        client_id="eche",
        status="ok",
        freed_vram_bytes=19 * GIB,
        unloaded_models=["inkling-2-mini.gguf"],
    )
    assert ack["status"] == "ok"
    assert ack["freed_vram_bytes"] == 19 * GIB
    # Resident model removed from Eche's client record
    eche_client = next(c for c in broker.list_clients() if c["client_id"] == "eche")
    assert eche_client["resident_models"] == []

    # Failed ack defaults to idle-unload-failed
    out_cmd2, _ = broker.request_clear_idle_weights(target_client_id="eche", requested_by="waerhouse")
    ack_fail = broker.ack_command(
        out_cmd2["command_id"],
        client_id="eche",
        status="failed",
        detail="Ollama refused keep_alive 0",
    )
    assert ack_fail["status"] == "failed"
    assert ack_fail["error_code"] == "idle-unload-failed"


# --- 5. HTTP, Auth, UI shapes, SSE & Long-Poll via MobileRuntime -----------------------------------


class _FakeHost:
    def __init__(self, home: Path):
        self.store = Store(home)
        self.bus = EventBus()
        self.engine = SimpleNamespace(reply_listener=None)


def test_http_routes_auth_ui_shapes_and_sse(tmp_path: Path):
    host = _FakeHost(tmp_path)
    clock = FakeClock()

    def fake_probe() -> dict:
        return {
            "gpu": {
                "util_pct": 52.0,
                "vram_used_bytes": 16 * GIB,
                "vram_total_bytes": 24 * GIB,
                "name": "AMD Radeon RX 7900 XTX",
            },
            "cpu": {"util_pct": 18.5},
            "ram": {"used_bytes": 20 * GIB, "total_bytes": 64 * GIB},
            "ts": clock(),
        }

    broker = SchedulerBroker(clock=clock, gpu_slots=1, resource_probe_fn=fake_probe, auto_clear_idle=False)
    port = _free_port()
    rt = MobileRuntime(host, detect=lambda: ["127.0.0.1"], broker=broker)
    snap = rt.apply({"mobile_enabled": True, "mobile_port": port, "mobile_allow_loopback": True})
    assert snap["running"] is True
    code = snap["code"]
    base = f"http://127.0.0.1:{port}"

    async def scenario():
        async with aiohttp.ClientSession() as sess:
            # Unauthenticated request rejected on both /api/v1/resources and /v1/resources
            async with sess.get(f"{base}/api/v1/resources") as r:
                assert r.status == 401
            async with sess.get(f"{base}/v1/resources") as r:
                assert r.status == 401

            # Pair to get bearer token
            async with sess.post(f"{base}/api/v1/pair", json={"code": code, "device_name": "test-client"}) as r:
                assert r.status == 200
                token = (await r.json())["token"]
            hdrs = {"Authorization": f"Bearer {token}"}

            # GET /api/v1/resources and /v1/resources match exact UI shape
            for path in ("/api/v1/resources", "/v1/resources"):
                async with sess.get(f"{base}{path}", headers=hdrs) as r:
                    assert r.status == 200
                    data = await r.json()
                    assert set(data.keys()) == {"gpu", "cpu", "ram", "ts"}
                    assert set(data["gpu"].keys()) == {"util_pct", "vram_used_bytes", "vram_total_bytes", "name"}
                    assert set(data["cpu"].keys()) == {"util_pct"}
                    assert set(data["ram"].keys()) == {"used_bytes", "total_bytes"}

            # Register eche & trade
            async with sess.post(
                f"{base}/api/v1/clients/register",
                headers=hdrs,
                json={"client_id": "eche", "kind": "eche", "capabilities": ["gpu", "clear-idle-weights"]},
            ) as r:
                assert r.status == 200
            async with sess.post(
                f"{base}/v1/clients/register",
                headers=hdrs,
                json={"client_id": "trade", "kind": "trade", "capabilities": ["gpu"]},
            ) as r:
                assert r.status == 200

            # Submit first GPU job -> 201 granted
            async with sess.post(
                f"{base}/api/v1/jobs",
                headers=hdrs,
                json={"client_id": "eche", "resource": "gpu", "model": "atomic_qwen4"},
            ) as r:
                assert r.status == 201
                j1 = await r.json()
                assert j1["state"] == "granted"

            # Submit second GPU job -> 202 queued (never cancelled!)
            async with sess.post(
                f"{base}/v1/jobs",
                headers=hdrs,
                json={
                    "client_id": "trade",
                    "resource": "gpu",
                    "model": "qwen-7b",
                    "channel_hint": {"platform": "trade", "channel_id": "status"},
                },
            ) as r:
                assert r.status == 202
                j2 = await r.json()
                assert j2["state"] == "queued"
                assert j2["position"] == 1

            # GET /api/v1/queue and /v1/queue match exact UI shape
            for path in ("/api/v1/queue", "/v1/queue"):
                async with sess.get(f"{base}{path}", headers=hdrs) as r:
                    assert r.status == 200
                    qdata = await r.json()
                    assert set(qdata.keys()) == {"entries", "ts"}
                    assert len(qdata["entries"]) == 2
                    for entry in qdata["entries"]:
                        assert set(entry.keys()) == {
                            "job_id", "client_id", "model", "resource", "state",
                            "position", "wait_s", "eta_s", "enqueued_at",
                        }

            # Long-poll catches the queued & wait_timer events for trade
            async with sess.get(
                f"{base}/api/v1/events/poll?client_id=trade&since=1&timeout_s=1",
                headers=hdrs,
            ) as r:
                assert r.status == 200
                polled = await r.json()
                ev_types = [e["event"] for e in polled["events"]]
                assert "job.queued" in ev_types
                assert "job.wait_timer" in ev_types

            # Ack, heartbeat, release j1 -> j2 promoted and visible over SSE (?token= auth)
            async with sess.post(
                f"{base}/api/v1/jobs/{j1['job_id']}/ack",
                headers=hdrs,
                json={"client_id": "eche", "lease_id": j1["lease_id"]},
            ) as r:
                assert r.status == 200
                assert (await r.json())["state"] == "running"

            async with sess.post(
                f"{base}/api/v1/jobs/{j1['job_id']}/release",
                headers=hdrs,
                json={"client_id": "eche", "lease_id": j1["lease_id"], "outcome": "completed"},
            ) as r:
                assert r.status == 200

            async with sess.get(f"{base}/api/v1/events?client_id=trade&since=1&token={token}") as r:
                assert r.status == 200
                assert "text/event-stream" in r.headers.get("Content-Type", "")
                found_granted = False
                for _ in range(30):
                    line = (await asyncio.wait_for(r.content.readline(), timeout=2.0)).decode("utf-8")
                    if "event: job.granted" in line:
                        found_granted = True
                        break
                assert found_granted is True

            # Two-way clear-idle-weights over HTTP
            async with sess.post(
                f"{base}/api/v1/commands/clear-idle-weights",
                headers=hdrs,
                json={"target_client_id": "eche", "requested_by": "waerhouse", "reason": "test"},
            ) as r:
                assert r.status == 202
                cmd = await r.json()

            async with sess.post(
                f"{base}/api/v1/commands/{cmd['command_id']}/ack",
                headers=hdrs,
                json={"client_id": "eche", "status": "ok", "freed_vram_bytes": 10 * GIB},
            ) as r:
                assert r.status == 200
                acked = await r.json()
                assert acked["status"] == "ok"

    try:
        asyncio.run(scenario())
    finally:
        rt.stop()
