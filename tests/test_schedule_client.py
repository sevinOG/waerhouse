"""Scheduling client against an in-process fake broker. No live Waerhouse host."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path

import pytest

from tests.schedule_fake_files import FakeFileBroker
from tests.schedule_fake_server import FakeSchedulerServer
from waerhouse.schedule_client import AuthError, ScheduleError, SchedulerClient, WaitTimeout, run_when_started
from waerhouse.schedule_client.backoff import reconnect_delay_s
from waerhouse.schedule_client.file_transport import FileHmacTransport
from waerhouse.schedule_client.logutil import redact
from tests.scheduler_schema import load_schema, validate_def
from waerhouse.schedule_client.protocol import ERROR_CODES, origin_to_channel_hint
from waerhouse.schedule_client.signing import stamp, verify

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "pairing-token-do-not-log"
KEY = "file-hmac-key-do-not-log"
LIB = ROOT / "waerhouse" / "schedule_client"


@pytest.fixture
def server():
    fake = FakeSchedulerServer(TOKEN)
    fake.start()
    try:
        yield fake
    finally:
        fake.stop()


def _client(server, **kwargs):
    logs = []

    def log(level, message, **fields):
        logs.append((level, message, fields))

    client = SchedulerClient(server.url, TOKEN, client_id="trade", log=log, **kwargs)
    client._test_logs = logs
    return client


async def _collect(job, timeout=3.0):
    events = []

    async def run():
        async for event in job.events():
            events.append(event)

    await asyncio.wait_for(run(), timeout=timeout)
    return events


def test_schedule_queued_started_done(server):
    async def go():
        client = _client(server)
        waits = []
        client.on_wait(waits.append)
        await client.start()
        try:
            job = await client.schedule(
                "chat",
                {"discord_channel_id": "123", "discord_message_id": "456"},
                1,
                client_req_id="req-1",
                est_vram_mb=512,
            )
            result = await run_when_started(job, lambda: {"ok": True})
            assert result == {"ok": True}
            assert job.job_id
            assert server.acks >= 1
            assert server.releases >= 1
            assert server.cancels == 0
        finally:
            await client.close()

    asyncio.run(go())


def test_queued_then_started_when_busy():
    fake = FakeSchedulerServer(TOKEN, grant_immediately=False, start_delay_s=0.25)
    fake.start()

    async def go():
        waits = []
        client = _client(fake)
        client.on_wait(waits.append)
        await client.start()
        try:
            job = await client.schedule("media", {"room_id": "room-1"}, 0)
            events = []

            async def reader():
                async for event in job.events():
                    events.append(event)
                    if event["type"] == "started":
                        await job.release()
                        break

            await asyncio.wait_for(reader(), timeout=3)
            kinds = [e["type"] for e in events]
            assert "queued" in kinds
            assert "started" in kinds
            assert waits and waits[0]["type"] == "queued"
            assert fake.cancels == 0
        finally:
            await client.close()

    try:
        asyncio.run(go())
    finally:
        fake.stop()


def test_wait_timer_does_not_cancel():
    fake = FakeSchedulerServer(TOKEN, grant_immediately=False, start_delay_s=0.4)
    fake.start()

    async def go():
        client = _client(fake)
        await client.start()
        try:
            job = await client.schedule("summary", {"room_id": "r"}, 0)
            with pytest.raises(WaitTimeout):
                await job.wait_started(timeout=0.05)
            await job.wait_started(timeout=2)
            await job.release()
            assert fake.cancels == 0
        finally:
            await client.close()

    try:
        asyncio.run(go())
    finally:
        fake.stop()


def test_cancel_only_on_user_stop(server):
    async def go():
        client = _client(server)
        await client.start()
        try:
            job = await client.schedule("chat", {}, 0)
            with pytest.raises(ScheduleError) as caught:
                await job.cancel(user_stop=False)
            assert caught.value.code == "invalid-request"
            assert server.cancels == 0
            await job.cancel(user_stop=True)
            assert server.cancels == 1
        finally:
            await client.close()

    asyncio.run(go())


def test_error_code_is_typed():
    fake = FakeSchedulerServer(TOKEN, fail_code="queue-full")
    fake.start()

    async def go():
        client = SchedulerClient(fake.url, TOKEN, auto_reconnect=False)
        await client.start()
        try:
            with pytest.raises(ScheduleError) as caught:
                await client.schedule("chat", {}, 0)
            assert caught.value.code == "queue-full"
            assert caught.value.retryable is True
        finally:
            await client.close()

    try:
        asyncio.run(go())
    finally:
        fake.stop()


def test_bad_token_is_auth_error(server):
    async def go():
        client = SchedulerClient(server.url, "wrong-token", auto_reconnect=False)
        with pytest.raises(AuthError):
            await client.start()
        await client.close()

    asyncio.run(go())


def test_heartbeat_while_running(server):
    async def go():
        client = _client(server)
        await client.start()
        try:
            job = await client.schedule("chat", {}, 0)
            await job.wait_started(timeout=2)
            deadline = time.time() + 2
            while time.time() < deadline and server.heartbeats < 1:
                await asyncio.sleep(0.05)
            assert server.heartbeats >= 1
            await job.release()
        finally:
            await client.close()

    asyncio.run(go())


def test_clear_idle_weights_handler():
    fake = FakeSchedulerServer(TOKEN, emit_clear_on_register=True)
    fake.start()

    async def go():
        seen = []

        def handler(command):
            seen.append(command)
            return {"unloaded": True, "freed_mb": 2, "reason": "idle"}

        client = _client(fake)
        client.on_clear_idle_weights(handler)
        await client.start()
        try:
            deadline = time.time() + 2
            while time.time() < deadline and not fake.command_acks:
                await asyncio.sleep(0.05)
            assert seen
            assert fake.command_acks
            ack = fake.command_acks[0]
            assert ack["status"] == "ok"
            assert ack["freed_vram_bytes"] == 2 * 1024 * 1024
        finally:
            await client.close()

    try:
        asyncio.run(go())
    finally:
        fake.stop()


def test_sse_reconnect_after_drop():
    fake = FakeSchedulerServer(TOKEN, drop_sse_once=True, grant_immediately=False, start_delay_s=0.35)
    fake.start()

    async def go():
        client = SchedulerClient(fake.url, TOKEN, auto_reconnect=True)
        await client.start()
        try:
            job = await client.schedule("chat", {}, 0)
            await job.wait_started(timeout=4)
            await job.release()
            assert fake.sse_count >= 2
        finally:
            await client.close()

    try:
        asyncio.run(go())
    finally:
        fake.stop()


def test_file_hmac_transport(tmp_path):
    broker = FakeFileBroker(tmp_path, KEY)
    broker.start()

    async def go():
        transport = FileHmacTransport(tmp_path, KEY, timeout_s=5)
        client = SchedulerClient(transport=transport, client_id="trade")
        await client.start()
        try:
            job = await client.schedule("asset", {"room_id": "r"}, 0)
            result = await run_when_started(job, lambda: "done")
            assert result == "done"
            assert broker.cancels == 0
        finally:
            await client.close()

    try:
        asyncio.run(go())
    finally:
        broker.stop()


def test_signed_file_rejects_replay_and_bad_sig():
    guard_msg = stamp({"hello": "world"}, KEY)
    assert verify(guard_msg, KEY) == ""
    bad = dict(guard_msg)
    bad["sig"] = "00" * 32
    assert verify(bad, KEY) == "bad signature"
    from waerhouse.schedule_client.signing import ReplayGuard

    guard = ReplayGuard()
    assert verify(guard_msg, KEY, guard) == ""
    assert verify(guard_msg, KEY, guard) == "replay"


def test_backoff_grows_and_caps():
    assert reconnect_delay_s(1, jitter=False) == 1.0
    assert reconnect_delay_s(2, jitter=False) == 2.0
    delayed = reconnect_delay_s(1, jitter=True)
    assert 1.0 <= delayed <= 1.3


def test_logs_redact_token_and_signature(server):
    async def go():
        client = _client(server)
        await client.start()
        try:
            job = await client.schedule("chat", {}, 0)
            await run_when_started(job, lambda: None)
        finally:
            await client.close()
        blob = json.dumps(client._test_logs)
        assert TOKEN not in blob
        assert "pairing-token" not in blob

    asyncio.run(go())
    sample = redact(f'Authorization: Bearer {TOKEN} token={TOKEN} sig={"ab" * 32}')
    assert TOKEN not in sample
    assert "ab" * 32 not in sample
    assert "[redacted]" in sample


def test_origin_maps_to_channel_hint():
    hint = origin_to_channel_hint({"discord_channel_id": "1", "discord_message_id": "2"})
    assert hint["platform"] == "discord"
    assert hint["channel_id"] == "1"
    room = origin_to_channel_hint({"room_id": "main"})
    assert room["platform"] == "waerhouse"


def test_library_has_no_trading_or_order_calls():
    banned = ("api_key", "apikey", "place_order", "buy(", "sell(")
    for path in LIB.rglob("*"):
        if path.suffix.lower() not in {".py", ".mjs", ".md", ".js"}:
            continue
        text = path.read_text(encoding="utf-8").lower()
        for word in banned:
            assert word not in text, f"{path} contains {word}"


def test_schema_error_enum_matches_client():
    schema = load_schema()
    assert set(schema["$defs"]["ErrorCode"]["enum"]) == set(ERROR_CODES)
    assert "checker_unavailable" in ERROR_CODES


def test_client_messages_match_json_schema(server):
    async def go():
        client = _client(server)
        session = await client.start()
        try:
            validate_def("ClientRegisterResponse", session)
            job = await client.schedule(
                "chat",
                {"discord_channel_id": "123", "discord_message_id": "456"},
                1,
                est_vram_mb=512,
            )
            validate_def("JobRecord", job.record)
            await run_when_started(job, lambda: None)
        finally:
            await client.close()

    asyncio.run(go())
    register = next(row["body"] for row in server.received if str(row["path"]).endswith("/clients/register"))
    submit = next(row["body"] for row in server.received if str(row["path"]).endswith("/jobs") and "resource" in row["body"])
    validate_def("ClientRegisterRequest", register)
    validate_def("JobSubmitRequest", submit)
    ack = next(row["body"] for row in server.received if str(row["path"]).endswith("/ack"))
    # Fake server strips lease_id from the recorded body; restore a dummy for schema shape.
    ack = dict(ack)
    ack.setdefault("lease_id", "lease_schema")
    validate_def("JobAckRequest", ack)


def test_error_envelope_matches_schema():
    validate_def(
        "ErrorResponse",
        {
            "error": "queue-full",
            "detail": "queue full",
            "retryable": True,
            "protocol_version": 1,
            "ts": 1798146000.12,
        },
    )
    validate_def(
        "ErrorResponse",
        {"error": "checker_unavailable", "detail": "checker down", "retryable": True},
    )


def test_reference_broker_if_available(tmp_path):
    import os
    import socket
    import subprocess
    import sys
    import time as time_mod

    root = os.environ.get("WAERHOUSE_SCHED_BROKER_ROOT", "").strip()
    if not root:
        pytest.skip("reference broker checkout not provided (set WAERHOUSE_SCHED_BROKER_ROOT)")
    helper = ROOT / "tests" / "reference_broker_server.py"
    proc = subprocess.Popen(
        [sys.executable, str(helper), str(tmp_path)],
        cwd=root,
        env={**os.environ, "PYTHONPATH": root, "WAERHOUSE_HOME": str(tmp_path / "home")},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"reference broker did not start: {err}")
        info = json.loads(line)
        url = f"http://127.0.0.1:{info['port']}"
        token = info["token"]

        async def go():
            client = SchedulerClient(url, token, client_id="trade")
            session = await client.start()
            try:
                validate_def("ClientRegisterResponse", session)
                job = await client.schedule("chat", {"room_id": "main"}, 0, model="qwen-7b")
                validate_def("JobRecord", job.record)
                result = await run_when_started(job, lambda: "ok")
                assert result == "ok"
            finally:
                await client.close()

        asyncio.run(go())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def test_js_client_against_fake_server(server):
    script = ROOT / "tests" / "test_schedule_client_js.mjs"
    proc = subprocess.run(
        ["node", str(script), server.url, TOKEN],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert TOKEN not in proc.stdout
    assert TOKEN not in proc.stderr
