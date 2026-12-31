"""Desktop Voice card Apply hung: POST /api/v1/eche/voice read the request body twice."""
from __future__ import annotations

import json
import threading
import time
import urllib.request

from tests.test_host import _write_profile
from waerhouse.eche import voice_control
from waerhouse.host.server import Host


class _FakeEche:
    running = True

    def __init__(self):
        self.sent = []
        self._replies = {}

    def send(self, command):
        self.sent.append(command)
        req = command.split()[1]
        self._replies[req] = {"req": req, "ok": True, "action": command.split()[0][6:].lower(), "guilds": []}

    def take_voice_reply(self, req):
        return self._replies.pop(req, None)


def _post(url, token, body, timeout):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_voice_post_answers_apply_without_hanging(tmp_path, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    _write_profile(tmp_path)
    host = Host(tmp_path)
    fake = _FakeEche()
    host.eche = fake
    host.start(0)
    try:
        port = host.httpd.server_address[1]
        started = time.monotonic()
        status, row = _post(
            f"http://127.0.0.1:{port}/api/v1/eche/voice",
            host.token,
            {"action": "set", "guild_id": "1001", "voice_id": "af_heart", "addressing": "name", "barge_in": "-"},
            timeout=8,
        )
        assert status == 200
        assert row["ok"] is True
        assert time.monotonic() - started < 5
        assert fake.sent and fake.sent[0].startswith("VOICE_SET ")
        assert fake.sent[0].endswith(" 1001 af_heart name -")
    finally:
        host.httpd.shutdown()


class _StuckSend:
    running = True

    def __init__(self):
        self.release = threading.Event()

    def send(self, command):
        self.release.wait(30)

    def take_voice_reply(self, req):
        return None


def test_blocked_stdin_write_returns_within_timeout(monkeypatch):
    monkeypatch.setattr(voice_control, "SEND_TIMEOUT_S", 0.5)
    eche = _StuckSend()
    started = time.monotonic()
    row = voice_control.request(eche, "set", {"guild_id": "1", "voice_id": "af_heart"})
    elapsed = time.monotonic() - started
    eche.release.set()
    assert elapsed < 3
    assert row["ok"] is False and row.get("timeout") is True
    assert "10 s" in row["error"]


def test_reply_wait_is_capped_at_ten_seconds(monkeypatch):
    seen = {}

    class _NoReply(_FakeEche):
        def send(self, command):
            seen["sent"] = command

    monkeypatch.setattr(voice_control, "REPLY_TIMEOUT_S", 0.3)
    started = time.monotonic()
    row = voice_control.request(_NoReply(), "get", timeout=60)
    assert time.monotonic() - started < 3
    assert row.get("timeout") is True
