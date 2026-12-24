"""Phone Eche screen endpoints: status light plus Run / Stop with confirm."""

from __future__ import annotations

import asyncio

import aiohttp
import pytest

from tests.test_mobile import phone  # noqa: F401  (fixture)
from waerhouse.mobile import eche_view


class FakeProc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class FakeEche:
    def __init__(self):
        self.proc = None

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None


@pytest.fixture
def fake_eche(phone, monkeypatch):
    host, runtime, port = phone
    host.eche = FakeEche()
    host.calls_eche = []

    def start():
        host.calls_eche.append("start")
        host.eche.proc = FakeProc()
        return {"running": True}

    def stop():
        host.calls_eche.append("stop")
        if host.eche.proc is not None:
            host.eche.proc.code = 0
        host.eche.proc = None
        return {"running": False}

    host.start_eche = start
    host.stop_eche = stop
    monkeypatch.setattr(eche_view, "_installed", lambda h: True)
    monkeypatch.setattr(eche_view, "_commit", lambda h: "4e1d580ccd31")
    eche_view.reset_for_tests()
    return host


async def _pair(session, base, runtime):
    code = runtime.snapshot()["code"]
    async with session.post(base + "/api/v1/pair", json={"code": code, "device_name": "Phone"}) as r:
        return {"Authorization": f"Bearer {(await r.json())['token']}"}


def test_eche_endpoints_need_auth(phone, fake_eche):
    _, runtime, port = phone
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as s:
            async with s.get(base + "/api/v1/eche/status") as r:
                assert r.status == 401
            async with s.post(base + "/api/v1/eche/run", json={"confirm": True}) as r:
                assert r.status == 401
            async with s.post(base + "/api/v1/eche/stop", json={"confirm": True}) as r:
                assert r.status == 401

    asyncio.run(go())
    assert fake_eche.calls_eche == []


def test_status_run_stop_with_confirm(phone, fake_eche):
    _, runtime, port = phone
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as s:
            h = await _pair(s, base, runtime)
            async with s.get(base + "/api/v1/eche/status", headers=h) as r:
                body = await r.json()
                assert body["state"] == "stopped" and body["can_run"] and not body["can_stop"]
                assert body["commit"] == "4e1d580ccd31"
            # no confirm -> refused, nothing started
            async with s.post(base + "/api/v1/eche/run", headers=h, json={}) as r:
                assert r.status == 400
            assert fake_eche.calls_eche == []
            async with s.post(base + "/api/v1/eche/run", headers=h, json={"confirm": True}) as r:
                assert r.status == 200
                body = await r.json()
                assert body["running"] is True and body["state"] in ("starting", "running")
                assert body["can_stop"] and not body["can_run"]
            async with s.post(base + "/api/v1/eche/stop", headers=h, json={"confirm": True}) as r:
                body = await r.json()
                assert body["state"] == "stopped" and body["running"] is False
            assert fake_eche.calls_eche == ["start", "stop"]

    asyncio.run(go())


def test_unexpected_exit_is_error_and_user_stop_is_not(phone, fake_eche):
    host = fake_eche
    host.start_eche()
    assert eche_view.status(host)["state"] in ("starting", "running")
    host.eche.proc.code = 1  # crashed
    out = eche_view.status(host)
    assert out["state"] == "error" and "exit code 1" in out["detail"]
    host.start_eche()
    eche_view.status(host)
    eche_view.stop(host)
    assert eche_view.status(host)["state"] == "stopped"


def test_not_installed(phone, fake_eche, monkeypatch):
    monkeypatch.setattr(eche_view, "_installed", lambda h: False)
    out = eche_view.status(fake_eche)
    assert out["state"] == "not_installed" and not out["can_run"]
    with pytest.raises(eche_view.NotInstalled):
        eche_view.run(fake_eche)
    assert fake_eche.calls_eche == []


def test_failed_start_is_error_and_redacted(phone, fake_eche):
    host = fake_eche

    def boom():
        raise RuntimeError("Eche is not installed. Install it from Settings.")

    host.start_eche = boom
    with pytest.raises(eche_view.Failed):
        eche_view.run(host)
    out = eche_view.status(host)
    assert out["state"] == "error" and "not installed" in out["detail"]


def test_status_does_not_drain_desktop_event_queue(phone, fake_eche):
    host = fake_eche
    drained = []
    host.eche_events = lambda: drained.append(1) or []
    host.eche_status = lambda: drained.append(2) or {}
    eche_view.status(host)
    assert drained == []


def test_no_settings_or_install_routes_for_phone(phone, fake_eche):
    _, runtime, port = phone
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as s:
            h = await _pair(s, base, runtime)
            for method, path in (("GET", "/api/v1/eche/settings"), ("POST", "/api/v1/eche/install"), ("POST", "/api/v1/eche/command")):
                async with s.request(method, base + path, headers=h, json={}) as r:
                    assert r.status in (404, 405), (method, path, r.status)

    asyncio.run(go())
