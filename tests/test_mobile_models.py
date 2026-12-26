"""Tests for mobile provider model listing, Eche model picker, and mobile_web model dropdown wiring."""

from __future__ import annotations

import asyncio
from pathlib import Path

import aiohttp

from tests.test_mobile import phone  # noqa: F401  (fixture)
from waerhouse.mobile import eche_view


async def _pair(session, base, runtime):
    code = runtime.snapshot()["code"]
    async with session.post(base + "/api/v1/pair", json={"code": code, "device_name": "Phone"}) as r:
        return {"Authorization": f"Bearer {(await r.json())['token']}"}


def test_provider_models_route(phone, monkeypatch):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    calls: list[tuple[str, str]] = []
    catalog = {
        "prov-xai": {"models": ["grok-4", "grok-3-mini"], "error": ""},
        "prov-llama": {"models": ["qwen2.5-27b-q4", "gemma-3-12b"], "error": ""},
    }

    def fake_list(provider_id: str, agent_id: str = "", typed_key: str = "") -> dict:
        calls.append((provider_id, agent_id))
        if provider_id not in catalog:
            raise KeyError(provider_id)
        return dict(catalog[provider_id])

    monkeypatch.setattr(host, "agent_model_list", fake_list, raising=False)

    async def check():
        async with aiohttp.ClientSession() as session:
            headers = await _pair(session, base, runtime)
            async with session.get(f"{base}/api/v1/providers/prov-xai/models?agent_id=ag-1", headers=headers) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["provider_id"] == "prov-xai"
                assert data["models"] == ["grok-4", "grok-3-mini"]
                assert data["error"] == ""
            async with session.get(f"{base}/api/v1/providers/missing/models", headers=headers) as resp:
                assert resp.status == 404

    asyncio.run(check())
    assert calls == [("prov-xai", "ag-1"), ("missing", "")]


def test_eche_models_get_and_set(phone, monkeypatch):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    eche_view.reset_for_tests()

    class _FakeEche:
        running = True
        proc = None

    host.eche = _FakeEche()
    values = {"provider_backend": "llamacpp", "llamacpp_model": "qwen2.5-27b-q4"}
    applied: list[dict] = []

    monkeypatch.setattr(eche_view, "_installed", lambda h: True)
    monkeypatch.setattr(host, "eche_read", lambda: {"ok": True, "values": dict(values), "secrets_set": {}}, raising=False)
    monkeypatch.setattr(
        host,
        "eche_models",
        lambda slot, refresh=False, key="": {
            "ok": True,
            "models": ["qwen2.5-27b-q4", "llama-3.3-70b-q4", "mistral-small-24b"],
            "error": "",
        },
        raising=False,
    )

    def fake_apply(changes: dict) -> dict:
        applied.append(dict(changes))
        values.update(changes)
        return {"ok": True, "keys": list(changes.keys()), "notice": "applies on the next Eche start"}

    monkeypatch.setattr(host, "eche_apply", fake_apply, raising=False)

    async def check():
        async with aiohttp.ClientSession() as session:
            headers = await _pair(session, base, runtime)
            async with session.get(f"{base}/api/v1/eche/models", headers=headers) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["installed"] is True
                assert data["slot"] == "llamacpp"
                assert data["current"] == "qwen2.5-27b-q4"
                assert "llama-3.3-70b-q4" in data["models"]
                assert "next Eche start" in data["restart_notice"]

            async with session.post(f"{base}/api/v1/eche/model", json={"model": "llama-3.3-70b-q4"}, headers=headers) as resp:
                assert resp.status == 200
                saved = await resp.json()
                assert saved["ok"] is True
                assert saved["current"] == "llama-3.3-70b-q4"
                assert saved["running"] is True
                assert "next Eche start" in saved["notice"]

            async with session.post(f"{base}/api/v1/eche/model", json={"model": "   "}, headers=headers) as resp:
                assert resp.status == 400

    asyncio.run(check())
    assert applied == [{"llamacpp_model": "llama-3.3-70b-q4"}]


def test_eche_models_not_installed(phone, monkeypatch):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    eche_view.reset_for_tests()
    monkeypatch.setattr(eche_view, "_installed", lambda h: False)

    async def check():
        async with aiohttp.ClientSession() as session:
            headers = await _pair(session, base, runtime)
            async with session.get(f"{base}/api/v1/eche/models", headers=headers) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["installed"] is False
                assert data["models"] == []

            async with session.post(f"{base}/api/v1/eche/model", json={"model": "qwen2.5-27b-q4"}, headers=headers) as resp:
                assert resp.status == 409

    asyncio.run(check())


def test_mobile_web_uses_shared_model_select_and_trade_stays_readonly():
    from waerhouse import features

    root = Path(__file__).resolve().parents[1] / "mobile_web" / "js"
    manage = (root / "manage.js").read_text(encoding="utf-8")
    eche = (root / "eche.js").read_text(encoding="utf-8")
    assert "createModelSelect" in manage
    assert "createModelSelect" in eche
    trading_js = root / "trading.js"
    if trading_js.is_file():
        trading = trading_js.read_text(encoding="utf-8")
        assert "createModelSelect" in trading
        assert 'el("select"' not in trading
        assert "buy" not in trading.lower().replace("no buy/sell", "")
    else:
        assert not features.trading_package_present()


def test_eche_reasoning_get_and_set(phone, monkeypatch):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    eche_view.reset_for_tests()

    class _FakeEche:
        running = True
        proc = None

    host.eche = _FakeEche()
    values = {"provider_backend": "llamacpp", "llamacpp_model": "atomic_qwen4", "reasoning_ollama": ""}
    applied: list[dict] = []

    monkeypatch.setattr(eche_view, "_installed", lambda h: True)
    monkeypatch.setattr(host, "eche_read", lambda: {"ok": True, "values": dict(values), "secrets_set": {}}, raising=False)

    def fake_apply(changes: dict) -> dict:
        applied.append(dict(changes))
        values.update(changes)
        return {"ok": True, "keys": list(changes.keys()), "notice": ""}

    monkeypatch.setattr(host, "eche_apply", fake_apply, raising=False)

    async def check():
        async with aiohttp.ClientSession() as session:
            # Auth required
            async with session.get(f"{base}/api/v1/eche/reasoning") as resp:
                assert resp.status == 401
            async with session.post(f"{base}/api/v1/eche/reasoning", json={"enabled": True}) as resp:
                assert resp.status == 401

            headers = await _pair(session, base, runtime)
            async with session.get(f"{base}/api/v1/eche/reasoning", headers=headers) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["installed"] is True
                assert data["slot"] == "llamacpp"
                assert data["key"] == "reasoning_ollama"
                assert data["enabled"] is False
                assert "no restart" in data["notice"].lower()

            async with session.post(f"{base}/api/v1/eche/reasoning", json={"enabled": True}, headers=headers) as resp:
                assert resp.status == 200
                saved = await resp.json()
                assert saved["ok"] is True
                assert saved["enabled"] is True
                assert saved["key"] == "reasoning_ollama"
                assert saved["running"] is True

            async with session.get(f"{base}/api/v1/eche/reasoning", headers=headers) as resp:
                assert resp.status == 200
                assert (await resp.json())["enabled"] is True

            async with session.post(f"{base}/api/v1/eche/reasoning", json={"enabled": False}, headers=headers) as resp:
                assert resp.status == 200
                assert (await resp.json())["enabled"] is False

            # Slot override maps cleanly
            async with session.get(f"{base}/api/v1/eche/reasoning?slot=openrouter", headers=headers) as resp:
                assert resp.status == 200
                assert (await resp.json())["key"] == "reasoning_openrouter"

            # Bad payloads rejected
            async with session.post(f"{base}/api/v1/eche/reasoning", json={"enabled": "yes"}, headers=headers) as resp:
                assert resp.status == 400
            async with session.post(f"{base}/api/v1/eche/reasoning", json={}, headers=headers) as resp:
                assert resp.status == 400

    asyncio.run(check())
    assert applied == [{"reasoning_ollama": "1"}, {"reasoning_ollama": "0"}]


def test_eche_reasoning_not_installed(phone, monkeypatch):
    host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    eche_view.reset_for_tests()
    monkeypatch.setattr(eche_view, "_installed", lambda h: False)

    async def check():
        async with aiohttp.ClientSession() as session:
            headers = await _pair(session, base, runtime)
            async with session.get(f"{base}/api/v1/eche/reasoning", headers=headers) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["installed"] is False
                assert data["enabled"] is False

            async with session.post(f"{base}/api/v1/eche/reasoning", json={"enabled": True}, headers=headers) as resp:
                assert resp.status == 409

    asyncio.run(check())
