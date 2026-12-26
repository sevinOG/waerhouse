"""Public-build trim checks: feature switches (Trading, GGUF downloader, video-to-audio), BYOM, and UI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from tests.test_mobile import phone  # noqa: F401
from waerhouse import features

ROOT = Path(__file__).resolve().parents[1]


def test_trading_feature_switch_precedence(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_TRADING", raising=False)

    # Default is off (public build default).
    assert features.trading_enabled({}) is False
    assert features.trading_enabled({"features": {"trading": False}}) is False
    if features.trading_package_present():
        # Opt-in via features.trading or legacy trading_enabled.
        assert features.trading_enabled({"features": {"trading": True}}) is True
        assert features.trading_enabled({"trading_enabled": True}) is True

        # WAERHOUSE_PUBLIC_BUILD=1 hard-disables even if settings opt in.
        monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
        assert features.trading_enabled({"features": {"trading": True}, "trading_enabled": True}) is False

        # WAERHOUSE_PUBLIC_BUILD=0 enables when package is present.
        monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
        assert features.trading_enabled({}) is True

    # When waerhouse.trading is deleted (public export), always False.
    monkeypatch.setattr(features, "trading_package_present", lambda: False)
    assert features.trading_enabled({"features": {"trading": True}}) is False


def test_gguf_download_and_v2a_feature_switches(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", raising=False)

    if features.gguf_download_package_present():
        assert features.gguf_download_enabled({}) is True
        monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
        assert features.gguf_download_enabled({}) is False
        monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
        assert features.gguf_download_enabled({}) is True
    else:
        assert features.gguf_download_enabled({}) is False

    monkeypatch.setattr(features, "gguf_download_package_present", lambda: False)
    assert features.gguf_download_enabled({}) is False

    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    if features.video_to_audio_package_present():
        assert features.video_to_audio_enabled({}) is True
        monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
        assert features.video_to_audio_enabled({}) is False
        monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
        assert features.video_to_audio_enabled({}) is True
    else:
        assert features.video_to_audio_enabled({}) is False

    monkeypatch.setattr(features, "video_to_audio_package_present", lambda: False)
    assert features.video_to_audio_enabled({}) is False


def test_public_build_hides_gguf_download_and_v2a_tools(monkeypatch):
    from waerhouse.rooms import allowed_tool_names

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    agent = SimpleNamespace(
        tool_search=False, tool_fetch=False, tool_files=False, tool_shell=False,
        tool_media=False, tool_audio=True, tool_swarm=False, swarm_worker=False,
    )
    hero_names = allowed_tool_names(agent, main=True, media=True, audio=["sfx", "music", "voice"])
    assert "download_gguf" not in hero_names
    assert "add_audio" not in hero_names
    assert "make_music" in hero_names
    assert "add_voice" in hero_names


def test_mobile_hides_trading_routes_and_exposes_features_in_public_build(phone, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    _host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    code = runtime.snapshot()["code"]

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as session:
            async with session.get(base + "/api/v1/health") as r:
                assert r.status == 200
                body = await r.json()
                assert body["features"] == {"trading": False, "gguf_download": False, "video_to_audio": False}
            async with session.post(base + "/api/v1/pair", json={"code": code, "device_name": "Phone"}) as r:
                token = (await r.json())["token"]
            headers = {"Authorization": f"Bearer {token}"}
            async with session.get(base + "/api/v1/me", headers=headers) as r:
                assert r.status == 200
                me = await r.json()
                assert me["features"] == {"trading": False, "gguf_download": False, "video_to_audio": False}
            for path in (
                "/api/v1/trading/status",
                "/api/v1/trading/events",
                "/api/v1/trading/ai-picker",
                "/api/v1/trading/ai-picker/models",
            ):
                async with session.get(base + path, headers=headers) as r:
                    assert r.status == 404, path

    asyncio.run(go())


def test_host_blocks_runtime_download_routes_in_public_build(tmp_path, monkeypatch):
    from tests.test_ui import _host
    from waerhouse.client import ClientError, HostClient

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        with pytest.raises(ClientError) as err:
            client.runtime_download(repo="Qwen/Qwen3-8B-GGUF", file="model.gguf", size=20, sha256="ab" * 32)
        assert err.value.status == 404
    finally:
        host.stop()


def test_phone_web_ui_has_no_static_trading_import_or_sw_precache():
    main_js = (ROOT / "mobile_web" / "js" / "main.js").read_text(encoding="utf-8")
    sw_js = (ROOT / "mobile_web" / "sw.js").read_text(encoding="utf-8")
    assert 'import { mountTrading } from "./trading.js"' not in main_js
    assert '"/js/trading.js"' not in sw_js


def test_audio_and_gen_panels_have_trimmed_download_buttons(qtbot, monkeypatch):
    from waerhouse.ui.audio_panel import AudioPanel
    from waerhouse.ui.gen_panel import GenerationPanel as GenPanel

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    audio = AudioPanel()
    qtbot.addWidget(audio)
    for attr in ("download_audio", "download_music", "download_voice", "download_lipsync"):
        assert not hasattr(audio, attr)
    assert audio.values()["local_audio_model"] == "none"

    gen = GenPanel()
    qtbot.addWidget(gen)
    assert hasattr(gen, "download_image")
    assert not hasattr(gen, "download_video")


def test_trading_enabled_survives_store_normalization(tmp_path, monkeypatch):
    from waerhouse.store import Store

    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_TRADING", raising=False)
    store = Store(tmp_path)
    store.save_settings({"trading_enabled": True})
    loaded = store.settings()
    if features.trading_package_present():
        assert loaded["features"]["trading"] is True
        assert features.trading_enabled(loaded) is True
        assert features.trading_enabled({"trading_enabled": True, "features": {"trading": False}}) is True
