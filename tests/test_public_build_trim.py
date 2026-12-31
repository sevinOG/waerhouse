"""Public-build feature checks: Hero GGUF downloader, video-to-audio, media download buttons, and trading exclusion."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from tests.test_mobile import phone  # noqa: F401
from waerhouse import extensions, features

ROOT = Path(__file__).resolve().parents[1]


def test_gguf_download_and_v2a_feature_switches(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", raising=False)

    assert features.gguf_download_package_present() is True
    assert features.gguf_download_enabled({}) is True
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    assert features.gguf_download_enabled({}) is True
    monkeypatch.setenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", "0")
    assert features.gguf_download_enabled({}) is False
    monkeypatch.delenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", raising=False)
    assert features.gguf_download_enabled({"features": {"gguf_download": False}}) is False

    monkeypatch.setattr(features, "gguf_download_package_present", lambda: False)
    assert features.gguf_download_enabled({}) is False

    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    assert features.video_to_audio_package_present() is True
    assert features.video_to_audio_enabled({}) is True
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    assert features.video_to_audio_enabled({}) is True
    monkeypatch.setenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", "0")
    assert features.video_to_audio_enabled({}) is False
    monkeypatch.delenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", raising=False)
    assert features.video_to_audio_enabled({"features": {"video_to_audio": False}}) is False

    monkeypatch.setattr(features, "video_to_audio_package_present", lambda: False)
    assert features.video_to_audio_enabled({}) is False


def test_public_build_exposes_gguf_download_and_v2a_tools(monkeypatch):
    from waerhouse.rooms import allowed_tool_names

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    monkeypatch.delenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", raising=False)
    agent = SimpleNamespace(
        tool_search=False, tool_fetch=False, tool_files=False, tool_shell=False,
        tool_media=False, tool_audio=True, tool_swarm=False, swarm_worker=False,
    )
    hero_names = allowed_tool_names(agent, main=True, media=True, audio=["sfx", "music", "voice"])
    assert "download_gguf" in hero_names
    assert "add_audio" in hero_names
    assert "make_music" in hero_names
    assert "add_voice" in hero_names


def test_mobile_ships_without_trading_routes_and_exposes_features_in_public_build(phone, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    monkeypatch.setenv("WAERHOUSE_DISABLE_EXTENSIONS", "1")
    monkeypatch.delenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", raising=False)
    extensions.registry().clear()
    _host, runtime, port = phone
    base = f"http://127.0.0.1:{port}"
    code = runtime.snapshot()["code"]

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as session:
            async with session.get(base + "/api/v1/health") as r:
                assert r.status == 200
                body = await r.json()
                assert body["features"] == {"gguf_download": True, "video_to_audio": True, "media_editor": False}
                assert body["extensions"] == []
            async with session.post(base + "/api/v1/pair", json={"code": code, "device_name": "Phone"}) as r:
                token = (await r.json())["token"]
            headers = {"Authorization": f"Bearer {token}"}
            async with session.get(base + "/api/v1/me", headers=headers) as r:
                assert r.status == 200
                me = await r.json()
                assert me["features"] == {"gguf_download": True, "video_to_audio": True, "media_editor": False}
                assert me["extensions"] == []
            for path in (
                "/api/v1/trading/status",
                "/api/v1/trading/events",
                "/api/v1/trading/ai-picker",
                "/api/v1/trading/ai-picker/models",
                "/api/v1/media-lib/items",
                "/api/v1/media-lib/jobs",
                "/api/v1/media-lib/edls",
            ):
                async with session.get(base + path, headers=headers) as r:
                    assert r.status == 404, path

    asyncio.run(go())


def test_host_blocks_runtime_download_routes_when_disabled(tmp_path, monkeypatch):
    from tests.test_ui import _host
    from waerhouse.client import ClientError, HostClient

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    monkeypatch.setenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", "0")
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        with pytest.raises(ClientError) as err:
            client.runtime_download(repo="Qwen/Qwen3-8B-GGUF", file="model.gguf", size=20, sha256="ab" * 32)
        assert err.value.status == 404
    finally:
        host.stop()


def test_phone_web_ui_has_no_trading_code_or_sw_precache():
    main_js = (ROOT / "mobile_web" / "js" / "main.js").read_text(encoding="utf-8")
    sw_js = (ROOT / "mobile_web" / "sw.js").read_text(encoding="utf-8")
    assert not (ROOT / "mobile_web" / "js" / "trading.js").exists()
    assert not (ROOT / "waerhouse" / "trading").exists()
    assert 'trading.js' not in main_js
    assert '"/js/trading.js"' not in sw_js


def test_audio_and_gen_panels_have_media_download_buttons(qtbot, monkeypatch):
    from waerhouse.ui.audio_panel import AudioPanel
    from waerhouse.ui.gen_panel import GenerationPanel as GenPanel

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    monkeypatch.delenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", raising=False)
    audio = AudioPanel()
    qtbot.addWidget(audio)
    for attr in ("download_audio", "download_music", "download_voice", "download_lipsync"):
        assert hasattr(audio, attr)

    gen = GenPanel()
    qtbot.addWidget(gen)
    assert hasattr(gen, "download_image")
    assert hasattr(gen, "download_video")
