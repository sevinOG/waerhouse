"""Tests for phone media previews, HTTP Range proxy/auth, all-runs tool calls, and shared media gallery."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import aiohttp
from aiohttp import web
import pytest

from waerhouse import extensions, tool_trace
from waerhouse.mobile.runtime import MobileRuntime


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _make_mp4(path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=15:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture(autouse=True)
def _clean_ext(monkeypatch):
    monkeypatch.setenv("WAERHOUSE_DISABLE_EXTENSIONS", "1")
    extensions.registry().clear()
    yield
    extensions.registry().clear()


def test_mobile_media_range_query_token_and_chat_endpoints(tmp_path):
    from tests.test_ui import _host

    vid_path = _make_mp4(tmp_path / "sample.mp4")
    vid_bytes = vid_path.read_bytes()

    async def _run():
        upstream_seen_qs: list[str] = []

        up_app = web.Application()

        async def _items(req):
            rid = req.query.get("room_id", "")
            items = [{
                "id": "m_render1",
                "name": "job_demo_combined.mp4",
                "kind": "render",
                "size_bytes": len(vid_bytes),
                "duration": 1.0,
                "created_at": 1798680000.0,
                "source_room_id": rid,
            }] if rid else []
            return web.json_response({"items": items})

        async def _file(req):
            upstream_seen_qs.append(req.query_string)
            return web.FileResponse(vid_path, headers={"Content-Type": "video/mp4", "Accept-Ranges": "bytes"})

        async def _thumb(req):
            upstream_seen_qs.append(req.query_string)
            return web.Response(body=b"\xff\xd8\xff\xd9", content_type="image/jpeg")

        up_app.router.add_get("/api/v1/media-lib/items", _items)
        up_app.router.add_get("/api/v1/media-lib/items/{item_id}/file", _file)
        up_app.router.add_get("/api/v1/media-lib/items/{item_id}/thumb", _thumb)

        up_runner = web.AppRunner(up_app)
        await up_runner.setup()
        up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
        await up_site.start()
        up_port = up_site._server.sockets[0].getsockname()[1]

        extensions.registry().register(
            extensions.Extension(
                id="media",
                label="Media",
                base_url=f"http://127.0.0.1:{up_port}",
                api_prefix="/api/v1/media-lib",
            )
        )

        host = _host(tmp_path / "wh")
        store = host.store
        room_id = "room_test"
        store.save_rooms([{"id": room_id, "name": "Main", "kind": "dm", "agent_ids": []}])
        mid_vid = store.save_media(vid_bytes, "video/mp4", name="chat_clip.mp4")
        store.append_message({
            "id": "m_vid", "room_id": room_id, "role": "user",
            "speaker_name": "You", "text": "", "media_id": mid_vid,
            "ts": "2026-12-31T01:00:00Z",
        })
        tool_trace.record_call(
            store.home, room_id=room_id, run_id="r1", agent_name="Muse",
            name="media_list", arguments={}, result="{}", status="ok",
        )
        tool_trace.record_call(
            store.home, room_id=room_id, run_id="r2", agent_name="Muse",
            name="video_edit", arguments={"inputs": [mid_vid]}, result="{}", status="ok",
        )

        wh_port = _free_port()
        runtime = MobileRuntime(host)
        runtime.apply({"mobile_enabled": True, "mobile_port": wh_port, "mobile_allow_loopback": True})
        base = f"http://127.0.0.1:{wh_port}"
        code = runtime.snapshot()["code"]
        try:
            async with aiohttp.ClientSession(trust_env=False) as sess:
                async with sess.post(f"{base}/api/v1/pair", json={"code": code, "device_name": "Phone"}) as r:
                    token = (await r.json())["token"]
                headers = {"Authorization": f"Bearer {token}"}

                # 1. Chat media Range request with ?token= query auth returns 206 Partial Content
                async with sess.get(
                    f"{base}/api/v1/media/{mid_vid}?token={token}",
                    headers={"Range": "bytes=0-255"},
                ) as r:
                    assert r.status == 206
                    assert r.headers.get("Accept-Ranges") == "bytes"
                    assert "bytes 0-255/" in (r.headers.get("Content-Range") or "")
                    assert len(await r.read()) == 256

                # 2. Extension media proxy Range request with ?token= returns 206 and strips token upstream
                async with sess.get(
                    f"{base}/api/v1/media-lib/items/m_render1/file?token={token}",
                    headers={"Range": "bytes=0-511"},
                ) as r:
                    assert r.status == 206
                    assert "bytes 0-511/" in (r.headers.get("Content-Range") or "")
                    assert len(await r.read()) == 512
                assert all("token=" not in qs for qs in upstream_seen_qs)

                # 3. GET /api/v1/chats/{id}/tools/all returns calls across both runs (newest first)
                async with sess.get(f"{base}/api/v1/chats/{room_id}/tools/all", headers=headers) as r:
                    assert r.status == 200
                    body = await r.json()
                    assert body["count"] == 2
                    assert [c["name"] for c in body["calls"]] == ["video_edit", "media_list"]

                # 4. GET /api/v1/chats/{id}/media returns both chat clip and Media Studio render
                async with sess.get(f"{base}/api/v1/chats/{room_id}/media", headers=headers) as r:
                    assert r.status == 200
                    body = await r.json()
                    by_id = {it["id"]: it for it in body["items"]}
                    assert mid_vid in by_id and by_id[mid_vid]["kind"] == "video"
                    assert "m_render1" in by_id and by_id["m_render1"]["kind"] == "video"
                    assert by_id["m_render1"]["source"] == "media_studio"
        finally:
            runtime.stop()
            host.stop()
            await up_runner.cleanup()

    asyncio.run(_run())


def test_phone_playwright_video_viewer_and_chat_header_buttons(tmp_path):
    """Playwright phone smoke test: chat header Tool calls & Shared media buttons + video viewer."""
    pw_dir = os.environ.get("WAERHOUSE_PLAYWRIGHT_DIR", "").strip()
    node = shutil.which("node")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not (pw_dir and Path(pw_dir).is_dir() and node and chrome):
        pytest.skip("Playwright/Node/Chrome not configured")

    from tests.test_ui import _host

    vid_path = _make_mp4(tmp_path / "clip.mp4")
    vid_bytes = vid_path.read_bytes()

    host = _host(tmp_path / "wh_pw")
    store = host.store
    room_id = "room_test"
    store.save_rooms([{"id": room_id, "name": "Main", "kind": "dm", "agent_ids": []}])
    mid_vid = store.save_media(vid_bytes, "video/mp4", name="clip.mp4")
    store.append_message({
        "id": "m1", "room_id": room_id, "role": "user",
        "speaker_name": "You", "text": "check this clip", "media_id": mid_vid,
        "ts": "2026-12-31T01:00:00Z",
    })
    tool_trace.record_call(
        store.home, room_id=room_id, run_id="r1", agent_name="Muse",
        name="video_edit", arguments={"inputs": [mid_vid]}, result='{"job_id": "j1"}', status="ok",
    )

    wh_port = _free_port()
    runtime = MobileRuntime(host)
    runtime.apply({"mobile_enabled": True, "mobile_port": wh_port, "mobile_allow_loopback": True})
    base = f"http://127.0.0.1:{wh_port}"
    code = runtime.snapshot()["code"]

    script = tmp_path / "smoke.mjs"
    script.write_text(
        f"""
import {{ createRequire }} from "module";
const require = createRequire({json.dumps(str(Path(pw_dir).parent.parent / "package.json"))});
const {{ chromium }} = require("playwright");

const pairRes = await fetch({json.dumps(base)} + "/api/v1/pair", {{
  method: "POST",
  headers: {{ "Content-Type": "application/json" }},
  body: JSON.stringify({{ code: {json.dumps(code)}, device_name: "SmokePhone" }}),
}});
const paired = await pairRes.json();
const browser = await chromium.launch({{ headless: true, executablePath: {json.dumps(chrome)} }});
const page = await (await browser.newContext({{ viewport: {{ width: 412, height: 915 }} }})).newPage();
await page.goto({json.dumps(base)} + "/", {{ waitUntil: "domcontentloaded" }});
await page.evaluate(({{ base, token, deviceId }}) => {{
  localStorage.setItem("waerhouse.serverUrl", base);
  localStorage.setItem("waerhouse.token", token);
  localStorage.setItem("waerhouse.deviceId", deviceId);
  localStorage.setItem("waerhouse.deviceName", "SmokePhone");
}}, {{ base: {json.dumps(base)}, token: paired.token, deviceId: paired.device_id || "d1" }});

await page.goto({json.dumps(base)} + "/#/chat/" + {json.dumps(room_id)}, {{ waitUntil: "domcontentloaded" }});
await page.reload({{ waitUntil: "networkidle" }});

// Inline chat video preview is a <video controls playsinline> with a working src
const inlineVid = page.locator("video.attach-video").first();
await inlineVid.waitFor({{ state: "visible", timeout: 8000 }});
const inlineSrc = await inlineVid.getAttribute("src");
if (!inlineSrc || !inlineSrc.includes("/api/v1/media/")) throw new Error("Bad inline video src: " + inlineSrc);

// Tool calls header button is always visible and opens the tool-call sheet
const toolsBtn = page.locator(".chat-tools-btn");
await toolsBtn.waitFor({{ state: "visible", timeout: 5000 }});
await toolsBtn.click();
await page.locator(".toolview-call").first().waitFor({{ state: "visible", timeout: 5000 }});
await page.locator(".toolview-close").click();

// Shared media header button is always visible, opens gallery, and tapping video opens <video> viewer
const mediaBtn = page.locator(".chat-media-btn");
await mediaBtn.waitFor({{ state: "visible", timeout: 5000 }});
await mediaBtn.click();
const card = page.locator(".sharedmedia-card").first();
await card.waitFor({{ state: "visible", timeout: 5000 }});
await card.click();

const viewerVid = page.locator(".mediaview video.mediaview-el").first();
await viewerVid.waitFor({{ state: "visible", timeout: 5000 }});
const viewerSrc = await viewerVid.getAttribute("src");
if (!viewerSrc) throw new Error("Missing viewer video src");
const resp = await fetch(viewerSrc, {{ headers: {{ Range: "bytes=0-127" }} }});
if (resp.status !== 206 && resp.status !== 200) throw new Error("Viewer video src failed: " + resp.status);

await browser.close();
console.log("PLAYWRIGHT SMOKE OK");
""",
        encoding="utf-8",
    )
    try:
        res = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=45)
        assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
        assert "PLAYWRIGHT SMOKE OK" in res.stdout
    finally:
        runtime.stop()
        host.stop()
