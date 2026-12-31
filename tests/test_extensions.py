"""Tests for the generic Waerhouse extension registry, HTTP proxy, and UI hooks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import aiohttp
from aiohttp import web
import pytest

from waerhouse import extensions
from waerhouse.mobile.runtime import MobileRuntime
from waerhouse.tools import registry as tool_registry


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setenv("WAERHOUSE_DISABLE_EXTENSIONS", "1")
    extensions.registry().clear()
    yield
    extensions.registry().clear()


def test_discover_manifest_and_python_plugin(tmp_path, monkeypatch):
    monkeypatch.delenv("WAERHOUSE_DISABLE_EXTENSIONS", raising=False)
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path / "home"))
    ext_root = tmp_path / "exts"
    (ext_root / "alpha" / "mobile_web").mkdir(parents=True)
    (ext_root / "alpha" / "mobile_web" / "app.js").write_text("export function mount() {}", encoding="utf-8")
    (ext_root / "alpha" / "extension.json").write_text(
        json.dumps({
            "id": "alpha",
            "label": "Alpha",
            "base_url": "http://127.0.0.1:19991/",
            "api_prefix": "/api/v1/alpha/",
            "mobile_module": "app.js",
            "nav_order": 40,
        }),
        encoding="utf-8",
    )

    (ext_root / "beta").mkdir(parents=True)
    (ext_root / "beta" / "plugin.py").write_text(
        "from waerhouse.extensions import Extension\n"
        "from waerhouse.tools.registry import Tool\n"
        "def _echo(ctx, args):\n"
        "    from waerhouse.tools.registry import ToolResult\n"
        "    return ToolResult(text=str(args.get('x', '')), ran=True, name='beta_echo')\n"
        "def get_extension():\n"
        "    return Extension(id='beta', label='Beta', nav_order=60, "
        "tools=(Tool(name='beta_echo', description='echo', handler=_echo),))\n",
        encoding="utf-8",
    )

    reg = extensions.ExtensionRegistry()
    found = reg.discover(extra_dirs=[ext_root], include_entry_points=False)
    assert [e.id for e in found] == ["alpha", "beta"]
    alpha = reg.get("alpha")
    assert alpha is not None
    assert alpha.base_url == "http://127.0.0.1:19991"
    assert alpha.api_prefix == "/api/v1/alpha"
    assert alpha.mobile_dir == (ext_root / "alpha" / "mobile_web").resolve()
    assert alpha.mobile_descriptor()["module_url"] == "/ext/alpha/app.js"

    count = reg.register_tools()
    assert count == 1
    assert tool_registry.get("beta_echo") is not None
    res = tool_registry.execute("beta_echo", {"x": "hi"}, {})
    assert res.ran and res.text == "hi"


def test_mobile_extension_proxy_online_and_offline(tmp_path, monkeypatch):
    from tests.test_ui import _host

    async def _run():
        # Start a tiny standalone upstream app to simulate an external service.
        up_app = web.Application()
        async def _health(_r):
            return web.json_response({"ok": True, "app": "demo"})

        async def _ping(_r):
            return web.json_response({"pong": True})

        async def _echo(req):
            data = await req.json()
            return web.json_response({"echo": data})

        async def _remote(_r):
            return web.Response(text="export const ok = 1;", content_type="application/javascript")

        up_app.router.add_get("/api/v1/health", _health)
        up_app.router.add_get("/api/v1/demo/ping", _ping)
        up_app.router.add_post("/api/v1/demo/echo", _echo)
        up_app.router.add_get("/mobile/remote.js", _remote)

        up_runner = web.AppRunner(up_app)
        await up_runner.setup()
        up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
        await up_site.start()
        up_port = up_site._server.sockets[0].getsockname()[1]

        assets = tmp_path / "ext_mobile"
        assets.mkdir()
        (assets / "demo.js").write_text("export function mount() {}", encoding="utf-8")

        extensions.registry().register(
            extensions.Extension(
                id="demo",
                label="Demo",
                base_url=f"http://127.0.0.1:{up_port}",
                api_prefix="/api/v1/demo",
                mobile_module="demo.js",
                mobile_dir=assets,
            )
        )

        host = _host(tmp_path / "wh")
        import socket
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        wh_port = sock.getsockname()[1]
        sock.close()
        runtime = MobileRuntime(host)
        runtime.apply({"mobile_enabled": True, "mobile_port": wh_port, "mobile_allow_loopback": True})
        base = f"http://127.0.0.1:{wh_port}"
        code = runtime.snapshot()["code"]
        try:
            async with aiohttp.ClientSession(trust_env=False) as session:
                async with session.post(base + "/api/v1/pair", json={"code": code, "device_name": "Phone"}) as r:
                    token = (await r.json())["token"]
                headers = {"Authorization": f"Bearer {token}"}

                async with session.get(base + "/api/v1/me", headers=headers) as r:
                    me = await r.json()
                    assert len(me["extensions"]) == 1
                    assert me["extensions"][0]["id"] == "demo"
                    assert me["extensions"][0]["module_url"] == "/ext/demo/demo.js"

                async with session.get(base + "/ext/demo/demo.js") as r:
                    assert r.status == 200
                    assert "mount" in await r.text()

                async with session.get(base + "/ext/demo/../secret.txt") as r:
                    assert r.status == 404

                async with session.get(base + "/api/v1/extensions/demo/health", headers=headers) as r:
                    assert r.status == 200
                    h = await r.json()
                    assert h["online"] is True
                    assert h["detail"]["app"] == "demo"

                async with session.get(base + "/api/v1/demo/ping", headers=headers) as r:
                    assert r.status == 200
                    assert (await r.json())["pong"] is True

                async with session.post(base + "/api/v1/demo/echo", headers=headers, json={"v": 42}) as r:
                    assert r.status == 200
                    assert (await r.json())["echo"] == {"v": 42}

                # Now stop the standalone server: Waerhouse stays up and reports clean 503 offline.
                await up_runner.cleanup()

                async with session.get(base + "/api/v1/demo/ping", headers=headers) as r:
                    assert r.status == 503
                    body = await r.json()
                    assert body["error"] == "extension_offline"

                async with session.get(base + "/api/v1/extensions/demo/health", headers=headers) as r:
                    assert r.status == 503
                    body = await r.json()
                    assert body["online"] is False
        finally:
            runtime.stop()
            host.stop()

    asyncio.run(_run())


def test_desktop_main_window_mounts_extension_tab(qtbot, tmp_path):
    from PySide6.QtWidgets import QLabel
    from tests.test_ui import _host
    from waerhouse.client import HostClient
    from waerhouse.ui.main_window import MainWindow

    host = _host(tmp_path / "wh1")
    try:
        # Without extensions: no Trade/Demo tab
        win1 = MainWindow(HostClient(host.base_url(), host.token))
        qtbot.addWidget(win1)
        labels1 = [win1.main_tabs.tabText(i) for i in range(win1.main_tabs.count())]
        assert "Trading" not in labels1
        assert "Trade" not in labels1
        assert win1.extension_pages == {}

        # With an extension registered: tab appears and _tab_key() resolves to its id
        extensions.registry().register(
            extensions.Extension(
                id="sample",
                label="SampleExt",
                desktop_widget_factory=lambda _w, _e: QLabel("hello ext"),
            )
        )
        win2 = MainWindow(HostClient(host.base_url(), host.token))
        qtbot.addWidget(win2)
        labels2 = [win2.main_tabs.tabText(i) for i in range(win2.main_tabs.count())]
        assert "SampleExt" in labels2
        assert "sample" in win2.extension_pages
        win2.main_tabs.setCurrentWidget(win2.extension_pages["sample"])
        assert win2._tab_key() == "sample"
    finally:
        host.stop()


def test_manifest_tool_proxy_schemas_and_chat_attachments_end_to_end(tmp_path, monkeypatch):
    """Regression: legacy extension.json without schemas must still expose full parameter schemas
    and forward arguments + room chat attachments end-to-end through the extension proxy."""
    import threading
    from waerhouse.store import Store

    monkeypatch.delenv("WAERHOUSE_DISABLE_EXTENSIONS", raising=False)
    wh_home = tmp_path / "wh_home"
    monkeypatch.setenv("WAERHOUSE_HOME", str(wh_home))

    received: list[tuple[str, dict]] = []
    remote_schemas = [
        {
            "name": "media_list",
            "description": "List media items and chat clips.",
            "parameters": {"type": "object", "properties": {"kind": {"type": "string"}}},
        },
        {
            "name": "media_probe",
            "description": "Probe a media item.",
            "parameters": {
                "type": "object",
                "properties": {"media_id": {"type": "string"}},
                "required": ["media_id"],
            },
        },
        {
            "name": "video_edit",
            "description": "Edit or combine videos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "inputs": {"type": "array", "items": {"type": "string"}},
                    "ops": {"type": "array", "items": {"type": "object"}},
                    "output_name": {"type": "string"},
                },
                "required": ["inputs", "ops"],
            },
        },
    ]

    ready = threading.Event()
    holder: dict[str, object] = {}

    def _serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _start():
            app = web.Application()

            async def _list_tools(_req):
                return web.json_response({"tools": remote_schemas})

            async def _run_tool(req):
                name = req.match_info["name"]
                body = await req.json()
                received.append((name, body))
                if name == "media_list":
                    clips = body.get("room_media") or []
                    return web.json_response({"ran": True, "status": "ok", "text": json.dumps({"library": clips})})
                if name == "media_probe":
                    mid = (body.get("arguments") or {}).get("media_id", "")
                    if not mid:
                        return web.json_response({"ran": False, "status": "error", "text": "media reference is empty"})
                    return web.json_response({"ran": True, "status": "ok", "text": json.dumps({"media_id": mid, "width": 320})})
                if name == "video_edit":
                    args = body.get("arguments") or {}
                    inputs = args.get("inputs") or []
                    ops = args.get("ops") or []
                    if not inputs or not ops:
                        return web.json_response({"ran": False, "status": "error", "text": "missing inputs or ops"})
                    room_ids = {m["id"] for m in (body.get("room_media") or [])}
                    assert set(inputs).issubset(room_ids)
                    return web.json_response({"ran": True, "status": "ok", "text": json.dumps({"job_id": "job_test", "status": "queued"})})
                return web.json_response({"ran": False, "status": "error", "text": "unknown"})

            app.router.add_get("/api/v1/media-lib/tools", _list_tools)
            app.router.add_post("/api/v1/media-lib/tools/{name}", _run_tool)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            holder["runner"] = runner
            holder["port"] = site._server.sockets[0].getsockname()[1]

        loop.run_until_complete(_start())
        holder["loop"] = loop
        ready.set()
        try:
            loop.run_forever()
        finally:
            loop.run_until_complete(holder["runner"].cleanup())
            loop.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)
    port = int(holder["port"])

    try:
        # Write a legacy extension.json WITHOUT "schemas" (matching existing PC installs)
        ext_dir = wh_home / "extensions" / "media"
        ext_dir.mkdir(parents=True, exist_ok=True)
        (ext_dir / "extension.json").write_text(
            json.dumps({
                "id": "media",
                "label": "Media",
                "base_url": f"http://127.0.0.1:{port}",
                "api_prefix": "/api/v1/media-lib",
                "tool_proxy": {
                    "permission": "allow_video_edit",
                    "endpoint": "/api/v1/media-lib/tools/{name}",
                    "names": ["media_list", "media_probe", "video_edit"],
                },
            }),
            encoding="utf-8",
        )

        reg = extensions.ExtensionRegistry()
        reg.discover(include_entry_points=False)
        specs = {s["function"]["name"]: s["function"] for s in tool_registry.specs_for(["media_list", "media_probe", "video_edit"])}
        assert "media_id" in specs["media_probe"]["parameters"]["properties"]
        assert "inputs" in specs["video_edit"]["parameters"]["properties"]
        assert "ops" in specs["video_edit"]["parameters"]["properties"]

        # Create a real Store with two extensionless chat video attachments in a room
        store = Store(wh_home)
        room_id = "room_main"
        mid1 = store.save_media(b"fake-mp4-1", "video/mp4", name="clip1.mp4")
        mid2 = store.save_media(b"fake-mp4-2", "video/mp4", name="clip2.mp4")
        store.append_message({"id": "m1", "room_id": room_id, "role": "user", "speaker_name": "Owner", "text": "", "media_id": mid1})
        store.append_message({"id": "m2", "room_id": room_id, "role": "user", "speaker_name": "Owner", "text": "", "media_id": mid2})

        ctx = {"allow_video_edit": True, "room_id": room_id, "store": store}

        r_list = tool_registry.execute("media_list", {}, ctx)
        assert r_list.ran is True
        listed_ids = [it["id"] for it in json.loads(r_list.text)["library"]]
        assert listed_ids == [mid1, mid2]

        r_probe = tool_registry.execute("media_probe", {"media_id": mid1}, ctx)
        assert r_probe.ran is True
        assert json.loads(r_probe.text)["media_id"] == mid1

        r_edit = tool_registry.execute(
            "video_edit",
            {"inputs": [mid1, mid2], "ops": [{"op": "concat", "transition": "cut"}], "output_name": "combined.mp4"},
            ctx,
        )
        assert r_edit.ran is True
        assert json.loads(r_edit.text)["job_id"] == "job_test"

        # Verify the proxy actually delivered non-empty arguments and room_media paths
        edit_payload = [body for name, body in received if name == "video_edit"][0]
        assert edit_payload["arguments"]["inputs"] == [mid1, mid2]
        assert edit_payload["arguments"]["ops"] == [{"op": "concat", "transition": "cut"}]
        assert {m["id"] for m in edit_payload["room_media"]} == {mid1, mid2}
        assert all(Path(m["path"]).is_file() for m in edit_payload["room_media"])
    finally:
        loop = holder["loop"]
        loop.call_soon_threadsafe(loop.stop)
        t.join(timeout=3.0)


def test_media_manifest_offline_fallback_schemas(tmp_path, monkeypatch):
    """Even when the Media server is offline during discovery, a legacy extension.json without
    schemas still registers non-empty parameter schemas from KNOWN_STANDALONE_APPS."""
    monkeypatch.delenv("WAERHOUSE_DISABLE_EXTENSIONS", raising=False)
    wh_home = tmp_path / "wh_offline"
    monkeypatch.setenv("WAERHOUSE_HOME", str(wh_home))
    ext_dir = wh_home / "extensions" / "media"
    ext_dir.mkdir(parents=True, exist_ok=True)
    (ext_dir / "extension.json").write_text(
        json.dumps({
            "id": "media",
            "label": "Media",
            "base_url": "http://127.0.0.1:1",
            "api_prefix": "/api/v1/media-lib",
            "tool_proxy": {
                "permission": "allow_video_edit",
                "endpoint": "/api/v1/media-lib/tools/{name}",
                "names": ["media_list", "media_probe", "video_edit"],
            },
        }),
        encoding="utf-8",
    )

    reg = extensions.ExtensionRegistry()
    reg.discover(include_entry_points=False)
    specs = {s["function"]["name"]: s["function"] for s in tool_registry.specs_for(["media_list", "media_probe", "video_edit"])}
    assert "kind" in specs["media_list"]["parameters"]["properties"]
    assert "media_id" in specs["media_probe"]["parameters"]["properties"]
    assert "inputs" in specs["video_edit"]["parameters"]["properties"]
    assert "ops" in specs["video_edit"]["parameters"]["properties"]
