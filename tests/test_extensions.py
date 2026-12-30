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
