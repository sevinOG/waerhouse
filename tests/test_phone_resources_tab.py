"""Phone Resources tab: gauges, queue pane, mock switch, and graceful missing endpoints."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "mobile_web"


def test_resources_tab_is_wired_into_the_phone_shell():
    main_js = (WEB / "js" / "main.js").read_text(encoding="utf-8")
    api_js = (WEB / "js" / "api.js").read_text(encoding="utf-8")
    resources_js = (WEB / "js" / "resources.js").read_text(encoding="utf-8")
    css = (WEB / "css" / "app.css").read_text(encoding="utf-8")
    sw = (WEB / "sw.js").read_text(encoding="utf-8")
    assert '["#/resources", "resources", "Resources"]' in main_js
    assert 'import { mountResources } from "./resources.js";' in main_js
    assert 'route.name === "resources"' in main_js
    assert 'request("GET", "/api/v1/resources")' in api_js
    assert 'request("GET", "/api/v1/queue")' in api_js
    assert "export function mountResources" in resources_js
    assert "mock=resources" in resources_js or 'mock")' in resources_js
    assert "visibilitychange" in resources_js
    assert ".res-gauge" in css and ".res-queue" in css and ".res-usage-bar" in css
    assert "#8fd4a8" in css and "#f5c97a" in css and "#ff5866" in css
    assert "/js/resources.js" in sw
    assert 'const CACHE = "waerhouse-shell-v25"' in sw  # bumped so phones drop the truncated shell from the Media extraction


def test_resources_tab_does_not_live_in_the_desktop_status_bar():
    ui = ROOT / "waerhouse" / "ui"
    for path in ui.rglob("*"):
        if path.suffix.lower() not in {".py", ".js", ".css", ".html"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert "mountResources" not in text
        assert "res-gauge" not in text


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_resources_formatters_in_node():
    script = r"""
import {
  formatBytes, formatDuration, formatPct, formatPair, usedPct, gaugeTone, usageColor, queueUsagePercent,
  resourcesMockConfig, mockResources, mockQueue,
} from "./mobile_web/js/resources.js";

function assert(cond, msg) { if (!cond) { console.error(msg); process.exit(1); } }

assert(formatBytes(0) === "0 B", "zero bytes");
assert(formatBytes(1536) === "1.5 KB", "kb");
assert(formatBytes(10_310_595_379).endsWith(" GB"), "vram gb");
assert(formatPair(10_310_595_379, 25_769_803_776).includes("/"), "pair");
assert(formatPct(42.4) === "42%", "pct");
assert(formatPct(null) === "--", "missing pct");
assert(formatBytes(null) === "--", "missing bytes");
assert(usedPct(null, 24) === null, "null used");
assert(gaugeTone(null) === "null", "null tone");
assert(formatDuration(18) === "18s", "seconds");
assert(formatDuration(90) === "1m 30s", "minutes");
assert(usedPct(12, 24) === 50, "used pct");
assert(gaugeTone(42) === "ok" && gaugeTone(75) === "warn" && gaugeTone(96) === "high", "tones");
assert(usageColor(42) === "#8fd4a8" && usageColor(75) === "#f5c97a" && usageColor(90) === "#ff5866", "usage colors");
assert(queueUsagePercent([]) === 0 && queueUsagePercent([{ state: "queued" }, { state: "running" }]) === 55, "queue usage");
assert(resourcesMockConfig("?mock=resources", { getItem() { return ""; } }).load === "moderate", "mock on");
assert(resourcesMockConfig("?mock=resources&load=high&queue=empty", { getItem() { return ""; } }).queue === "empty", "empty");
assert(resourcesMockConfig("?mock=resources&gpu=null", { getItem() { return ""; } }).gpuUtilNull === true, "null gpu flag");
assert(resourcesMockConfig("", { getItem() { return ""; } }) === null, "mock off");
const high = mockResources("high");
assert(high.gpu.util_pct >= 90 && high.gpu.name, "high mock");
assert(typeof high.ts === "number", "resources ts is unix seconds");
const missing = mockResources("moderate", Date.now(), { gpuUtilNull: true });
assert(missing.gpu.util_pct === null, "null gpu util mock");
assert(mockQueue("busy").entries.length >= 3, "busy queue");
assert(mockQueue("busy").entries.every((e) => typeof e.enqueued_at === "number"), "enqueued_at unix");
assert(mockQueue("busy").entries.filter((e) => e.state !== "queued").every((e) => e.position === 0), "active position 0");
assert(mockQueue("empty").entries.length === 0, "empty queue");
console.log("resources formatters ok");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.skipif(
    shutil.which("node") is None or not (WEB / "dev" / "node_modules" / "playwright").is_dir(),
    reason="needs node and Playwright in mobile_web/dev (npm install)",
)
def test_phone_resources_tab_in_a_browser():
    env = dict(os.environ)
    proc = subprocess.run(
        ["node", "mobile_web/dev/test_resources.mjs"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
