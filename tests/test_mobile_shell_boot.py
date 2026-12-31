"""The phone shell must parse, boot, and survive a broken extension module.

Regression for the blank phone app: a bad merge (3e2a286) dropped lines into the
wrong functions of mobile_web/js/main.js, and the Media extraction (525a1e7) cut
the tail off main.js and api.js. The browser then failed with a SyntaxError and
rendered nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "mobile_web"
NODE = shutil.which("node")


def _module_syntax_ok(path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [NODE, "--check", "--input-type=module"],
        input=path.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        encoding="utf-8",  # Windows pipes default to cp1252, which cannot carry the arrows in the sources
        timeout=30,
    )


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_every_phone_module_parses():
    files = sorted((WEB / "js").glob("*.js")) + [WEB / "sw.js"]
    assert files
    failures = []
    for path in files:
        proc = _module_syntax_ok(path)
        if proc.returncode != 0:
            lines = proc.stderr.strip().splitlines()
            failures.append(f"{path.name}: {lines[-1] if lines else 'failed'}")
    assert not failures, failures


def test_shell_keeps_its_boot_and_extension_route():
    main_js = (WEB / "js" / "main.js").read_text(encoding="utf-8")
    api_js = (WEB / "js" / "api.js").read_text(encoding="utf-8")
    assert "\nboot();" in main_js
    assert "function render()" in main_js
    assert 'if (head === "ext" && parts[1])' in main_js
    assert "const current = underMore" in main_js
    # The Media route line from the bad merge must not sit inside buildTabs().
    build_tabs = main_js.split("function buildTabs()", 1)[1].split("\n}\n", 1)[0]
    assert "head ===" not in build_tabs
    for name in ("standaloneMigration()", "standaloneMigrationDismiss(", "standaloneInstallStart(", "mediaBlob("):
        assert name in api_js
    assert "return response.blob();" in api_js
    assert 'CACHE = "waerhouse-shell-v25"' in (WEB / "sw.js").read_text(encoding="utf-8")


def _playwright_dir() -> Path | None:
    candidates = [WEB / "dev" / "node_modules" / "playwright"]
    extra = os.environ.get("WAERHOUSE_PLAYWRIGHT_DIR", "").strip()
    if extra:
        candidates.insert(0, Path(extra))
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


SMOKE = r"""
import { pathToFileURL } from "node:url";
const dir = process.env.PW_DIR;
let pw = null;
for (const name of ["index.mjs", "index.js"]) {
  try { pw = await import(pathToFileURL(dir + "/" + name).href); break; } catch {}
}
const chromium = pw.chromium || pw.default.chromium;
const launch = { headless: true };
if (process.env.CHROME_PATH) launch.executablePath = process.env.CHROME_PATH;
const browser = await chromium.launch(launch);
const page = await browser.newPage({ viewport: { width: 412, height: 915 } });
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
const base = process.env.SMOKE_BASE;
await page.goto(base + "/", { waitUntil: "load" });
await page.waitForTimeout(800);
if (await page.locator("button[type=submit]").count()) {
  await page.locator("input[inputmode=numeric]").fill(process.env.SMOKE_CODE);
  await page.locator("button[type=submit]").click();
  await page.waitForTimeout(2500);
}
const tabs = async () => page.$$eval("nav.tabs a", (as) => as.map((a) => a.textContent.trim()));
const result = { tabs: await tabs(), views: {} };
for (const id of ["media", "trade", "broken"]) {
  await page.evaluate((id) => { location.hash = "#/ext/" + id; }, id);
  await page.waitForTimeout(1500);
  result.views[id] = await page.evaluate(() => ({
    tabs: document.querySelectorAll("nav.tabs a").length,
    text: document.body.innerText,
  }));
}
await page.evaluate(() => { location.hash = "#/chats"; });
await page.waitForTimeout(800);
result.backTabs = await tabs();
result.children = await page.evaluate(() => document.getElementById("app").children.length);
result.errors = errors;
console.log("SMOKE_RESULT " + JSON.stringify(result));
await browser.close();
"""


@pytest.mark.skipif(NODE is None or _playwright_dir() is None, reason="needs node and Playwright")
def test_shell_boots_with_extensions_and_survives_a_broken_one(tmp_path, monkeypatch):
    from waerhouse.host.server import Host
    from waerhouse.mobile.runtime import MobileRuntime
    from waerhouse.safety.checker import AllowChecker
    from tests.test_mobile import _free_port, _on
    from tests.test_rooms import _agent, _profile

    home = tmp_path / "home"
    _profile(home)
    ext_root = tmp_path / "exts"
    assets = {
        "media": ("media.js", "export function mount(parent) { const d = document.createElement('p'); d.textContent = 'Media module ok'; parent.append(d); return {}; }"),
        "trade": ("trading.js", "export function mount(parent) { const d = document.createElement('p'); d.textContent = 'Trade module ok'; parent.append(d); return {}; }"),
        "broken": ("broken.js", "export function mount() { throw new Error('boom'); }\nthis is not valid js {{{"),
    }
    for ext_id, (module, source) in assets.items():
        folder = ext_root / ext_id
        (folder / "mobile_web").mkdir(parents=True)
        (folder / "mobile_web" / module).write_text(source, encoding="utf-8")
        (folder / "extension.json").write_text(
            json.dumps({"id": ext_id, "label": ext_id.title(), "mobile_module": module}), encoding="utf-8"
        )
    monkeypatch.setenv("WAERHOUSE_HOME", str(home))
    monkeypatch.setenv("WAERHOUSE_EXTENSIONS_DIR", str(ext_root))
    monkeypatch.delenv("WAERHOUSE_DISABLE_EXTENSIONS", raising=False)
    # Earlier tests may have discovered an empty registry; rescan with these extensions.
    from waerhouse import extensions as _extensions
    _extensions.registry().clear()

    host = Host(home, checker=AllowChecker(), confirm=lambda _c: False)
    host.store.upsert_agent(_agent("ada", "Ada Voss", reply="always"))
    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], web_root=WEB)
    snap = runtime.apply(_on(port))
    assert snap["running"], snap
    try:
        env = os.environ.copy()
        env.update({
            "PW_DIR": str(_playwright_dir()),
            "SMOKE_BASE": f"http://127.0.0.1:{port}",
            "SMOKE_CODE": str(snap["code"]),
        })
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
        if chrome:
            env.setdefault("CHROME_PATH", chrome)
        proc = subprocess.run([NODE, "--input-type=module", "-e", SMOKE], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=120)
    finally:
        runtime.apply({"mobile_enabled": False})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = next(l for l in proc.stdout.splitlines() if l.startswith("SMOKE_RESULT "))
    result = json.loads(line[len("SMOKE_RESULT "):])
    assert result["errors"] == [], result
    labels = [t.lower() for t in result["tabs"]]
    assert any("media" in t for t in labels) and any("trade" in t for t in labels), result["tabs"]
    assert "Media module ok" in result["views"]["media"]["text"]
    assert "Trade module ok" in result["views"]["trade"]["text"]
    assert "offline" in result["views"]["broken"]["text"].lower()
    assert result["views"]["broken"]["tabs"] >= 3
    assert len(result["backTabs"]) >= 3
    assert result["children"] > 0
