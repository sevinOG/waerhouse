"""Phone Eche tab: the version picker is a dropdown (the room/agent sheet picker) with one Switch button."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "mobile_web"


def test_phone_eche_versions_use_the_sheet_dropdown():
    js = (WEB / "js" / "eche.js").read_text(encoding="utf-8")
    # Same button-and-sheet picker as the room and agent forms; native <select> menus can fail to open in the APK WebView.
    assert 'import { menuSelect } from "./manage.js";' in js
    assert 'menuSelect("eche-ver-select")' in js
    assert 'el("select"' not in js
    assert "eche-ver-row" not in js
    assert "api.echeVersionSwitch(commit)" in js
    assert "api.echeVersionPrevious()" in js
    manage = (WEB / "js" / "manage.js").read_text(encoding="utf-8")
    assert "export function menuSelect(id)" in manage
    assert 'class: "confirm menu-sheet"' in manage
    css = (WEB / "css" / "app.css").read_text(encoding="utf-8")
    assert ".eche-ver-select" in css
    assert ".menu-select-btn" in css and ".menu-sheet" in css


def test_service_worker_cache_was_bumped_for_the_dropdown():
    sw = (WEB / "sw.js").read_text(encoding="utf-8")
    assert 'const CACHE = "waerhouse-shell-v11"' not in sw
    assert 'const CACHE = "waerhouse-shell-v12"' not in sw
    assert "/js/eche.js" in sw and "/js/manage.js" in sw


@pytest.mark.skipif(
    shutil.which("node") is None or not (WEB / "dev" / "node_modules" / "playwright").is_dir(),
    reason="needs node and Playwright in mobile_web/dev (npm install)",
)
def test_phone_eche_version_dropdown_in_a_browser():
    env = dict(os.environ)
    proc = subprocess.run(["node", "mobile_web/dev/test_eche_versions.mjs"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
