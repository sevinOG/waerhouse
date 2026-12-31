"""Phone app files must be revalidated so an updated Voice card reaches the APK WebView."""
from pathlib import Path

from waerhouse.mobile.runtime import _static_file

WEB = Path(__file__).resolve().parents[1] / "mobile_web"


def test_static_file_asks_for_revalidation():
    response = _static_file(WEB / "js" / "eche.js")
    assert response.headers["Cache-Control"] == "no-cache"


def test_page_handler_uses_revalidated_static_files():
    src = (Path(__file__).resolve().parents[1] / "waerhouse" / "mobile" / "runtime.py").read_text(encoding="utf-8")
    page = src[src.index("async def _page"):]
    page = page[: page.index("\n    async def ", 10)] if "\n    async def " in page[10:] else page
    assert "web.FileResponse(" not in page
    assert page.count("_static_file(") == 3


def test_service_worker_cache_bumped_past_v25():
    sw = (WEB / "sw.js").read_text(encoding="utf-8")
    assert 'const CACHE = "waerhouse-shell-v26"' in sw


def test_voice_card_is_in_served_eche_js():
    assert "voice" in (WEB / "js" / "eche.js").read_text(encoding="utf-8").lower()
