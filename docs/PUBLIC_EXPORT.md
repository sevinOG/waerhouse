# Waerhouse Public Build & Export Guide

## Feature Switch Design (`waerhouse/features.py`)

Trading is excluded from the public build via a single switch module (`waerhouse/features.py`) with `features.trading = false` as the default.

### Precedence for `trading_enabled(settings)`
1. **Package presence (no import):** `importlib.util.find_spec("waerhouse.trading")` — if `waerhouse/trading/` has been deleted for the public export, returns `False` and never imports any trading code.
2. **`WAERHOUSE_PUBLIC_BUILD` environment variable:**
   - `1` / `true` / `yes` / `on` → `False` (hard off, overrides config).
   - `0` / `false` / `no` / `off` → `True` (private build, enables Trading if package is present).
3. **`WAERHOUSE_ENABLE_TRADING` environment variable:** explicit override when `WAERHOUSE_PUBLIC_BUILD` is unset.
4. **Config:** `settings["features"]["trading"]` (boolean, default `False`).
5. **Private-install backwards compatibility:** `settings["trading_enabled"] == True` (so existing private installs keep Trading without manual migration unless `WAERHOUSE_PUBLIC_BUILD=1`).
6. **Default:** `False`.

### What is gated when `trading_enabled()` is `False`
- **Desktop UI (`waerhouse/ui/main_window.py`):** `TradingPage` is never imported or added to `main_tabs`.
- **AI Picker background thread (`waerhouse/__main__.py`):** `waerhouse.trading.picker_agent` is never imported or started.
- **Phone API routes (`waerhouse/mobile/runtime.py`):** `/api/v1/trading/status`, `/api/v1/trading/events`, `/api/v1/trading/ai-picker`, `/api/v1/trading/ai-picker/models` are not registered (return 404). `/api/v1/health` and `/api/v1/me` expose `"features": {"trading": false}`.
- **Phone Web UI (`mobile_web/js/main.js`, `state.js`, `sw.js`):** No static import of `./trading.js`; the Trading tab is hidden when `state.features.trading` is false; `#/trading` falls back to `#/chats`; `/js/trading.js` is not precached by the service worker.

## Files Dropped by Public Export

When exporting a clean public repository, delete these paths safely (Waerhouse boots and runs cleanly without them):

- `waerhouse/trading/` (`__init__.py`, `ai_picker.py`, `feed.py`, `picker_agent.py`, `service.py`)
- `waerhouse/ui/trading_page.py`
- `waerhouse/ui/ai_picker_panel.py`
- `mobile_web/js/trading.js`
- `tests/test_trading.py`
- `tests/test_ai_picker.py`
- `tests/fixtures/trading/`

## No Bundled Models / Bring Your Own Model

- No GGUFs, safetensors, or model weights are shipped in the repository.
- No default Hero model auto-download manifest (e.g. Qwen/Gemma) is shipped.
- On first run with no model configured, `BootstrapCard` displays a friendly prompt to select a local GGUF file/folder or connect an API provider.

## Additional Public-Build Exclusions

- **Hero GGUF downloader:** `waerhouse/runtime/download.py`, `waerhouse/runtime/gguf_tool.py`, `tests/test_runtime_download.py`, `tests/test_hero_download_gguf.py` (gated by `waerhouse.features.gguf_download_enabled`).
- **Video-to-audio:** `waerhouse/localgen/v2a/`, `waerhouse/localgen/audio_run.py`, `tests/test_v2a_audio.py`, `tests/test_v2a_layering.py` (gated by `waerhouse.features.video_to_audio_enabled`).
