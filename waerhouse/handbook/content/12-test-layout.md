---
id: test-layout
title: Test Suite Layout, Playwright Smoke & Coverage Gates
summary: Pytest conventions, offscreen Qt testing, Playwright phone tests, CI workflows, and handbook coverage gates.
category: Architecture
order: 120
tags: tests, pytest, qt, playwright, ci, coverage, smoke
---
## Running Tests
- Full headless suite:
  `QT_QPA_PLATFORM=offscreen pytest -q -p no:cacheprovider`
- Phone PWA smoke tests use Playwright when `WAERHOUSE_PLAYWRIGHT_DIR` points to a directory containing `playwright`.
- Tests isolate state using `WAERHOUSE_HOME` pointing at pytest's `tmp_path` and injectable HTTP sessions (no live network or real GPU required).

## Test File Organization (`tests/`)
- **UI & Desktop:** `test_ui.py`, `test_tabbed_ui.py`, `test_hero_drawer.py`, `test_tab_popout.py`, `test_standalone_installer.py`, `test_installer.py`.
- **Rooms, Agents & Tools:** `test_rooms.py`, `test_toolsets_and_media_honesty.py`, `test_files_edit.py`, `test_swarm.py`, `test_delegation.py`, `test_context_compact.py`, `test_multi_agent_gpu.py`.
- **Runtime & GGUF Downloader:** `test_runtime_download.py`, `test_hero_download_gguf.py`, `test_hero_tools_models.py`, `test_llamacpp_server.py`.
- **Media & Audio:** `test_v2a_audio.py`, `test_v2a_layering.py`, `test_audio_tools.py`, `test_audio_defaults.py`, `test_voice.py`, `test_lipsync.py`, `test_long_video_and_wan22.py`, `test_user_cancel.py`.
- **Mobile, Scheduler & Eche:** `test_mobile.py`, `test_phone_tools.py`, `test_scheduler_broker.py`, `test_schedule_client.py`, `test_eche_phase1.py`, `test_eche_bridge_bidirectional.py`.
- **Updater, Lab & Public Build:** `test_app_update.py`, `test_lab_*.py`, `test_public_build_trim.py`.
- **Handbook & Coverage Gates:** `test_handbook.py` enforces that every registered tool (core + loaded extensions), every Host/Mobile/Scheduler HTTP route, and every top-level `waerhouse.*` module/package is covered by the Handbook.

## GitHub Actions CI (`.github/workflows/`)
- Runs `pytest` on `ubuntu-latest` and `windows-latest`, plus the Windows PyInstaller installer build check.
