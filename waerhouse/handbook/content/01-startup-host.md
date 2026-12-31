---
id: startup-host
title: Startup, Desktop Window & Host Server
summary: Entry points, windowless Windows boot, process tree cleanup, PySide6 UI, typed client, and local host HTTP server.
category: Architecture
order: 10
tags: startup, host, server, desktop, client, ui, boot, process
---
## Entry Points & Process Lifecycle
- `waerhouse.__main__` (`python -m waerhouse`): CLI entry point supporting normal desktop launch plus `--screenshot PATH`, `--screenshot-onboarding PATH`, and `--smoke`.
- `waerhouse.desktop_boot`: Windowless startup sequence used by the Windows installer launcher (`pythonw.exe`); starts the in-process host, verifies readiness, and opens the PySide6 window without a console window.
- `waerhouse.noconsole_hook` & `waerhouse.winproc`: Suppresses console flashes for child processes spawned from the Waerhouse virtual environment on Windows (`hidden_kwargs`).
- `waerhouse.proc_children`: Tracks PIDs of child processes spawned by Waerhouse so Quit and Restart cleanly terminate the full process tree.
- `waerhouse.demo`: Seeds a lightweight demo room used by `--screenshot` and empty first launches.
- `waerhouse.worker_log`: Captures generation worker failures (error type, traceback tail, stderr tail) into `logs/worker.log`.
- `waerhouse.status_probe`: Polls live runtime state (built-in `llama-server`, active model, GPU/Eche status) for the always-visible desktop status bar.

## Host Server & Typed Client
- `waerhouse.host` (`server.py`, `records.py`, `schemas.py`, `ws.py`): Local loopback HTTP/SSE server (`ThreadingHTTPServer` + `BaseHTTPRequestHandler`) that owns the `Store`, `RoomEngine`, `SchedulerBroker`, local runtime manager, Lab job manager, Eche process manager, and updater. Authenticated with per-process host token (plus scoped bridge tokens for `/api/v1/eche-bridge/`).
- `waerhouse.client`: Typed HTTP client (`HostClient`) wrapping every host endpoint. The desktop UI talks to the backend exclusively through `waerhouse.client`.
- `waerhouse.ui`: PySide6 (LGPL) desktop window (`MainWindow`), navigation rail (`nav_rail.py`), chat view, `HeroDrawer`, `SettingsDialog`, `Models` tabs, `AudioPanel`, `GenerationPanel`, `EchePanel`, `LabPage`, `ExtensionPage`, `TabPopout`, and confirmation dialogs.
- `waerhouse.handbook`: Self-contained encyclopedia engine (`engine.py`), live tool reference generator (`tool_ref.py`), markdown content, and read-only `handbook` / `handbook_search` tools.
