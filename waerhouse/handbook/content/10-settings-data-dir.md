---
id: settings-data-dir
title: Settings Files, Secrets & Data Directory Layout
summary: WAERHOUSE_HOME resolution, atomic JSON/JSONL persistence, OS keyring secrets, and local user profile storage.
category: Architecture
order: 100
tags: settings, store, data, paths, secrets, keyring, profile, json, jsonl
---
## Data Directory Resolution (`waerhouse.paths`)
- `data_dir()` checks `WAERHOUSE_HOME` first (used by tests for isolated temporary directories).
- Otherwise defaults to `%LOCALAPPDATA%/Waerhouse` on Windows or `~/.local/share/waerhouse` on Linux/macOS.
- `package_dir()` returns the installed `waerhouse/` package root.

## Persistence & Secrets
- `waerhouse.store`: Atomic JSON persistence (temp file + `os.replace`) for app settings (`settings.json`), agents (`agents.json`), providers (`providers.json`), rooms (`rooms.json`), paired mobile devices (`devices.json`), and one append-only JSONL transcript per room (`rooms/<room_id>.jsonl`).
- `waerhouse.secrets`: Stores provider API keys and per-agent unique keys in the OS keyring (`keyring`). Keys are never written to JSON settings, logs, or `repr()`.
- `waerhouse.profile`: Local user profile (name and date of birth) stored strictly in the local data directory; never uploaded.
- Common subdirectories under `data_dir()`:
  - `rooms/` — per-room JSONL message logs and media attachments
  - `models/` — local GGUF and Diffusers weights (configurable via `models_dir`)
  - `logs/` — `worker.log`, runtime event logs, and audit logs
  - `extensions/` — user-installed standalone app manifests and plugins
  - `eche/` — managed Eche runtime, lockfile, and version state
