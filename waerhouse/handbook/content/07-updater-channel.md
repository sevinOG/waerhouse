---
id: updater-channel
title: In-App Updater & Release Channel
summary: Public-first GitHub update checks, channel override, safe staging, PyInstaller env scrubbing, restart, and rollback.
category: Architecture
order: 70
tags: update, updater, channel, release, rollback, pyinstaller, github
---
## Update Architecture (`waerhouse.update`)
- `channel.py`: Resolves the active update channel. Default is **public** (`sevinOG/waerhouse`, no authentication required). Optional `WAERHOUSE_UPDATE_CHANNEL=dev` override is supported for legacy private dev installs.
- `check.py`: Polls GitHub releases/commits for newer versions without blocking the UI thread; compares installed commit/version against remote HEAD and emits structured update status (`up_to_date`, `update_available`, `updating`, `failed`, `rolled_back`).
- `apply.py`: Downloads and stages the new release tree into a sibling staging folder, validates payload integrity, preserves user settings and data dir, scrubs PyInstaller bootloader environment variables (`_MEIPASS`, `_PYI_*`) before relaunching so the new executable never reads a deleted temp dir, and automatically rolls back on failed health checks.
- `jobs.py`, `service.py`, `watch.py`: Background update job state machine, periodic checker, and desktop/phone banner state (including sticky dismiss persistence).
- `token.py` & `redact.py`: Optional GitHub token lookup for private channels and log redaction so tokens never appear in diagnostics or update notices.
- Exposed over both host and mobile APIs via `GET/POST /api/v1/update`, `POST /api/v1/update/rollback`, and `POST /api/v1/update/dismiss`.
