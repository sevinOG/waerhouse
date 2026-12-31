---
id: extensions-standalone
title: Extensions, Standalone Apps & Draggable Tabs
summary: Extension discovery registry, Trade/Media/Eche standalone apps, one-click install/adopt flow, migration banner, and drag-out tabs.
category: Architecture
order: 50
tags: extensions, standalone, trade, media, eche, tabs, drag, install, features
---
## Generic Extension Registry (`waerhouse.extensions`)
- External apps (such as **Media** and **Trade**) plug into Waerhouse via `waerhouse.extensions` rather than living inside the core repository.
- `discover()` scans extension folders (`<data_dir>/extensions/`, sibling app dirs, and `WAERHOUSE_EXTENSIONS_DIR`) for manifests (`manifest.json`) or Python entry points (`plugin.py` defining `register(registry)` or `get_extension()`).
- Loaded extensions can contribute:
  - Desktop tabs (`ExtensionPage` iframe/webview or native widget)
  - Mobile web tab bundles served under `/ext/<ext_id>/...`
  - Agent tools registered into `waerhouse.tools.registry` (automatically included in the Waerhouse Handbook when loaded)
  - Health probes exposed via `GET /api/v1/extensions/{ext_id}/health`.
- `waerhouse.features`: Feature flag module (`gguf_download_enabled`, `video_to_audio_enabled`, `media_editor_enabled`, `features_dict`, `is_public_build`). Both `gguf_download` and `video_to_audio` are enabled by default in public builds, with `WAERHOUSE_ENABLE_*` env vars and settings overrides.

## Standalone Apps, Install/Adopt & Draggable Tabs
- `waerhouse.standalone`: Decision engine for dragging a standalone tab out of the desktop window (`SNAP_BACK`, `LAUNCH`, `OFFER_INSTALL`, `ALREADY_OUT`). Expands `{pythonw}`, `{dir}`, `{home}` placeholders; refuses `.bat/.cmd/.ps1/.vbs` and `python.exe` so launches never go through a shell or flash a console.
- `waerhouse.standalone_installer`: One-click installer and existing-install adopter for public GitHub standalone apps (Trade, Media, Eche GUI) directly from Waerhouse desktop or phone UI.
- `waerhouse.standalone_migration`: One-time migration notice for older installs transitioning built-in Media/Trade tabs to standalone apps.
- `waerhouse.eche`: Managed backend for the Eche Discord bot (`install.py`, `process.py`, `versions.py`, `feed.py`, `bridge_api.py`, `discord_tools.py`, `gui_app.py`, `settings_client.py`, `lock.py`, `paths.py`, `runtime_file.py`). Supports Run/Stop, live feed, version switching, and two-way Discord bridge tools.
