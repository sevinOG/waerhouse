---
id: mobile-apk
title: Phone Web App, Android APK & Mobile API
summary: Opt-in Tailscale mobile server, PWA web UI, Capacitor Android APK, pairing auth, SSE stream, and phone-control bridge.
category: Architecture
order: 60
tags: mobile, phone, apk, android, tailscale, pwa, pairing, sse, bridge
---
## Mobile Server (`waerhouse.mobile`)
Opt-in phone access over Tailscale; disabled unless turned on in **Settings → Mobile**.
- `runtime.py`: `aiohttp` web server serving both the PWA static assets (`mobile_web/`) and the `/api/v1/*` JSON/SSE mobile API, plus mounted extension routes (`/ext/{ext_id}/...`) and Scheduler Protocol v1 routes (`scheduler_routes.py`).
- `bind.py` & `service.py`: Detects Tailscale network address, manages server lifecycle, and reports pairing URL + status to the desktop UI.
- `auth.py`: Short-lived pairing codes (`POST /api/v1/pair`) exchanging for per-device Bearer tokens stored in the host device list (revocable from desktop Settings).
- `views.py`, `mutate.py`, `eche_view.py`: Read/write adapters translating mobile requests (chats, rooms, agents, Eche status/run/stop/versions/models, update banner) to the host store and engine.
- `phone_bridge.py` & `phone_control.py`: Two-way job queue (`/api/v1/phone/job`, `/api/v1/phone/result`, `/api/v1/phone/stop`) powering the 11 `phone_*` accessibility/UI-automation tools when an Android APK is paired.

## Phone Web UI (`mobile_web/`) & Android APK (`android/`)
- `mobile_web/`: Vanilla JS/CSS PWA (`index.html`, `sw.js`, `js/main.js`, `js/api.js`, `js/model_select.js`, etc.) with service worker caching and isolated extension module loading so one broken extension tab cannot blank the shell.
- `android/`: Android shell packaging the phone UI with on-device local fallback GGUF support and accessibility bridge for `phone_*` tools.
