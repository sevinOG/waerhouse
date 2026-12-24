# Waerhouse v1.0.0 — Public Release Notes (Draft)

## What Waerhouse Is

Waerhouse is a local-first desktop app for building AI agents and talking to them in group chats. You and one or more agents share a room, with each agent backed by a local GGUF model (via the built-in local runtime), a local Ollama model, xAI, or any OpenAI-compatible API endpoint.

Waerhouse includes:
- **Chat agents** for multi-agent group conversations and direct messages.
- **Media & Edit agents** for local or API-backed image, video, and audio workflows behind built-in safety checks.
- **Tools agents** with scoped workspace file access, web search/fetch, and opt-in shell execution that asks before running commands.
- **Phone web client** over the local host API (`/api/v1`) so you can connect from your phone on your own network.

## How to Install

### Windows (Recommended)
1. Download `Waerhouse-Installer.exe` from the release assets.
2. Run the setup wizard. It installs per-user into `%LOCALAPPDATA%\Programs\Waerhouse` (no administrator rights required), creates an isolated Python virtual environment, and adds Start Menu and Desktop shortcuts plus an **Apps & features** uninstall entry.
3. Uninstalling removes the app and shortcuts while keeping your chat history and settings in `%LOCALAPPDATA%\Waerhouse` unless you check the option to remove user data.

### From Source (Windows, Linux, or macOS)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m waerhouse
```

## Bring Your Own Model

Waerhouse does **not** bundle any model weights, GGUF files, or default model auto-downloads.

On first launch without a configured model, Waerhouse shows a setup card where you can:
- Pick an existing local `.gguf` file or add a folder of local GGUF models,
- Connect an API provider (such as xAI or an OpenAI-compatible endpoint) using your own API key (stored in your OS keyring), or
- Skip and configure models later in Settings.

## Known Limits

- **Unsigned Windows installer:** `Waerhouse-Installer.exe` is not code-signed, so Windows SmartScreen will display an "Unknown publisher" warning on first run. Choose **More info → Run anyway** if you trust the download.
- **Windows installer wizard UI:** Automated Windows CI verifies silent install, hidden launch, and clean uninstall, but manual click-through on a real desktop PC has not been completed yet.
- **Android APK:** The companion Android shell has been scrubbed of private defaults (the server address now starts empty for you to fill in), and requires a separate Android build and device verification.
- **Public build scope:** Private trading features, Hero's GGUF model download tool, and video-to-audio are excluded from the public build and installer payload.
- **Third-party model licenses:** Because you bring your own models, check the license of any third-party weights you download (some optional media models have non-commercial licenses).

## License

Waerhouse is released under the **MIT License** (see `LICENSE`). Third-party notices and dependency attributions are listed in `THIRD_PARTY_NOTICES.md`.
