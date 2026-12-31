# Waerhouse

Waerhouse is a desktop app for making AI agents and talking to them in group chats. You and one or more agents share a room. Each agent talks through xAI, an OpenAI-compatible base URL, the built-in local runtime, or a local Ollama model.

Agent kinds:

- **chat** talks in the room.
- **media** makes images and short videos through xAI image and video generation, behind the app's safety checks.
- **tools** can search the web, fetch a page, and read or write files inside that agent's own workspace folder. Shell is off unless you turn it on, and every shell command asks you first.

The desktop app is the host. The window talks to a local API (`/api/v1`) on 127.0.0.1. A future phone client can use that same API.

## Run

Windows 10 or 11: double-click `RUN.bat`. It runs `UPDATE.bat` first (fetch, switch to `eche-tab-native`, `git pull --ff-only`, install `requirements.txt` into `.venv`), then starts the app. If the update can't run (offline or local edits), it starts the copy already on disk. Double-click `UPDATE.bat` on its own to update without starting the app.

Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m waerhouse
```

## No console window

`RUN.bat` stays as it is. It still opens a console, updates, and starts the app. Use that when you want the console, including the remote restart that runs `cmd.exe /k RUN.bat`.

To start with no console:

- Double-click `Waerhouse.exe` in this folder. It is a small launcher, not a copy of the app. It does not bundle Python or PySide6. It starts the `.venv` already here with `pythonw.exe`, so llama-server and the other tools stay the copies you installed. Build it on Windows with `python tools/build_windows_exe.py` (needs `pyinstaller` and `pillow`), or download `Waerhouse.exe` from a `desktop-v*` prerelease (for example `desktop-v0.1.0`). Put the file next to `RUN.bat`.
- Or double-click `RUN_HIDDEN.vbs`. That starts the same hidden `pythonw` without building the exe.

The tray icon has **Open Waerhouse**, **Restart**, **Open logs folder**, and **Quit**. **Start at login** is on that menu and is off until you turn it on. Quit and Restart stop the app, Eche, and every llama-server this app started. A second double-click focuses the window that is already open instead of starting another copy.

Logs stay in `%LOCALAPPDATA%\Waerhouse\logs\` (`desktop.log` for the hidden app, `llama-server.log` for the local model server, `worker.log` for generation). The llama-server API key is not written there.

A console for debugging:

- `RUN.bat`, or
- `Waerhouse.exe --console`, or
- `python -m waerhouse --console`

### Remote restart, still hidden

`Waerhouse.exe` exits as soon as it has started `pythonw.exe -m waerhouse`. The process to stop is that `pythonw`, not the exe.

From this folder, one step:

```bat
Waerhouse.exe --restart
```

That finds the running app, runs `taskkill /F /T` on it (llama-server and Eche workers die with it), kills any recorded child that was left behind, and starts the app hidden again. `%LOCALAPPDATA%\Waerhouse\run\children.json` lists those children as a pid and a kind only. There is no command line in that file.

To stop and not start again: `Waerhouse.exe --stop`.

By hand, if the exe is not there yet:

```bat
taskkill /F /T /PID <the pythonw pid>
wscript //B RUN_HIDDEN.vbs
```

The pid is the `pythonw.exe` whose command line contains `-m waerhouse`. `taskkill /T` is what kills llama-server. Ending `pythonw.exe` without `/T` can leave llama-server running.

Data lives in `%LOCALAPPDATA%\Waerhouse` on Windows and `~/.local/share/waerhouse` elsewhere. Set `WAERHOUSE_HOME` to use another folder. API keys are stored in the OS keyring under the service name `waerhouse`. If the keyring has no backend, Waerhouse refuses to save a key.

Headless checks:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
QT_QPA_PLATFORM=offscreen python -m waerhouse --screenshot waerhouse_main.png
QT_QPA_PLATFORM=offscreen python -m waerhouse --screenshot-onboarding waerhouse_onboarding.png
python -m waerhouse --smoke
```

## Host API

The host binds to 127.0.0.1 on a free port. Every request needs `Authorization: Bearer` with the install token, including the WebSocket at `/api/v1/events`. Keys are write-only.

Remote access is off until you turn on **Allow phone/remote access** in Settings. That binds on the local network only, with no TLS in this version. The warning in Settings is: LAN only, unencrypted; don't enable on public Wi-Fi. A 6-digit pairing code lasts 5 minutes and can be used once. Revoke a paired device from Settings.

OpenAPI: `GET /api/v1/openapi.json`.

## Profile

The first launch asks for a name and a date of birth before the main window can be used. Closing that dialog without finishing quits the app. The date stays in `profile.json` in the app data folder on this PC. It is not written to the audit log and it is not included in API responses. You can change the name and date of birth in Settings. A date change is refused if the safety audit cannot be written.

`GET /api/v1/profile` returns `name`, `is_adult`, and `onboarded`. `PUT /api/v1/profile` is limited to the desktop host token. Until a profile exists, every other route except `/api/v1/profile`, `/api/v1/openapi.json`, and `/api/v1/pair` returns `409` with `{"error": "onboarding_required"}`.

## Safety

This is a single-user app. Chat is ordinary conversation: a short system prompt plus the personality you wrote. Chat text is not keyword-filtered and does not carry a safety footer.

Media prompts are checked before anything is generated, and generated images and videos are checked afterwards. A failed check, a checker error, or a failed safety audit stops the action. The media checks are the minors word list, the school-and-sexual rule, the girl-to-woman rewrite (left unchanged when a youth cue is present), the block on sexual anime, chibi, or loli-style art, a prompt child check, and an output check. An output block is retried once. A second block is refused. A checker error is not retried. The safety footer is the last part of a media prompt.

People in those prompts are described with an age band. 18–29 uses 25–30, 30–39 uses 30–39, 40–49 uses 40–49, 50–59 uses 50–59, and 60 or older uses 60–69. The band is never under 25.

Sexual content in anime, chibi, or loli-style art stays blocked. Ordinary scenes and non-sexual anime do not.

## Local media

Waerhouse can make images and short videos on this PC with Stable Diffusion XL and Wan. `RUN.bat` does not install PyTorch. In Settings, choose **Install local image support**, or double-click `INSTALL_LOCAL_MEDIA.bat`. That script uses the virtual environment `RUN.bat` already created.

- **NVIDIA**: the CUDA 12.8 PyTorch wheel from `https://download.pytorch.org/whl/cu128`.
- **AMD Radeon RX 7000 and RX 9000 on Windows**: AMD's ROCm wheel index at `https://stable.repo.amd.com/rocm/whl-next/`, with a build for that card (`gfx1100` for the 7900 series, `gfx1101` for the 7800 and 7700, `gfx1102` for the 7600, `gfx1200` for the 9060, `gfx1201` for the 9070).
- **Other machines**: CPU PyTorch. That path is very slow.

Model files are not downloaded on their own. Use **Download image model** or **Download video model** in Settings. Rough sizes: SDXL base about 7 GB, SDXL Turbo about 7 GB, Wan 2.1 1.3B about 30 GB, and Wan 2.1 14B about 80 GB. The 14B video model is only offered when the GPU has at least 20 GB of VRAM, and it always uses CPU offload. Files go in the models folder from Settings, which defaults to the `models` directory inside the app data folder.

After a local model sits idle, Waerhouse unloads it so VRAM is free for Ollama. The idle time is a Settings value. Only one local model stays loaded.

The llama.cpp runtime works like Ollama. No model is loaded when Waerhouse starts. The first chat, Hero, Swarm, runtime API (127.0.0.1:8090) or Eche request that needs a model starts llama-server with it. Requests that arrive while it loads wait for that one start. After the last request or stream ends, the model stays loaded for the time set in **Models > Unload when idle** (`llamacpp_keep_alive_s`). The default is 5 minutes. **Keep loaded** is -1 and **Unload right away** is 0. A model is never unloaded while it is answering. Asking for another model unloads the current one first. Waerhouse only stops a llama-server it started itself.

## Eche

Eche and Waerhouse queue local GPU work separately; heavy use of both at once can contend.

## Scheduling client

`waerhouse/schedule_client/` is the reusable Phase 1 client for Eche and a future Trade app. It follows `docs/SCHEDULER_PROTOCOL.md` on branch `wh-sched-contract` (HTTP + SSE, Bearer auth, leases and heartbeats). The earlier sketch used signed `{type, sig}` messages; those differences are listed in `waerhouse/schedule_client/README.md`. Transport stays pluggable: HTTP+SSE is the default, and an HMAC-signed file transport is included. The library does not change the broker. Tests use a fake server only.

## Local runtime

llama-server is built in. It is not a provider you add. One process owns the GPU. Waerhouse and Eche share one loopback address, 127.0.0.1 on port 8090 unless you change it. On AMD, a Vulkan build is preferred. The Models tab lists GGUF files in the models folder, in `~/models`, and, if you turn it on, Ollama models as read-only names. Copy makes a new file in the models folder. Nothing is moved or deleted.

The first time Hero has no model, a card offers Qwen3 8B (Q4_K_M, about 5 GB). Download it, pick a GGUF you already have, or skip.

Ollama stays installed. The local safety checker may still use it. The swarm uses llama-server.

## Lab

The Lab tab merges Hugging Face folders, quantizes them to GGUF, fine-tunes a LoRA, exports or merges that adapter, and runs an A/B eval. Mergekit, PyYAML, and the training libraries are optional. Install them from the Lab tab. They are not part of the base install.

Fine-tune is experimental. On this Windows + AMD machine the default trainer is WSL2 with Linux ROCm and PEFT. Vulkan `llama-finetune-lora` is the fallback when that preflight fails. DirectML is not offered. AMD PyTorch on Windows is not offered. A GPU job unloads the managed llama-server first. A CPU merge or quantize does not.

Quantize writes the finished GGUF into the models folder. It does not replace a file that is already there. Merge stays on the CPU unless you turn on GPU merge. Adapters exports a PEFT folder to a GGUF adapter, or merges one or more GGUF adapters into a base. The merged GGUF is written into the models folder only after the tool exits 0, with a `<name>.lab.json` recipe beside it, and it shows up in the Models list on Refresh. Evaluate runs two local GGUF models on the same prompts, one at a time, and you vote on the Lab page. Lab does not start llama-server. If the runtime is not available, load a GGUF from the Models tab (Refresh, then use it in Chat).

The Fine-tune card can download the named QVAC Vulkan trainer (tetherto/qvac-fabric-llm.cpp release b7349, `llama-b7349-bin-win-vulkan-x64.zip`) after you confirm. The download must match the pinned size and SHA-256 or it is thrown away. Redirects are followed only over https to github.com, objects.githubusercontent.com or release-assets.githubusercontent.com. The whole zip (the trainer and its DLLs) is unpacked safely into a versioned folder under the Lab tools folder, never overwriting, and `lab_finetune_exe` points at the exe there.

Each start asks first. The dialog names the paths, the rough estimate, and free disk against that estimate. No, or closing it, starts nothing. The host route `POST /api/v1/lab/jobs` refuses unless the JSON body has `"confirmed": true` as a boolean. The string `"true"` and the number `1` are refused. Callers set that flag themselves. Nothing in Lab starts by itself. Hero can propose a job. You confirm it. There is no abliteration tool. The host routes `POST /api/v1/lab/jobs` (start) and `POST /api/v1/lab/jobs/{id}/resume` both refuse unless the body has `confirmed` set to the boolean `true`; the UI and Hero set it only after their own confirm dialog or card. Resume in the UI asks first too. Adapter merges can run `llama-quantize` afterwards (K-quants); an adapter export supports none, F16 or Q8_0. Only LoRA GGUFs (Lab adapters folder, or GGUF metadata marking a LoRA) can be stacked.

Ollama stays installed for the local safety checker.

## Cloud keys

Settings → Cloud has a write-only key for xAI, Meta, Groq, and OpenRouter. Leave a box blank to keep the saved key. Refresh loads that provider's model list. There is no Add Provider button. Providers that were already on this install stay listed under the slots and can still be edited.

## Ask Hero

Ask Hero opens a drawer over the tab you are on. It does not switch tabs. Ctrl+0 opens it. The first time you open it on a tab, Hero posts a short note about that tab.

Hero can change allowlisted settings, look up a GGUF and download it after you confirm, and read this source checkout. A check (pytest, git status, git diff --stat, or git log) asks first. Hero cannot write files, patch them, or open a shell.

## Roadmap

- **v1** — this desktop host: agents, group rooms, xAI and Ollama, tools, media safety, and the local API.
- **Next** — an Android client that talks to the host API and pairs with a code.
- **Later** — TLS for remote access, and push notifications.

## Media backend priority

In the agent editor, a media agent has an ordered list of backends (Imagine, Local SDXL/Wan) with an
enable checkbox each. Drag or use Up/Down to reorder. The first enabled backend that supports the
request (image or video) is tried first. It moves to the next one only when the backend is unavailable
(not installed, weights missing, out of memory, load timeout, network or API error). A safety block
(prompt check, output check, checker error, minor profile) stops the request and is never retried on
another backend. API: `media_backends: [{"id": "local", "enabled": true}, ...]`; the old
`media_backend` value still works.

## Local model downloads

Models download into `<Models folder>\repos\<org--name>` as plain files (no symlinks, no Hugging Face cache layout), so it works on Windows without Developer Mode. Before a download starts, Settings shows how much it needs and how much is free; if there is not enough, the exact numbers are shown and nothing is started. Pick a Models folder on another drive with Browse. An interrupted or cancelled download resumes where it stopped. Progress and Cancel appear in the queue panel. SDXL downloads only the fp16 parts (about 6.5 GB). Wan 1.3B is about 27 GB.

## Waerhouse Handbook

Waerhouse includes a built-in, read-only encyclopedia (`handbook` and `handbook_search` tools) always available to models without confirmation. Calling `handbook()` returns a compact Table of Contents; `handbook(section="<id>")` reads a paged architecture section or single live tool (`tool:<name>`), and `handbook_search(query="...")` runs BM25 keyword search over all architecture docs and live core/extension tools.

The engine in `waerhouse/handbook/engine.py` is pure standard-library Python with no Waerhouse-specific imports, so other harnesses such as Eche can reuse it with their own markdown directory and tool registry provider to keep system prompts small for smaller models.
