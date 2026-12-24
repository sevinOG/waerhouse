# Eche tab gaps

These are things the native Eche tab does not do. The frozen `gui_bridge` protocol and the settings helper cannot express them, and this pass does not add protocol fields.

## G1. Runtime paths

`save_all` drops changes to `runtime_server_path` and `runtime_extra_dirs` unless `allow_runtime_paths=True`. Eche documents that as the owner's Settings window only. The Waerhouse helper calls `save_all` without that flag. Whether this helper counts as an owner GUI is a security decision, so the tab shows the paths read-only and never sends them. The hint is "Set these in Eche's own Settings window".

## G2. Model lists

The provider tile has an editable model list and a Refresh button. Lists come from the settings helper (`list_models`), not from `gui_bridge`. The helper, running in the Eche venv, calls a provider's `/models` endpoint, Eche's GGUF discover, or Ollama's `/api/tags`. Cache fills when the provider changes; Refresh hits the network off the UI thread. Keys never appear in a log or a return value. An unsaved key typed in the tile is used only for that refresh. Google is not a chat slot, so it has no list. This is not a protocol command.

## G3. Eche's runtime window

Start, stop, and swap of Eche's own llama-server, plus downloads and residency, are not stdin commands. The only signal is a passive `gpu_queue` event. The Overview shows that summary read-only.

## G4. Known-cog list

`LIST_COGS` returns loaded modules only. Unloaded names come from reading filenames under the active backend's `cogs` directory, with no import. A `LIST_KNOWN_COGS` command would be a protocol change, so it is not added. The bridge still refuses media modules, and that `cogs` log line is shown.

## G5. Two llama.cpp paths

`eche_use_runtime` points Eche's Ollama slot at Waerhouse's llama-server (`OLLAMA_API_URL`). Eche 2.2.0 also has its own llama.cpp slot, with its own llama-server and GPU budget. Which path is canonical is undecided. When both run their own llama-server, they now take turns on the card through `waerhouse/gpu_share.py` and Eche's `core/gpu_share.py`. Each writes `gpu.resident.*.json` beside Eche's `gpu.lock`, and each can ask the other with `gpu.yield.<target>.<from>-<pid>.json`. The other side unloads its idle model and never stops one mid-request. A model stays loaded for at least 45 s, and the asker waits at most 180 s. The Eche tab and the status bar show who holds the GPU. `WAERHOUSE_GPU_SHARE=off` and `ECHE_GPU_SHARE=off` turn this off. The runtime checkbox stays, labelled for the Ollama slot, and is greyed out unless that slot is selected.

## G6. Reasoning settings for xAI, Meta, and llama.cpp

Eche 2.2.0 has reasoning keys for cloud, OpenRouter, and Ollama only. There is no reasoning key for xAI, Meta, or llama.cpp, so those slots do not show a reasoning toggle and the form does not send one.

## G7. Desktop chat and chat-reply visibility

`chat` events only cover what the bot emits. There is no stdin command to say something as the bot. DM Eche goes through the existing relay (`EcheProvider` to the bridge inbox and outbox), not through `gui_bridge`.

## G8. Retired memory caps

`KEEP_MEMORY_CAPS` is false upstream, and that choice is marked as a user decision still open. The caps card and the old cap keys are not sent. If that flag flips back on, the caps card would need to return.

## G9. Reset and unlock results

`memory_reset` and `memory_access` carry only `ok` and `summary`. There are no progress events. Reset and unlock stay host confirmation buttons. They are not Hero tools and they are not on the allowlist.
