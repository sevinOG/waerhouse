---
id: models-runtime
title: Model Picker, Local Runtime & Hero GGUF Downloader
summary: Built-in llama-server manager, Ollama read-only import, cloud providers, Grok Bot bridge, and Hero's Hugging Face GGUF downloader.
category: Architecture
order: 30
tags: runtime, llama-server, ollama, providers, gguf, download, hero, bridge
---
## Built-in Local Runtime (`waerhouse.runtime`)
- `llama-server` is built in (not added as an external provider); one process owns the GPU on `127.0.0.1:8090` by default. Vulkan builds are preferred on AMD GPUs.
- `waerhouse.runtime` submodules:
  - `api.py`, `gateway.py`, `config.py`: Single entry point for starting, stopping, probing, and configuring the local runtime.
  - `gguf.py`, `catalog.py`: Scans GGUF files in the app's models folder, `~/models`, and configured extra folders, plus alias resolution.
  - `ollama_transfer.py`: Lists Ollama models read-only and copies selected weights into the Waerhouse models folder without moving or deleting Ollama's copy.
  - `download.py`, `gguf_tool.py`: Hero's GGUF downloader (`download_gguf` tool + `/api/v1/runtime/download` host routes). Downloads user-chosen GGUF files exclusively from third-party Hugging Face repositories (`https://huggingface.co/<repo>/resolve/main/<file>`) after an explicit confirmation card, fail-closed audit log entry, and SHA-256 verification.
  - `eventlog.py`: Fail-closed JSONL audit log for runtime actions (`copy`, `verify`, `repoint`, `rm`, `start`, `gguf_download`).

## Chat Providers & External Bridges
- `waerhouse.providers`: Pluggable chat provider layer (`base.py`, `llamacpp.py`, `llamacpp_server.py`, `ollama.py`, `openai_compat.py`, `xai.py`, `eche.py`, `bridge.py`, `localgen.py`, `cloud_slots.py`, `text_tools.py`). All HTTP calls go through an injectable session for offline unit testing.
- `waerhouse.bridge`: File-backed Grok Bot bridge (`bots.py`, `posts.py`, `__main__.py`) allowing an external assistant on the same machine to answer as a room agent.
- `waerhouse.main_agent`: Hero (the owner's hands-on agent) with allowlisted settings/workspace/sandbox tools (`tools.py`, `allowlist.py`), model search/download tools (`model_tools.py`), read-only Waerhouse code inspection tools (`code_tools.py`), Lab job proposal tools (`lab_tools.py`), and UI tab guides (`tab_guides.py`).
