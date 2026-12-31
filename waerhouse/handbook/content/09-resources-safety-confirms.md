---
id: resources-safety-confirms
title: Resources, Safety Checks, Tool Registry & Confirmations
summary: Fail-closed media safety pipeline, age bands, audit log, tool registry, approval cards, and room workspace sandboxing.
category: Architecture
order: 90
tags: safety, audit, approval, confirm, sandbox, workspace, tools, registry, resources
---
## Tool Registry & Confirmation Gates (`waerhouse.tools`, `waerhouse.workspace`)
- `waerhouse.tools.registry`: Central `Tool` / `ToolResult` registry (`register`, `get`, `registered`, `specs_for`, `execute`, `display_name`).
- `waerhouse.tools.builtin`: Registers all core tools plus calls `install_main()`, `install_phone_tools()`, `install_discord_bridge_tools()`, `install_handbook_tools()`, and `extensions.register_tools()`.
- `waerhouse.tools.approval`: Interactive confirmation flow (`confirm_fn`) used by shell commands, out-of-allowlist file writes, Hero settings/workspace/sandbox changes, GGUF downloads, and process swarms. Declined confirmations return `ToolResult(declined=True)` without side effects.
- `waerhouse.workspace`: Per-room workspace directory resolution and path-containment enforcement. When a room has `sandbox_locked=True`, `shell` is withheld from `allowed_tool_names`.

## Fail-Closed Media Safety (`waerhouse.safety`)
Applies to generated and shared media (chat text is not filtered here); fails closed on checker errors.
- `age_band.py`: Derives policy band from the local user profile's date of birth.
- `intent.py`, `blocklist.py`, `media_filter.py`: Pre-generation prompt intent screening and blocklist checks.
- `checker.py`, `output_check.py`, `check_runtime.py`, `local_model.py`, `frames.py`: Post-generation image and video frame safety classification (automatic xAI Grok checker when an xAI key is configured, else local checker model).
- `audit.py`: Append-only audit log with `register_secret()` redaction so API keys never leak into logs.
- `burn.py`, `footer.py`, `generate.py`: Safe media redaction/burn-in and generation safety wrappers.
