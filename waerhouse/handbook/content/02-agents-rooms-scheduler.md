---
id: agents-rooms-scheduler
title: Agents, Rooms, Chats & GPU Scheduler
summary: Agent records, group-chat turn taking, delegation, process swarms, context compaction, and the FIFO GPU/resource scheduler.
category: Architecture
order: 20
tags: agents, rooms, chats, scheduler, gpu, vram, delegation, swarm, compaction
---
## Agents, Rooms & Conversation Engine
- `waerhouse.agents`: Agent records and toolset checkboxes (`tool_search`, `tool_fetch`, `tool_files`, `tool_shell`, `tool_media`, `tool_audio`, `tool_swarm`, `tool_phone`, `tool_video_edit`).
- `waerhouse.agent_keys`: Per-agent "Unique key" API key override stored in the OS keyring.
- `waerhouse.avatars` & `waerhouse.attachments`: Agent avatar cropping (128px PNG) and user-attached/pasted images or video clips.
- `waerhouse.rooms`: Core multi-agent room engine (`RoomEngine`, `allowed_tool_names`, turn scheduling, tool-call loop, `done` silent mode, mention routing, and streaming replies). Always attaches `handbook` and `handbook_search` to every tool-capable turn.
- `waerhouse.capabilities`: Builds the per-turn capabilities prompt block dynamically from what is actually enabled and downloaded right now.
- `waerhouse.collab`: Loop-protection rules for Collaboration response mode.
- `waerhouse.delegation`: Delegation chat mode where a Delegator model reviews a Worker model's output against a brief.
- `waerhouse.context_compact`: Compacts room message history to fit within the active model's context window.
- `waerhouse.reply_stream`, `waerhouse.text_repair`, `waerhouse.tool_trace`: Token-delta streaming, mojibake UTF-8 repair, and per-run tool-call traces surfaced to desktop and phone UIs.
- `waerhouse.swarm`: Process swarm orchestrator (`process_swarm`) that spawns multiple small local `llama-server` workers inside a sandboxed directory to complete a goal.

## GPU Sharing & Scheduler Protocol v1
- `waerhouse.gpu_scheduler`: Single FIFO worker queue serializing local GPU jobs across chat, image, video, and audio models.
- `waerhouse.gpu_budget`, `waerhouse.gpu_resident`, `waerhouse.gpu_share`, `waerhouse.gpu_marker`, `waerhouse.gpu_health`, `waerhouse.gpu_errors`: VRAM budgeting, `gpu.resident.waerhouse.json` state file for cooperative GPU sharing with Eche, active-generation marker files, Windows driver-reset detection, and plain-language GPU error classification.
- `waerhouse.scheduler_broker`, `waerhouse.scheduler_errors`, `waerhouse.scheduler_resources`: Scheduler Protocol v1 broker (client registration, job leases, heartbeats, ack/release/cancel, idle-weight clear commands, SSE + long-poll event replay, and live GPU/CPU/RAM telemetry).
- `waerhouse.resources_view`: Formats GPU/VRAM, CPU/RAM, and job queue snapshots for the desktop Resources tab.
- `waerhouse.schedule_client`: Reusable Phase 1 scheduler client library (HTTP+SSE default transport, HMAC-signed file transport, in-memory test transport) shared by Eche and standalone apps.
