---
id: media-audio-pipelines
title: Media & Audio Generation Pipelines
summary: Local Diffusers image/video engines, MMAudio video-to-audio, ACE-Step music, Kokoro TTS, LatentSync lip-sync, Whisper, and download buttons.
category: Architecture
order: 40
tags: localgen, media, image, video, audio, mmaudio, v2a, acestep, kokoro, latentsync, whisper
---
## Local Generation Package (`waerhouse.localgen`)
Heavy dependencies (`torch`, `diffusers`, `transformers`) are imported lazily inside worker functions so the desktop app starts fast even without local media extras installed.
- **Images (`engine.py`, `masking.py`, `models.py`):** Presets for SDXL Base, SDXL Turbo, SDXL Lightning, Chroma1-HD, and Z-Image-Turbo, plus CLIPSeg-masked inpainting and custom Hugging Face repo IDs.
- **Video (`longvideo.py`, `expand.py`, `worker.py`):** Wan 2.2 TI2V 5B, Wan 2.1 1.3B, and Wan 2.1 14B (shown on >=20 GB VRAM cards) with multi-part chaining, last-frame handoff, prompt expansion, and VRAM estimates.
- **Video-to-Audio / MMAudio (`v2a/`, `audio_run.py`, `audio.py`, `audio_video.py`):** Vendored MIT-licensed MMAudio + BigVGAN v2 + Synchformer inference pipeline (`add_audio` tool). Weights download on user click from Hugging Face (`hkchengrex/MMAudio`, `apple/DFN5B-CLIP-ViT-H-14-384`, `nvidia/bigvgan_v2_44khz_128band_512x`).
- **Music, Voice & Lip-Sync:** ACE-Step 1.5 (`acestep/`, `make_music`), Kokoro 82M ONNX TTS (`voice_pipeline.py`, `add_voice`), LatentSync 1.6 (`lipsync/`, `lipsync_run.py`, `lip_sync`), and Whisper small (`listen_run.py`).
- **Download Buttons:** Every preset model has an explicit Download button in **Models → Media models** (`waerhouse/ui/dialogs.py`) and per-agent buttons in **Edit Agent → Generation** (`gen_panel.py`) and **Edit Agent → Audio** (`audio_panel.py`). Nothing downloads automatically; all weights come from third-party Hugging Face repositories.

## Routing, Consent & Video Watching
- `waerhouse.media_providers` & `waerhouse.media_backends`: Unified provider abstraction selecting native chat-model media, local Diffusers, or cloud media backends in per-agent priority order with fallback notices.
- `waerhouse.media_policy`: Single app-wide policy gate checking whether the local profile may generate or view images/video.
- `waerhouse.audio_consent`: Pure text-rule enforcer ensuring agents only add sound, music, voice, or lip-sync when the user explicitly asked for it or accepted an offer.
- `waerhouse.edit_intent`: Classifies follow-up media requests as `edit`, `inpaint`, or `regenerate` from the user's wording.
- `waerhouse.watch_video`: Shared video-watching helper extracting scaled frames plus optional Whisper transcript for agent vision.
