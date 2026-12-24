"""Who makes the media: one provider abstraction for both tool classes.

Two tool classes, each its own checkbox on the agent: Media (image, video) and Audio (sound for a video, music, voice,
lip sync).
A class is backed by one of three providers:

* native: the agent's own chat model produces the output itself. Which models can is capability metadata
  (`NATIVE_MODELS`, below); no model in the current catalog does, so today this resolves to nothing and the shape
  is the only thing here. A native provider is any object with the same methods the other two have:
  generate_image / generate_video for Media, add_audio / make_music for Audio. A local native model's work is one
  GPU job: it runs inside the chat model's own turn, so it needs no unload and no second queue slot.
* local: a model on this machine (its own GPU job through the scheduler and the VRAM budget).
* cloud: a web API (Imagine for Media; nothing for Audio yet). It skips the GPU queue.

The agent's setting is `auto` (default), `native`, `local` or `cloud`. `auto` means the model's own whenever the agent's
model supports it, otherwise the configured local or cloud tool in the order the agent already has. An explicit choice
is taken at its word: if it isn't available the class is unavailable (nothing falls back behind the user's back).

Whatever the provider, the output then goes through the same pipeline (age gate, safety check, audit log, the
ask-first rule for audio on another agent's video, room media storage); that lives in the tools, not here.
"""

from __future__ import annotations

import re

NATIVE, LOCAL, CLOUD = "native", "local", "cloud"
CHOICES = ("auto", NATIVE, LOCAL, CLOUD)
CAPABILITIES = ("image", "video", "sfx", "music", "voice", "lipsync")  # what a model can produce itself (the tool classes' kinds)
CLASS_KINDS = {"media": ("image", "video"), "audio": ("sfx", "music", "voice", "lipsync")}

# Capability metadata: (regex on "<provider kind>:<model name>", the outputs that model can produce itself).
# Empty today. A chat model that can emit images, video or audio natively is listed here and nothing else changes.
NATIVE_MODELS: tuple[tuple[str, frozenset], ...] = ()


def normalize_choice(value) -> str:
    text = str(value or "auto").strip().lower()
    return text if text in CHOICES else "auto"


def native_caps(provider_kind: str, model: str) -> frozenset:
    """The outputs this chat model can produce itself (empty for every model that exists today)."""
    name = f"{provider_kind or ''}:{model or ''}".lower()
    caps: set = set()
    for pattern, kinds in NATIVE_MODELS:
        if re.search(pattern, name):
            caps |= set(kinds)
    return frozenset(caps)


_METHODS = {"image": "generate_image", "video": "generate_video", "sfx": "add_audio", "music": "make_music", "voice": "add_voice",
            "lipsync": "lip_sync"}


def native_provider(chat, model: str, kind: str):
    """The chat provider itself when its model can produce `kind` natively and it has the method; else None."""
    if kind not in _METHODS or kind not in native_caps(str(getattr(chat, "kind", "") or ""), model):
        return None
    return chat if callable(getattr(chat, _METHODS[kind], None)) else None


def order(choice, *, native, backends: list) -> list:
    """The providers to try, in order: [(provider_id, object_or_None)].

    `native` is the native provider or None; `backends` is [(id, object_or_None)] already in the agent's own priority
    order (id "local" is the local provider, anything else is a cloud API). `auto` puts native first and keeps the
    rest as they are; an explicit choice lists only that provider."""
    choice = normalize_choice(choice)
    if choice == NATIVE:
        return [("provider", native)] if native is not None else []
    if choice == LOCAL:
        return [item for item in backends if item[0] == "local"]
    if choice == CLOUD:
        return [item for item in backends if item[0] != "local"]
    return ([("provider", native)] if native is not None else []) + list(backends)


def label_for(provider_id: str) -> str:
    """The word the prompt uses for a provider: native, local or cloud."""
    return {"provider": NATIVE, "local": LOCAL, "imagine": CLOUD}.get(provider_id, provider_id or "")
