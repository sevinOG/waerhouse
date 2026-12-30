"""Build-time and config feature switches for Waerhouse.

Public builds exclude:
- Hero's GGUF model download tool and host download endpoints (waerhouse/runtime/download.py, gguf_tool.py).
- Video-to-audio (waerhouse/localgen/v2a/, waerhouse/localgen/audio_run.py).

External apps (such as the private standalone Trade app) plug into Waerhouse via
waerhouse.extensions rather than living in this repository.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Mapping

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

# Files dropped when exporting the public build (documented in docs/PUBLIC_EXPORT.md).
PUBLIC_EXPORT_DROP_FILES: tuple[str, ...] = (
    "waerhouse/runtime/download.py",
    "waerhouse/runtime/gguf_tool.py",
    "tests/test_runtime_download.py",
    "tests/test_hero_download_gguf.py",
    "waerhouse/localgen/v2a/",
    "waerhouse/localgen/audio_run.py",
    "tests/test_v2a_audio.py",
    "tests/test_v2a_layering.py",
    "waerhouse/media/",
    "waerhouse/ui/media_page.py",
    "mobile_web/js/media.js",
    "tests/test_media_editor.py",
)


def _env_flag(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return None


def is_public_build() -> bool:
    """True unless WAERHOUSE_PUBLIC_BUILD is explicitly set to a falsy value."""
    flag = _env_flag("WAERHOUSE_PUBLIC_BUILD")
    if flag is not None:
        return flag
    return True


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def gguf_download_package_present() -> bool:
    """True when waerhouse.runtime.download exists without importing it."""
    return _module_present("waerhouse.runtime.download")


def gguf_download_enabled(settings: Mapping | None = None) -> bool:
    """Whether Hero's GGUF model download tool and host download endpoints are active."""
    if not gguf_download_package_present():
        return False
    pub = _env_flag("WAERHOUSE_PUBLIC_BUILD")
    if pub is True:
        return False
    if pub is False:
        return True
    explicit = _env_flag("WAERHOUSE_ENABLE_GGUF_DOWNLOAD")
    if explicit is not None:
        return explicit
    if isinstance(settings, Mapping):
        feats = settings.get("features")
        if isinstance(feats, Mapping) and "gguf_download" in feats:
            return bool(feats.get("gguf_download"))
    return True


def video_to_audio_package_present() -> bool:
    """True when waerhouse.localgen.v2a exists without importing it."""
    return _module_present("waerhouse.localgen.v2a")


def video_to_audio_enabled(settings: Mapping | None = None) -> bool:
    """Whether video-to-audio generation is active."""
    if not video_to_audio_package_present():
        return False
    pub = _env_flag("WAERHOUSE_PUBLIC_BUILD")
    if pub is True:
        return False
    if pub is False:
        return True
    explicit = _env_flag("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO")
    if explicit is not None:
        return explicit
    if isinstance(settings, Mapping):
        feats = settings.get("features")
        if isinstance(feats, Mapping) and "video_to_audio" in feats:
            return bool(feats.get("video_to_audio"))
    return True


def media_editor_package_present() -> bool:
    """True when waerhouse.media exists without importing it."""
    return _module_present("waerhouse.media")


def media_editor_enabled(settings: Mapping | None = None) -> bool:
    """Whether the Media tab, video-editing agent tools, and mobile media endpoints are active."""
    if not media_editor_package_present():
        return False
    pub = _env_flag("WAERHOUSE_PUBLIC_BUILD")
    if pub is True:
        return False
    if pub is False:
        return True
    explicit = _env_flag("WAERHOUSE_ENABLE_MEDIA_EDITOR")
    if explicit is not None:
        return explicit
    if isinstance(settings, Mapping):
        feats = settings.get("features")
        if isinstance(feats, Mapping) and bool(feats.get("media_editor")):
            return True
        if bool(settings.get("media_editor_enabled")):
            return True
        if isinstance(feats, Mapping) and "media_editor" in feats:
            return bool(feats.get("media_editor"))
    return False


def features_dict(settings: Mapping | None = None) -> dict[str, bool]:
    """Feature flags exposed to the desktop UI and phone web UI."""
    return {
        "gguf_download": gguf_download_enabled(settings),
        "video_to_audio": video_to_audio_enabled(settings),
        "media_editor": media_editor_enabled(settings),
    }
