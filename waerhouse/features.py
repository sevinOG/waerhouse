"""Build-time and config feature switches for Waerhouse.

Public builds exclude:
- The Trading tab, its API routes, and its AI picker thread (waerhouse/trading/).
- Hero's GGUF model download tool and host download endpoints (waerhouse/runtime/download.py, gguf_tool.py).
- Video-to-audio (waerhouse/localgen/v2a/, waerhouse/localgen/audio_run.py).

Private installs keep all three while the public export drops those modules cleanly.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Mapping

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

# Files dropped when exporting the public build (documented in docs/PUBLIC_EXPORT.md).
PUBLIC_EXPORT_DROP_FILES: tuple[str, ...] = (
    "waerhouse/trading/",
    "waerhouse/ui/trading_page.py",
    "waerhouse/ui/ai_picker_panel.py",
    "mobile_web/js/trading.js",
    "tests/test_trading.py",
    "tests/test_ai_picker.py",
    "tests/test_research_shadows.py",
    "tests/fixtures/trading/",
    "waerhouse/runtime/download.py",
    "waerhouse/runtime/gguf_tool.py",
    "tests/test_runtime_download.py",
    "tests/test_hero_download_gguf.py",
    "waerhouse/localgen/v2a/",
    "waerhouse/localgen/audio_run.py",
    "tests/test_v2a_audio.py",
    "tests/test_v2a_layering.py",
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
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return False
    if spec is None:
        return False
    pkg_root = Path(__file__).resolve().parent
    origin = getattr(spec, "origin", None)
    if origin:
        try:
            Path(origin).resolve().relative_to(pkg_root)
        except ValueError:
            return False
    return True


def trading_package_present() -> bool:
    """True when waerhouse.trading exists without importing it."""
    return _module_present("waerhouse.trading")


def trading_enabled(settings: Mapping | None = None) -> bool:
    """Whether the Trading tab, its mobile API routes, and AI picker thread are active."""
    if not trading_package_present():
        return False
    pub = _env_flag("WAERHOUSE_PUBLIC_BUILD")
    if pub is True:
        return False
    if pub is False:
        return True
    explicit = _env_flag("WAERHOUSE_ENABLE_TRADING")
    if explicit is not None:
        return explicit
    if isinstance(settings, Mapping):
        feats = settings.get("features")
        if isinstance(feats, Mapping) and bool(feats.get("trading")):
            return True
        if bool(settings.get("trading_enabled")):
            return True
        if isinstance(feats, Mapping) and "trading" in feats:
            return bool(feats.get("trading"))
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


def features_dict(settings: Mapping | None = None) -> dict[str, bool]:
    """Feature flags exposed to the desktop UI and phone web UI."""
    return {
        "trading": trading_enabled(settings),
        "gguf_download": gguf_download_enabled(settings),
        "video_to_audio": video_to_audio_enabled(settings),
    }
