"""GGUF alias helpers. Waerhouse ships no models and has no default model download manifest."""

from __future__ import annotations

import os
import re
from pathlib import Path

# Public builds ship no default hero-model manifest; users bring their own GGUF or API provider.
HERO_DEFAULT: dict | None = None

_SPLIT = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)


def alias_for(filename: str) -> str:
    """The same alias discover() would give a file: the stem, without a split-file suffix."""
    stem = Path(str(filename or "")).name
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    return _SPLIT.sub("", stem)


def first_alias(settings: dict | None) -> str:
    """The first discovered GGUF alias, or ''. Tests set WAERHOUSE_NO_STRAY_SCAN so this does not walk the disk."""
    if os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):
        return ""
    from waerhouse.runtime.gguf import discover

    try:
        entries = discover(dict(settings or {}))
    except Exception:
        return ""
    for entry in entries:
        alias = str(getattr(entry, "alias", "") or "")
        if alias:
            return alias
    return ""
