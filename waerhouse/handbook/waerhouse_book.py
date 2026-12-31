"""Default Waerhouse Handbook singleton combining markdown architecture docs + live tool reference."""

from __future__ import annotations

from pathlib import Path

from waerhouse.handbook.engine import Handbook
from waerhouse.handbook.tool_ref import build_tool_sections, resolve_tool_section

CONTENT_DIR = Path(__file__).resolve().parent / "content"

_DEFAULT: Handbook | None = None


def default_handbook(*, reload: bool = False) -> Handbook:
    global _DEFAULT
    if _DEFAULT is None or reload:
        book = Handbook.from_markdown_dir(
            CONTENT_DIR,
            name="Waerhouse Handbook",
            category_order=("Architecture", "Tool Reference"),
        )
        book.register_provider(build_tool_sections)
        book.register_resolver(resolve_tool_section)
        _DEFAULT = book
    return _DEFAULT
