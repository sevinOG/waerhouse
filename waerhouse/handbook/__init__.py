"""Reusable handbook engine and Waerhouse encyclopedia tools.

The core engine (waerhouse.handbook.engine) has no Waerhouse-specific imports so
other apps (such as Eche) can reuse it with their own markdown directory and tool
registry provider.
"""

from __future__ import annotations

from waerhouse.handbook.engine import Handbook, SearchHit, Section, load_markdown_dir, load_markdown_file
from waerhouse.handbook.tools import HANDBOOK_TOOLS, install_handbook_tools
from waerhouse.handbook.waerhouse_book import default_handbook

__all__ = [
    "HANDBOOK_TOOLS",
    "Handbook",
    "SearchHit",
    "Section",
    "default_handbook",
    "install_handbook_tools",
    "load_markdown_dir",
    "load_markdown_file",
]
