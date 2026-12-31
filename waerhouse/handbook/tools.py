"""Read-only, always-available handbook tools registered in Waerhouse's tool registry."""

from __future__ import annotations

from waerhouse.handbook.waerhouse_book import default_handbook
from waerhouse.tools.registry import Tool, ToolResult, register

HANDBOOK_TOOLS: tuple[str, ...] = ("handbook", "handbook_search")


def tool_handbook(context, arguments) -> ToolResult:
    args = arguments or {}
    section = str(args.get("section") or "").strip()
    try:
        page = int(args.get("page") or 1)
    except (TypeError, ValueError):
        page = 1
    book = default_handbook()
    text = book.read(section, page=page) if section else book.toc()
    return ToolResult(text=text, ran=True, name="handbook", status="ok")


def tool_handbook_search(context, arguments) -> ToolResult:
    args = arguments or {}
    query = str(args.get("query") or "").strip()
    try:
        limit = int(args.get("limit") or 8)
    except (TypeError, ValueError):
        limit = 8
    book = default_handbook()
    text = book.format_search(query, limit=limit)
    return ToolResult(text=text, ran=True, name="handbook_search", status="ok")


def install_handbook_tools() -> None:
    register(Tool(
        name="handbook",
        description=(
            "Read the Waerhouse Handbook encyclopedia. Call with no arguments to get the Table of Contents "
            "(all architecture sections and live tool categories). Pass section='<id>' to read a section "
            "(paged if long) or section='tool:<name>' to inspect any registered tool's schema and example."
        ),
        handler=tool_handbook,
        parameters={
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "Section id from the TOC, or 'tool:<name>' for a single tool. Omit for TOC.",
                },
                "page": {
                    "type": "integer",
                    "description": "1-based page number for long sections (default 1).",
                },
            },
        },
    ))
    register(Tool(
        name="handbook_search",
        description=(
            "Search the Waerhouse Handbook (architecture docs and all live core/extension tools) using BM25 "
            "keyword ranking. Returns top matching section ids and short snippets."
        ),
        handler=tool_handbook_search,
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords, module name, HTTP route, or tool name to search for.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of hits to return (1-20, default 8).",
                },
            },
            "required": ["query"],
        },
    ))
