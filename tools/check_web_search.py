#!/usr/bin/env python3
"""Optional live check of web_search and web_fetch. Not part of the pytest suite.

Run from the repo root:

    python tools/check_web_search.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from waerhouse.tools.builtin import (  # noqa: E402
    clear_web_caches,
    tool_web_fetch,
    tool_web_search,
)

QUERIES = (
    "moon formation giant impact",
    "AI trends 2024",
    "Sustainable architecture",
)
FETCH_URLS = (
    "https://en.wikipedia.org/wiki/Giant-impact_hypothesis",
    "https://www.space.com/19275-moon-formation.html",
    "https://science.nasa.gov/moon/formation/",
)


def main() -> int:
    clear_web_caches()
    failed = 0
    print("== web_search ==")
    for query in QUERIES:
        result = tool_web_search({"allow_search": True}, {"query": query})
        preview = " ".join(result.text.split())
        ok = result.ran and "No results." not in result.text and "Search failed" not in result.text
        print(f"{'OK' if ok else 'FAIL'}  {query!r}  status={result.status or 'ok'}  {preview[:220]}")
        failed += not ok
    print("\n== web_fetch ==")
    for url in FETCH_URLS:
        result = tool_web_fetch({"allow_fetch": True}, {"url": url})
        preview = " ".join(result.text.split())
        ok = result.ran and "Theia" in result.text and "Join our community" not in result.text
        print(f"{'OK' if ok else 'FAIL'}  {url}  status={result.status or 'ok'}  {preview[:220]}")
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
