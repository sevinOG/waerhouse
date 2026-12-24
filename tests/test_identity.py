"""Waerhouse does not carry another product's name. Eche is the bundled bot, so that name stays."""

from __future__ import annotations

import re

from waerhouse.paths import package_dir

FORBIDDEN = re.compile(r"\b(sm0l|sm0k|interface|muse)\b", re.IGNORECASE)
SKIP = {".png", ".pyc", ".pyo"}


def test_package_has_no_forbidden_names():
    root = package_dir()
    hits = []
    for path in root.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix.lower() in SKIP:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for number, line in enumerate(text.splitlines(), 1):
            if FORBIDDEN.search(line):
                hits.append(f"{path.relative_to(root)}:{number}:{line.strip()}")
    assert hits == []
