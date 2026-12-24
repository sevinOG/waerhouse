"""Undo UTF-8 text that was read as latin-1 or cp1252 ('Whatâ\x80\x99s', 'thanksâ€”glad').

Replies stored while the llama.cpp stream was decoded as latin-1 kept that mojibake in the room. A model reads the
room as its history and copies the broken characters into new replies, so the damage spread after the decoding fix.
Each broken sequence (a lead character plus the right number of continuation characters) is turned back into
bytes and decoded as UTF-8. It is replaced only when that decoding succeeds. Other text is left as it is."""

from __future__ import annotations

import re

_CONT: dict[str, int] = {}
for _b in range(0x80, 0xC0):
    _CONT[chr(_b)] = _b  # latin-1: C1 controls and U+00A0..U+00BF
    try:
        _CONT.setdefault(bytes([_b]).decode("cp1252"), _b)  # cp1252: € ‚ … ’ “ ” – — ™ ...
    except UnicodeDecodeError:
        pass
_CONT_CLASS = "".join(re.escape(c) for c in _CONT)
_RUN = re.compile(f"[\u00c2-\u00f4][{_CONT_CLASS}]{{1,3}}")


def _need(lead: int) -> int:
    return 1 if lead < 0xE0 else 2 if lead < 0xF0 else 3


def fix_mojibake(text: str) -> str:
    if not text or not isinstance(text, str) or not _RUN.search(text):
        return text

    def repl(match: re.Match) -> str:
        run = match.group(0)
        lead = ord(run[0])
        need = _need(lead)
        if len(run) - 1 < need:
            return run
        raw = bytes([lead] + [_CONT[c] for c in run[1:1 + need]])
        try:
            char = raw.decode("utf-8")
        except UnicodeDecodeError:
            return run
        return char + run[1 + need:]

    return _RUN.sub(repl, text)
