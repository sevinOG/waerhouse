"""Strip GitHub tokens and bearer credentials from any string that might be shown or logged."""

from __future__ import annotations

import re

_BEARER = re.compile(r"(?i)(bearer\s+)(\S+)")
_TOKEN_EQ = re.compile(r"(?i)((?:access[_-]?token|github[_-]?token|token)\s*[=:]\s*)(\S+)")
_GH = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{8,}\b")
_AUTH = re.compile(r"(?i)(authorization\s*[:=]\s*)(\S+(?:\s+\S+)?)")


def redact(text, token: str = "") -> str:
    """Return text with the given token and common credential shapes replaced by [redacted]."""
    out = str(text or "")
    secret = str(token or "")
    if secret:
        out = out.replace(secret, "[redacted]")
    out = _BEARER.sub(r"\1[redacted]", out)
    out = _TOKEN_EQ.sub(r"\1[redacted]", out)
    out = _AUTH.sub(r"\1[redacted]", out)
    out = _GH.sub("[redacted]", out)
    return out
