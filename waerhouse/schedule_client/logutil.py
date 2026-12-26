"""Logging hook with token, signature, and secret redaction."""

from __future__ import annotations

import re
from typing import Any, Callable

LogHook = Callable[..., None]

_BEARER = re.compile(
    r"(?i)((?:authorization\s*[:=]\s*)?bearer\s+)(?!\[redacted\])[^\s'\",}]+"
)
_TOKEN_FIELD = re.compile(
    r'(?i)("?(?:token|sig|signature|pairing_code|pair_code|lease_id)"?\s*[:=]\s*"?)(?!\[redacted\])[^"\s,}]+'
)
_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
_SECRET_KEYS = ("token", "secret", "password", "sig", "authorization", "lease")


def redact(text: str, extra_secrets: list[str] | tuple[str, ...] = ()) -> str:
    """Mask bearer values, token/signature fields, 64-hex signatures, and known secrets."""
    out = str(text)
    for secret in extra_secrets:
        if secret and secret in out:
            out = out.replace(secret, "[redacted]")
    out = _BEARER.sub(lambda m: m.group(1) + "[redacted]", out)
    out = _TOKEN_FIELD.sub(lambda m: m.group(1) + "[redacted]", out)
    return _HEX64.sub("[redacted]", out)


def emit(hook: LogHook | None, level: str, message: str, **fields: Any) -> None:
    if hook is None:
        return
    safe_fields = {}
    secrets: list[str] = []
    for key, value in fields.items():
        low = str(key).lower()
        if any(part in low for part in _SECRET_KEYS):
            safe_fields[key] = "[redacted]"
            if isinstance(value, str) and value:
                secrets.append(value)
            continue
        if isinstance(value, str):
            safe_fields[key] = redact(value)
        else:
            safe_fields[key] = value
    try:
        hook(level, redact(message, secrets), **safe_fields)
    except Exception:
        pass
