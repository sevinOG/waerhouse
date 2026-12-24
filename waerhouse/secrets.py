"""API keys in the OS keyring. Never written to JSON, logs, or repr.

Service name is "waerhouse". The username is the provider profile id.
If the keyring has no backend, saving is refused. There is no plaintext fallback.
"""

from __future__ import annotations

import re
import unicodedata

import keyring
from keyring.errors import KeyringError

SERVICE = "waerhouse"
_BEARER_PREFIX = re.compile(r"^(?:bearer\s+)+", re.IGNORECASE)
_WRAPS = {'"': '"', "'": "'", "`": "`", "\u201c": "\u201d", "\u2018": "\u2019"}
# Compared after whitespace is removed, so "not set" is "notset".
_PLACEHOLDERS = frozenset({
    "set", "notset", "none", "null", "undefined",
    "leaveblanktokeepthesavedkey",
    "write-onlykeyforthisagent",
    "saved—typetoreplace",
    "saved-typetoreplace",
    "write-only.leaveblanktokeepthesavedkey",
})
_MASK_CHARS = frozenset("•*·.…xX-–—_●○◦∙")


class SecretsError(RuntimeError):
    def __init__(self, message: str = "No keyring backend is available, so the key was not saved."):
        super().__init__(message)


def _unwrap_quotes(text: str) -> str:
    while len(text) >= 2 and _WRAPS.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text


def _without_format_chars(text: str) -> str:
    """Drop a BOM, zero-width characters, and other Unicode format marks."""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def normalize_api_key(value) -> str:
    """The key that should be stored and sent. No surrounding space, quotes, or a pasted ``Bearer `` prefix.

    Internal whitespace and invisible characters are removed. API keys do not contain them, and a leftover
    newline or zero-width character is enough for xAI to answer HTTP 400.
    """
    text = _without_format_chars(str(value or "")).strip()
    text = _unwrap_quotes(text)
    text = _BEARER_PREFIX.sub("", text).strip()
    text = _unwrap_quotes(text)
    return "".join(ch for ch in _without_format_chars(text) if not ch.isspace())


def is_masked_placeholder(key: str) -> bool:
    """True for a status word, a masked hint, or a bullet placeholder. Never treat one as a key."""
    compact = normalize_api_key(key).casefold().strip(".")
    if not compact:
        return False
    if compact in _PLACEHOLDERS:
        return True
    core = compact.lstrip(".…•*")
    if compact[0] in ".…•*" and core.isalnum() and len(core) <= 6 and len(compact) <= 12:
        return True
    return all(ch in _MASK_CHARS for ch in compact)


class Secrets:
    def __init__(self, service: str = SERVICE):
        self.service = service

    def __repr__(self) -> str:
        return f"Secrets(service={self.service!r})"

    def __str__(self) -> str:
        return self.__repr__()

    def set_key(self, profile_id: str, key: str) -> None:
        profile_id = (profile_id or "").strip()
        if not profile_id:
            raise SecretsError("Missing provider profile id.")
        original = str(key or "")
        cleaned = normalize_api_key(original)
        if is_masked_placeholder(cleaned):
            raise SecretsError("That value is not a key, so it was not saved.")
        if not cleaned:
            raise SecretsError("Empty key.")
        try:
            keyring.set_password(self.service, profile_id, cleaned)
        except KeyringError as exc:
            raise SecretsError(
                "No keyring backend is available, so the key was not saved."
            ) from exc
        except Exception as exc:
            raise SecretsError(
                "No keyring backend is available, so the key was not saved."
            ) from exc
        from waerhouse.safety.audit import register_secret

        register_secret(cleaned)
        if original != cleaned:
            register_secret(original)

    def delete_key(self, profile_id: str) -> None:
        try:
            keyring.delete_password(self.service, profile_id)
        except Exception:
            return

    def has_key(self, profile_id: str) -> bool:
        return bool(self.get_key(profile_id))

    def get_key(self, profile_id: str) -> str:
        """Internal use only. Do not log, format, or put this in an error.

        The stored value is normalised on the way out. A masked placeholder is not a key: it is dropped
        and nothing is returned, so it can never be sent.
        """
        profile_id = (profile_id or "").strip()
        try:
            value = keyring.get_password(self.service, profile_id) or ""
        except Exception:
            return ""
        cleaned = normalize_api_key(value)
        if not cleaned or is_masked_placeholder(cleaned):
            if value and profile_id:
                try:
                    keyring.delete_password(self.service, profile_id)
                except Exception:
                    pass
            return ""
        if value != cleaned and profile_id:
            try:
                keyring.set_password(self.service, profile_id, cleaned)
            except Exception:
                pass
        from waerhouse.safety.audit import register_secret

        register_secret(cleaned)
        if value != cleaned:
            register_secret(value)
        return cleaned

    def status_label(self, profile_id: str) -> str:
        return "set" if self.has_key(profile_id) else "not set"


def load_host_token(home_key: str) -> str | None:
    try:
        return keyring.get_password(SERVICE, "host:" + home_key) or None
    except Exception:
        return None


def save_host_token(home_key: str, token: str) -> bool:
    try:
        keyring.set_password(SERVICE, "host:" + home_key, token)
        return True
    except Exception:
        return False
