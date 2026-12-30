"""Optional GitHub token for the private dev repo. Never logged or returned to a UI."""

from __future__ import annotations

import os

from waerhouse.secrets import SERVICE

KEYRING_USER = "github_update"
ENV_NAMES = ("WAERHOUSE_GITHUB_TOKEN", "GITHUB_TOKEN")


def github_token() -> str:
    """Env first, then the OS keyring. Empty when neither has a token."""
    for name in ENV_NAMES:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    try:
        import keyring

        value = (keyring.get_password(SERVICE, KEYRING_USER) or "").strip()
    except Exception:
        return ""
    return value
