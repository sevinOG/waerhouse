"""Build channel for the in-app update check.

Default is always the public channel: GitHub releases and tags of
sevinOG/waerhouse, with no authentication. The private dev repo
channel is optional and secondary. Turn it on only with
WAERHOUSE_UPDATE_CHANNEL=dev. A private install (WAERHOUSE_PUBLIC_BUILD=0)
still checks the public repo unless that override is set, so dropping the
dev repo later does not strand the updater.
"""

from __future__ import annotations

import os

PUBLIC_REPO = "sevinOG/waerhouse"
DEV_REPO = "sevinOG/waerhouse-dev"
PUBLIC = "public"
DEV = "dev"


def channel() -> str:
    raw = (os.environ.get("WAERHOUSE_UPDATE_CHANNEL") or "").strip().lower()
    if raw == DEV:
        return DEV
    return PUBLIC


def repo_for(name: str | None = None) -> str:
    picked = (name or channel()).strip().lower()
    return DEV_REPO if picked == DEV else PUBLIC_REPO


def needs_auth(name: str | None = None) -> bool:
    return (name or channel()) == DEV
