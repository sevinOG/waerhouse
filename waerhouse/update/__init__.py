"""In-app update check and safe updater for Waerhouse.

Public builds watch sevinOG/waerhouse. Private/dev builds can watch the private dev repo.
See docs/UPDATE.md for the channel and version-comparison scheme.
"""

from waerhouse.update.channel import channel, repo_for
from waerhouse.update.check import check_for_update, compare_versions, reset_for_tests
from waerhouse.update.redact import redact
from waerhouse.update.service import (
    banner_state,
    dismiss,
    job_status,
    rollback_now,
    start_update,
)

__all__ = [
    "banner_state",
    "channel",
    "check_for_update",
    "compare_versions",
    "dismiss",
    "job_status",
    "redact",
    "repo_for",
    "reset_for_tests",
    "rollback_now",
    "start_update",
]
