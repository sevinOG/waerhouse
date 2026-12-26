"""Reusable client for the Waerhouse two-way scheduling protocol.

Stdlib only. A Windows Trade exe can import this package. The matching
JavaScript module in ``js/schedule_client.mjs`` is what an Android WebView
or APK loads.

Wire shapes follow ``docs/SCHEDULER_PROTOCOL.md`` on branch
``wh-sched-contract`` (HTTP + SSE, Bearer auth). The high-level API keeps
the Phase 1 sketch names: ``SchedulerClient.schedule``, ``Job.events``,
``run_when_started``, ``on_clear_idle_weights``, ``on_wait``.

This library is read-only with respect to trading: it has no API keys and
no buy, sell, or order calls.
"""

from waerhouse.schedule_client.client import Job, SchedulerClient, run_when_started
from waerhouse.schedule_client.errors import (
    AuthError,
    ConnectionLost,
    ProtocolError,
    ScheduleError,
    Timeout,
    WaitTimeout,
)
from waerhouse.schedule_client.protocol import PROTOCOL_ID, PROTOCOL_VERSION

__all__ = [
    "PROTOCOL_ID",
    "PROTOCOL_VERSION",
    "AuthError",
    "ConnectionLost",
    "Job",
    "ProtocolError",
    "ScheduleError",
    "SchedulerClient",
    "Timeout",
    "WaitTimeout",
    "run_when_started",
]
