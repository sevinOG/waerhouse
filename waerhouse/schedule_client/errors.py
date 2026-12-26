"""Typed errors for the scheduling client."""

from __future__ import annotations


class ScheduleError(Exception):
    """Base error. ``code`` is a stable machine-readable string."""

    def __init__(
        self,
        code: str,
        detail: str = "",
        *,
        request_id: str | None = None,
        retryable: bool = False,
        job_id: str | None = None,
    ):
        self.code = str(code or "error")
        self.detail = str(detail or self.code)
        self.request_id = request_id
        self.retryable = bool(retryable)
        self.job_id = job_id
        super().__init__(self.detail)

    def __str__(self) -> str:
        ident = self.job_id or self.request_id
        if ident:
            return f"{self.code}: {self.detail} ({ident})"
        return f"{self.code}: {self.detail}"


class AuthError(ScheduleError):
    def __init__(self, detail: str = "unauthorized", *, request_id: str | None = None):
        super().__init__("unauthorized", detail, request_id=request_id, retryable=False)


class ConnectionLost(ScheduleError):
    def __init__(self, detail: str = "connection lost", *, request_id: str | None = None):
        super().__init__("client-disconnected", detail, request_id=request_id, retryable=True)


class ProtocolError(ScheduleError):
    def __init__(self, detail: str = "protocol error", *, request_id: str | None = None):
        super().__init__("invalid-request", detail, request_id=request_id, retryable=False)


class Timeout(ScheduleError):
    def __init__(self, detail: str = "timed out", *, request_id: str | None = None):
        super().__init__("timeout", detail, request_id=request_id, retryable=True)


class WaitTimeout(ScheduleError):
    """The wait timer elapsed. The queued job is left in place; nothing is cancelled."""

    def __init__(self, detail: str = "wait timer elapsed", *, request_id: str | None = None, job_id: str | None = None):
        super().__init__("wait_timeout", detail, request_id=request_id, retryable=True, job_id=job_id)
