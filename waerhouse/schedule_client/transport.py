"""Pluggable transport for the scheduling client.

The contract transport is HTTP + SSE with a Bearer token. A signed-file
transport is also provided so a later HMAC bridge can plug in without
changing ``SchedulerClient``. Tokens and signatures are never logged.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Protocol


class Transport(Protocol):
    async def start(self) -> None: ...

    async def close(self) -> None: ...

    async def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]: ...

    def events(self, *, client_id: str, since: int = 0) -> AsyncIterator[dict]: ...
