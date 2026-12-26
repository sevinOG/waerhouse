"""In-memory transport for unit tests. Never talks to a live host."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Callable


class MemoryTransport:
    def __init__(self, handler: Callable):
        self.handler = handler
        self._queue: asyncio.Queue = asyncio.Queue()
        self._closed = False
        self.requests: list[tuple[str, str, dict | None]] = []

    async def start(self) -> None:
        self._closed = False

    async def close(self) -> None:
        self._closed = True
        await self._queue.put(None)

    async def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        self.requests.append((method, path, body))
        result = self.handler(method, path, body)
        if asyncio.iscoroutine(result):
            result = await result
        return result

    async def push(self, event: dict) -> None:
        await self._queue.put(event)

    async def events(self, *, client_id: str, since: int = 0) -> AsyncIterator[dict]:
        while not self._closed:
            item = await self._queue.get()
            if item is None:
                break
            yield item
