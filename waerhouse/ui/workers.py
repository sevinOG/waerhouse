"""Background workers so the window never blocks on the host."""

from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal


class CallThread(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self.done.emit(self._fn())
        except Exception as exc:
            self.failed.emit(_public_failure(exc))


def _public_failure(exc: BaseException) -> str:
    text = str(exc or "")
    if "not_available" in text:
        return "Not available."
    return text[:700]


class EventThread(QThread):
    got = Signal(object)  # object, not dict: PySide6 copies a dict signal to QVariantMap (str keys only)

    def __init__(self, client, stop: threading.Event):
        super().__init__()
        self._client = client
        self._stop = stop

    def run(self) -> None:
        try:
            for event in self._client.events(self._stop):
                if self._stop.is_set():
                    break
                self.got.emit(event)
        except Exception:
            return
