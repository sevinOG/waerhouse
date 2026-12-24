"""Ask the user before every shell command. Called from the host thread."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox


class ConfirmBridge(QObject):
    """Injectable confirm callback. Tests pass a lambda that returns False instead."""

    _ask = Signal(str)

    def __init__(self):
        super().__init__()
        self._gate = threading.Lock()
        self._holder: dict = {}
        self._ask.connect(self._on_ask)

    def __call__(self, command: str) -> bool:
        if QApplication.instance() is None:
            return False
        done = threading.Event()
        holder = {"ok": False, "done": done}
        with self._gate:
            self._holder = holder
            self._ask.emit(command or "")
            done.wait(120)
            return bool(holder.get("ok"))

    def _on_ask(self, command: str) -> None:
        holder = self._holder
        answer = QMessageBox.question(
            None,
            "Allow shell",
            "Run this command in the agent workspace?\n\n" + (command or ""),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        holder["ok"] = answer == QMessageBox.StandardButton.Yes
        done = holder.get("done")
        if done is not None:
            done.set()
