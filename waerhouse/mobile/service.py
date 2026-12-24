"""Qt-facing wrapper. The server thread reports status through a signal."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from waerhouse.mobile.runtime import MobileRuntime


class MobileService(QObject):
    """Start and stop the phone server without restarting Waerhouse."""

    changed = Signal()

    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.runtime = MobileRuntime(host)
        self.runtime.on_change = self._emit

    def _emit(self) -> None:
        self.changed.emit()

    def snapshot(self) -> dict:
        return self.runtime.snapshot()

    def save_and_apply(self, fields: dict) -> dict:
        self.runtime.host.store.save_settings(dict(fields or {}))
        settings = self.runtime.host.store.settings()
        return self.runtime.apply(settings)

    def restore(self) -> dict:
        """Start the server when it was left on. A failure stays in the status line."""
        try:
            settings = self.runtime.host.store.settings()
        except Exception:
            return self.snapshot()
        if not settings.get("mobile_enabled"):
            return self.snapshot()
        return self.runtime.apply(settings)

    def revoke(self, device_id: str) -> bool:
        removed = self.runtime.auth.revoke(device_id)
        if removed:
            self.runtime.drop_device(device_id)
        self.changed.emit()
        return removed

    def stop(self) -> None:
        self.runtime.stop()
        self.changed.emit()
