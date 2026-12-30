"""Slim, dismissible 'update available' banner for the desktop window."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from waerhouse.ui.theme import ACCENT, BG_ELEVATED, TEXT, TEXT_BRIGHT


class UpdateBanner(QWidget):
    update_clicked = Signal()
    rollback_clicked = Signal()
    dismissed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("updateBanner")
        self.setVisible(False)
        self.setFixedHeight(36)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            f"""
            QWidget#updateBanner {{
                background-color: {BG_ELEVATED};
                border-bottom: 1px solid #28263b;
            }}
            QLabel#updateBannerText {{
                color: {TEXT_BRIGHT};
                background: transparent;
                font-size: 12px;
            }}
            QPushButton#updateBannerGo {{
                background-color: {ACCENT};
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 4px 12px;
                font-weight: 650;
            }}
            QPushButton#updateBannerGo:disabled {{
                background-color: #3a3458;
                color: {TEXT};
            }}
            QPushButton#updateBannerDismiss, QPushButton#updateBannerRollback {{
                background: transparent;
                color: {TEXT};
                border: 1px solid #35324a;
                border-radius: 6px;
                padding: 4px 10px;
            }}
            """
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 4, 12, 4)
        row.setSpacing(8)
        self.label = QLabel("")
        self.label.setObjectName("updateBannerText")
        self.label.setWordWrap(False)
        self.update_btn = QPushButton("Update")
        self.update_btn.setObjectName("updateBannerGo")
        self.update_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rollback_btn = QPushButton("Roll back")
        self.rollback_btn.setObjectName("updateBannerRollback")
        self.rollback_btn.setVisible(False)
        self.dismiss_btn = QPushButton("Dismiss")
        self.dismiss_btn.setObjectName("updateBannerDismiss")
        row.addWidget(self.label, 1)
        row.addWidget(self.rollback_btn)
        row.addWidget(self.update_btn)
        row.addWidget(self.dismiss_btn)
        self.update_btn.clicked.connect(self.update_clicked.emit)
        self.rollback_btn.clicked.connect(self.rollback_clicked.emit)
        self.dismiss_btn.clicked.connect(self._dismiss)
        self._state: dict = {}

    def _dismiss(self) -> None:
        self.setVisible(False)
        self.dismissed.emit()

    def apply_state(self, state: dict | None) -> None:
        state = dict(state or {})
        self._state = state
        job = state.get("job") or {}
        phase = str(job.get("phase") or "idle")
        failed_text = f"{job.get('error') or ''} {job.get('line') or ''}".lower()
        # "Already up to date" is not a failure; a dismissed failure stays hidden.
        failed = phase == "failed" and "already up to date" not in failed_text and state.get("failed") is not False
        running = phase == "running"
        show = running or (bool(state.get("show")) and bool(state.get("available"))) or failed
        self.setVisible(show)
        if not show:
            return
        message = str(state.get("message") or "")
        if not message and state.get("latest"):
            message = f"Update available: {state.get('latest')}"
        self.label.setText(message)
        busy = bool(state.get("busy"))
        self.update_btn.setEnabled(not running and not busy and bool(state.get("available")))
        self.update_btn.setVisible(bool(state.get("available")) or running)
        self.update_btn.setText("Updating…" if running else "Update")
        self.rollback_btn.setVisible(bool(state.get("can_rollback")) and not running)
        self.dismiss_btn.setEnabled(not running)
        self.dismiss_btn.setVisible(not running)

    def current_state(self) -> dict:
        return dict(self._state)


def attach_update_banner(window) -> UpdateBanner:
    banner = UpdateBanner(window)
    window.update_banner = banner
    return banner
