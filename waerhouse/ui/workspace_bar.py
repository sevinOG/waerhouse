"""Room header: workspace path, Browse, Reset, and the Sandbox toggle."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from waerhouse.ui.theme import AMBER


class WorkspaceBar(QWidget):
    browse_clicked = Signal()
    reset_clicked = Signal()
    sandbox_toggled = Signal(bool)

    def __init__(self, parent=None, *, sandbox: bool = True):
        super().__init__(parent)
        self.setObjectName("workspaceBar")
        row = QHBoxLayout(self)
        # The room header keeps side inset; a compact form (Lab Training) passes sandbox=False.
        row.setContentsMargins(0 if not sandbox else 16, 0, 0 if not sandbox else 16, 6)
        row.setSpacing(8)
        self.path = QLabel("Workspace")
        self.path.setObjectName("workspacePath")
        self.path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path.setMinimumWidth(0)
        self.path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.path, 1)
        self.badge = QLabel("Full computer access")
        self.badge.setObjectName("fullAccessBadge")
        self.badge.setStyleSheet(
            f"color: {AMBER}; background: transparent; border: 1px solid {AMBER}; padding: 1px 6px;"
        )
        self.badge.setToolTip("This room's file tools and shell can reach the whole computer.")
        self.badge.hide()
        row.addWidget(self.badge)
        self.browse = QPushButton("Browse…")
        self.browse.setToolTip("Choose this room's workspace folder.")
        self.browse.clicked.connect(self.browse_clicked.emit)
        self.reset = QPushButton("Reset to default")
        self.reset.setToolTip("Use this room's own folder under workspaces.")
        self.reset.clicked.connect(self.reset_clicked.emit)
        self.sandbox = QPushButton("Sandbox")
        self.sandbox.setCheckable(True)
        self.sandbox.setChecked(True)
        self.sandbox.setToolTip("Locked: file tools stay inside the workspace and the shell is off.")
        self.sandbox.clicked.connect(self._toggled)
        for button in (self.browse, self.reset, self.sandbox):
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            # Ignored let the stretched path label take every pixel, so the buttons drew at zero width.
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row.addWidget(self.browse)
        row.addWidget(self.reset)
        row.addWidget(self.sandbox)
        if not sandbox:
            self.sandbox.hide()
            self.badge.hide()
        self._full = ""

    def set_path(self, path: str) -> None:
        self._full = str(path or "")
        shown = self._full
        if len(shown) > 48:
            shown = "…" + shown[-47:]
        self.path.setText(shown or "Workspace")
        self.path.setToolTip(self._full)

    def set_locked(self, locked: bool) -> None:
        self.sandbox.blockSignals(True)
        self.sandbox.setChecked(bool(locked))
        self.sandbox.blockSignals(False)
        self.badge.setVisible(not locked)
        if locked:
            self.sandbox.setToolTip("Locked: file tools stay inside the workspace and the shell is off.")
        else:
            self.sandbox.setToolTip("Unlocked: file tools and the shell can reach the whole computer.")

    def _toggled(self, checked: bool) -> None:
        self.set_locked(checked)
        self.sandbox_toggled.emit(bool(checked))


def room_marker(locked: bool) -> str:
    return "" if locked else "● "
