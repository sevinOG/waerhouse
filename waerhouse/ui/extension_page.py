"""Generic desktop host page for standalone HTTP Waerhouse extensions."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from waerhouse.extensions import Extension


class ExtensionHostPage(QWidget):
    """Fallback desktop tab for an external HTTP extension without a custom Qt widget."""

    def __init__(self, ext: Extension, parent=None):
        super().__init__(parent)
        self.ext = ext
        self.setObjectName(f"extensionPage_{ext.id}")
        self._pending: list[tuple[bool, str]] = []
        self._lock = threading.Lock()
        self._checking = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        card = QFrame()
        card.setProperty("card", "true")
        box = QVBoxLayout(card)
        box.setContentsMargins(16, 14, 16, 14)
        box.setSpacing(8)

        title = QLabel(ext.label)
        title.setStyleSheet("font-size: 18px; font-weight: 600;")
        box.addWidget(title)

        if ext.description:
            desc = QLabel(ext.description)
            desc.setWordWrap(True)
            desc.setStyleSheet("color: #9aa4b2;")
            box.addWidget(desc)

        self.status_label = QLabel("Checking standalone service...")
        self.status_label.setObjectName("extensionStatusLabel")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        box.addWidget(self.status_label)

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color: #9aa4b2;")
        box.addWidget(self.detail_label)

        row = QHBoxLayout()
        self.retry_btn = QPushButton("Retry")
        self.retry_btn.clicked.connect(self.refresh)
        row.addWidget(self.retry_btn)
        row.addStretch(1)
        box.addLayout(row)

        root.addWidget(card)
        root.addStretch(1)

        self._drain_timer = QTimer(self)
        self._drain_timer.setInterval(150)
        self._drain_timer.timeout.connect(self._drain)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(5000)
        self._poll_timer.timeout.connect(self.refresh)
        self._poll_timer.start()
        self.refresh()

    def refresh(self) -> None:
        if not self.ext.base_url:
            self.status_label.setText('<span style="color:#3ecf8e;">●</span> Active (in-process extension)')
            self.detail_label.setText("")
            return
        if self._checking:
            return
        self._checking = True
        url = self.ext.base_url + self.ext.health_path

        def _probe():
            try:
                with urllib.request.urlopen(url, timeout=2.5) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    ok = 200 <= resp.status < 300
                    detail = raw[:300]
                    try:
                        data = json.loads(raw)
                        if isinstance(data, dict):
                            detail = ", ".join(f"{k}={v}" for k, v in list(data.items())[:6])
                    except Exception:
                        pass
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                ok = False
                detail = f"Start the standalone {self.ext.label} app ({self.ext.base_url}). ({type(exc).__name__})"
            with self._lock:
                self._pending.append((ok, detail))

        threading.Thread(target=_probe, daemon=True).start()
        if not self._drain_timer.isActive():
            self._drain_timer.start()

    def _drain(self) -> None:
        with self._lock:
            items = list(self._pending)
            self._pending.clear()
        if not items:
            return
        self._checking = False
        self._drain_timer.stop()
        ok, detail = items[-1]
        if ok:
            self.status_label.setText(f'<span style="color:#3ecf8e;">●</span> Online · {self.ext.base_url}')
        else:
            self.status_label.setText(f'<span style="color:#ef5b5b;">●</span> Offline · {self.ext.label} is not running')
        self.detail_label.setText(detail)
