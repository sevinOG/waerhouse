"""Desktop progress dialog and one-time migration banner for standalone apps."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from waerhouse import standalone as sa
from waerhouse.standalone_installer import manager as install_manager
from waerhouse.ui.theme import ACCENT, BG_ELEVATED, TEXT, TEXT_BRIGHT


class StandaloneInstallProgressDialog(QDialog):
    """Progress UI for one-click GitHub installation / adoption of a standalone app."""

    installed = Signal(str)       # app_id
    launch_requested = Signal(str)  # app_id

    def __init__(self, spec: sa.StandaloneSpec, parent=None, *, auto_start: bool = True):
        super().__init__(parent)
        self.spec = spec
        self._finished = False
        self.setObjectName("standaloneInstallProgressDialog")
        self.setWindowTitle(f"Installing {spec.label}")
        self.setMinimumWidth(460)
        self.setStyleSheet(
            f"""
            QDialog#standaloneInstallProgressDialog {{
                background-color: #11131c;
                color: {TEXT_BRIGHT};
            }}
            QLabel {{ color: {TEXT_BRIGHT}; background: transparent; }}
            QProgressBar {{
                background: #1b1826;
                border: 1px solid #2d2742;
                border-radius: 6px;
                text-align: center;
                color: {TEXT_BRIGHT};
                height: 20px;
            }}
            QProgressBar::chunk {{
                background: {ACCENT};
                border-radius: 5px;
            }}
            QPushButton#installLaunchBtn {{
                background-color: {ACCENT};
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }}
            QPushButton#installCloseBtn {{
                background: #231f33;
                color: {TEXT_BRIGHT};
                border: 1px solid #352f4d;
                border-radius: 6px;
                padding: 6px 14px;
            }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        self.title_label = QLabel(f"Installing {spec.label}")
        self.title_label.setStyleSheet("font-size: 17px; font-weight: 600;")
        root.addWidget(self.title_label)

        sub_repo = f"Source: github.com/{spec.repo}" if spec.repo else ""
        self.sub_label = QLabel(sub_repo)
        self.sub_label.setStyleSheet(f"color: {TEXT}; font-size: 12px;")
        root.addWidget(self.sub_label)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        root.addWidget(self.bar)

        self.stage_label = QLabel("Preparing…")
        self.stage_label.setWordWrap(True)
        self.stage_label.setStyleSheet(f"color: {TEXT}; font-size: 13px;")
        root.addWidget(self.stage_label)

        row = QHBoxLayout()
        row.addStretch(1)
        self.launch_btn = QPushButton(f"Launch {spec.label}")
        self.launch_btn.setObjectName("installLaunchBtn")
        self.launch_btn.setVisible(False)
        self.launch_btn.clicked.connect(self._on_launch)
        row.addWidget(self.launch_btn)

        self.close_btn = QPushButton("Close")
        self.close_btn.setObjectName("installCloseBtn")
        self.close_btn.clicked.connect(self.accept)
        row.addWidget(self.close_btn)
        root.addLayout(row)

        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)

        if auto_start:
            self.start()

    def start(self) -> None:
        install_manager().start_install(self.spec)
        self._timer.start()
        self._poll()

    def set_snapshot(self, state: dict) -> None:
        phase = str(state.get("phase") or "idle")
        pct = int(state.get("progress") or 0)
        msg = str(state.get("message") or state.get("stage") or "")
        self.bar.setValue(max(0, min(100, pct)))
        if msg:
            self.stage_label.setText(msg)
        if phase in ("completed", "adopted"):
            self.title_label.setText(
                f"{self.spec.label} connected" if phase == "adopted" else f"{self.spec.label} installed"
            )
            self.launch_btn.setVisible(True)
            if not self._finished:
                self._finished = True
                self._timer.stop()
                self.installed.emit(self.spec.key)
        elif phase == "failed":
            self.title_label.setText(f"Could not install {self.spec.label}")
            self.stage_label.setStyleSheet("color: #fca5a5; font-size: 13px;")
            self._finished = True
            self._timer.stop()

    def _poll(self) -> None:
        self.set_snapshot(install_manager().status(self.spec.key))

    def _on_launch(self) -> None:
        self.launch_requested.emit(self.spec.key)
        self.accept()


class StandaloneMigrationBanner(QWidget):
    """One-time desktop banner prompting existing Media/Trade users to install or connect standalone apps."""

    install_clicked = Signal(list)  # list[str] of app_ids
    dismissed = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._apps: list[dict] = []
        self.setObjectName("standaloneMigrationBanner")
        self.setVisible(False)
        self.setFixedHeight(38)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            f"""
            QWidget#standaloneMigrationBanner {{
                background-color: {BG_ELEVATED};
                border-bottom: 1px solid #28263b;
            }}
            QLabel#migrationBannerText {{
                color: {TEXT_BRIGHT};
                background: transparent;
                font-size: 12px;
            }}
            QPushButton#migrationBannerGo {{
                background-color: {ACCENT};
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 4px 12px;
                font-weight: 650;
            }}
            QPushButton#migrationBannerDismiss {{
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
        self.label.setObjectName("migrationBannerText")
        self.install_btn = QPushButton("Install")
        self.install_btn.setObjectName("migrationBannerGo")
        self.install_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss_btn = QPushButton("Dismiss")
        self.dismiss_btn.setObjectName("migrationBannerDismiss")
        row.addWidget(self.label, 1)
        row.addWidget(self.install_btn)
        row.addWidget(self.dismiss_btn)
        self.install_btn.clicked.connect(self._on_install)
        self.dismiss_btn.clicked.connect(self._on_dismiss)

    def apply_state(self, data: dict) -> None:
        show = bool(data.get("show")) and bool(data.get("apps"))
        self._apps = list(data.get("apps") or [])
        self.setVisible(show)
        if not show:
            return
        self.label.setText(str(data.get("message") or "Standalone apps now install separately"))
        self.install_btn.setText(str(data.get("action_label") or "Install"))

    def _on_install(self) -> None:
        ids = [str(a.get("id") or "") for a in self._apps if a.get("id")]
        self.install_clicked.emit(ids)

    def _on_dismiss(self) -> None:
        ids = [str(a.get("id") or "") for a in self._apps if a.get("id")]
        self.setVisible(False)
        self.dismissed.emit(ids)
