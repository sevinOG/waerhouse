"""Waerhouse installer and uninstaller window."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import install as install_mod
from ..core import uninstall as uninstall_mod
from ..core.layout import APP_NAME, default_install_dir, user_data_dir


def brand_icon() -> QIcon:
    from ..core.layout import bundle_dir

    for candidate in (
        bundle_dir() / "assets" / "icon.png",
        bundle_dir() / "assets" / "waerhouse.ico",
        bundle_dir().parent / "waerhouse" / "assets" / "icon.png",
    ):
        if candidate.is_file():
            pix = QPixmap(str(candidate))
            if not pix.isNull():
                return QIcon(pix)
    return QIcon()


class InstallWorker(QThread):
    logged = Signal(str)
    progressed = Signal(int, str)
    finished_ok = Signal(bool)

    def __init__(self, opts: install_mod.InstallOptions):
        super().__init__()
        self.opts = opts

    def run(self) -> None:
        worker = install_mod.Installer(self.logged.emit, self.progressed.emit)
        self.finished_ok.emit(worker.install(self.opts))


class UninstallWorker(QThread):
    logged = Signal(str)
    progressed = Signal(int, str)
    finished_ok = Signal(bool)

    def __init__(self, install_dir: Path, remove_data: bool):
        super().__init__()
        self.install_dir = install_dir
        self.remove_data = remove_data

    def run(self) -> None:
        worker = uninstall_mod.Uninstaller(self.logged.emit, self.progressed.emit)
        self.finished_ok.emit(worker.uninstall(self.install_dir, self.remove_data))


class InstallerWindow(QWidget):
    def __init__(self, uninstall_mode: bool = False, install_dir: str | None = None):
        super().__init__()
        self.uninstall_mode = uninstall_mode
        self.worker = None
        self.started = 0.0
        self.setWindowTitle(f"{APP_NAME} {'Uninstaller' if uninstall_mode else 'Installer'}")
        self.setWindowIcon(brand_icon())
        self.resize(640, 480)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        header = QHBoxLayout()
        logo = QLabel()
        pix = brand_icon().pixmap(40, 40)
        if not pix.isNull():
            logo.setPixmap(pix)
        header.addWidget(logo)
        title = QLabel(f"{APP_NAME} {'Uninstaller' if uninstall_mode else 'Setup'}")
        title.setObjectName("TitleLabel")
        header.addWidget(title)
        header.addStretch(1)
        root.addLayout(header)

        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        self.pages.addWidget(self._uninstall_page(install_dir) if uninstall_mode else self._options_page(install_dir))
        self.pages.addWidget(self._progress_page())
        self.pages.addWidget(self._finish_page())

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    # --- pages -------------------------------------------------------------
    def _options_page(self, install_dir: str | None) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        intro = QLabel(
            "Installs Waerhouse for your user account only. No administrator rights are needed.\n"
            "Python packages are installed into a private environment. No AI models are included; "
            "you connect or add your own."
        )
        intro.setWordWrap(True)
        intro.setObjectName("MutedLabel")
        lay.addWidget(intro)
        lay.addSpacing(10)
        lay.addWidget(QLabel("Install folder"))
        row = QHBoxLayout()
        self.dir_edit = QLineEdit(install_dir or str(default_install_dir()))
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.dir_edit, 1)
        row.addWidget(browse)
        lay.addLayout(row)
        lay.addSpacing(8)
        self.desktop_box = QCheckBox("Create a desktop shortcut")
        self.desktop_box.setChecked(True)
        self.start_box = QCheckBox("Create Start menu shortcuts")
        self.start_box.setChecked(True)
        self.public_box = QCheckBox("Public build (trading features off)")
        self.public_box.setChecked(True)
        self.public_box.setToolTip("Leave this on unless you were told to turn it off.")
        for box in (self.desktop_box, self.start_box, self.public_box):
            lay.addWidget(box)
        lay.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.close)
        self.install_btn = QPushButton("Install")
        self.install_btn.setObjectName("Primary")
        self.install_btn.clicked.connect(self._start_install)
        buttons.addWidget(cancel)
        buttons.addWidget(self.install_btn)
        lay.addLayout(buttons)
        return page

    def _uninstall_page(self, install_dir: str | None) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        self.uninstall_dir = uninstall_mod.detect_install_dir(install_dir)
        where = str(self.uninstall_dir) if self.uninstall_dir else "(no install found)"
        text = QLabel(
            f"Remove Waerhouse from:\n{where}\n\nYour chats, settings and keys in\n{user_data_dir()}\n"
            "are kept unless you tick the box below."
        )
        text.setWordWrap(True)
        lay.addWidget(text)
        self.remove_data_box = QCheckBox("Also delete my Waerhouse data (chats, settings, saved keys)")
        lay.addWidget(self.remove_data_box)
        lay.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.close)
        self.uninstall_btn = QPushButton("Uninstall")
        self.uninstall_btn.setObjectName("Primary")
        self.uninstall_btn.setEnabled(self.uninstall_dir is not None)
        self.uninstall_btn.clicked.connect(self._start_uninstall)
        buttons.addWidget(cancel)
        buttons.addWidget(self.uninstall_btn)
        lay.addLayout(buttons)
        return page

    def _progress_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        self.status = QLabel("Working...")
        lay.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        lay.addWidget(self.bar)
        self.elapsed = QLabel("")
        self.elapsed.setObjectName("MutedLabel")
        lay.addWidget(self.elapsed)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        lay.addWidget(self.log_view, 1)
        return page

    def _finish_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        self.finish_label = QLabel("")
        self.finish_label.setWordWrap(True)
        lay.addWidget(self.finish_label)
        self.launch_box = QCheckBox("Start Waerhouse now")
        self.launch_box.setChecked(True)
        self.launch_box.setVisible(not self.uninstall_mode)
        lay.addWidget(self.launch_box)
        lay.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.close_btn = QPushButton("Close")
        self.close_btn.setObjectName("Primary")
        self.close_btn.clicked.connect(self._finish_close)
        buttons.addWidget(self.close_btn)
        lay.addLayout(buttons)
        return page

    # --- actions ----------------------------------------------------------
    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Choose install folder", self.dir_edit.text())
        if chosen:
            path = Path(chosen)
            if path.name.lower() != APP_NAME.lower():
                path = path / APP_NAME
            self.dir_edit.setText(str(path))

    def _begin_progress(self) -> None:
        self.pages.setCurrentIndex(1)
        self.started = time.time()
        self.timer.start(500)

    def _tick(self) -> None:
        secs = int(time.time() - self.started)
        self.elapsed.setText(f"Elapsed {secs // 60}:{secs % 60:02d}. Downloading can take a few minutes.")

    def _append(self, line: str) -> None:
        self.log_view.appendPlainText(line)

    def _on_progress(self, pct: int, msg: str) -> None:
        if pct < 0:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, 100)
            self.bar.setValue(pct)
        if msg:
            self.status.setText(msg)

    def _start_install(self) -> None:
        opts = install_mod.InstallOptions(
            install_dir=self.dir_edit.text().strip(),
            desktop_shortcut=self.desktop_box.isChecked(),
            start_menu_shortcut=self.start_box.isChecked(),
            public_build=self.public_box.isChecked(),
        )
        try:
            install_mod.check_install_dir(Path(opts.install_dir))
        except RuntimeError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self.install_dir = Path(opts.install_dir)
        self._begin_progress()
        self.worker = InstallWorker(opts)
        self._connect(self.worker)
        self.worker.start()

    def _start_uninstall(self) -> None:
        self.install_dir = self.uninstall_dir
        self._begin_progress()
        self.worker = UninstallWorker(self.uninstall_dir, self.remove_data_box.isChecked())
        self._connect(self.worker)
        self.worker.start()

    def _connect(self, worker) -> None:
        worker.logged.connect(self._append)
        worker.progressed.connect(self._on_progress)
        worker.finished_ok.connect(self._done)

    def _done(self, ok: bool) -> None:
        self.timer.stop()
        self.pages.setCurrentIndex(2)
        if self.uninstall_mode:
            self.finish_label.setText("Waerhouse was removed." if ok else "Uninstall did not finish. See the log.")
            self.launch_box.setVisible(False)
        elif ok:
            self.finish_label.setText(
                f"Waerhouse is installed in\n{self.install_dir}\n\n"
                "Open it from the Start menu or desktop shortcut. It starts with no console window."
            )
        else:
            self.finish_label.setText("Install did not finish. Go back to the log for details.")
            self.launch_box.setVisible(False)
        self.ok = ok

    def _finish_close(self) -> None:
        if not self.uninstall_mode and getattr(self, "ok", False) and self.launch_box.isChecked():
            try:
                install_mod.launch_installed(self.install_dir)
            except Exception:
                pass
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker is not None and self.worker.isRunning():
            event.ignore()
            return
        super().closeEvent(event)
