"""Drag side-menu tabs to reorder them, or out of the window to open their standalone app."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from waerhouse import standalone as sa


class StandaloneRunningPage(QWidget):
    """Shown in place of a tab while its standalone app runs on its own."""

    bring_back = Signal()

    def __init__(self, label: str, detail: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("standaloneRunningPage")
        outer = QVBoxLayout(self)
        outer.addStretch(1)
        card = QFrame()
        card.setProperty("card", "true")
        card.setMaximumWidth(460)
        box = QVBoxLayout(card)
        box.setContentsMargins(24, 20, 24, 20)
        box.setSpacing(10)
        title = QLabel(f"{label} is running in its own window")
        title.setObjectName("standaloneRunningTitle")
        title.setStyleSheet("font-size: 18px; font-weight: 600;")
        title.setWordWrap(True)
        box.addWidget(title)
        note = QLabel(detail or f"The {label} tab comes back here when {label} closes.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #9aa4b2;")
        box.addWidget(note)
        row = QHBoxLayout()
        self.bring_back_btn = QPushButton("Bring back")
        self.bring_back_btn.setObjectName("standaloneBringBack")
        self.bring_back_btn.clicked.connect(self.bring_back.emit)
        row.addWidget(self.bring_back_btn)
        row.addStretch(1)
        box.addLayout(row)
        line = QHBoxLayout()
        line.addStretch(1)
        line.addWidget(card)
        line.addStretch(1)
        outer.addLayout(line)
        outer.addStretch(1)


class StandaloneInstallDialog(QDialog):
    """'X isn't installed. Download it?' prompt shown when a standalone tab is dragged out."""

    def __init__(self, spec: sa.StandaloneSpec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.choice = ""  # "install" | "download" | ""
        self.setObjectName("standaloneInstallDialog")
        self.setWindowTitle(f"{spec.label} isn't installed")
        self.setMinimumWidth(420)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 18, 22, 18)
        box.setSpacing(12)
        title = QLabel(f"{spec.label} isn't installed")
        title.setStyleSheet("font-size: 17px; font-weight: 600;")
        box.addWidget(title)
        url = spec.download_url()
        if spec.installer == "eche":
            text = ("Eche isn't installed in Waerhouse yet. Install it now with Waerhouse's Eche installer, "
                    "or open the Eche download page.")
        elif spec.private:
            where = f" ({spec.repo})" if spec.repo else ""
            text = (f"The standalone {spec.label} app wasn't found on this computer. {spec.label} is a private "
                    f"app{where}, so download it from its download page with an account that has access, "
                    "install it, then drag the tab out again.")
        elif spec.can_auto_install():
            text = (f"The standalone {spec.label} app isn't installed yet. Install it now in one click "
                    f"from github.com/{spec.repo}, or open its download page.")
        else:
            text = (f"The standalone {spec.label} app wasn't found on this computer. "
                    "Download and install it, then drag the tab out again.")
        if spec.app_dir and spec.installer != "eche":
            text += f"\n\nLooked in: {spec.app_dir}"
        body = QLabel(text)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(body)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Not now")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        if url:
            self.download_btn = QPushButton("Open download page")
            self.download_btn.setObjectName("standaloneDownload")
            self.download_btn.clicked.connect(self._download)
            row.addWidget(self.download_btn)
        else:
            self.download_btn = None
        if spec.can_auto_install():
            self.install_btn = QPushButton(f"Install {spec.label}")
            self.install_btn.setObjectName("standaloneInstall")
            self.install_btn.setDefault(True)
            self.install_btn.clicked.connect(self._install)
            row.addWidget(self.install_btn)
        else:
            self.install_btn = None
            if self.download_btn is not None:
                self.download_btn.setDefault(True)
        box.addLayout(row)

    def _download(self) -> None:
        self.choice = "download"
        self.accept()

    def _install(self) -> None:
        self.choice = "install"
        self.accept()


class NavDragController(QObject):
    """Mouse handling for the side menu: drag up/down to reorder, drag outside the window to pop out."""

    reordered = Signal(list)
    popped_out = Signal(str)

    def __init__(self, rail):
        super().__init__(rail)
        self.rail = rail
        self._press_pos: QPoint | None = None
        self._press_key = ""
        self._dragging = False
        self._ghost: QLabel | None = None
        self._indicator = QFrame(rail)
        self._indicator.setObjectName("navDropIndicator")
        self._indicator.setFixedHeight(3)
        self._indicator.setStyleSheet("background: #6c8cff; border-radius: 1px;")
        self._indicator.hide()
        self._drop_index: int | None = None
        self.suppress_click = False

    # -- helpers
    def _button_for(self, obj) -> object | None:
        widget = obj if isinstance(obj, QWidget) else None
        while widget is not None and widget is not self.rail:
            if widget in self.rail.items.values():
                return widget
            widget = widget.parentWidget()
        return None

    def visible_buttons(self) -> list:
        out = []
        for i in range(self.rail._list.count()):
            w = self.rail._list.itemAt(i).widget()
            if w is not None and not w.isHidden():
                out.append(w)
        return out

    def _key_of(self, button) -> str:
        return str(getattr(button, "tab_key", "") or "")

    def _show_ghost(self, button, global_pos: QPoint) -> None:
        if self._ghost is None:
            ghost = QLabel(button.text_label.text(), None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
            ghost.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            ghost.setStyleSheet(
                "background: #2a3142; color: #e6e9ef; border: 1px solid #6c8cff;"
                " border-radius: 6px; padding: 6px 14px;"
            )
            self._ghost = ghost
        self._ghost.adjustSize()
        self._ghost.move(global_pos + QPoint(14, 10))
        self._ghost.show()

    def _hide_drag_visuals(self) -> None:
        self._indicator.hide()
        if self._ghost is not None:
            self._ghost.hide()
            self._ghost.deleteLater()
            self._ghost = None

    def _outside_window(self, global_pos: QPoint) -> bool:
        window = self.rail.window()
        return not window.frameGeometry().contains(global_pos)

    def _update_indicator(self, global_pos: QPoint) -> None:
        buttons = self.visible_buttons()
        local = self.rail.mapFromGlobal(global_pos)
        index = len(buttons)
        for i, b in enumerate(buttons):
            top = b.mapTo(self.rail, QPoint(0, 0)).y()
            if local.y() < top + b.height() / 2:
                index = i
                break
        self._drop_index = index
        if not buttons:
            return
        if index < len(buttons):
            ref = buttons[index]
            y = ref.mapTo(self.rail, QPoint(0, 0)).y() - 2
        else:
            ref = buttons[-1]
            y = ref.mapTo(self.rail, QPoint(0, ref.height())).y()
        x = ref.mapTo(self.rail, QPoint(0, 0)).x()
        self._indicator.setGeometry(x, y, ref.width(), 3)
        self._indicator.show()
        self._indicator.raise_()

    # -- event filter
    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        et = event.type()
        if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            button = self._button_for(obj)
            self.suppress_click = False
            if button is not None:
                self._press_pos = event.globalPosition().toPoint()
                self._press_key = self._key_of(button)
                self._press_button = button
                self._dragging = False
            else:
                self._press_pos = None
            return False
        if et == QEvent.Type.MouseMove and self._press_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            pos = event.globalPosition().toPoint()
            if not self._dragging:
                if (pos - self._press_pos).manhattanLength() < QApplication.startDragDistance():
                    return False
                self._dragging = True
                self.suppress_click = True
                self._press_button.setDown(False)
            self._show_ghost(self._press_button, pos)
            if self._outside_window(pos):
                self._indicator.hide()
                self._drop_index = None
                if self._ghost is not None:
                    spec = self.rail.standalone_for(self._press_key) if hasattr(self.rail, "standalone_for") else None
                    self._ghost.setText(
                        f"Open {self._press_button.text_label.text()} in its own window" if spec is not None
                        else self._press_button.text_label.text()
                    )
                    self._ghost.adjustSize()
            elif self.rail.rect().contains(self.rail.mapFromGlobal(pos)):
                self._update_indicator(pos)
            else:
                self._indicator.hide()
                self._drop_index = None
            return True
        if et == QEvent.Type.MouseButtonRelease and self._press_pos is not None:
            pos = event.globalPosition().toPoint()
            was_dragging = self._dragging
            key = self._press_key
            drop_index = self._drop_index
            self._press_pos = None
            self._dragging = False
            self._drop_index = None
            self._hide_drag_visuals()
            if not was_dragging:
                return False
            self.suppress_click = True
            if self._outside_window(pos):
                QTimer.singleShot(0, lambda k=key: self.popped_out.emit(k))
            elif drop_index is not None:
                self._reorder(key, drop_index)
            return True
        return False

    def _reorder(self, key: str, drop_index: int) -> None:
        keys = [self._key_of(b) for b in self.visible_buttons()]
        if key not in keys:
            return
        old = keys.index(key)
        keys.pop(old)
        if drop_index > old:
            drop_index -= 1
        drop_index = max(0, min(drop_index, len(keys)))
        keys.insert(drop_index, key)
        if keys != [self._key_of(b) for b in self.visible_buttons()]:
            self.reordered.emit(keys)

    def cancel(self) -> None:
        self._press_pos = None
        self._dragging = False
        self._hide_drag_visuals()
