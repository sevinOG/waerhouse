"""Custom title bar: tray, then the usual minimize / maximize / close buttons.

The native caption is hidden so a tray button can sit immediately left of
minimize. Minimize still goes to the taskbar; close quits unless close-to-tray
is turned on.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtGui import QCursor, QMouseEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

_EDGE = 6


class WindowTitleBar(QWidget):
    def __init__(self, window: QWidget):
        super().__init__(window)
        self._window = window
        self.setObjectName("windowTitleBar")
        self.setFixedHeight(36)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 0, 0, 0)
        row.setSpacing(0)
        self.title_label = QLabel(window.windowTitle() or "Waerhouse")
        self.title_label.setObjectName("windowTitleLabel")
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self.title_label, 1)
        self.tray_btn = self._button("windowTrayBtn", "↓", "Minimize to the system tray")
        self.min_btn = self._button("windowMinBtn", "–", "Minimize")
        self.max_btn = self._button("windowMaxBtn", "☐", "Maximize")
        self.close_btn = self._button("windowCloseBtn", "✕", "Close")
        for button in (self.tray_btn, self.min_btn, self.max_btn, self.close_btn):
            row.addWidget(button)
        self.tray_btn.clicked.connect(window.hide_to_tray)
        self.min_btn.clicked.connect(self._minimize)
        self.max_btn.clicked.connect(self._toggle_max)
        self.close_btn.clicked.connect(window.close)
        self.sync_max_button()

    def _button(self, name: str, text: str, tip: str) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(name)
        button.setToolTip(tip)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.ArrowCursor)
        button.setFixedSize(46, 36)
        return button

    def set_title(self, title: str) -> None:
        self.title_label.setText(title or "Waerhouse")

    def _minimize(self) -> None:
        self._window.showMinimized()

    def _toggle_max(self) -> None:
        if self._window.isMaximized():
            self._window.showNormal()
        else:
            self._window.showMaximized()
        self.sync_max_button()

    def sync_max_button(self) -> None:
        if self._window.isMaximized():
            self.max_btn.setText("❐")
            self.max_btn.setToolTip("Restore")
        else:
            self.max_btn.setText("☐")
            self.max_btn.setToolTip("Maximize")

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._toggle_max()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.childAt(event.position().toPoint()) is None:
            handle = self._window.windowHandle()
            if handle is not None:
                handle.startSystemMove()
                event.accept()
                return
        super().mousePressEvent(event)


class _FrameResize(QObject):
    """Click-and-drag resize on the frameless window's edges."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self._window = window
        self._edges: Qt.Edge = Qt.Edge(0)

    def eventFilter(self, obj, event) -> bool:
        if obj is not self._window:
            return False
        typ = event.type()
        if typ in (QEvent.Type.HoverMove, QEvent.Type.MouseMove) and not (event.buttons() & Qt.MouseButton.LeftButton):
            edges = _edges_at(self._window, _pos(event, self._window))
            self._window.setCursor(_cursor_for(edges))
        elif typ == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            edges = _edges_at(self._window, _pos(event, self._window))
            if edges:
                handle = self._window.windowHandle()
                if handle is not None:
                    handle.startSystemResize(edges)
                    return True
        elif typ in (QEvent.Type.Leave, QEvent.Type.HoverLeave):
            self._window.unsetCursor()
        return False


def install_window_chrome(window: QWidget) -> WindowTitleBar:
    """Hide the native caption and use the custom title bar already on `window`."""
    window.setWindowFlags(
        Qt.WindowType.Window
        | Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowSystemMenuHint
        | Qt.WindowType.WindowMinimizeButtonHint
        | Qt.WindowType.WindowMaximizeButtonHint
        | Qt.WindowType.WindowCloseButtonHint
    )
    window.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
    hook = _FrameResize(window)
    window.installEventFilter(hook)
    window._frame_resize = hook
    return getattr(window, "title_bar", None)


def _pos(event, window: QWidget) -> QPoint:
    if hasattr(event, "position"):
        point = event.position().toPoint()
        if isinstance(event, QMouseEvent) and event.buttons() is not None:
            return point
        return point
    if hasattr(event, "pos"):
        return event.pos()
    return window.mapFromGlobal(QCursor.pos())


def _edges_at(window: QWidget, pos: QPoint) -> Qt.Edge:
    if window.isMaximized():
        return Qt.Edge(0)
    rect: QRect = window.rect()
    edges = Qt.Edge(0)
    if pos.x() <= _EDGE:
        edges |= Qt.Edge.LeftEdge
    elif pos.x() >= rect.width() - _EDGE:
        edges |= Qt.Edge.RightEdge
    if pos.y() <= _EDGE:
        edges |= Qt.Edge.TopEdge
    elif pos.y() >= rect.height() - _EDGE:
        edges |= Qt.Edge.BottomEdge
    return edges


def _cursor_for(edges: Qt.Edge):
    if not edges:
        return Qt.CursorShape.ArrowCursor
    left = bool(edges & Qt.Edge.LeftEdge)
    right = bool(edges & Qt.Edge.RightEdge)
    top = bool(edges & Qt.Edge.TopEdge)
    bottom = bool(edges & Qt.Edge.BottomEdge)
    if (left and top) or (right and bottom):
        return Qt.CursorShape.SizeFDiagCursor
    if (right and top) or (left and bottom):
        return Qt.CursorShape.SizeBDiagCursor
    if left or right:
        return Qt.CursorShape.SizeHorCursor
    return Qt.CursorShape.SizeVerCursor
