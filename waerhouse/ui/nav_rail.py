"""Left side menu and the persistent runtime status card (desktop redesign, Phase B)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

ICONS = {
    "Chat": "\U0001f4ac",
    "Agents": "\U0001f465",
    "Eche": "\u26a1",
    "Resources": "\U0001f4ca",
    "Models": "\U0001f9e0",
    "Lab": "\U0001f9ea",
    "Settings": "\u2699",
}


class NavItem(QPushButton):
    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self.label = label
        self.setObjectName("navItem")
        self.setCheckable(True)
        self.setAutoDefault(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(36)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 0, 10, 0)
        row.setSpacing(10)
        icon = QLabel(ICONS.get(label, "\u2022"))
        icon.setObjectName("navIcon")
        icon.setFixedWidth(20)
        icon.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        text = QLabel(label)
        text.setObjectName("navLabel")
        text.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.badge = QLabel("")
        self.badge.setObjectName("navBadge")
        self.badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.badge.setVisible(False)
        row.addWidget(icon)
        row.addWidget(text, 1)
        row.addWidget(self.badge)
        self.text_label = text

    def set_badge(self, text: str, tone: str = "") -> None:
        text = str(text or "")
        self.badge.setText(text)
        self.badge.setVisible(bool(text))
        self.badge.setProperty("tone", tone)
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)


class RuntimeStatusCard(QFrame):
    """Pinned at the bottom of the side menu: loaded model, VRAM and scheduler queue, from every screen."""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("runtimeStatusCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Open Resources")
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 10, 12, 10)
        col.setSpacing(4)
        head = QHBoxLayout()
        title = QLabel("RUNTIME")
        title.setObjectName("runtimeCardTitle")
        self.state = QLabel("\u25cf Checking")
        self.state.setObjectName("runtimeCardState")
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.state)
        col.addLayout(head)
        self.model = self._row(col, "Model", "none loaded")
        vram_row = QHBoxLayout()
        vram_name = QLabel("VRAM")
        vram_name.setObjectName("runtimeCardKey")
        self.vram = QLabel("\u2014")
        self.vram.setObjectName("runtimeCardValue")
        vram_row.addWidget(vram_name)
        vram_row.addStretch(1)
        vram_row.addWidget(self.vram)
        col.addLayout(vram_row)
        self.bar = QProgressBar()
        self.bar.setObjectName("runtimeCardBar")
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        col.addWidget(self.bar)
        self.queue = self._row(col, "Queue", "idle")

    def _row(self, col, key: str, value: str) -> QLabel:
        row = QHBoxLayout()
        name = QLabel(key)
        name.setObjectName("runtimeCardKey")
        label = QLabel(value)
        label.setObjectName("runtimeCardValue")
        row.addWidget(name)
        row.addStretch(1)
        row.addWidget(label)
        col.addLayout(row)
        return label

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def update_from(self, snap: dict | None, resources=None) -> None:
        snap = snap if isinstance(snap, dict) else {}
        runtime = snap.get("runtime") if isinstance(snap.get("runtime"), dict) else {}
        model = str(runtime.get("model") or "")
        if not model:
            loaded = snap.get("ollama") or []
            if loaded and isinstance(loaded, list) and isinstance(loaded[0], dict):
                model = str(loaded[0].get("name") or "")
        self.model.setText(model or "none loaded")
        self.model.setToolTip(model)
        self.state.setText("\u25cf Ready" if model else "\u25cb Idle")
        self.state.setProperty("ready", bool(model))
        self.state.style().unpolish(self.state)
        self.state.style().polish(self.state)
        used = total = None
        gb = 1024 ** 3
        gpu_info = getattr(resources, "gpu", None)
        if gpu_info is not None:
            u = getattr(gpu_info, "vram_used_bytes", None)
            t = getattr(gpu_info, "vram_total_bytes", None)
            used = u / gb if isinstance(u, (int, float)) else None
            total = t / gb if isinstance(t, (int, float)) else None
        if used is None:
            gpu = snap.get("gpu_used_gb")
            used = gpu if isinstance(gpu, (int, float)) else None
        if isinstance(used, (int, float)) and isinstance(total, (int, float)) and total > 0:
            self.vram.setText(f"{used:.1f} / {total:.0f} GB")
            self.bar.setValue(int(max(0, min(100, used / total * 100))))
        elif isinstance(used, (int, float)):
            self.vram.setText(f"{used:.1f} GB used")
        else:
            self.vram.setText("—")
        waiting = 0
        queue = snap.get("queue")
        if isinstance(queue, dict):
            raw = queue.get("waiting", 0)
            try:
                waiting = int(raw or 0)
            except (TypeError, ValueError):
                waiting = 0
        waiting_res = getattr(resources, "_queued", None)
        self.queue.setText(f"{waiting} waiting" if waiting else "idle")


class NavRail(QFrame):
    """Vertical menu that drives the main tab widget."""

    #: Called with a tab key; returns its standalone spec or None (set by MainWindow).
    standalone_lookup = None

    def __init__(self, tabs, parent=None):
        super().__init__(parent)
        self.setObjectName("navRail")
        self.tab_keys: dict[QWidget, str] = {}
        self.saved_order: list[str] = []
        self.default_keys: list[str] = []
        self.drag = None
        self.setMinimumWidth(150)  # narrow windows may squeeze the menu; it prefers 224
        self.setMaximumWidth(224)
        self._tabs = tabs
        self.items: dict[QWidget, NavItem] = {}
        col = QVBoxLayout(self)
        col.setContentsMargins(10, 12, 10, 12)
        col.setSpacing(2)
        kicker = QLabel("WORKSPACE")
        kicker.setObjectName("navKicker")
        col.addWidget(kicker)
        col.addSpacing(6)
        self._list = QVBoxLayout()
        self._list.setSpacing(2)
        col.addLayout(self._list)
        col.addStretch(1)
        self.hero_slot = QVBoxLayout()
        col.addLayout(self.hero_slot)
        self.status_card = RuntimeStatusCard(self)
        col.addWidget(self.status_card)
        self._settings_item: NavItem | None = None
        tabs.currentChanged.connect(lambda _i: self.sync())

    def page_key(self, page) -> str:
        key = self.tab_keys.get(page)
        if key:
            return key
        index = self._tabs.indexOf(page)
        text = self._tabs.tabText(index) if index >= 0 else ""
        return (text.split(" ")[0] or text).lower()

    def standalone_for(self, key: str):
        lookup = self.standalone_lookup
        if not callable(lookup):
            return None
        try:
            return lookup(key)
        except Exception:
            return None

    def ordered_keys(self) -> list[str]:
        out = []
        for i in range(self._list.count()):
            w = self._list.itemAt(i).widget()
            key = getattr(w, "tab_key", "")
            if key:
                out.append(key)
        return out

    def rebuild(self) -> None:
        from waerhouse.standalone import merge_tab_order

        tabs = self._tabs
        while self._list.count():
            item = self._list.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.removeEventFilter(self.drag) if self.drag is not None else None
                widget.setParent(None)
                widget.deleteLater()
        self.items.clear()
        pages = [tabs.widget(i) for i in range(tabs.count())]
        order = sorted(range(len(pages)), key=lambda i: self._rank(tabs.tabText(i)))
        default_keys = [self.page_key(pages[i]) for i in order]
        if "settings" in default_keys:  # Settings sits last by default, below any extension tabs
            default_keys = [k for k in default_keys if k != "settings"] + ["settings"]
        self.default_keys = default_keys
        by_key = {self.page_key(pages[i]): i for i in order}
        ordered = merge_tab_order(default_keys, self.saved_order)
        for key in ordered:
            i = by_key[key]
            label = tabs.tabText(i).split(" ")[0] or tabs.tabText(i)
            button = NavItem(label)
            button.tab_key = key
            page = pages[i]
            button.clicked.connect(lambda _c=False, p=page, b=button: self._activate(p, b))
            button.installEventFilter(self._drag())
            button.setToolTip(
                "Drag to reorder. Drag out of the window to open it in its own window."
                if self.standalone_for(key) is not None else "Drag to reorder."
            )
            self.items[page] = button
            self._list.addWidget(button)
        self.sync()

    def _drag(self):
        if self.drag is None:
            from waerhouse.ui.tab_popout import NavDragController

            self.drag = NavDragController(self)
        return self.drag

    def _activate(self, page, button) -> None:
        if self.drag is not None and self.drag.suppress_click:
            self.drag.suppress_click = False
            self.sync()
            return
        self._tabs.setCurrentWidget(page)

    def set_saved_order(self, order: list[str]) -> None:
        self.saved_order = list(order or [])
        self.rebuild()

    @staticmethod
    def _rank(text: str) -> int:
        label = text.split(" ")[0]
        order = ["Chat", "Agents", "Eche", "Resources", "Models", "Lab", "Settings"]
        return order.index(label) if label in order else 50

    def sync(self) -> None:
        tabs = self._tabs
        current = tabs.currentWidget()
        for i in range(tabs.count()):
            page = tabs.widget(i)
            button = self.items.get(page)
            if button is None:
                continue
            button.setChecked(page is current)
            text = tabs.tabText(i)
            parts = text.split(" ", 1)
            if len(parts) == 2 and parts[0] == "Eche":
                mark = parts[1].strip()
                tone = {"\u25cf": "ok", "!": "bad"}.get(mark, "")
                button.set_badge({"\u25cf": "Live", "!": "Error", "\u25cb": "Off"}.get(mark, mark), tone)
        for button in self.items.values():
            button.style().unpolish(button)
            button.style().polish(button)

