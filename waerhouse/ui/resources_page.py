"""Resources tab: circular gauges for GPU, VRAM, CPU and RAM, plus the job queue pane.

Data comes from waerhouse.resources_view (read_all). Refreshes every REFRESH_MS while the tab is
visible, on a worker thread, so sampling never blocks the UI thread. Read-only: no controls.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from waerhouse import resources_view as rv
from waerhouse.ui.theme import BG_ELEVATED, BORDER, TEXT, TEXT_BRIGHT, TEXT_MUTED
from waerhouse.ui.workers import CallThread

REFRESH_MS = 1500
ACCENT = "#7c6df2"
TRACK = "#262b38"

# Gauge colors borrowed from the Queue usage bar of another app of ours (MIT,
# iface/usage.py bar_color): green under 75%, amber from 75%, red from 90%.
USAGE_GREEN = "#8fd4a8"
USAGE_AMBER = "#f5c97a"
USAGE_RED = "#ff5866"
AMBER_AT = 75
RED_AT = 90
WARN = "#f2b84b"  # queued state text


def gauge_color(pct: float | None) -> str:
    if pct is None:
        return TRACK
    if pct >= RED_AT:
        return USAGE_RED
    if pct >= AMBER_AT:
        return USAGE_AMBER
    return USAGE_GREEN


class CircularGauge(QWidget):
    """A 270-degree ring with the percentage in the middle, a title above and a detail line below."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("resourceGauge")
        self.title = title
        self.pct: float | None = None
        self.center = "--"
        self.detail = ""
        self.setMinimumSize(150, 170)

    def set_value(self, pct: float | None, center: str, detail: str = "") -> None:
        self.pct = None if pct is None else max(0.0, min(100.0, float(pct)))
        self.center = center
        self.detail = detail
        self.setAccessibleName(f"{self.title}: {center} {detail}".strip())
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        top = 22
        bottom = 22
        side = max(40.0, min(w - 16.0, h - top - bottom))
        stroke = max(7.0, side * 0.09)
        rect = QRectF((w - side) / 2 + stroke / 2, top + (h - top - bottom - side) / 2 + stroke / 2,
                      side - stroke, side - stroke)

        font = QFont(self.font())
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor(TEXT_MUTED))
        p.drawText(QRectF(0, 0, w, top), Qt.AlignmentFlag.AlignCenter, self.title)

        start = 225 * 16
        span = -270 * 16
        p.setPen(QPen(QColor(TRACK), stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(rect, start, span)
        if self.pct is not None and self.pct > 0:
            p.setPen(QPen(QColor(gauge_color(self.pct)), stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(rect, start, int(span * self.pct / 100.0))

        big = QFont(self.font())
        big.setBold(True)
        big.setPointSizeF(max(11.0, side * 0.17))
        p.setFont(big)
        p.setPen(QColor(TEXT_BRIGHT))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.center)

        p.setFont(self.font())
        p.setPen(QColor(TEXT))
        p.drawText(QRectF(0, h - bottom, w, bottom), Qt.AlignmentFlag.AlignCenter, self.detail)
        p.end()


def _card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setProperty("card", "true")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)
    return frame, layout


class ResourcesPage(QWidget):
    def __init__(self, parent=None, source=None):
        super().__init__(parent)
        self.setObjectName("resourcesPage")
        self.source = source if source is not None else rv.LocalSource()
        self._thread: CallThread | None = None
        self._last: tuple | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        head = QHBoxLayout()
        title = QLabel("Resources")
        title.setObjectName("resourcesTitle")
        f = title.font()
        f.setPointSizeF(f.pointSizeF() + 4)
        f.setBold(True)
        title.setFont(f)
        head.addWidget(title)
        head.addStretch(1)
        self.gpu_name = QLabel("")
        self.gpu_name.setObjectName("resourcesGpuName")
        self.gpu_name.setStyleSheet(f"color: {TEXT_MUTED};")
        head.addWidget(self.gpu_name)
        root.addLayout(head)

        gauges_card, gauges_box = _card()
        grid = QGridLayout()
        grid.setSpacing(8)
        self.gpu_gauge = CircularGauge("GPU")
        self.vram_gauge = CircularGauge("VRAM")
        self.cpu_gauge = CircularGauge("CPU")
        self.ram_gauge = CircularGauge("RAM")
        for i, g in enumerate((self.gpu_gauge, self.vram_gauge, self.cpu_gauge, self.ram_gauge)):
            grid.addWidget(g, 0, i)
            grid.setColumnStretch(i, 1)
        gauges_box.addLayout(grid)
        root.addWidget(gauges_card)

        queue_card, queue_box = _card()
        qhead = QHBoxLayout()
        qtitle = QLabel("Queue")
        qtitle.setObjectName("resourcesQueueTitle")
        qf = qtitle.font()
        qf.setBold(True)
        qtitle.setFont(qf)
        qhead.addWidget(qtitle)
        qhead.addStretch(1)
        self.queue_summary = QLabel("")
        self.queue_summary.setObjectName("resourcesQueueSummary")
        self.queue_summary.setStyleSheet(f"color: {TEXT_MUTED};")
        qhead.addWidget(self.queue_summary)
        queue_box.addLayout(qhead)

        self.table = QTableWidget(0, len(rv.QUEUE_COLUMNS))
        self.table.setObjectName("resourcesQueue")
        self.table.setHorizontalHeaderLabels(rv.QUEUE_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setStyleSheet(
            f"QTableWidget {{ background: {BG_ELEVATED}; color: {TEXT}; border: 1px solid {BORDER};"
            f" alternate-background-color: #12151d; }}"
            f"QHeaderView::section {{ background: {BG_ELEVATED}; color: {TEXT_MUTED}; border: none;"
            f" border-bottom: 1px solid {BORDER}; padding: 4px 8px; }}"
        )
        queue_box.addWidget(self.table, 1)
        root.addWidget(queue_card, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)

    # ---- lifecycle: only poll while visible
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        prime = getattr(self.source, "prime", None)
        if callable(prime):
            try:
                prime()
            except Exception:
                pass
        self._timer.start()
        QTimer.singleShot(250, self.refresh)

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._timer.stop()

    def refresh(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        thread = CallThread(lambda: rv.read_all(self.source))
        thread.done.connect(self._apply)
        thread.failed.connect(lambda _m: None)
        self._thread = thread
        thread.start()

    def apply_now(self, snap: rv.ResourceSnapshot, entries: list) -> None:
        """Synchronous apply, for tests and screenshots."""
        self._apply((snap, entries))

    def _apply(self, result) -> None:
        try:
            snap, entries = result
        except Exception:
            return
        self._last = (snap, entries)
        self.last_snapshot = snap
        window = self.window()
        rail = getattr(window, "nav_rail", None)
        if rail is not None:
            try:
                rail.status_card.update_from(getattr(window, "_last_status_snap", None), snap)
                queued = sum(1 for e in entries if getattr(e, "state", "") == "queued")
                rail.status_card.queue.setText(f"{queued} waiting" if queued else "idle")
            except Exception:
                pass
        g = snap.gpu
        self.gpu_name.setText(g.name or "")
        self.gpu_gauge.set_value(g.util_pct, rv.fmt_pct(g.util_pct), "utilization")
        vram_pct = rv.ratio_pct(g.vram_used_bytes, g.vram_total_bytes)
        self.vram_gauge.set_value(vram_pct, rv.fmt_pct(vram_pct), rv.fmt_used_total(g.vram_used_bytes, g.vram_total_bytes))
        self.cpu_gauge.set_value(snap.cpu.util_pct, rv.fmt_pct(snap.cpu.util_pct), "utilization")
        ram_pct = rv.ratio_pct(snap.ram.used_bytes, snap.ram.total_bytes)
        self.ram_gauge.set_value(ram_pct, rv.fmt_pct(ram_pct), rv.fmt_used_total(snap.ram.used_bytes, snap.ram.total_bytes))

        self.table.clearSpans()
        self.table.setRowCount(len(entries) or 1)
        if not entries:
            item = QTableWidgetItem("Nothing running or queued.")
            item.setForeground(QColor(TEXT_MUTED))
            self.table.setItem(0, 0, item)
            self.table.setSpan(0, 0, 1, len(rv.QUEUE_COLUMNS))
        for r, entry in enumerate(entries):
            for c, text in enumerate(rv.row_cells(entry)):
                item = QTableWidgetItem(text)
                if c in (0, 3, 5, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 4:
                    color = {"running": "#3ecf8e", "granted": ACCENT}.get(entry.state, WARN)
                    item.setForeground(QColor(color))
                self.table.setItem(r, c, item)
        running = sum(1 for e in entries if e.state in ("running", "granted"))
        queued = sum(1 for e in entries if e.state == "queued")
        self.queue_summary.setText(f"{running} running · {queued} queued" if entries else "")
