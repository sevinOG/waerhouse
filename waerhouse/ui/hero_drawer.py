"""Ask Hero. A drawer over the current tab, bound to the Hero DM. It is not a chat-tab room."""

from __future__ import annotations

import re

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget

_JOB = re.compile(r"Download started\. Job ([0-9a-fA-F]{8,})\.")

from waerhouse.ui.main_window import Bubble, Composer
from waerhouse.ui.theme import BG, BORDER


class HeroDrawer(QFrame):
    """Right-hand overlay. Not in a layout, so it does not widen the window."""

    WIDTH = 420

    def __init__(self, window):
        super().__init__(window.main_tabs)
        self._window = window
        self._closing = False
        self._room_id = ""
        self._tab = ""
        self._asked: set[str] = set()
        self._seen: set[str] = set()
        self._gen = 0
        self.setObjectName("heroDrawer")
        self.setMinimumWidth(0)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(BG))
        self.setPalette(palette)
        self.setStyleSheet(f"QFrame#heroDrawer {{ border-left: 1px solid {BORDER}; }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("Ask Hero")
        title.setObjectName("Title")
        close = QPushButton("Close")
        close.setObjectName("heroDrawerClose")
        close.setAutoDefault(False)
        close.setMinimumWidth(0)
        close.clicked.connect(lambda _checked=False: self.close_drawer())
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(close)
        root.addLayout(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setMinimumWidth(0)
        self.transcript = QWidget()
        self.transcript.setObjectName("heroTranscript")
        self.chat_layout = QVBoxLayout(self.transcript)
        self.chat_layout.setContentsMargins(0, 0, 0, 0)
        self.chat_layout.setSpacing(8)
        self.chat_layout.addStretch(1)
        self.scroll.setWidget(self.transcript)
        root.addWidget(self.scroll, 1)

        self.progress = QProgressBar()
        self.progress.setObjectName("heroDownload")
        self.progress.setMinimumWidth(0)
        self.progress.setVisible(False)
        self.download_status = QLabel("")
        self.download_status.setObjectName("Muted")
        self.download_status.setVisible(False)
        self.download_status.setMinimumWidth(0)
        root.addWidget(self.progress)
        root.addWidget(self.download_status)
        self._job = ""

        self.composer = Composer(self._send, self)
        self.composer.setMinimumWidth(0)
        root.addWidget(self.composer)

        self._esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc.setContext(Qt.ShortcutContext.WindowShortcut)
        self._esc.setEnabled(False)
        self._esc.activated.connect(self.close_drawer)
        self.hide()

    def place(self) -> None:
        try:
            parent = self.parentWidget()
            if parent is None:
                return
            bar = parent.tabBar() if hasattr(parent, "tabBar") else None
            top = bar.height() if bar is not None else 0
            width = min(self.WIDTH, max(0, parent.width()))
            self.setGeometry(max(0, parent.width() - width), top, width, max(0, parent.height() - top))
            if self.isVisible():
                self.raise_()
        except RuntimeError:
            return

    def open_room(self, room: dict, tab: str) -> None:
        try:
            if self._closing:
                return
        except RuntimeError:
            return
        self._room_id = str((room or {}).get("id") or "")
        self._tab = str(tab or "")
        self.place()
        self._esc.setEnabled(True)
        self.show()
        self.raise_()
        self.composer.setFocus()
        self._reload()

    def close_drawer(self) -> None:
        try:
            self._esc.setEnabled(False)
            self.hide()
        except RuntimeError:
            return

    def note_tab(self, tab: str) -> None:
        """The main tabs changed while the drawer is open. Ask for that tab's guide the first time."""
        try:
            if self._closing or not self.isVisible():
                return
        except RuntimeError:
            return
        self._tab = str(tab or "")
        self.place()
        if self._tab and self._tab not in self._asked:
            self._reload()

    def take_event(self, event: dict) -> None:
        try:
            if self._closing:
                return
        except RuntimeError:
            return
        kind = str((event or {}).get("type") or "")
        if kind == "message":
            self._add(dict((event or {}).get("message") or {}))
        elif kind == "activity":
            self._paint(str((event or {}).get("agent_id") or ""), str((event or {}).get("state") or ""))
        elif kind == "run_done":
            self._paint("", "")

    def _reload(self) -> None:
        try:
            if self._closing:
                return
        except RuntimeError:
            return
        room_id = self._room_id
        tab = self._tab
        if not room_id:
            return
        self._gen += 1
        gen = self._gen
        ask = bool(tab) and tab not in self._asked
        if ask:
            self._asked.add(tab)
        client = getattr(self._window, "client", None)

        def work():
            guide_ok = True
            if ask and client is not None:
                post = getattr(client, "post_guide", None)
                if callable(post):
                    try:
                        post(room_id, tab)
                    except Exception:
                        guide_ok = False
            rows = []
            if client is not None:
                list_messages = getattr(client, "list_messages", None)
                if callable(list_messages):
                    try:
                        rows = list(list_messages(room_id, limit=80) or [])
                    except Exception:
                        rows = []
            return {"gen": gen, "room_id": room_id, "tab": tab, "ask": ask, "guide_ok": guide_ok, "rows": rows}

        def done(payload):
            try:
                if self._closing or not isinstance(payload, dict):
                    return
                if payload.get("ask") and not payload.get("guide_ok"):
                    self._asked.discard(str(payload.get("tab") or ""))
                if payload.get("gen") != self._gen or payload.get("room_id") != self._room_id:
                    return
                self._fill(payload.get("rows") or [])
            except RuntimeError:
                return

        self._run(work, done)

    def _send(self) -> None:
        try:
            if self._closing:
                return
            text = self.composer.toPlainText().strip()
            room_id = self._room_id
            if not text or not room_id:
                return
            tab = self._tab
            self.composer.clear()
            client = self._window.client
            post = getattr(client, "post_message", None)
            if not callable(post):
                return
        except RuntimeError:
            return

        def work():
            return post(room_id, text, ui_tab=tab)

        def done(result):
            try:
                if self._closing or not isinstance(result, dict):
                    return
                message = result.get("message")
                if isinstance(message, dict):
                    self._add(message)
            except RuntimeError:
                return

        self._run(work, done)

    def _run(self, fn, callback) -> None:
        def safe(payload):
            try:
                if self._closing:
                    return
                callback(payload)
            except RuntimeError:
                return

        try:
            self._window._run(fn, safe, failed=lambda _message: None)
        except RuntimeError:
            return

    def _fill(self, rows) -> None:
        self._clear()
        for row in rows or []:
            self._add(row)

    def _clear(self) -> None:
        self._seen.clear()
        while self.chat_layout.count():
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.chat_layout.addStretch(1)

    def _add(self, message: dict) -> None:
        try:
            if self._closing or not message:
                return
        except RuntimeError:
            return
        if message.get("room_id") not in {self._room_id, None, ""}:
            return
        mid = str(message.get("id") or "")
        if mid and mid in self._seen:
            return
        if mid:
            self._seen.add(mid)
        found = _JOB.search(str(message.get("text") or ""))
        if found:
            self._watch_download(found.group(1))
        bubble = Bubble(message)
        stretch = self.chat_layout.takeAt(self.chat_layout.count() - 1)
        self.chat_layout.addWidget(bubble)
        if stretch is not None:
            self.chat_layout.addItem(stretch)
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _watch_download(self, job_id: str) -> None:
        try:
            if self._closing:
                return
        except RuntimeError:
            return
        client = getattr(self._window, "client", None)
        if not callable(getattr(client, "runtime_download_status", None)):
            return
        self._job = str(job_id or "")
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.download_status.setText("Downloading…")
        self.download_status.setVisible(True)
        self._poll_job()

    def _poll_job(self) -> None:
        try:
            if self._closing or not self.isVisible():
                return
        except RuntimeError:
            return
        job = self._job
        client = getattr(self._window, "client", None)
        status = getattr(client, "runtime_download_status", None)
        if not job or not callable(status):
            return

        def work():
            try:
                return {"ok": True, "job": job, "row": status(job) or {}}
            except Exception:
                return {"ok": False, "job": job}

        self._run(work, lambda payload: self._on_job(payload))

    def _on_job(self, payload: dict) -> None:
        try:
            if self._closing or not isinstance(payload, dict) or payload.get("job") != self._job:
                return
        except RuntimeError:
            return
        if not payload.get("ok"):
            self.download_status.setText("The download status could not be read.")
            self.progress.setVisible(False)
            self._job = ""
            return
        row = payload.get("row") or {}
        received = int(row.get("received") or 0)
        total = int(row.get("total") or 0)
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(min(received, total))
        state = str(row.get("status") or "")
        if state == "running":
            QTimer.singleShot(400, self._poll_job)
            return
        if state == "done":
            if total > 0:
                self.progress.setRange(0, total)
                self.progress.setValue(total)
            self.download_status.setText("Saved.")
            self._job = ""
            return
        if state == "cancelled":
            self.download_status.setText("Download cancelled.")
        else:
            self.download_status.setText(str(row.get("error") or "The download failed. Try again."))
        self.progress.setVisible(False)
        self._job = ""

    def _paint(self, agent_id: str, state: str) -> None:
        try:
            latest = None
            for bubble in self.transcript.findChildren(Bubble):
                if agent_id and getattr(bubble, "speaker_id", "") != agent_id:
                    continue
                bubble.set_activity("", "")
                latest = bubble
            if latest is not None and state:
                latest.set_activity(state, "")
        except RuntimeError:
            return
