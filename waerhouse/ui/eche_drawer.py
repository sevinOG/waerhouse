"""DM Eche. A drawer over the current tab, bound to one Eche DM. It is not a chat-tab room."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from waerhouse.providers.eche import STOPPED
from waerhouse.ui.main_window import Bubble, Composer
from waerhouse.ui.theme import BG, BORDER


def ensure_eche_room(client) -> dict:
    """Find or create one Eche agent and its DM through the host HTTP API.

    The real app uses Host.ensure_eche_agent, which can store kind=dm. This path is for a client
    with no app host. POST /rooms cannot set kind, so a room created here keeps the host's kind.
    """
    providers = list(client.list_providers() or [])
    provider = next((row for row in providers if str(row.get("kind") or "") == "eche"), None)
    if provider is None:
        raise RuntimeError("Eche provider is missing.")
    provider_id = str(provider.get("id") or "")
    agents = list(client.list_agents() or [])
    agent = next(
        (
            row for row in agents
            if str(row.get("name") or "") == "Eche" and str(row.get("provider_id") or "") == provider_id
        ),
        None,
    )
    if agent is None:
        created = client.create_agent(
            name="Eche",
            provider_id=provider_id,
            model="eche",
            personality="",
            reply_mode="always",
            enabled=True,
            toolsets_v=1,
        )
        if isinstance(created, dict) and isinstance(created.get("agent"), dict):
            agent = created["agent"]
        else:
            agent = created if isinstance(created, dict) else {}
    agent_id = str((agent or {}).get("id") or "")
    if not agent_id:
        raise RuntimeError("Eche's agent could not be created.")
    for room in list(client.list_rooms() or []):
        members = [str(item) for item in (room.get("member_ids") or [])]
        kind = str(room.get("kind") or "")
        name = str(room.get("name") or "")
        if members == [agent_id] and (kind == "dm" or name == "Eche"):
            _remember_eche_agent(client, agent_id)
            return room
    created_room = client.create_room("Eche", [agent_id])
    room = created_room if isinstance(created_room, dict) else {}
    _remember_eche_agent(client, agent_id)
    return room


def _remember_eche_agent(client, agent_id: str) -> None:
    update = getattr(client, "update_settings", None)
    if not callable(update):
        return
    try:
        update(eche_agent_id=agent_id)
    except Exception:
        return


class EcheDrawer(QFrame):
    """Right-hand overlay. Not in a layout, so it does not widen the window."""

    WIDTH = 420

    def __init__(self, window):
        super().__init__(window.main_tabs)
        self._window = window
        self._closing = False
        self._room_id = ""
        self._tab = ""
        self._running = False
        self._seen: set[str] = set()
        self._gen = 0
        self.setObjectName("echeDrawer")
        self.setMinimumWidth(0)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(BG))
        self.setPalette(palette)
        self.setStyleSheet(f"QFrame#echeDrawer {{ border-left: 1px solid {BORDER}; }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("DM Eche")
        title.setObjectName("Title")
        close = QPushButton("Close")
        close.setObjectName("echeDrawerClose")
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
        self.transcript.setObjectName("echeTranscript")
        self.chat_layout = QVBoxLayout(self.transcript)
        self.chat_layout.setContentsMargins(0, 0, 0, 0)
        self.chat_layout.setSpacing(8)
        self.chat_layout.addStretch(1)
        self.scroll.setWidget(self.transcript)
        root.addWidget(self.scroll, 1)

        self.stopped = QLabel(STOPPED)
        self.stopped.setObjectName("echeDrawerStopped")
        self.stopped.setWordWrap(True)
        self.run_btn = QPushButton("Run Eche")
        self.run_btn.setObjectName("echeDrawerRun")
        self.run_btn.setAutoDefault(False)
        self.run_btn.clicked.connect(self._run_eche)
        root.addWidget(self.stopped)
        root.addWidget(self.run_btn)

        self.composer = Composer(self._send, self)
        self.composer.setMinimumWidth(0)
        root.addWidget(self.composer)
        self.set_running(False)

        self._esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc.setContext(Qt.ShortcutContext.WindowShortcut)
        self._esc.setEnabled(False)
        self._esc.activated.connect(self.close_drawer)
        self._watch = QTimer(self)
        self._watch.setInterval(2000)
        self._watch.timeout.connect(self._refresh_running)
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

    def open_room(self, room: dict, tab: str, *, running: bool = False) -> None:
        try:
            if self._closing:
                return
        except RuntimeError:
            return
        self._room_id = str((room or {}).get("id") or "")
        self._tab = str(tab or "")
        self.set_running(running)
        self.place()
        self._esc.setEnabled(True)
        self.show()
        self.raise_()
        if self._running:
            self.composer.setFocus()
        self._reload()
        self._watch.start()

    def close_drawer(self) -> None:
        try:
            self._watch.stop()
            self._esc.setEnabled(False)
            self.hide()
        except RuntimeError:
            return

    def set_running(self, running: bool) -> None:
        self._running = bool(running)
        self.stopped.setVisible(not self._running)
        self.run_btn.setVisible(not self._running)
        self.composer.setEnabled(self._running)
        if not self._running:
            self.stopped.setText(STOPPED)

    def take_event(self, event: dict) -> None:
        try:
            if self._closing:
                return
        except RuntimeError:
            return
        kind = str((event or {}).get("type") or "")
        if kind == "message":
            self._add(dict((event or {}).get("message") or {}))
        elif kind in {"activity", "run_done"}:
            return

    def _run_eche(self) -> None:
        """Start Eche only when the owner presses Run. Opening the drawer never starts it."""
        window = self._window
        panel = getattr(window, "eche_panel", None)
        if panel is not None and callable(getattr(panel, "_run", None)):
            panel._run()
            return
        client = getattr(window, "client", None)
        start = getattr(client, "eche_start", None)
        if callable(start) and callable(getattr(window, "_run", None)):
            window._run(start, lambda _row: None)

    def _refresh_running(self) -> None:
        try:
            if self._closing or not self.isVisible():
                return
        except RuntimeError:
            return
        host = getattr(self._window, "app_host", None)
        if host is None:
            return
        running = bool(getattr(getattr(host, "eche", None), "running", False))
        if running != self._running:
            self.set_running(running)

    def _reload(self) -> None:
        try:
            if self._closing:
                return
        except RuntimeError:
            return
        room_id = self._room_id
        if not room_id:
            return
        self._gen += 1
        gen = self._gen
        client = getattr(self._window, "client", None)

        def work():
            rows = []
            list_messages = getattr(client, "list_messages", None)
            if callable(list_messages):
                try:
                    rows = list(list_messages(room_id, limit=80) or [])
                except Exception:
                    rows = []
            return {"gen": gen, "room_id": room_id, "rows": rows}

        def done(payload):
            try:
                if self._closing or not isinstance(payload, dict):
                    return
                if payload.get("gen") != self._gen or payload.get("room_id") != self._room_id:
                    return
                self._fill(payload.get("rows") or [])
            except RuntimeError:
                return

        self._run(work, done)

    def _send(self) -> None:
        try:
            if self._closing or not self._running:
                return
            text = self.composer.toPlainText().strip()
            room_id = self._room_id
            if not text or not room_id:
                return
            self.composer.clear()
            client = self._window.client
            post = getattr(client, "post_message", None)
            if not callable(post):
                return
        except RuntimeError:
            return

        def work():
            return post(room_id, text)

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
        bubble = Bubble(message)
        stretch = self.chat_layout.takeAt(self.chat_layout.count() - 1)
        self.chat_layout.addWidget(bubble)
        if stretch is not None:
            self.chat_layout.addItem(stretch)
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
