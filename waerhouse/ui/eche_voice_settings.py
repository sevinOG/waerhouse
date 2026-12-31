"""Voice section of the Eche tab's Settings: per-server voice chat settings.

Reads and changes the running Eche's per-server VoiceSettings (the same store
`?voice set`, `?voice addressing` and `?voice bargein` write) through
GET/POST /api/v1/eche/voice.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QFormLayout,
)

from waerhouse.ui.workers import CallThread

ADDRESSING_LABELS = {
    "name": "Only when someone says Eche's name",
    "auto": "Sounds like they're talking to Eche",
    "always": "Reply to everyone in the channel",
}
BARGE_IN_LABELS = {
    "addressed_clear": "Only a clear line meant for Eche",
    "never": "Never interrupt Eche",
    "always": "Any speech interrupts Eche",
}
REFRESH_MS = 15000


class VoiceSettingsCard(QFrame):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("echeVoiceCard")
        self.setProperty("card", "true")
        self.setProperty("cardTitle", "Voice")
        self._request = None  # callable(action, **fields) -> dict
        self._runner = None  # callable(work, done) like the window's _run
        self._threads: list[CallThread] = []
        self._data: dict = {}
        self._busy = False
        self._loading = False
        self._guild_id = ""

        box = QVBoxLayout(self)
        box.setContentsMargins(12, 12, 12, 12)
        box.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("Voice")
        title.setObjectName("PanelTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("echeVoiceRefresh")
        self.refresh_btn.setToolTip("Ask Eche which servers it is in and what its voice settings are.")
        self.refresh_btn.clicked.connect(self.refresh)
        head.addWidget(self.refresh_btn)
        box.addLayout(head)

        hint = QLabel("Voice chat settings for each server, the same ones ?voice changes in Discord.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        box.addWidget(hint)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        self.guild = QComboBox()
        self.guild.setObjectName("echeVoiceGuild")
        self.guild.setMinimumHeight(34)
        self.guild.currentIndexChanged.connect(self._on_guild)
        form.addRow("Server", self.guild)

        self.status = QLabel("—")
        self.status.setObjectName("echeVoiceStatus")
        self.status.setWordWrap(True)
        form.addRow("Voice chat", self.status)

        self.voice = QComboBox()
        self.voice.setObjectName("echeVoicePick")
        self.voice.setMinimumHeight(34)
        form.addRow("Voice", self.voice)

        self.addressing = QComboBox()
        self.addressing.setObjectName("echeVoiceAddressing")
        self.addressing.setMinimumHeight(34)
        for key, label in ADDRESSING_LABELS.items():
            self.addressing.addItem(label, key)
        self.addressing.setToolTip("When Eche treats something said in the voice channel as meant for it.")
        form.addRow("Replies to", self.addressing)

        self.barge_in = QComboBox()
        self.barge_in.setObjectName("echeVoiceBargeIn")
        self.barge_in.setMinimumHeight(34)
        for key, label in BARGE_IN_LABELS.items():
            self.barge_in.addItem(label, key)
        self.barge_in.setToolTip("What can cut Eche off while it is talking.")
        form.addRow("Barge-in", self.barge_in)
        box.addLayout(form)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("echeVoiceApply")
        self.apply_btn.clicked.connect(self.apply)
        self.leave_btn = QPushButton("Leave VC")
        self.leave_btn.setObjectName("echeVoiceLeave")
        self.leave_btn.setToolTip("Turn voice chat off in this server, like ?voice off.")
        self.leave_btn.clicked.connect(self.leave)
        buttons.addWidget(self.apply_btn)
        buttons.addWidget(self.leave_btn)
        buttons.addStretch(1)
        box.addLayout(buttons)

        self.note = QLabel("")
        self.note.setObjectName("echeVoiceNote")
        self.note.setWordWrap(True)
        box.addWidget(self.note)

        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self._auto_refresh)
        self._set_enabled(False)

    # ---- wiring -------------------------------------------------------
    def bind(self, request, runner=None) -> None:
        self._request = request
        self._runner = runner

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._timer.start()
        self.refresh()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._timer.stop()

    def _auto_refresh(self) -> None:
        if not self._busy and self.isVisible():
            self.refresh(quiet=True)

    def _set_enabled(self, on: bool) -> None:
        for w in (self.guild, self.voice, self.addressing, self.barge_in, self.apply_btn):
            w.setEnabled(on)
        row = self.current_guild()
        self.leave_btn.setEnabled(bool(on and row and row.get("on")))

    # ---- requests -----------------------------------------------------
    def _call(self, action: str, fields: dict, done) -> None:
        if self._request is None:
            done({"ok": False, "error": "Voice settings aren't available here."})
            return
        self._busy = True
        request = self._request

        def work():
            try:
                return dict(request(action, **fields) or {})
            except Exception as exc:
                return {"ok": False, "error": str(exc)[:240] or "Voice settings failed."}

        def finish(row):
            self._busy = False
            done(row if isinstance(row, dict) else {"ok": False, "error": "Voice settings failed."})

        if callable(self._runner):
            self._runner(work, finish)
            return
        thread = CallThread(work)
        thread.done.connect(finish)
        thread.failed.connect(lambda text: finish({"ok": False, "error": text}))
        thread.finished.connect(lambda: self._threads.remove(thread) if thread in self._threads else None)
        self._threads.append(thread)
        thread.start()

    def refresh(self, quiet: bool = False) -> None:
        if self._busy:
            return
        if not quiet:
            self.note.setText("Loading…")
        self._call("get", {}, lambda row: self._loaded(row, quiet))

    def apply(self) -> None:
        gid = self._guild_id
        if not gid:
            return
        fields = {
            "guild_id": gid,
            "voice_id": self.voice.currentData() or "-",
            "addressing": self.addressing.currentData() or "-",
            "barge_in": self.barge_in.currentData() or "-",
        }
        self.note.setText("Saving…")
        self._call("set", fields, self._saved)

    def leave(self) -> None:
        gid = self._guild_id
        if not gid:
            return
        self.note.setText("Leaving…")
        self._call("leave", {"guild_id": gid}, self._saved)

    # ---- painting -----------------------------------------------------
    def _loaded(self, row: dict, quiet: bool) -> None:
        if quiet and self._edited():
            # Don't overwrite a choice the user hasn't applied yet.
            self._data_status_only(row)
            return
        self.show_data(row)
        if not quiet or not row.get("ok"):
            self.note.setText("" if row.get("ok") else str(row.get("error") or ""))

    def _saved(self, row: dict) -> None:
        keep = self._guild_id
        self.show_data(row, keep=keep)
        if row.get("ok"):
            self.note.setText(str(row.get("note") or "Saved."))
        else:
            self.note.setText(str(row.get("error") or "Voice settings could not be saved."))
        self.changed.emit()

    def _data_status_only(self, row: dict) -> None:
        if not row.get("ok"):
            return
        by_id = {str(g.get("id")): g for g in row.get("guilds") or []}
        current = by_id.get(self._guild_id)
        if current is not None:
            self._paint_status(current)

    def _edited(self) -> bool:
        row = self.current_guild()
        if not row:
            return False
        return (
            (self.voice.currentData() or "") != str(row.get("voice_id") or "")
            or (self.addressing.currentData() or "") != str(row.get("addressing") or "")
            or (self.barge_in.currentData() or "") != str(row.get("barge_in") or "")
        )

    def guilds(self) -> list[dict]:
        return [dict(g) for g in self._data.get("guilds") or [] if isinstance(g, dict)]

    def current_guild(self) -> dict | None:
        for g in self.guilds():
            if str(g.get("id")) == self._guild_id:
                return g
        return None

    def show_data(self, row: dict, keep: str = "") -> None:
        row = dict(row or {})
        if not row.get("ok") and not row.get("guilds"):
            self._data = row
            self._loading = True
            self.guild.clear()
            self._loading = False
            self._guild_id = ""
            self.status.setText("—")
            self._set_enabled(False)
            if row.get("error"):
                self.note.setText(str(row.get("error")))
            return
        self._data = row
        want = keep or self._guild_id
        self._loading = True
        self.guild.clear()
        for g in self.guilds():
            label = str(g.get("name") or g.get("id"))
            if g.get("on"):
                label += "  (voice on)"
            self.guild.addItem(label, str(g.get("id")))
        voices_now = [self.voice.itemData(i) for i in range(self.voice.count())]
        voices = [v for v in row.get("voices") or [] if isinstance(v, dict)]
        if voices and voices_now != [v.get("id") for v in voices]:
            self.voice.clear()
            for v in voices:
                self.voice.addItem(str(v.get("name") or v.get("id")), str(v.get("id")))
                self.voice.setItemData(self.voice.count() - 1, str(v.get("description") or ""), Qt.ItemDataRole.ToolTipRole)
        index = self.guild.findData(want) if want else -1
        if index < 0 and self.guild.count():
            # Prefer a server where voice is on.
            index = next((i for i, g in enumerate(self.guilds()) if g.get("on")), 0)
        if index >= 0:
            self.guild.setCurrentIndex(index)
        self._loading = False
        self._guild_id = str(self.guild.currentData() or "")
        self._fill_guild()
        self._set_enabled(self.guild.count() > 0)
        if self.guild.count() == 0:
            self.status.setText("Eche isn't in any server.")

    def _on_guild(self, _index: int) -> None:
        if self._loading:
            return
        self._guild_id = str(self.guild.currentData() or "")
        self._fill_guild()
        self._set_enabled(True)
        self.note.setText("")

    def _fill_guild(self) -> None:
        row = self.current_guild()
        if row is None:
            self.status.setText("—")
            return
        self._paint_status(row)
        self._select(self.voice, str(row.get("voice_id") or ""))
        self._select(self.addressing, str(row.get("addressing") or "name"))
        self._select(self.barge_in, str(row.get("barge_in") or "addressed_clear"))

    def _paint_status(self, row: dict) -> None:
        if row.get("on"):
            channel = str(row.get("channel") or "").strip()
            self.status.setText("On, in " + channel if channel else "On")
        else:
            self.status.setText("Off. Use ?voice on in Discord while you're in a voice channel.")

    @staticmethod
    def _select(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)
