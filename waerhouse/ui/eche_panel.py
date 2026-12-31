"""Eche tab: run, stop, settings, cogs, and a read-only feed. Chat with Eche is the DM drawer."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from waerhouse.eche.process import COG_MODULE
from waerhouse.safety.audit import redact
from waerhouse.ui.eche_settings import RESTART_NOTICE, EcheSettings
from waerhouse.ui.layout_fit import FlowLayout, fit_widgets
from waerhouse.ui.theme import DANGER_TEXT, SUCCESS_TEXT

_BACKEND_NAMES = {
    "cloud": "Groq",
    "openrouter": "OpenRouter",
    "ollama": "Ollama",
    "xai": "xAI",
    "meta": "Meta",
    "llamacpp": "llama.cpp",
}
_FEED_CHIPS = ("chat", "tool", "log", "reasoning", "errors")

def _runtime_state(settings: dict, ollama_model: str) -> dict:
    """Aliases for the runtime dropdown. Tests skip the disk scan."""
    aliases = []
    if not os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):
        try:
            from waerhouse.runtime.api import RuntimeClient

            aliases = [entry.alias for entry in RuntimeClient().models()]
        except Exception:
            aliases = []
    enabled = bool(settings.get("eche_use_runtime"))
    return {
        "enabled": enabled,
        "aliases": aliases,
        "previous": dict(settings.get("eche_runtime_previous") or {}),
        "selected": str(ollama_model or "") if enabled else "",
    }


def _offer_cog(name: str) -> bool:
    """Filename-level filter. The bridge still refuses media modules and the log line is shown."""
    text = str(name or "")
    if not COG_MODULE.fullmatch(text):
        return False
    lowered = text.lower()
    if text == "cogs.flash" or text.endswith(".flash"):
        return False
    if "relay" in lowered or "launcher" in lowered:
        return False
    return True


def _scan_cog_modules(root: Path) -> list[str]:
    """Read cog filenames only. Never import or execute them."""
    folder = Path(root) / "cogs"
    if not folder.is_dir():
        return []
    found = []
    for path in sorted(folder.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        parts = path.relative_to(folder).with_suffix("").parts
        module = "cogs." + ".".join(parts)
        if _offer_cog(module):
            found.append(module)
    return found


def _chip_for(kind: str) -> str:
    from waerhouse.eche.feed import chip_for

    return chip_for(kind)


def _gpu_summary(data: dict) -> str:
    running = data.get("running")
    if isinstance(running, dict):
        run = str(running.get("label") or running.get("model") or "running")
    elif running:
        run = str(running)
    else:
        run = "idle"
    waiting = data.get("waiting", 0)
    loaded = data.get("loaded") or []
    count = len(loaded) if isinstance(loaded, list) else loaded
    notice = " ".join(str(data.get("notice") or "").split())
    line = f"{run}, waiting {waiting}, loaded {count}"
    if notice:
        line = f"{line}. {notice}"
    return line


_MAX_LINES = 2000
_RESTART_KEYS = (
    "provider_backend", "cloud_model", "ollama_model", "openrouter_model", "xai_model",
    "meta_model", "llamacpp_model", "discord_token", "home_server_id", "inf_api_key",
    "openrouter_api_key", "meta_api_key", "xai_api_key", "chat_ctx", "runtime_backend",
    "gpu_vram_gb", "gpu_reserve_gb",
)


class _FeedPop(QDialog):
    """The live feed in its own window. Closing it puts the feed back."""

    def __init__(self, panel: "EchePanel"):
        super().__init__(None)
        self.setWindowTitle("Eche")
        self.setObjectName("echeFeedPop")
        self._panel = panel
        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._panel._return_feed()
        super().closeEvent(event)


class EchePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._host = parent
        self.setObjectName("echePanel")
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.platforms = QListWidget()
        self.platforms.setObjectName("echePlatforms")
        self.platforms.addItem("Discord")
        self.platforms.setCurrentRow(0)
        self.platforms.setFixedWidth(160)
        root.addWidget(self.platforms)
        # Only one platform today: the one-word sidebar wasted width, so it stays hidden (kept for tests/future).
        self.platforms.setVisible(False)

        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(8, 8, 8, 8)
        header = QHBoxLayout()
        self.dot = QLabel("")
        self.dot.setObjectName("StatusDot")
        self.dot.setFixedSize(8, 8)
        self.title_dot = self.dot
        self.run_btn = QPushButton("\u25b6  Run Eche")
        self.run_btn.setObjectName("echeRun")
        self.stop_btn = QPushButton("\u25a0  Stop Eche")
        self.stop_btn.setObjectName("echeStop")
        self.backend_label = QLabel("Groq")
        self.backend_label.setObjectName("echeBackend")
        self.reasoning_toggle = QCheckBox("Reasoning")
        self.reasoning_toggle.setObjectName("echeQuickReasoning")
        self.reasoning_toggle.setToolTip("Turn Eche's model thinking on or off. Applies on the next reply without restarting Eche.")
        self.reasoning_toggle.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.dm_btn = QPushButton("DM Eche")
        self.dm_btn.setObjectName("echeDm")
        self.dm_btn.setToolTip("Open a direct message with Eche.")
        for button, tip in (
            (self.run_btn, "Start Eche."),
            (self.stop_btn, "Stop Eche."),
            (self.dm_btn, "Open a direct message with Eche."),
        ):
            button.setToolTip(tip)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        header.addWidget(self.dot)
        header.addWidget(self.run_btn)
        header.addWidget(self.stop_btn)
        header.addWidget(self.backend_label, 1)
        header.addWidget(self.reasoning_toggle)
        header.addWidget(self.dm_btn)
        column.addLayout(header)

        self.settings_form = EcheSettings()
        self.settings_form.save_btn.clicked.connect(self._save_form)
        self.settings_form.voice_card.bind(self._voice_request, self._voice_runner())
        self.settings_form.install_btn.clicked.connect(self._eche_install)
        self.settings_form.update_btn.clicked.connect(self._eche_install)
        self.settings_form.rollback_btn.clicked.connect(self._eche_rollback)
        self.default_tools = self.settings_form.default_tools
        self.admin_tools = self.settings_form.admin_tools
        self.settings_form.provider.currentIndexChanged.connect(lambda _index: self._refresh_backend())
        self.settings_form.provider.currentIndexChanged.connect(lambda _index: self._fill_eche_models(False))
        self.settings_form.model.textChanged.connect(lambda _text: self._refresh_backend())
        self.settings_form.reasoning.toggled.connect(lambda _checked: self._sync_quick_reasoning())
        self.reasoning_toggle.toggled.connect(self._on_quick_reasoning)
        self.settings_form.refresh_models.clicked.connect(lambda: self._fill_eche_models(True))
        self._models_pending = None
        self._models_seq = 0

        overview = QWidget()
        overview_col = QVBoxLayout(overview)
        overview_col.setContentsMargins(12, 12, 12, 12)
        self.ready_label = QLabel("Ready: —")
        self.guilds_label = QLabel("Guilds: —")
        self.latency_label = QLabel("Latency: —")
        self.music_label = QLabel("Music: —")
        self.gpu_label = QLabel("GPU queue: —")
        self.gpu_label.setObjectName("echeGpuQueue")
        self.gpu_label.setWordWrap(True)
        self.gpu_holder_label = QLabel("GPU: —")
        self.gpu_holder_label.setObjectName("echeGpuHolder")
        self.gpu_holder_label.setWordWrap(True)
        self.gpu_holder_label.setToolTip("Who has a model on the GPU right now. Waerhouse and Eche take turns: each "
                                         "unloads its idle model when the other needs the room.")
        self.unifier_label = QLabel("")
        self.unifier_label.setObjectName("echeUnifier")
        self.unifier_label.setWordWrap(True)
        cards = QGridLayout()
        cards.setContentsMargins(0, 0, 0, 0)
        cards.setHorizontalSpacing(12)
        cards.setVerticalSpacing(12)
        self.status_cards = {}
        for col, (key, title, label) in enumerate((
            ("discord", "DISCORD", self.ready_label),
            ("guilds", "SERVERS", self.guilds_label),
            ("latency", "LATENCY", self.latency_label),
            ("music", "VOICE / MUSIC", self.music_label),
        )):
            card = QFrame()
            card.setObjectName("echeStatusCard")
            card.setProperty("card", "true")
            box = QVBoxLayout(card)
            box.setContentsMargins(14, 12, 14, 12)
            box.setSpacing(6)
            head = QLabel(title)
            head.setObjectName("PanelTitle")
            box.addWidget(head)
            label.setObjectName(label.objectName() or f"echeCard_{key}")
            label.setWordWrap(True)
            label.setVisible(False)  # raw text kept for readers/tests; the card shows a friendly value
            box.addWidget(label)
            value = QLabel("\u2014")
            value.setObjectName(f"echeCardValue_{key}")
            value.setWordWrap(True)
            box.addWidget(value)
            self.__dict__.setdefault("_card_values", {})[key] = value
            box.addStretch(1)
            card.setMinimumHeight(84)
            cards.addWidget(card, 0, col)
            cards.setColumnStretch(col, 1)
            self.status_cards[key] = card
        overview_col.addLayout(cards)
        gpu_card = QFrame()
        gpu_card.setObjectName("echeGpuCard")
        gpu_card.setProperty("card", "true")
        gpu_box = QVBoxLayout(gpu_card)
        gpu_box.setContentsMargins(14, 12, 14, 12)
        gpu_box.setSpacing(6)
        gpu_head = QLabel("GPU")
        gpu_head.setObjectName("PanelTitle")
        gpu_box.addWidget(gpu_head)
        for label in (self.gpu_label, self.gpu_holder_label, self.unifier_label):
            gpu_box.addWidget(label)
        overview_col.addWidget(gpu_card)
        self.status_cards["gpu"] = gpu_card
        actions_host = QWidget()
        actions = FlowLayout(actions_host)
        self.announce_btn = QPushButton("Announce…")
        self.reset_btn = QPushButton("Reset memory…")
        self.unlock_btn = QPushButton("Unlock memory…")
        for button, tip in (
            (self.announce_btn, "Send an announcement through Eche."),
            (self.reset_btn, "Reset Eche's memory. This cannot be undone."),
            (self.unlock_btn, "Unlock Eche's memory."),
        ):
            button.setToolTip(tip)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            if button is not self.reset_btn:
                actions.addWidget(button)
        actions_title = QLabel("QUICK ACTIONS")
        actions_title.setObjectName("PanelTitle")
        overview_col.addSpacing(6)
        overview_col.addWidget(actions_title)
        overview_col.addWidget(actions_host)
        overview_col.addStretch(1)
        danger = QFrame()
        danger.setObjectName("echeDangerZone")
        danger_row = QHBoxLayout(danger)
        danger_row.setContentsMargins(14, 10, 14, 10)
        danger_text = QVBoxLayout()
        danger_title = QLabel("Danger zone")
        danger_title.setObjectName("echeDangerTitle")
        danger_note = QLabel("Reset memory wipes Eche's conversation memory. It asks you to type RESET first.")
        danger_note.setObjectName("Muted")
        danger_note.setWordWrap(True)
        danger_text.addWidget(danger_title)
        danger_text.addWidget(danger_note)
        danger_row.addLayout(danger_text, 1)
        self.reset_btn.setParent(danger)
        self.reset_btn.setObjectName("danger")
        danger_row.addWidget(self.reset_btn)
        overview_col.addWidget(danger)

        cogs_page = QWidget()
        cogs_col = QVBoxLayout(cogs_page)
        cogs_col.setContentsMargins(12, 12, 12, 12)
        cog_row = QHBoxLayout()
        self.cog_refresh = QPushButton("Refresh")
        self.cog_refresh.setObjectName("echeCogRefresh")
        self.cog_refresh.setToolTip("Ask Eche which cogs are loaded.")
        self.cog_refresh.clicked.connect(lambda: self._send("LIST_COGS"))
        cog_row.addWidget(self.cog_refresh)
        cog_row.addStretch(1)
        cogs_col.addLayout(cog_row)
        self.cog_list = QListWidget()
        self.cog_list.setObjectName("echeCogs")
        self.cog_list.itemChanged.connect(self._toggle_cog)
        cogs_col.addWidget(self.cog_list, 1)
        self.cog_note = QLabel("")
        self.cog_note.setObjectName("echeCogNote")
        self.cog_note.setWordWrap(True)
        cogs_col.addWidget(self.cog_note)

        settings_page = QWidget()
        settings_col = QVBoxLayout(settings_page)
        settings_col.setContentsMargins(0, 0, 0, 0)
        settings_col.setSpacing(8)
        scroll = QScrollArea()
        scroll.setObjectName("echeSettingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMinimumWidth(0)
        scroll.setWidget(self.settings_form)
        settings_col.addWidget(scroll, 1)
        save_row = QHBoxLayout()
        save_row.setContentsMargins(12, 0, 12, 12)
        save_row.setSpacing(8)
        save_row.addWidget(self.settings_form.save_btn)
        save_row.addWidget(self.settings_form.notice, 1)
        settings_col.addLayout(save_row)

        feed_page = QWidget()
        feed_col = QVBoxLayout(feed_page)
        feed_col.setContentsMargins(12, 12, 12, 12)
        feed_col.setSpacing(8)
        chip_row = QHBoxLayout()
        self._chips: dict[str, QPushButton] = {}
        for name in _FEED_CHIPS:
            chip = QPushButton(name)
            chip.setObjectName("echeChip" + name[:1].upper() + name[1:])
            chip.setCheckable(True)
            chip.setChecked(True)
            chip.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            chip.toggled.connect(lambda _checked: self._render_feed())
            self._chips[name] = chip
            chip_row.addWidget(chip)
        chip_row.addStretch(1)
        feed_col.addLayout(chip_row)
        feed_row = QHBoxLayout()
        feed_title = QLabel("Live feed")
        feed_title.setObjectName("PanelTitle")
        self.float_btn = QPushButton("Pop out")
        self.float_btn.setObjectName("echePopOut")
        self.float_btn.setToolTip("Open the live feed in its own window.")
        self.float_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.float_btn.clicked.connect(self._pop_feed)
        feed_row.addWidget(feed_title)
        feed_row.addStretch(1)
        feed_row.addWidget(self.float_btn)
        feed_col.addLayout(feed_row)
        self._feed_home = QVBoxLayout()
        self.feed = QPlainTextEdit()
        self.feed.setObjectName("echeFeed")
        self.feed.setReadOnly(True)
        self.feed.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.feed.setPlaceholderText("Eche")
        self._feed_home.addWidget(self.feed)
        feed_col.addLayout(self._feed_home, 1)

        self.subtabs = QTabWidget()
        self.subtabs.setObjectName("echeSubTabs")
        self.subtabs.tabBar().setObjectName("subTabs")
        self.subtabs.addTab(overview, "Overview")
        self.subtabs.addTab(cogs_page, "Cogs")
        self.subtabs.addTab(settings_page, "Settings")
        self.subtabs.addTab(feed_page, "Feed")

        # The sub-tabs fill the width like the other main tabs. An empty splitter pad used to sit to their right
        # (a leftover of the standalone Eche window's right pane), which left a blank column.
        column.addWidget(self.subtabs, 1)
        root.addWidget(right, 1)

        self._status = {}
        self._tab_ready = False
        self._tab_error = False
        self._feed_pop: _FeedPop | None = None
        self._feed_entries: list[dict] = []
        self._filling_cogs = False
        self._loaded_once = False
        self.run_btn.clicked.connect(self._run)
        self.stop_btn.clicked.connect(self._stop)
        self.dm_btn.clicked.connect(self._open_dm)
        self.announce_btn.clicked.connect(self._announce)
        self.reset_btn.clicked.connect(self._reset)
        self.unlock_btn.clicked.connect(self._unlock)
        self._timer = QTimer(self)
        self._timer.setInterval(10_000)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._paint_dot(False)
        self._refresh_gpu_holder()
        self._refresh_backend()
        self._render_cogs([])
        fit_widgets(self)

    def _sync_quick_reasoning(self) -> None:
        checked = bool(self.settings_form.reasoning.isChecked())
        self.reasoning_toggle.blockSignals(True)
        try:
            self.reasoning_toggle.setChecked(checked)
        finally:
            self.reasoning_toggle.blockSignals(False)

    def _on_quick_reasoning(self, checked: bool) -> None:
        key = self.settings_form.reasoning_key()
        self.settings_form.set_reasoning_live(bool(checked))
        self._setting(key, bool(checked))

    def _refresh_backend(self) -> None:
        form = self.settings_form
        backend = form._backend()
        label = _BACKEND_NAMES.get(backend, backend)
        model = form.model.text().strip()
        if model.lower() in {"no model saved"}:
            model = ""
        self.backend_label.setText(f"{label} · {model}" if model else label)
        self._sync_quick_reasoning()

    def _fill_eche_models(self, refresh: bool = False) -> None:
        """Cache fill (refresh=False) or a network Refresh. Runs off the UI thread."""
        window = self._window()
        client = getattr(window, "client", None)
        run = getattr(window, "_run", None)
        if client is None or not callable(getattr(client, "eche_models", None)) or not callable(run):
            return
        form = self.settings_form
        backend = form._backend()
        key = form.typed_slot_key() if refresh else ""
        self._models_seq = int(self._models_seq or 0) + 1
        token = (backend, bool(refresh), self._models_seq)
        self._models_pending = token
        if refresh:
            form.refresh_models.setEnabled(False)

        def work():
            try:
                row = dict(client.eche_models(backend, refresh=refresh, key=key) or {})
            except Exception:
                row = {"models": [], "error": "The model list could not be fetched. Try again."}
            models = [
                str(item).strip()
                for item in (row.get("models") or [])
                if str(item or "").strip()
            ]
            return {
                "models": models,
                "error": str(row.get("error") or "").strip(),
                "_backend": backend,
                "_token": token,
            }

        def done(row):
            if refresh:
                form.refresh_models.setEnabled(True)
            row = row or {}
            if row.get("_token") != self._models_pending:
                return
            if form._backend() != row.get("_backend"):
                return
            form.apply_model_list(row.get("models") or [], row.get("error") or "")
            self._refresh_backend()

        run(work, done)

    def _open_dm(self) -> None:
        window = self._window()
        opener = getattr(window, "open_eche_dm", None)
        if callable(opener):
            opener()

    def _eche_home(self) -> Path | None:
        window = self._window()
        if window is None:
            return None
        host = getattr(window, "app_host", None)
        for owner in (host, window, getattr(window, "client", None)):
            if owner is None:
                continue
            home = getattr(owner, "home", None)
            if home:
                return Path(home)
        return None

    def _known_cogs(self) -> list[str]:
        home = self._eche_home()
        if home is None:
            return []
        try:
            from waerhouse.eche.paths import active_backend

            root = active_backend(home)
        except Exception:
            return []
        if root is None:
            return []
        try:
            return _scan_cog_modules(root)
        except OSError:
            return []

    def _render_cogs(self, loaded: list[str]) -> None:
        names = []
        seen = set()
        for name in list(loaded or []) + self._known_cogs():
            if name in seen or not _offer_cog(name):
                continue
            seen.add(name)
            names.append(name)
        self._filling_cogs = True
        self.cog_list.blockSignals(True)
        try:
            self.cog_list.clear()
            loaded_set = set(loaded or [])
            for name in names:
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Checked if name in loaded_set else Qt.CheckState.Unchecked
                )
                self.cog_list.addItem(item)
        finally:
            self.cog_list.blockSignals(False)
            self._filling_cogs = False

    def _toggle_cog(self, item: QListWidgetItem) -> None:
        if self._filling_cogs:
            return
        name = item.text().strip()
        if not _offer_cog(name):
            return
        self._send("TOGGLE_COG " + name)

    def _render_feed(self) -> None:
        allowed = {name for name, chip in self._chips.items() if chip.isChecked()}
        lines = [row["text"] for row in self._feed_entries if row["chip"] in allowed]
        if len(lines) > _MAX_LINES:
            lines = lines[-_MAX_LINES:]
        self.feed.setPlainText("\n".join(lines))

    def _window(self):
        host = getattr(self, "_host", None)
        if host is not None and hasattr(host, "main_tabs"):
            return host
        widget = self
        while widget is not None:
            if hasattr(widget, "client") and hasattr(widget, "_run") and hasattr(widget, "main_tabs"):
                return widget
            parent = widget.parent() if callable(getattr(widget, "parent", None)) else None
            widget = parent
        return None

    def sync_tab(self) -> None:
        window = self._window()
        tabs = getattr(window, "main_tabs", None)
        page = getattr(window, "eche_page", None)
        if tabs is None or page is None:
            return
        index = tabs.indexOf(page)
        if index < 0:
            return
        if self._tab_error:
            mark = "!"
        elif self._tab_ready:
            mark = "●"
        else:
            mark = "○"
        tabs.setTabText(index, f"Eche {mark}")
        rail = getattr(window, "nav_rail", None)
        if rail is not None:
            rail.sync()

    def _call(self, fn, note: str) -> None:
        window = self._window()
        if window is None:
            return
        run = getattr(window, "_run", None)

        def work():
            try:
                return fn()
            except Exception:
                return {"_error": note}

        def done(row):
            if isinstance(row, dict) and row.get("_error"):
                self._note(str(row["_error"]))
                return
            self._drain()

        if callable(run):
            run(work, done)
            return
        done(work())

    def _start(self):
        window = self._window()
        client = getattr(window, "client", None)
        host = getattr(window, "app_host", None)
        if client is not None and callable(getattr(client, "eche_start", None)):
            return lambda: client.eche_start()
        if host is not None:
            return lambda: host.start_eche()
        return None

    def _stopper(self):
        window = self._window()
        client = getattr(window, "client", None)
        host = getattr(window, "app_host", None)
        if client is not None and callable(getattr(client, "eche_stop", None)):
            return lambda: client.eche_stop()
        if host is not None:
            return lambda: host.stop_eche()
        return None

    def _commander(self):
        window = self._window()
        client = getattr(window, "client", None)
        host = getattr(window, "app_host", None)
        if client is not None and callable(getattr(client, "eche_command", None)):
            return lambda command: client.eche_command(command)
        if host is not None:
            return lambda command: host.eche_command(command)
        return None

    def _run(self) -> None:
        start = self._start()
        if start is None:
            return
        self._call(start, "Eche could not be started. Details in logs.")

    def _stop(self) -> None:
        stop = self._stopper()
        if stop is None:
            return
        self._call(stop, "Eche could not be stopped. Details in logs.")

    def _announce(self) -> None:
        text, ok = QInputDialog.getText(self, "Announce", "Announcement")
        if not ok or not str(text).strip():
            return
        self._send("ANNOUNCE " + " ".join(str(text).split()))

    def _reset(self) -> None:
        typed, ok = QInputDialog.getText(self, "Reset memory", "Type RESET to reset Eche's memory.")
        if not ok or str(typed).strip() != "RESET":
            return
        self._send("RESET_MEMORY")

    def _unlock(self) -> None:
        answer = QMessageBox.question(self, "Unlock memory", "Unlock Eche's memory?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._send("UNLOCK_MEMORY")

    def _send(self, command: str) -> None:
        command_of = self._commander()
        if command_of is None:
            return
        self._call(lambda: command_of(command), "That could not be sent. Details in logs.")

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        # Saved values are read on the first show and after a save. Coming back to the tab with unsaved edits
        # keeps them (a reload used to wipe a half-typed token on every tab switch).
        if self._loaded_once and self.settings_form.has_unsaved():
            return
        self._loaded_once = True
        self._load_saved()

    def _setting(self, key: str, value) -> None:
        """One flag, as "1" or "0". Failures land on the Eche save bar."""
        text = "1" if value is True or str(value).strip().lower() in {"1", "true", "yes", "on"} else "0"
        window = self._window()
        client = getattr(window, "client", None)
        host = getattr(window, "app_host", None)
        run = getattr(window, "_run", None)
        if client is not None and callable(getattr(client, "eche_settings", None)):
            call = lambda: client.eche_settings({key: text})
        elif host is not None:
            call = lambda: host.eche_apply({key: text})
        else:
            return

        def work():
            try:
                return call() or {}
            except Exception as exc:
                return {"_error": str(exc)}

        def done(row):
            if isinstance(row, dict) and row.get("_error"):
                self._save_error(str(row["_error"]))
                return
            self._drain()

        if callable(run):
            run(work, done)
            return
        done(work())

    def _save_error(self, text: str) -> None:
        raw = " ".join(str(text or "").split())
        page = self.settings_form
        if "can't be blank" in raw:
            page.mark_invalid(page.admin_ids)
            page.show_notice("Set Admin IDs (or Owner UID) first.")
            return
        if "needs a set object" in raw or "Update Eche to load saved values" in raw:
            page.show_notice("Update Eche to load saved values")
            return
        if raw.startswith("HTTP ") and ":" in raw:
            raw = raw.split(":", 1)[1].strip() or raw
        page.show_notice(raw[:240] or "Eche settings could not be saved. Details in logs.")

    def _load_saved(self) -> None:
        window = self._window()
        client = getattr(window, "client", None)
        run = getattr(window, "_run", None)
        if client is None or not callable(getattr(client, "eche_settings_read", None)) or not callable(run):
            return

        def work():
            try:
                row = dict(client.eche_settings_read() or {})
            except Exception as exc:
                return {"_error": str(exc)}
            uid = ""
            settings = {}
            if callable(getattr(client, "get_settings", None)):
                try:
                    settings = dict(client.get_settings() or {})
                    uid = str(settings.get("eche_owner_uid") or "")
                except Exception:
                    settings = {}
            row["_owner_uid"] = uid
            row["_runtime"] = _runtime_state(settings, (row.get("values") or {}).get("ollama_model") or "")
            return row

        def done(row):
            row = row or {}
            if row.get("_error"):
                self._save_error(str(row["_error"]))
                return
            if self.settings_form.has_unsaved():
                return  # the user started editing while the read was out: their edits win
            self.settings_form.load(
                row.get("values") or {},
                row.get("secrets_set") or {},
                owner_uid=row.get("_owner_uid", ""),
            )
            runtime = row.get("_runtime") or {}
            self.settings_form.set_runtime(
                runtime.get("enabled"), runtime.get("aliases") or [], runtime.get("previous") or {},
                selected=str(runtime.get("selected") or ""),
            )
            self._refresh_backend()
            self._fill_eche_models(False)
            self._refresh_versions()

        run(work, done)

    def _voice_runner(self):
        window = self._window()
        run = getattr(window, "_run", None) if window is not None else None
        return run if callable(run) else None

    def _voice_request(self, action: str = "get", **fields) -> dict:
        """Voice settings live in the running Eche; ask it over the host's Eche pipe."""
        window = self._window()
        client = getattr(window, "client", None)
        host = getattr(window, "app_host", None)
        if client is not None and callable(getattr(client, "eche_voice", None)):
            return dict(client.eche_voice(action, **fields) or {})
        if host is not None and callable(getattr(host, "eche_voice", None)):
            return dict(host.eche_voice(action, fields) or {})
        return {"ok": False, "error": "Voice settings aren't available here."}

    def _save_form(self) -> None:
        page = self.settings_form
        message = page.validate()
        if message:
            page.show_notice(message)
            return
        eche = page.values()
        fields = {}
        if page.owner_edited():
            fields["eche_owner_uid"] = page.owner()
        if page.runtime_dirty():
            plan = page.runtime_plan()
            eche.update(plan["changes"])
            fields["eche_use_runtime"] = plan["enabled"]
            fields["eche_runtime_previous"] = plan["previous"]
        window = self._window()
        client = getattr(window, "client", None)
        run = getattr(window, "_run", None)
        if client is None or not callable(run):
            return
        restart = bool(eche) and any(key in eche for key in _RESTART_KEYS)

        def work():
            try:
                if eche and callable(getattr(client, "eche_settings", None)):
                    client.eche_settings(eche)
                saved = {}
                if fields and callable(getattr(client, "update_settings", None)):
                    saved = client.update_settings(**fields) or {}
                read = None
                read_error = ""
                if callable(getattr(client, "eche_settings_read", None)):
                    try:
                        read = client.eche_settings_read()
                    except Exception as exc:
                        read_error = str(exc)
                return {"_saved": True, "_read": read, "_read_error": read_error, "_settings": saved}
            except Exception as exc:
                return {"_error": str(exc)}

        def done(row):
            row = row or {}
            if row.get("_error"):
                self._save_error(str(row["_error"]))
                return
            read = row.get("_read")
            if isinstance(read, dict):
                page.load(read.get("values") or {}, read.get("secrets_set") or {}, owner_uid=page.owner())
                self._refresh_backend()
                self._fill_eche_models(False)
            saved = row.get("_settings") or {}
            if isinstance(saved, dict) and "eche_use_runtime" in saved:
                page.set_runtime(
                    saved.get("eche_use_runtime"),
                    [page.runtime_model.itemText(i) for i in range(page.runtime_model.count())],
                    saved.get("eche_runtime_previous") or {},
                    selected=str(((read.get("values") or {}) if isinstance(read, dict) else {}).get("ollama_model") or ""),
                )
            if row.get("_read_error"):
                self._save_error(str(row["_read_error"]))
                return
            page.show_notice(RESTART_NOTICE if restart else "")

        run(work, done)

    def _refresh_versions(self) -> None:
        window = self._window()
        client = getattr(window, "client", None)
        run = getattr(window, "_run", None)
        if client is None or not callable(getattr(client, "eche_status", None)) or not callable(run):
            return

        def work():
            try:
                return dict(client.eche_status() or {})
            except Exception:
                return {}

        def done(row):
            row = row or {}
            self.settings_form.set_versions(str(row.get("commit") or ""), str(row.get("latest") or ""))

        run(work, done)

    def _eche_install(self) -> None:
        window = self._window()
        client = getattr(window, "client", None)
        run = getattr(window, "_run", None)
        if client is None or not callable(getattr(client, "eche_install", None)) or not callable(run):
            return

        def done(_row):
            self._watch_eche()

        self.settings_form.show_progress("Installing…")
        run(client.eche_install, done)

    def _watch_eche(self) -> None:
        window = self._window()
        client = getattr(window, "client", None)
        run = getattr(window, "_run", None)
        if client is None or not callable(getattr(client, "eche_install_status", None)) or not callable(run):
            return

        def done(row):
            row = row or {}
            phase = str(row.get("phase") or "")
            if row.get("error") or phase == "failed":
                self.settings_form.show_progress("Install failed. Details in logs.")
                return
            if row.get("ok") or phase == "finished":
                self.settings_form.show_progress("Installed.")
                self._refresh_versions()
                return
            line = str(row.get("line") or phase or "")
            self.settings_form.show_progress(line)
            if phase in {"", "idle"}:
                return
            QTimer.singleShot(400, self._watch_eche)

        run(client.eche_install_status, done)

    def _eche_rollback(self) -> None:
        window = self._window()
        client = getattr(window, "client", None)
        run = getattr(window, "_run", None)
        if client is None or not callable(getattr(client, "eche_rollback", None)) or not callable(run):
            return

        def done(row):
            if (row or {}).get("ok"):
                self.settings_form.show_progress("Rolled back.")
                self._refresh_versions()
            else:
                self.settings_form.show_progress("Rollback failed. Details in logs.")

        run(client.eche_rollback, done)

    def _pop_feed(self) -> None:
        pop = self._feed_pop
        if pop is not None and pop.isVisible():
            pop.raise_()
            return
        pop = _FeedPop(self)
        self.feed.setParent(None)
        pop.layout().addWidget(self.feed)
        self._feed_pop = pop
        pop.resize(640, 320)
        pop.show()

    def _return_feed(self) -> None:
        if self.feed.parent() is not self:
            self.feed.setParent(None)
            self._feed_home.addWidget(self.feed)
        self._feed_pop = None

    def _refresh_gpu_holder(self) -> None:
        """'GPU: Eche · Inkling-2-Mini 19.6 GB (busy)' / 'GPU: Waerhouse · …' / 'GPU: free'. Tiny local files only."""
        try:
            from waerhouse import gpu_resident, gpu_share

            if not gpu_share.enabled():
                self.gpu_holder_label.setText("GPU sharing with Eche: off")
                return
            text = gpu_share.holder_line(own_rows=gpu_resident.collect())
            waiting = gpu_share.waiting_text()
            if waiting:
                text = (text + " · " if text else "") + waiting
            self.gpu_holder_label.setText(redact(text or "GPU: —"))
        except Exception:
            self.gpu_holder_label.setText("GPU: —")

    def _poll(self) -> None:
        self._refresh_gpu_holder()
        window = self._window()
        client = getattr(window, "client", None)
        host = getattr(window, "app_host", None)
        running = False
        if host is not None:
            running = bool(getattr(getattr(host, "eche", None), "running", False))
        if not running or client is None:
            self._drain()
            return
        command_of = self._commander()
        if command_of is None:
            return
        self._call(lambda: command_of("STATUS"), "")

    def _drain(self) -> None:
        window = self._window()
        client = getattr(window, "client", None)
        host = getattr(window, "app_host", None)
        events = []
        if client is not None and callable(getattr(client, "eche_events", None)):
            try:
                events = list(client.eche_events() or [])
            except Exception:
                events = []
        elif host is not None and callable(getattr(host, "eche_events", None)):
            try:
                events = list(host.eche_events() or [])
            except Exception:
                events = []
        for event in events:
            if isinstance(event, dict):
                self.take_event(event)

    def take_event(self, event: dict) -> None:
        kind = str((event or {}).get("event") or "")
        data = (event or {}).get("data")
        if kind in {"ready", "fatal", "status"}:
            if isinstance(data, dict):
                self._status = dict(data)
            ready = kind != "fatal" and bool((self._status or {}).get("ready", kind == "ready"))
            self._paint_dot(ready, error=kind == "fatal")
        if kind == "gpu_queue" and isinstance(data, dict):
            self.gpu_label.setText("GPU queue: " + redact(_gpu_summary(data)))
        if kind == "cog_list" and isinstance(data, dict):
            loaded = data.get("loaded") or []
            self._render_cogs([str(name) for name in loaded])
        if kind == "unifier_update":
            text = _line(kind, data)
            self.unifier_label.setText(redact(" ".join(str(text or "").split()))[:240])
        chip = _chip_for(kind)
        if chip:
            self._note(_line(kind, data), chip)
        if kind == "log" and isinstance(data, dict) and str(data.get("channel") or "") == "cogs":
            note = self._feed_entries[-1]["text"] if self._feed_entries else ""
            self.cog_note.setText(note)

    def _paint_dot(self, ready: bool, error: bool = False) -> None:
        self._tab_ready = bool(ready) and not error
        self._tab_error = bool(error)
        color = SUCCESS_TEXT if self._tab_ready else DANGER_TEXT
        style = f"background: {color}; border-radius: 2px; min-width: 8px; max-width: 8px;"
        self.dot.setStyleSheet(style)
        status = self._status or {}
        ready_text = status.get("ready", ready)
        guilds = status.get("guilds", "")
        latency = status.get("latency_ms", "")
        music = status.get("music_playing", "")
        self.dot.setToolTip(
            "ready {ready}, guilds {guilds}, latency_ms {latency}, music_playing {music}".format(
                ready=ready_text,
                guilds=guilds,
                latency=latency,
                music=music,
            )
        )
        if error:
            state = "Error"
        elif self._tab_ready:
            state = "Online"
        elif ready_text in (False, "False", "", None) and not status:
            state = "Stopped"
        else:
            state = "Not ready"
        color = SUCCESS_TEXT if self._tab_ready else (DANGER_TEXT if error else "")
        self.ready_label.setText(f"Ready: {ready_text}")
        self.ready_state = state
        guild_text = str(guilds).strip()
        self.guilds_label.setText(f"Guilds: {guilds}" if guild_text else "Guilds: \u2014")
        latency_text = str(latency).strip()
        if latency_text:
            try:
                latency_text = f"{float(latency_text):.0f} ms"
            except ValueError:
                pass
        self.latency_label.setText(f"Latency: {latency_text or chr(0x2014)}")
        music_text = str(music).strip()
        if music_text in ("True", "true"):
            music_text = "Playing"
        elif music_text in ("False", "false"):
            music_text = "Idle"
        self.music_label.setText(f"Music: {music_text or chr(0x2014)}")
        self._paint_state_labels(state, color)
        self.sync_tab()

    def _paint_state_labels(self, state: str, color: str) -> None:
        values = getattr(self, "_card_values", {})
        big = "font-size: 20px; font-weight: 700;"
        if "discord" in values:
            values["discord"].setText(state)
            values["discord"].setStyleSheet(f"{big} color: {color};" if color else big)
        for key, label in (("guilds", self.guilds_label), ("latency", self.latency_label), ("music", self.music_label)):
            if key in values:
                text = label.text().split(":", 1)[-1].strip() or "\u2014"
                if key == "guilds" and text.isdigit():
                    text = f"{text} guild" + ("" if text == "1" else "s")
                values[key].setText(text)
                values[key].setStyleSheet("font-size: 18px; font-weight: 600;")
        self.ready_label.setToolTip(self.ready_label.text())

    def _note(self, text: str, chip: str = "chat") -> None:
        line = redact(" ".join(str(text or "").split()))
        if len(line) > 240:
            line = line[:237] + "..."
        if not line:
            return
        self._feed_entries.append({"chip": chip, "text": line})
        if len(self._feed_entries) > _MAX_LINES:
            self._feed_entries = self._feed_entries[-_MAX_LINES:]
        self._render_feed()


def _line(kind: str, data) -> str:
    if isinstance(data, dict):
        if kind == "log":
            return str(data.get("message") or data.get("text") or "")
        if kind == "tool":
            parts = [data.get("name") or "", data.get("user") or "", data.get("detail") or ""]
            return " ".join(str(part) for part in parts if str(part).strip())
        if kind in {"reasoning", "unifier_update"}:
            return str(data.get("text") or "")
        text = data.get("text") or data.get("message") or data.get("content") or data.get("summary") or ""
        return str(text or kind)
    return str(data or kind)
