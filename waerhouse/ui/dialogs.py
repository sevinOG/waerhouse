"""Agent editor, provider profiles, and settings."""

from __future__ import annotations

from pathlib import Path

import shiboken6
from PySide6.QtCore import QDate, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel as PlainLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from waerhouse.agents import AGENT_COLORS, PRESETS, REPLY_LABELS, apply_kind_limits, migrate_toolsets
from waerhouse.media_backends import BACKENDS, normalize_backends
from waerhouse.safety.output_check import DEFAULT_LOCAL_CHECK_MODEL, DEFAULT_XAI_CHECK_MODEL
from waerhouse.ui.model_combo import ModelComboBox, current_model, fill_model_combo
from waerhouse.ui.badges import circle_pixmap
from waerhouse.ui.layout_fit import SCROLLBAR_GUTTER, FlowLayout, fit_widgets
from waerhouse.ui.layout_fit import WrapLabel as QLabel
from waerhouse.ui.layout_fit import WrapCheckBox as QCheckBox
from waerhouse.ui.window_guard import track_user_edits
from waerhouse.ui.workers import CallThread

COLORS = AGENT_COLORS


def _local_time(ts: str) -> str:
    """An audit timestamp (UTC ISO) as this PC's local date and time."""
    from datetime import datetime

    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%b %d %H:%M:%S")
    except (TypeError, ValueError):
        return ts


class ToolHistoryDialog(QDialog):
    """Recent tool calls for one agent. Newest first; no prompt text or secrets."""

    def __init__(self, client, agent_id: str, agent_name: str = "", activity: str = "", parent=None):
        super().__init__(parent)
        self.client = client
        self.agent_id = agent_id
        self.setWindowTitle(f"Tool history — {agent_name or agent_id}")
        self.setMinimumWidth(360)
        self.setMinimumHeight(220)
        root = QVBoxLayout(self)
        self.activity = QLabel("")
        self.activity.setObjectName("toolHistoryActivity")
        self.set_activity(activity, refresh=False)
        root.addWidget(self.activity)
        self.list = QListWidget()
        self.list.setObjectName("toolHistoryList")
        root.addWidget(self.list, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        root.addWidget(close)
        self._fill()

    def set_activity(self, state: str, refresh: bool = True) -> None:
        """What the agent is doing now (kept live by the main window); a finished tool refreshes the list."""
        from waerhouse.rooms import activity_icon

        glyph = activity_icon(state)
        shown = {"": "idle", "gpu_wait": "waiting for the GPU", "thinking": "thinking", "swarm": "running a swarm",
                 "bridge_wait": "waiting for Grok Bot"}.get(str(state or ""), str(state))
        self.activity.setText(f"Now: {glyph} {shown}".replace("  ", " ") if glyph else f"Now: {shown}")
        if refresh:
            self._fill()

    def _fill(self) -> None:
        from waerhouse.tools.registry import display_name

        try:
            rows = self.client.agent_tools(self.agent_id, limit=50)
        except Exception:
            rows = []
        self.list.clear()
        for row in rows or []:
            when = _local_time(str(row.get("ts") or ""))
            name = display_name(str(row.get("tool") or ""))
            if row.get("tool") == "swarm_worker":
                name = f"swarm round {row.get('round', '?')}, worker {row.get('worker', '?')}"
                if row.get("task_kind"):
                    name += f" ({row['task_kind']})"
                orchestrator = str(row.get("orchestrator_name") or "")
                if orchestrator and orchestrator != str(row.get("agent_name") or ""):
                    name += f" for {orchestrator}"
            status = str(row.get("status") or "")
            sha = str(row.get("args_sha") or "")[:8]
            bits = [when, name]
            if status:
                bits.append(status)
            if sha:
                bits.append(sha)
            if row.get("declined"):
                bits.append("declined")
            if row.get("auto_approved"):
                bits.append("auto")
            if row.get("collaborative"):
                bits.append("collaboration")
            self.list.addItem(" · ".join(b for b in bits if b))


SWARM_SHELL_LABEL = "Swarm workers may use a sandboxed shell"
SWARM_SHELL_TIP = (
    "Off by default. Only for a repository target: each worker gets its own scratch copy, and only allowlisted "
    "build / test / lint commands run there, with a time limit. No installs, no network unless the orchestrator "
    "grants it for a task. The result lands on a new branch; nothing is pushed.")
SWARM_SHELL_OFF_HINT = "Turn on Process swarm first."
SWARM_SHELL_WORKER_HINT = "Set this on the orchestrating agent; a swarm worker never runs commands itself."


# provider kind -> what the Kind list shows. Ollama is not offered for a new agent.
KIND_LABELS = {
    "xai": "xai", "meta": "meta", "groq": "groq", "openrouter": "openrouter",
    "openai": "openai", "llamacpp": "llama.cpp", "bridge": "bridge",
}
LOCAL_MODEL_KINDS = {"ollama", "llamacpp"}  # the Model box lists the server's models (Refresh) and takes a typed name
CLOUD_KINDS = {"xai", "meta", "groq", "openrouter"}


class AgentForm(QWidget):
    """Agent editor fields shared by the dialog and the Agents tab."""

    saved = Signal()
    embedded_done = Signal()

    def __init__(self, client, agent: dict | None, parent=None, media_allowed: bool = True):
        super().__init__(parent)
        self.client = client
        self.agent = migrate_toolsets(dict(agent or {})) if agent else {}  # an older agent: the boxes its kind implied
        self._media_allowed = bool(media_allowed)
        self._threads: list[CallThread] = []
        self._providers: list[dict] = []
        self._touched = False  # the person changed something since the last save
        self._closing = False
        self._leave_pending = False
        self._discarded = False
        self._hold_open = False
        self._avatar_bytes: bytes | None = None
        self._avatar_remove = False
        self._previous_provider = str(self.agent.get("previous_provider") or "")
        self._previous_model = str(self.agent.get("previous_model") or "")
        self._runtime_entries: list[dict] = []
        self._runtime_match = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("agentScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(4, 4, SCROLLBAR_GUTTER + 4, 4)  # the scrollbar never sits on the fields
        self.scroll.setWidget(content)
        outer.addWidget(self.scroll, 1)
        form = QFormLayout()
        form.setSpacing(8)
        self.name = QLineEdit(self.agent.get("name") or "")
        self.name.setPlaceholderText("Name")
        form.addRow("Name", self.name)

        color_row = QHBoxLayout()
        self.color = QLineEdit(self.agent.get("avatar_color") or COLORS[0])
        color_row.addWidget(self.color)
        for hex_color in COLORS:
            chip = QPushButton("")
            chip.setFixedSize(18, 18)
            chip.setStyleSheet(f"background:{hex_color}; border:1px solid #2C2E37; border-radius:0px;")
            chip.clicked.connect(lambda _checked=False, value=hex_color: self.color.setText(value))
            color_row.addWidget(chip)
        wrap = QWidget()
        wrap.setLayout(color_row)
        form.addRow("Colour", wrap)

        picture = QHBoxLayout()
        picture.setContentsMargins(0, 0, 0, 0)
        picture.setSpacing(8)
        self.avatar_preview = PlainLabel("")
        self.avatar_preview.setObjectName("agentAvatarPreview")
        self.avatar_preview.setFixedSize(48, 48)
        self.choose_picture = QPushButton("Choose picture…")
        self.choose_picture.setObjectName("choosePicture")
        self.choose_picture.clicked.connect(self._choose_picture)
        self.remove_picture = QPushButton("Remove")
        self.remove_picture.setObjectName("removePicture")
        self.remove_picture.clicked.connect(self._remove_picture)
        picture.addWidget(self.avatar_preview)
        picture.addWidget(self.choose_picture)
        picture.addWidget(self.remove_picture)
        picture.addStretch(1)
        picture_wrap = QWidget()
        picture_wrap.setLayout(picture)
        form.addRow("Picture", picture_wrap)
        self._paint_editor_avatar(None)

        self.provider = QComboBox()
        self.provider.currentIndexChanged.connect(self._on_provider)
        form.addRow("Provider", self.provider)
        # Grok Bot bridge: which registered bot answers (bridge/bots.json; register with
        # `python -m waerhouse.bridge register`). Replaces typing a webhook URL and key.
        self.bridge_bot = QComboBox()
        self.bridge_bot.setObjectName("bridgeBot")
        self.bridge_bot.setToolTip("The registered Grok Bot this agent's requests ping. Register one with:\n"
                                   "python -m waerhouse.bridge register --name NAME --url URL --key-stdin")
        self._bridge_bots: list[dict] = []
        form.addRow("Grok Bot", self.bridge_bot)
        self._form_main = form
        self._show_bridge_row(False)

        model_row = QHBoxLayout()
        self.model = QLineEdit(self.agent.get("model") or "")
        self.model_list = QComboBox()
        self.model_list.setEditable(True)  # a model name can be typed when the list is empty (server not running)
        self.model_list.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_list.setMinimumContentsLength(8)
        self.model_list.setMinimumWidth(0)
        self.model_list.setVisible(False)
        self.refresh_models = QPushButton("Refresh")
        self.refresh_models.clicked.connect(lambda: self._refresh_models(True))
        self.move_runtime = QPushButton("Move to local runtime")
        self.move_runtime.setObjectName("moveToRuntime")
        self.move_runtime.setVisible(False)
        self.move_runtime.setMinimumWidth(0)
        self.move_runtime.clicked.connect(self._move_to_runtime)
        self.revert_runtime = QPushButton("Revert")
        self.revert_runtime.setObjectName("revertRuntime")
        self.revert_runtime.setVisible(False)
        self.revert_runtime.setMinimumWidth(0)
        self.revert_runtime.clicked.connect(self._revert_runtime)
        model_row.addWidget(self.model, 1)
        model_row.addWidget(self.model_list, 1)
        model_row.addWidget(self.refresh_models)
        model_row.addWidget(self.move_runtime)
        model_row.addWidget(self.revert_runtime)
        model_wrap = QWidget()
        model_wrap.setLayout(model_row)
        form.addRow("Model", model_wrap)
        self.model_hint = QLabel("")
        self.model_hint.setObjectName("Muted")
        self.model_hint.setWordWrap(True)
        self.model_hint.setVisible(False)
        form.addRow("", self.model_hint)

        # Unique key: an API key for this agent only. It overrides the provider's global key; unchecking or clearing it
        # falls back to the global one. The key is write-only (kept in the keyring); only a masked suffix shows.
        self.unique_key = QCheckBox("Unique key")
        self.unique_key.setObjectName("uniqueKey")
        self.unique_key.setToolTip("Give this agent its own API key. It is used for this agent's replies, Test and "
                                   "model list instead of the provider's key. Unchecked: the provider's key is used.")
        self.unique_key.setChecked(bool(self.agent.get("unique_key")))
        self.unique_key_field = QLineEdit()
        self.unique_key_field.setObjectName("uniqueKeyField")
        self.unique_key_field.setEchoMode(QLineEdit.EchoMode.Password)
        self.unique_key_field.setMinimumWidth(0)
        self.unique_key_clear = QPushButton("Clear key")
        self.unique_key_clear.setObjectName("uniqueKeyClear")
        self.unique_key_clear.clicked.connect(self._clear_unique_key)
        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.addWidget(self.unique_key_field, 1)
        key_row.addWidget(self.unique_key_clear)
        self._unique_key_wrap = QWidget()
        self._unique_key_wrap.setLayout(key_row)
        self.unique_key_status = QLabel("")
        self.unique_key_status.setObjectName("Muted")
        self.unique_key_status.setWordWrap(True)
        form.addRow("Key", self.unique_key)
        form.addRow("API key", self._unique_key_wrap)
        form.addRow("", self.unique_key_status)
        self._unique_available = False  # the chosen provider takes an API key (a cloud kind)
        self.unique_key.toggled.connect(lambda _on: self._sync_unique_key())
        self._sync_unique_key()

        self.personality = QTextEdit()
        self.personality.setPlainText(self.agent.get("personality") or PRESETS["Helpful"])
        self.personality.setFixedHeight(110)
        form.addRow("Personality", self.personality)
        preset_wrap = QWidget()
        presets = FlowLayout(preset_wrap)
        for label in PRESETS:
            button = QPushButton(label)
            button.setObjectName("ghost")
            button.clicked.connect(lambda _checked=False, name=label: self.personality.setPlainText(PRESETS[name]))
            presets.addWidget(button)
        form.addRow("Presets", preset_wrap)

        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 2.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setValue(float(self.agent.get("temperature") or 0.7))
        form.addRow("Temperature", self.temperature)

        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(16, 8192)
        self.max_tokens.setValue(int(self.agent.get("max_tokens") or 1024))
        form.addRow("Max tokens", self.max_tokens)

        self.reply = QComboBox()
        for label, value in REPLY_LABELS:
            self.reply.addItem(label, value)
        current = self.agent.get("reply_mode") or "auto"
        index = max(0, self.reply.findData(current))
        self.reply.setCurrentIndex(index)
        form.addRow("Reply", self.reply)

        self._backend_label = QLabel("Media backends\n(first is tried first)")
        self.media_backends = QListWidget()
        self.media_backends.setObjectName("mediaBackends")
        self.media_backends.setMaximumHeight(72)
        self.media_backends.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        for item in normalize_backends(
                self.agent.get("media_backends"), self.agent.get("media_backend") or "auto",
                self.agent.get("media_backends_v") or 0,
            ):
            row = QListWidgetItem(BACKENDS[item["id"]]["label"])
            row.setData(Qt.ItemDataRole.UserRole, item["id"])
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
            row.setCheckState(Qt.CheckState.Checked if item["enabled"] else Qt.CheckState.Unchecked)
            self.media_backends.addItem(row)
        self.media_backends.setCurrentRow(0)
        self.backend_up = QPushButton("Up")
        self.backend_up.setObjectName("backendUp")
        self.backend_down = QPushButton("Down")
        self.backend_down.setObjectName("backendDown")
        self.backend_up.clicked.connect(lambda: self._move_backend(-1))
        self.backend_down.clicked.connect(lambda: self._move_backend(1))
        backend_buttons = QVBoxLayout()
        backend_buttons.addWidget(self.backend_up)
        backend_buttons.addWidget(self.backend_down)
        self._backend_box = QWidget()
        backend_row = QHBoxLayout(self._backend_box)
        backend_row.setContentsMargins(0, 0, 0, 0)
        backend_row.addWidget(self.media_backends, 1)
        backend_row.addLayout(backend_buttons)
        form.addRow(self._backend_label, self._backend_box)

        self.tool_search = QCheckBox("Web search")
        self.tool_fetch = QCheckBox("Web fetch")
        self.tool_files = QCheckBox("Workspace files")
        self.tool_shell = QCheckBox("Shell (asks every time)")
        self.tool_media = QCheckBox("Make images and video")
        self.tool_media.setObjectName("toolMedia")
        self.tool_audio = QCheckBox("Audio tools (sound for a video, music, spoken lines, lip sync)")
        self.tool_audio.setObjectName("toolAudio")
        self.tool_phone = QCheckBox("Phone control")
        self.tool_phone.setObjectName("toolPhone")
        self.tool_phone.setToolTip(
            "Lets this agent tap, type, and read the screen when the chat is open in the Waerhouse Android app."
        )
        self.tool_search.setChecked(bool(self.agent.get("tool_search")))
        self.tool_fetch.setChecked(bool(self.agent.get("tool_fetch")))
        self.tool_files.setChecked(bool(self.agent.get("tool_files")))
        self.tool_shell.setChecked(bool(self.agent.get("tool_shell")))
        self.tool_media.setChecked(bool(self.agent.get("tool_media")) and self._media_allowed)
        self.tool_audio.setChecked(bool(self.agent.get("tool_audio")) and self._media_allowed)
        self.tool_phone.setChecked(bool(self.agent.get("tool_phone")))
        self.tool_video_edit = QCheckBox("Video editing")
        self.tool_video_edit.setObjectName("toolVideoEdit")
        self.tool_video_edit.setToolTip("Lets this agent cut, splice, reframe, and auto-edit videos in the local Media Library.")
        self.tool_video_edit.setChecked(bool(self.agent.get("tool_video_edit")))
        from waerhouse.features import media_editor_enabled
        if not media_editor_enabled():
            self.tool_video_edit.setVisible(False)
        self.auto_approve = QCheckBox("Auto-approve tools")
        self.auto_approve.setObjectName("autoApproveTools")
        self.auto_approve.setChecked(bool(self.agent.get("auto_approve_tools")))
        self.auto_approve.setToolTip(
            "Skip the shell confirmation prompt, including running scripts and programs (python, pytest, PowerShell, "
            "builds and tests). Deleting or overwriting files, anything that leaves this computer, installing "
            "software or models, admin rights and encoded commands still ask. Safety checks always run."
        )
        self.tool_swarm = QCheckBox("Process swarm")
        self.tool_swarm.setObjectName("toolSwarm")
        self.tool_swarm.setChecked(bool(self.agent.get("tool_swarm")))
        self.tool_swarm.setToolTip("This agent can split a text or code job across small local worker models, in rounds.")
        self.swarm_shell = QCheckBox(SWARM_SHELL_LABEL)
        self.swarm_shell.setObjectName("swarmShell")
        self.swarm_shell.setChecked(bool(self.agent.get("swarm_shell")))
        self.swarm_worker = QCheckBox("Swarm worker")
        self.swarm_worker.setObjectName("swarmWorker")
        self.swarm_worker.setChecked(bool(self.agent.get("swarm_worker")))
        self.swarm_worker.setToolTip(
            "Local (llama-server) agents only. Swarms started in a chat this agent is in use its model and "
            "temperature as a worker, in place of the default worker model. As a worker it gets only the swarm's "
            "task: no tools, no media, and it cannot start a swarm. An older Ollama-style model name is used when "
            "that model has been copied to a GGUF.")

        def _worker_toggled(on: bool) -> None:
            if on:
                self.tool_swarm.setChecked(False)  # a worker never orchestrates (no spawning)
            self._refresh_swarm_boxes()

        self.swarm_worker.toggled.connect(_worker_toggled)
        self.tool_swarm.toggled.connect(lambda _on: self._refresh_swarm_boxes())
        _worker_toggled(self.swarm_worker.isChecked())
        self.tool_media.toggled.connect(lambda _on: self._refresh_backends_visibility())
        self.tool_audio.toggled.connect(lambda _on: self._refresh_backends_visibility())
        if not self._media_allowed:
            self.tool_media.setChecked(False)
            self.tool_media.setVisible(False)  # media toolset is off for under-18
            self.tool_audio.setChecked(False)
            self.tool_audio.setVisible(False)
        tools = QVBoxLayout()
        for box in (self.tool_search, self.tool_fetch, self.tool_files, self.tool_shell, self.tool_media, self.tool_audio,
                    self.tool_phone, self.tool_video_edit, self.tool_swarm, self.swarm_shell, self.swarm_worker, self.auto_approve):
            tools.addWidget(box)
        tools_wrap = QWidget()
        tools_wrap.setLayout(tools)
        form.addRow("Tools", tools_wrap)

        self.enabled = QCheckBox("Enabled")
        self.enabled.setChecked(bool(self.agent.get("enabled", True)))
        form.addRow("", self.enabled)
        root.addLayout(form)

        # This agent's own image/video models, resolution and quality: only for an agent that makes media.
        from waerhouse.ui.gen_panel import GenerationPanel

        self._gen_title = None
        self.gen_panel = None
        self.audio_panel = None
        self._audio_title = None
        if self._media_allowed:  # under 18: no media settings exist in the window at all
            self._gen_title = QLabel("MEDIA GENERATION")
            self._gen_title.setObjectName("PanelTitle")
            self.gen_panel = GenerationPanel(client)
            self.gen_panel.load(self.agent.get("gen") or {}, is_new=not self.agent.get("id"))
            self.media_provider = QComboBox()
            self.media_provider.setObjectName("mediaProvider")
            for label, value in (("Automatic (the chat model's own if it can, else the media backends below)", "auto"),
                                 ("The chat model's own", "native"), ("A model on this computer", "local"),
                                 ("Cloud service (Imagine)", "cloud")):
                self.media_provider.addItem(label, value)
            index = self.media_provider.findData(self.agent.get("media_provider") or "auto")
            self.media_provider.setCurrentIndex(max(0, index))
            self.gen_panel.layout().insertRow(0, "Provided by", self.media_provider)
            root.addWidget(self._gen_title)
            root.addWidget(self.gen_panel)
            from waerhouse.ui.audio_panel import AudioPanel

            self._audio_title = QLabel("AUDIO TOOLS")
            self._audio_title.setObjectName("PanelTitle")
            self.audio_panel = AudioPanel(client)
            self.audio_panel.load(self.agent.get("gen") or {}, str(self.agent.get("audio_provider") or "auto"))
            root.addWidget(self._audio_title)
            root.addWidget(self.audio_panel)

        self.test_result = QLabel("")
        self.test_result.setObjectName("Muted")
        self.test_result.setWordWrap(True)
        outer.addWidget(self.test_result)

        buttons = QHBoxLayout()
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("deleteAgent")
        self.delete_btn.clicked.connect(self._delete)
        self.delete_btn.setVisible(bool(self.agent.get("id")))
        self.test_btn = QPushButton("Test")
        self.test_btn.clicked.connect(self._test)
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("primary")
        self.save_btn.clicked.connect(lambda _checked=False: self._save_only())
        self.save_status = QLabel("")
        self.save_status.setObjectName("saveStatus")
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(lambda: self.save_status.setText(""))
        self.close_btn = QPushButton("Close")
        self.close_btn.setObjectName("closeEditor")
        self.close_btn.clicked.connect(self._request_close)
        self.save_status.setAlignment(Qt.AlignmentFlag.AlignRight)
        outer.addWidget(self.save_status)  # its own line above the buttons: the button row stays as narrow as before
        buttons.addWidget(self.delete_btn)
        buttons.addWidget(self.test_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.save_btn)
        buttons.addWidget(self.close_btn)
        outer.addLayout(buttons)
        fit_widgets(self)
        track_user_edits(self, self._edited)
        self._refresh_backends_visibility()
        self._load_providers()
        self._load_avatar_preview()
        if self.gen_panel is not None:
            self.gen_panel.refresh_status()
        if self.audio_panel is not None:
            self.audio_panel.refresh_status()

    def _load_providers(self) -> None:
        def work():
            rows = self.client.list_providers()
            bots = []
            if any((r or {}).get("kind") == "bridge" for r in rows or []) and callable(
                    getattr(self.client, "bridge_bots", None)):
                try:
                    bots = self.client.bridge_bots()
                except Exception:
                    bots = []
            self._bridge_bots = list(bots or [])
            return rows

        self._run(work, self._fill_providers)

    def _show_bridge_row(self, on: bool) -> None:
        self.bridge_bot.setVisible(on)
        label = self._form_main.labelForField(self.bridge_bot)
        if label is not None:
            label.setVisible(on)

    def _fill_bridge_bots(self) -> None:
        wanted = self.bridge_bot.currentData() if self.bridge_bot.count() else (self.agent.get("bridge_bot") or "")
        self.bridge_bot.blockSignals(True)
        self.bridge_bot.clear()
        self.bridge_bot.addItem("Provider's own webhook (none chosen)", "")
        for bot in self._bridge_bots:
            hint = f" · key {bot.get('key_hint')}" if bot.get("key_set") and bot.get("key_hint") else (
                " · key set" if bot.get("key_set") else " · no key")
            self.bridge_bot.addItem(f"{bot.get('name')}{hint}", bot.get("id"))
            self.bridge_bot.setItemData(self.bridge_bot.count() - 1, str(bot.get("url") or ""),
                                        Qt.ItemDataRole.ToolTipRole)
        if wanted and self.bridge_bot.findData(wanted) < 0:
            self.bridge_bot.addItem(f"{wanted} (not registered)", wanted)  # kept until the user picks another
        self.bridge_bot.setCurrentIndex(max(0, self.bridge_bot.findData(wanted)))
        self.bridge_bot.blockSignals(False)

    def _fill_providers(self, rows) -> None:
        current = str(self.agent.get("provider_id") or "")
        self._providers = []
        self.provider.blockSignals(True)
        self.provider.clear()
        for row in rows or []:
            kind = str((row or {}).get("kind") or "")
            provider_id = str((row or {}).get("id") or "")
            kept = {current, self._previous_provider}
            if kind == "ollama" and provider_id not in kept:
                continue  # a new agent, or one on another provider, is not offered Ollama
            self._providers.append(row)
            label = "Ollama (legacy)" if kind == "ollama" else (row.get("name") or provider_id or "provider")
            self.provider.addItem(label, provider_id)
        if current:
            index = max(0, self.provider.findData(current))
        else:
            index = 0
            for row_index, item in enumerate(self._providers):
                if str(item.get("kind") or "") == "llamacpp":
                    index = row_index
                    break
        if self.provider.count():
            self.provider.setCurrentIndex(index)
        self.provider.blockSignals(False)
        self._on_provider()

    def _current_provider(self) -> dict | None:
        provider_id = self.provider.currentData()
        for row in self._providers:
            if row.get("id") == provider_id:
                return row
        return None

    def _show_form_row(self, widget, on: bool) -> None:
        widget.setVisible(on)
        label = self._form_main.labelForField(widget)
        if label is not None:
            label.setVisible(on)

    def _sync_unique_key(self, kind: str | None = None) -> None:
        """Show the Unique key box for a provider that takes a key, and the masked field only while it is checked."""
        from waerhouse import agent_keys

        if kind is None:
            kind = str((self._current_provider() or {}).get("kind") or "") if self._providers else ""
        self._unique_available = agent_keys.takes_key(kind)
        checked = self.unique_key.isChecked()
        stored = bool(self.agent.get("unique_key"))
        hint = str(self.agent.get("unique_key_hint") or "")
        self._show_form_row(self.unique_key, self._unique_available)
        self._show_form_row(self._unique_key_wrap, self._unique_available and checked)
        self.unique_key_clear.setVisible(stored)
        self.unique_key_field.setPlaceholderText(
            f"Leave blank to keep the saved key {hint}".strip() if stored else "Write-only key for this agent")
        if not (self._unique_available and checked):
            text = ""
        elif stored:
            own = f"its own key {hint}" if hint else "its own key"
            text = f"This agent uses {own}. Clear it or uncheck the box to use the provider's key."
        else:
            text = "No key saved yet: this agent uses the provider's key until you save one."
        self.unique_key_status.setText(text)
        self._show_form_row(self.unique_key_status, bool(text))

    def _clear_unique_key(self) -> None:
        """Remove this agent's own key now; it falls back to the provider's key."""
        self.unique_key_field.clear()
        agent_id = str(self.agent.get("id") or "")
        if not agent_id or not callable(getattr(self.client, "clear_agent_key", None)):
            self._sync_unique_key()
            return

        def work():
            return self.client.clear_agent_key(agent_id)

        def done(_result):
            self.agent = dict(self.agent, unique_key=False, unique_key_hint="")
            self._sync_unique_key()
            self.saved.emit()

        self._run(work, done)

    def _apply_unique_key(self, saved: dict) -> dict:
        """After the agent row exists: store a typed key in the keyring (the row keeps only the masked hint)."""
        saved = dict(saved or {})
        typed = self.unique_key_field.text().strip()
        agent_id = str(saved.get("id") or "")
        if (self._unique_available and self.unique_key.isChecked() and typed and agent_id
                and callable(getattr(self.client, "set_agent_key", None))):
            result = self.client.set_agent_key(agent_id, typed) or {}
            saved["unique_key"] = bool(result.get("unique_key", True))
            saved["unique_key_hint"] = str(result.get("unique_key_hint") or "")
        return saved

    def _unique_key_saved(self) -> None:
        """Main thread, after a save: the typed key is stored, so the field empties and shows only the suffix."""
        self.unique_key_field.clear()
        self._sync_unique_key()

    def _on_provider(self) -> None:
        row = self._current_provider()
        kind = (row or {}).get("kind") or "xai"
        self._sync_unique_key(str(kind))
        self.model_hint.setVisible(False)
        self._show_bridge_row(kind == "bridge")
        if kind == "bridge":
            self._fill_bridge_bots()
        if not self.model.text().strip():
            default = str((row or {}).get("default_model") or "")
            if not default and kind == "xai":
                default = "grok-4"
            if default:
                self.model.setText(default)
        self.model.setVisible(False)
        self.model_list.setVisible(True)
        self.refresh_models.setVisible(True)
        if self.model_list.count() == 0 and self.model.text().strip():
            self.model_list.addItem(self.model.text().strip())
            self.model_list.setCurrentText(self.model.text().strip())
        # Local kinds always reload so a matching Ollama model can offer Move. A seeded cloud
        # name stays put until Refresh.
        if kind in {"ollama", "llamacpp"} or self.model_list.count() == 0:
            self._refresh_models(False)
        else:
            self._update_move_button()

    def _refresh_models(self, force: bool = False) -> None:
        row = self._current_provider()
        if not row:
            return
        kind = str(row.get("kind") or "")
        from waerhouse import agent_keys

        own = self._unique_available and self.unique_key.isChecked() and agent_keys.takes_key(kind)
        typed_key = self.unique_key_field.text().strip() if own else ""
        own_agent_id = str(self.agent.get("id") or "") if own else ""
        use_own = own and (bool(typed_key) or bool(self.agent.get("unique_key")))

        def work():
            entries = []
            try:
                if use_own and callable(getattr(self.client, "agent_models", None)):
                    # this agent's key (typed now, or saved) lists the models, not the provider's
                    data = self.client.agent_models(row["id"], agent_id=own_agent_id, key=typed_key) or {}
                    return {"models": list(data.get("models") or []), "error": str(data.get("error") or ""),
                            "entries": []}
                if kind in {"ollama", "llamacpp"}:
                    from waerhouse.ui.runtime_page import list_entries

                    settings = {}
                    if callable(getattr(self.client, "get_settings", None)):
                        try:
                            settings = self.client.get_settings() or {}
                        except Exception:
                            settings = {}
                    entries = list(list_entries(settings) or [])
                if kind == "llamacpp" and entries:
                    from waerhouse.ui.runtime_page import folder_aliases

                    folder = [item for item in entries if isinstance(item, dict)
                              and str(item.get("source") or "") != "ollama"]
                    return {"models": folder_aliases(entries), "error": "", "entries": folder}
                if kind in CLOUD_KINDS and callable(getattr(self.client, "cloud_models", None)):
                    data = self.client.cloud_models(kind, refresh=1 if force else 0) or {}
                    return {"models": list(data.get("models") or []), "error": str(data.get("error") or ""),
                            "entries": entries}
                if callable(getattr(type(self.client), "models_status", None)):
                    data = self.client.models_status(row["id"])
                else:
                    data = {"models": self.client.list_models(row["id"]), "error": ""}
                if not isinstance(data, dict):
                    data = {"models": list(data or []), "error": ""}
                data = dict(data)
                data["entries"] = entries
                return data
            except Exception as exc:
                return {"models": [], "error": str(exc)[:300], "entries": []}

        def fill(result):
            if self._closing:
                return
            self._runtime_entries = list((result or {}).get("entries") or [])
            names = list((result or {}).get("models") or [])
            why = str((result or {}).get("error") or "")
            if not names:
                hint = why or "The server listed no models."
                self.model_hint.setText(hint + " You can type the model name.")
                self.model_hint.setVisible(True)
            else:
                self.model_hint.setVisible(False)
            typed = self.model_list.currentText().strip() or self.model.text().strip()
            if kind == "llamacpp" and typed:
                from waerhouse.providers.llamacpp_server import canonical_model

                mapped = canonical_model(typed)
                if mapped:
                    typed = mapped
            if not names and row.get("kind") == "ollama" and why:
                # The server could not be reached: offer a common default, not a stale saved name as installed.
                fill_model_combo(self.model_list, ["llama3.1"] if not typed else ["llama3.1"], typed, loaded=True)
            else:
                # Rebuild from the models that exist now. A saved name that is gone stays selected, marked missing.
                fill_model_combo(self.model_list, names or [], typed, loaded=True)
            self._update_move_button()

        self._run(work, fill)

    def _update_move_button(self, *_args) -> None:
        from waerhouse.ui.runtime_page import match_alias

        row = self._current_provider() or {}
        kind = str(row.get("kind") or "")
        model = self.model_list.currentText().strip() or self.model.text().strip()
        self._runtime_match = match_alias(model, self._runtime_entries) if kind == "ollama" else ""
        self.move_runtime.setVisible(bool(self._runtime_match))
        self.revert_runtime.setVisible(bool(self._previous_provider))

    def _runtime_provider_index(self) -> int:
        for index, row in enumerate(self._providers):
            if str(row.get("kind") or "") == "llamacpp":
                return index
        return -1

    def _move_to_runtime(self) -> None:
        """Point this Ollama agent at the matching local model. Nothing else switches."""
        alias = self._runtime_match
        current = self._current_provider() or {}
        if not alias or str(current.get("kind") or "") != "ollama":
            return
        target = self._runtime_provider_index()
        if target < 0:
            return
        self._previous_provider = str(current.get("id") or "")
        self._previous_model = self.model_list.currentText().strip() or self.model.text().strip()
        self.model.setText(alias)
        self.model_list.clear()
        self.provider.setCurrentIndex(target)
        if self.model_list.findText(alias) < 0:
            self.model_list.addItem(alias)
        self.model_list.setCurrentText(alias)
        self._edited()
        self._update_move_button()

    def _revert_runtime(self) -> None:
        prev_id = self._previous_provider
        prev_model = self._previous_model
        if not prev_id:
            return
        self._previous_provider = ""
        self._previous_model = ""
        self.model.setText(prev_model)
        self.model_list.clear()
        index = self.provider.findData(prev_id)
        if index >= 0:
            self.provider.setCurrentIndex(index)
        if prev_model:
            if self.model_list.findText(prev_model) < 0:
                self.model_list.addItem(prev_model)
            self.model_list.setCurrentText(prev_model)
        self._edited()
        self._update_move_button()

    def _refresh_backends_visibility(self) -> None:
        """The media backend list only matters when the media toolset is checked."""
        show = self.tool_media.isChecked() and self._media_allowed
        self._backend_box.setVisible(show)
        self._backend_label.setVisible(show)
        if self.gen_panel is not None:
            self.gen_panel.setVisible(show)
            self._gen_title.setVisible(show)
        if self.audio_panel is not None:  # its own class: shown by its own box, whatever the Media box says
            audio_on = self.tool_audio.isChecked() and self._media_allowed
            self.audio_panel.setVisible(audio_on)
            self._audio_title.setVisible(audio_on)

    def _refresh_swarm_boxes(self) -> None:
        """The sandboxed-shell box belongs to the orchestrator: usable whenever Process swarm is ticked, and when it
        is not, its label and tooltip say why (a greyed-out box with no reason looked broken)."""
        worker = self.swarm_worker.isChecked()
        self.tool_swarm.setEnabled(not worker)
        self.tool_swarm.setToolTip(
            "A swarm worker cannot start swarms (untick Swarm worker first)." if worker else
            "This agent can split a text or code job across small local worker models, in rounds.")
        usable = self.tool_swarm.isChecked() and not worker
        self.swarm_shell.setEnabled(usable)
        if usable:
            self.swarm_shell.setText(SWARM_SHELL_LABEL)
            self.swarm_shell.setToolTip(SWARM_SHELL_TIP)
        else:
            why = (SWARM_SHELL_WORKER_HINT if worker else SWARM_SHELL_OFF_HINT)
            self.swarm_shell.setText(f"{SWARM_SHELL_LABEL} ({why[0].lower()}{why[1:].rstrip('.')})")
            self.swarm_shell.setToolTip(f"{why} {SWARM_SHELL_TIP}")

    def _move_backend(self, step: int) -> None:
        row = self.media_backends.currentRow()
        target = row + step
        if row < 0 or not 0 <= target < self.media_backends.count():
            return
        item = self.media_backends.takeItem(row)
        self.media_backends.insertItem(target, item)
        self.media_backends.setCurrentRow(target)

    def _backend_value(self) -> list[dict]:
        out = []
        for index in range(self.media_backends.count()):
            item = self.media_backends.item(index)
            out.append({
                "id": item.data(Qt.ItemDataRole.UserRole),
                "enabled": item.checkState() == Qt.CheckState.Checked,
            })
        return out

    def _payload(self) -> dict:
        row = self._current_provider()
        model = self.model_list.currentText().strip() or self.model.text().strip()
        if not model and (row or {}).get("kind") == "xai":
            model = "grok-4"
        if (row or {}).get("kind") == "llamacpp" and model:
            from waerhouse.providers.llamacpp_server import canonical_model

            model = canonical_model(model) or model
        tools = {
            "tool_search": self.tool_search.isChecked(),
            "tool_fetch": self.tool_fetch.isChecked(),
            "tool_files": self.tool_files.isChecked(),
            "tool_shell": self.tool_shell.isChecked(),
            "tool_media": self.tool_media.isChecked() and self._media_allowed,
            "tool_audio": self.tool_audio.isChecked() and self._media_allowed,
            "tool_phone": self.tool_phone.isChecked(),
            "tool_video_edit": self.tool_video_edit.isChecked(),
            "auto_approve_tools": self.auto_approve.isChecked(),
            "tool_swarm": self.tool_swarm.isChecked() and not self.swarm_worker.isChecked(),
            "swarm_shell": self.tool_swarm.isChecked() and self.swarm_shell.isChecked()
            and not self.swarm_worker.isChecked(),
            "swarm_worker": self.swarm_worker.isChecked(),
        }
        return {
            "name": self.name.text().strip() or "Agent",
            "avatar_color": self.color.text().strip() or COLORS[0],
            "kind": apply_kind_limits(dict(tools, toolsets_v=1))["kind"],  # a summary only; the boxes decide
            "toolsets_v": 1,
            "provider_id": self.provider.currentData() or "",
            "previous_provider": self._previous_provider,
            "previous_model": self._previous_model,
            **({"bridge_bot": self.bridge_bot.currentData() or ""}
               if ((self._current_provider() or {}).get("kind") == "bridge") else {}),
            "model": model,
            # only the on/off state travels in the agent row; a typed key goes to the keyring through the /key route
            **({"unique_key": self.unique_key.isChecked()} if self._unique_available else {}),
            "personality": self.personality.toPlainText(),
            "temperature": float(self.temperature.value()),
            "max_tokens": int(self.max_tokens.value()),
            **tools,
            "reply_mode": self.reply.currentData() or "auto",
            "enabled": self.enabled.isChecked(),
            "media_backends": self._backend_value(),
            "media_backends_v": 2,
            **({"gen": {**self.gen_panel.values(), **(self.audio_panel.values() if self.audio_panel is not None else {})},
                "media_provider": self.media_provider.currentData() or "auto",
                "audio_provider": self.audio_panel.provider_value() if self.audio_panel is not None else "auto"}
               if self.gen_panel is not None else {}),
        }

    def _delete(self) -> None:
        agent_id = self.agent.get("id") or ""
        if not agent_id:
            return
        name = self.name.text().strip() or self.agent.get("name") or "agent"
        answer = QMessageBox.question(
            self,
            "Delete agent",
            f"Delete agent {name}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        def work():
            return self.client.delete_agent(agent_id)

        def done(_row):
            self.saved.emit()
            self.accept()

        self._run(work, done)

    def _paint_editor_avatar(self, source: QPixmap | None) -> None:
        name = self.name.text().strip() or str(self.agent.get("name") or "")
        color = self.color.text().strip() or COLORS[0]
        self.avatar_preview.setPixmap(circle_pixmap(48, color, (name[:1] or "?").upper(), source))

    def _choose_picture(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            self, "Choose picture", "", "Pictures (*.png *.jpg *.jpeg *.webp)",
        )
        if not path:
            return
        try:
            raw = Path(path).read_bytes()
        except OSError:
            self._fail("the picture could not be read")
            return
        image = QImage.fromData(raw)
        if image.isNull():
            self._fail("the picture could not be read")
            return
        self._avatar_bytes = raw
        self._avatar_remove = False
        self._edited()
        self._paint_editor_avatar(QPixmap.fromImage(image))

    def _remove_picture(self) -> None:
        self._avatar_bytes = None
        self._avatar_remove = True
        self._edited()
        self._paint_editor_avatar(None)

    def _load_avatar_preview(self) -> None:
        agent_id = str(self.agent.get("id") or "")
        digest = str(self.agent.get("avatar") or "")
        if not agent_id or not digest or not callable(getattr(self.client, "get_avatar", None)):
            return

        def work():
            return self.client.get_avatar(agent_id)

        def done(data):
            if self._avatar_bytes or self._avatar_remove:
                return
            pix = QPixmap()
            if data:
                pix.loadFromData(bytes(data))
            if not pix.isNull():
                self._paint_editor_avatar(pix)

        thread = CallThread(work)
        self._threads.append(thread)
        thread.done.connect(done)
        thread.start()

    def _apply_avatar(self, saved: dict) -> dict:
        """Upload or clear the picture only after the agent row exists."""
        agent_id = str((saved or {}).get("id") or "")
        saved = dict(saved or {})
        if "avatar" not in saved:
            saved["avatar"] = str(self.agent.get("avatar") or "")
        if self._avatar_remove:
            if agent_id and callable(getattr(self.client, "delete_avatar", None)):
                self.client.delete_avatar(agent_id)
                saved["avatar"] = ""
            self._avatar_remove = False
        elif self._avatar_bytes:
            if agent_id and callable(getattr(self.client, "put_avatar", None)):
                result = self.client.put_avatar(agent_id, self._avatar_bytes)
                saved["avatar"] = str((result or {}).get("avatar") or "")
            self._avatar_bytes = None
        self.agent = saved
        return saved

    def _save(self) -> dict:
        payload = self._payload()
        if self.agent.get("id"):
            saved = self.client.update_agent(self.agent["id"], **payload)
        else:
            saved = self.client.create_agent(**payload)
            self.agent = saved
        return self._apply_avatar(self._apply_unique_key(saved))

    def _edited(self) -> None:
        self._touched = True

    def _save_only(self, close_after: bool = False) -> None:
        """Save and stay open: a brief "Saved" shows next to the button. (close_after: save, then close.)"""
        self.save_btn.setEnabled(False)
        self.save_status.setText("Saving…")

        def work():
            return self._save()

        def done(_row):
            self.save_btn.setEnabled(True)
            self._touched = False
            self._unique_key_saved()
            self.delete_btn.setVisible(bool(self.agent.get("id")))
            top = self.window()
            if isinstance(top, QDialog):
                top.setWindowTitle("Edit agent")
            self.saved.emit()
            if close_after:
                self.accept()
                return
            self.save_status.setText("Saved")
            self.save_timer.start(2500)

        def failed(message):
            self.save_btn.setEnabled(True)
            self.save_status.setText("")
            self._hold_open = False
            self._leave_pending = False
            self._fail(message)

        thread = CallThread(work)
        self._threads.append(thread)
        thread.done.connect(done)
        thread.failed.connect(failed)
        thread.start()

    def has_unsaved_changes(self) -> bool:
        return bool(self._touched)

    def _test(self) -> None:
        self.test_result.setText("Testing…")

        def work():
            saved = self._save()
            result = self.client.test_agent(saved["id"])
            return result

        def done(result):
            text = (result or {}).get("text") or "No text."
            self.test_result.setText(text[:400])
            self._touched = False  # testing saves the agent first
            self._unique_key_saved()
            self.saved.emit()

        self._run(work, done)

    def _run(self, fn, callback) -> None:
        def safe(result):
            try:
                if self._closing:
                    return
                callback(result)
            except RuntimeError:
                return  # the editor was already closed

        def failed(message: str):
            try:
                if not self._closing:
                    self._fail(message)
            except RuntimeError:
                return

        thread = CallThread(fn)
        self._threads.append(thread)
        thread.done.connect(safe)
        thread.failed.connect(failed)
        thread.start()

    def _fail(self, message: str) -> None:
        self.test_result.setText(message)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._cleanup()
        super().closeEvent(event)

    def _confirm_close(self) -> bool:
        """True when the editor may be left now. With unsaved changes it asks: Save (saves, then closes by itself),
        Discard, or Cancel (stay)."""
        self._leave_pending = False
        self._discarded = False
        if not self._touched:
            return True
        box = QMessageBox.StandardButton
        answer = QMessageBox.question(self, "Unsaved changes", "Save your changes to this agent before closing?",
                                      box.Save | box.Discard | box.Cancel, box.Save)
        if answer == box.Discard:
            self._touched = False
            self._discarded = True
            return True
        if answer == box.Save:
            self._leave_pending = True
            self._save_only(close_after=True)
        return False

    def discard_and_close(self) -> None:
        """Close without asking (the app is quitting)."""
        self._touched = False
        self._request_close()

    def _request_close(self) -> None:
        top = self.window()
        if top is not self and isinstance(top, QDialog):
            top.close()
            return
        if not self._closing and not self._confirm_close():
            return
        if self._leave_pending:
            return
        self._cleanup()
        self.embedded_done.emit()

    def _cleanup(self) -> None:
        if self._closing:
            return
        self._closing = True
        for thread in self._threads:
            thread.wait(1500)
        if self.gen_panel is not None:
            self.gen_panel.stop()
        if self.audio_panel is not None:
            self.audio_panel.stop()

    def showEvent(self, event) -> None:
        self._closing = False  # shown again after a close: it can be closed (and asked about) again
        super().showEvent(event)

    def accept(self) -> None:
        """Close the dialog, or tell the Agents tab this embedded editor is finished."""
        if getattr(self, "_hold_open", False):
            self._hold_open = False
            self._leave_pending = False
            return
        if not self._closing:
            self._cleanup()
        top = self.window()
        if top is not self and isinstance(top, QDialog):
            QDialog.accept(top)
            return
        self.embedded_done.emit()


class AgentEditor(QDialog):
    """The agent editor as its own window. The Agents tab embeds AgentForm directly."""

    saved = Signal()

    def __init__(self, client, agent: dict | None, parent=None, media_allowed: bool = True):
        super().__init__(parent)
        self.setObjectName("agentEditor")
        self.setWindowTitle("Edit agent" if agent else "New agent")
        self.setMinimumWidth(460)
        self.setMinimumHeight(260)
        self.resize(SettingsDialog.setting_width(), SettingsDialog.default_height())
        self.form = AgentForm(client, agent, self, media_allowed=media_allowed)
        self.form.saved.connect(self.saved.emit)
        # QWidget.scroll is a method, so the dialog must carry the form's scroll area itself.
        self.scroll = self.form.scroll
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.form)
        fit_widgets(self)

    def __getattr__(self, name):
        form = self.__dict__.get("form")
        if form is not None:
            try:
                return getattr(form, name)
            except AttributeError:
                pass
        raise AttributeError(name)

    def __setattr__(self, name, value):
        # Tests clear the form's dirty flag on the dialog (`editor._touched = False`).
        form = self.__dict__.get("form")
        if name == "_touched" and form is not None:
            form._touched = value
            return
        super().__setattr__(name, value)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        form = self.__dict__.get("form")
        if form is not None:
            form._closing = False
        super().showEvent(event)

    def accept(self) -> None:
        form = self.__dict__.get("form")
        if form is not None:
            form._cleanup()
        super().accept()

    def reject(self) -> None:  # Esc and the window's own close button
        form = self.__dict__.get("form")
        if form is not None and form._closing:
            super().reject()
        else:
            self.close()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        form = self.__dict__.get("form")
        if form is not None and not form._closing and not form._confirm_close():
            event.ignore()
            return
        if form is not None:
            form._cleanup()
        super().closeEvent(event)


class ProvidersDialog(QDialog):
    def __init__(self, client, parent=None, edit_id: str = ""):
        super().__init__(parent)
        self.client = client
        self._edit_id = str(edit_id or "")
        self.setWindowTitle("Providers")
        self.setMinimumSize(640, 420)
        self._threads: list[CallThread] = []
        self._rows: list[dict] = []
        root = QHBoxLayout(self)
        self.list = QListWidget()
        self.list.setFixedWidth(180)
        self.list.currentRowChanged.connect(self._select)
        root.addWidget(self.list)

        form = QFormLayout()
        self.name = QLineEdit()
        self.kind = QComboBox()
        for value in KIND_LABELS:
            self.kind.addItem(KIND_LABELS[value], value)
        self.kind.setItemData(self.kind.findData("bridge"), "Grok Bot bridge: replies come from Grok Bot through files in the bridge folder",
                              Qt.ItemDataRole.ToolTipRole)
        self.kind.currentIndexChanged.connect(lambda _i: self._kind_changed(self._kind()))
        self.kind.setEnabled(False)  # built-in slots and existing rows keep their kind
        self.base_url = QLineEdit()
        self.default_model = QLineEdit()
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("Write-only. Leave blank to keep the saved key.")
        self.key_status = QLabel("not set")
        self.key_status.setObjectName("Muted")
        self.detail = QLabel("")
        self.detail.setObjectName("Muted")
        self.detail.setWordWrap(True)
        self.reply_timeout = QSpinBox()
        self.reply_timeout.setObjectName("bridgeReplyTimeout")
        self.reply_timeout.setRange(30, 86400)
        self.reply_timeout.setValue(600)
        self.reply_timeout.setToolTip("How long an agent on the Grok Bot bridge waits for a reply before the chat "
                                      "says no reply came.")
        self.models_dir = QLineEdit()
        self.models_dir.setObjectName("llamacppModelsDir")
        self.models_dir.setPlaceholderText(str(Path.home() / "models"))
        self.models_dir.setToolTip("Folder searched (with subfolders) for .gguf models, so the Model list fills even "
                                   "when no llama.cpp server is running. Empty = the models folder in your home.")
        self.server_path = QLineEdit()
        self.server_path.setObjectName("llamacppServerPath")
        self.server_path.setPlaceholderText("Newest llama.cpp\\b*-vulkan\\llama-server.exe")
        self.server_path.setToolTip("llama-server Waerhouse starts on the first chat. Empty = the newest one found in "
                                    "the llama.cpp folder in your home.")
        self.auto_start = QCheckBox("Start llama-server on the first chat, stop it when idle")
        self.auto_start.setObjectName("llamacppAutoStart")
        self.auto_start.setChecked(True)
        self.idle_min = QSpinBox()
        self.idle_min.setObjectName("llamacppIdleMin")
        self.idle_min.setRange(0, 1440)
        self.idle_min.setValue(5)
        self.idle_min.setToolTip("Minutes without a request before the server Waerhouse started is stopped (0 = never).")
        self.ctx = QSpinBox()
        self.ctx.setObjectName("llamacppCtx")
        self.ctx.setRange(512, 1048576)
        self.ctx.setSingleStep(4096)
        self.ctx.setValue(32768)
        self.parallel = QSpinBox()
        self.parallel.setObjectName("llamacppParallel")
        self.parallel.setRange(1, 16)
        self.parallel.setValue(1)
        self.parallel.setToolTip("Parallel slots. Each slot keeps its own context in VRAM: 1 uses the least.")
        self._llama_rows = [self.models_dir, self.server_path, self.auto_start, self.idle_min, self.ctx, self.parallel]
        self._form = form
        form.addRow("Name", self.name)
        form.addRow("Kind", self.kind)
        form.addRow("Base URL", self.base_url)
        form.addRow("Default model", self.default_model)
        form.addRow("API key", self.key)
        form.addRow("Key", self.key_status)
        form.addRow("Bridge reply timeout (s)", self.reply_timeout)
        self.bridge_note = QLabel("Webhooks are registered bots: each agent on this provider picks one in its own "
                                  "settings. Register a bot with\npython -m waerhouse.bridge register --name NAME "
                                  "--url URL --key-stdin")
        self.bridge_note.setObjectName("Muted")
        self.bridge_note.setWordWrap(True)
        self.bridge_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("Bots", self.bridge_note)
        form.addRow("Models folder", self.models_dir)
        form.addRow("llama-server path", self.server_path)
        form.addRow("Auto-start", self.auto_start)
        form.addRow("Idle shutdown (min)", self.idle_min)
        form.addRow("Context", self.ctx)
        form.addRow("Parallel slots", self.parallel)
        form.addRow("", self.detail)
        buttons = QHBoxLayout()
        save = QPushButton("Save")
        save.setObjectName("primary")
        save.clicked.connect(self._save)
        test = QPushButton("Test connection")
        test.clicked.connect(self._test)
        buttons.addWidget(test)
        buttons.addWidget(save)
        button_wrap = QWidget()
        button_wrap.setLayout(buttons)
        form.addRow("", button_wrap)
        side = QWidget()
        side.setLayout(form)
        root.addWidget(side, 1)
        fit_widgets(self)
        self._reload()

    def _reload(self) -> None:
        self._run(self.client.list_providers, self._fill)

    def _fill(self, rows) -> None:
        self._rows = list(rows or [])
        want = self._edit_id or getattr(self, "_select_after", "")
        self._edit_id = ""
        self._select_after = ""
        self.list.clear()
        for row in self._rows:
            self.list.addItem(row.get("name") or row.get("id") or "provider")
        if self._rows:
            ids = [r.get("id") for r in self._rows]
            self.list.setCurrentRow(ids.index(want) if want in ids else 0)
        else:
            self._new()

    def _select(self, index: int) -> None:
        if index < 0 or index >= len(self._rows):
            return
        self._editing_new = False
        row = self._rows[index]
        self.name.setText(row.get("name") or "")
        self._set_kind(row.get("kind") or "xai")
        self.base_url.setText(row.get("base_url") or "")
        self.default_model.setText(row.get("default_model") or "")
        self.key.clear()
        self.key_status.setText(row.get("key_status") or "not set")
        self.reply_timeout.setValue(int(row.get("reply_timeout_s") or 600))
        self.models_dir.setText(row.get("models_dir") or "")
        self.server_path.setText(row.get("server_path") or "")
        self.auto_start.setChecked(row.get("auto_start", True) is not False)
        self.idle_min.setValue(int(round(float(row.get("idle_min", 5) or 0))))
        self.ctx.setValue(int(row.get("ctx") or 32768))
        self.parallel.setValue(int(row.get("parallel") or 1))
        self.detail.setText("")
        self._kind_changed(self._kind())

    def _kind(self) -> str:
        return str(self.kind.currentData() or self.kind.currentText() or "xai")

    def _set_kind(self, kind: str) -> None:
        kind = str(kind or "xai")
        if kind == "ollama" and self.kind.findData("ollama") < 0:
            self.kind.addItem("Ollama (legacy)", "ollama")
        index = self.kind.findData(kind)
        self.kind.setCurrentIndex(index if index >= 0 else 0)

    def _kind_changed(self, kind: str) -> None:
        ollama = kind == "ollama"
        bridge = kind == "bridge"
        self.key.setEnabled(not ollama)
        self.key.setPlaceholderText("Write-only. Leave blank to keep the saved key.")
        labels = {self.base_url: "Bridge webhook URL" if bridge else "Base URL",
                  self.key: "Bridge webhook key" if bridge else "API key"}
        for widget, text in labels.items():
            label = self._form.labelForField(widget)
            if label is not None:
                label.setText(text)
        # the bridge's webhook URL and key come from the registered bot each agent picks (no typing here); a URL
        # saved before stays in the hidden field, so Save keeps it (agents with no bot chosen still use it)
        for widget, on in ((self.reply_timeout, bridge), (self.bridge_note, bridge), (self.base_url, not bridge),
                           (self.key, not bridge), (self.key_status, not bridge)):
            widget.setVisible(on)
            label = self._form.labelForField(widget)
            if label is not None:
                label.setVisible(on)
        for widget in self._llama_rows:
            widget.setVisible(kind == "llamacpp")
            label = self._form.labelForField(widget)
            if label is not None:
                label.setVisible(kind == "llamacpp")
        self.base_url.setPlaceholderText("Optional: pinged with {id, agent, room} for each request" if bridge else "")
        if bridge:
            if self.base_url.text().strip().startswith(("https://api.", "http://localhost:11434")):
                self.base_url.clear()
            if not self.default_model.text().strip() or self.default_model.text().strip() == "grok-4":
                self.default_model.setText("grok-bot")
        if ollama:
            self.key.clear()
            self.key_status.setText("not set")
            if not self.base_url.text().strip():
                self.base_url.setText("http://localhost:11434")
        elif kind == "xai" and not self.base_url.text().strip():
            self.base_url.setText("https://api.x.ai/v1")
            if not self.default_model.text().strip():
                self.default_model.setText("grok-4")
        elif kind == "openai" and not self.base_url.text().strip():
            self.base_url.setText("https://api.openai.com/v1")
        elif kind == "llamacpp":
            if not self.base_url.text().strip() or self.base_url.text().strip() in {
                    "https://api.x.ai/v1", "https://api.openai.com/v1", "http://localhost:11434"}:
                self.base_url.setText("http://127.0.0.1:8081/v1")
            if self.default_model.text().strip() in {"grok-4", "grok-bot"}:
                self.default_model.clear()
            self.key.setPlaceholderText("Optional (only if llama-server was started with --api-key).")

    def _new(self) -> None:
        # a new, unsaved entry: no list row is current, so Save creates instead of overwriting the one selected
        # (clearSelection alone kept the current row, and Save updated that provider: the live bug)
        self._editing_new = True
        self.list.blockSignals(True)
        self.list.setCurrentRow(-1)
        self.list.clearSelection()
        self.list.blockSignals(False)
        self.name.setText("xAI")
        self._set_kind("xai")
        self.base_url.setText("https://api.x.ai/v1")
        self.default_model.setText("grok-4")
        self.key.clear()
        self.key_status.setText("not set")
        self.models_dir.clear()
        self.server_path.clear()
        self.auto_start.setChecked(True)
        self.idle_min.setValue(5)
        self.ctx.setValue(32768)
        self.parallel.setValue(1)
        self.detail.setText("")

    def _current_id(self) -> str:
        if getattr(self, "_editing_new", False):
            return ""
        index = self.list.currentRow()
        if index < 0 or index >= len(self._rows):
            return ""
        return self._rows[index].get("id") or ""

    def _save(self) -> None:
        fields = {
            "name": self.name.text().strip() or self.kind.currentText(),
            "kind": self._kind(),
            "base_url": self.base_url.text().strip(),
            "default_model": self.default_model.text().strip(),
        }
        if fields["kind"] == "bridge":
            fields["reply_timeout_s"] = int(self.reply_timeout.value())
        if fields["kind"] == "llamacpp":
            fields["models_dir"] = self.models_dir.text().strip()
            fields["server_path"] = self.server_path.text().strip()
            fields["auto_start"] = bool(self.auto_start.isChecked())
            fields["idle_min"] = int(self.idle_min.value())
            fields["ctx"] = int(self.ctx.value())
            fields["parallel"] = int(self.parallel.value())
        key = self.key.text()
        provider_id = self._current_id()
        clash = next((r for r in self._rows if r.get("id") != provider_id
                      and str(r.get("name") or "").strip().lower() == fields["name"].lower()), None)
        if clash is not None:
            self.detail.setText(f"A provider named '{fields['name']}' already exists. Pick another name.")
            return

        def work():
            if provider_id:
                row = self.client.update_provider(provider_id, **fields)
            else:
                row = self.client.create_provider(**fields)
            if key.strip() and fields["kind"] != "ollama":
                self.client.set_key(row["id"], key.strip())
            return row

        def done(row):
            self.key.clear()
            self.detail.setText("Saved.")
            self._editing_new = False
            self._select_after = str((row or {}).get("id") or "")
            self._reload()

        self._run(work, done)

    def _test(self) -> None:
        provider_id = self._current_id()
        if not provider_id:
            self.detail.setText("Save the profile first.")
            return
        self.detail.setText("Testing…")

        def work():
            return self.client.test_provider(provider_id, self.key.text())

        def done(result):
            ok = "Connected." if (result or {}).get("ok") else "Not connected."
            detail = (result or {}).get("detail") or ""
            self.detail.setText(f"{ok} {detail}".strip())

        self._run(work, done)

    def _run(self, fn, callback) -> None:
        thread = CallThread(fn)
        self._threads.append(thread)
        thread.done.connect(callback)
        thread.failed.connect(lambda message: self.detail.setText(message))
        thread.start()

    def closeEvent(self, event) -> None:
        for thread in self._threads:
            thread.wait(1500)
        super().closeEvent(event)


class SettingsDialog(QDialog):
    changed = Signal()

    def __init__(self, client, parent=None, *, autoload: bool = True):
        super().__init__(parent)
        self.client = client
        self.setWindowTitle("Settings")
        self.setMinimumWidth(440)
        self._autoload = autoload
        self._threads: list[CallThread] = []
        self._profile_ready = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("settingsScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        root = QVBoxLayout(content)
        self._body = root
        root.setContentsMargins(4, 4, SCROLLBAR_GUTTER + 4, 4)  # the scrollbar never sits on the fields
        self.scroll.setWidget(content)
        outer.addWidget(self.scroll, 1)
        self.setMinimumHeight(260)
        self.resize(self.setting_width(), self.default_height())
        form = QFormLayout()
        self._top_form = form
        self.profile_name = QLineEdit()
        self.profile_name.setObjectName("settingsName")
        self.profile_dob = QDateEdit()
        self.profile_dob.setObjectName("settingsDob")
        self.profile_dob.setCalendarPopup(True)
        self.profile_dob.setDisplayFormat("yyyy-MM-dd")
        today = QDate.currentDate()
        self.profile_dob.setMaximumDate(today)
        self.profile_dob.setMinimumDate(today.addYears(-121))
        self.profile_dob.setDate(today.addYears(-30))
        form.addRow("Name", self.profile_name)
        form.addRow("Date of birth", self.profile_dob)
        self.data_dir = QLabel("")
        self.data_dir.setWordWrap(True)
        self.data_dir.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.checker_model = ModelComboBox()
        self.checker_model.setObjectName("checkerModel")
        self.xai_check_model = ModelComboBox()
        self.xai_check_model.setObjectName("xaiCheckModel")
        self.local_check_model = ModelComboBox()
        self.local_check_model.setObjectName("localCheckModel")
        self.max_hops = QSpinBox()
        self.max_hops.setRange(0, 8)
        self.remote = QCheckBox("Allow phone/remote access")
        self.close_to_tray = QCheckBox("Keep running in the tray when I close the window")
        self.close_to_tray.setObjectName("closeToTray")
        self.close_to_tray.setToolTip(
            "When this is off, the close button quits Waerhouse, stops the backends it started, and frees the GPU. "
            "Turn it on to hide to the tray instead. Minimize always goes to the taskbar."
        )
        self.warning = QLabel("")
        self.warning.setObjectName("Muted")
        self.warning.setWordWrap(True)
        form.addRow("Data folder", self.data_dir)
        form.addRow("Safety checker model", self.checker_model)
        form.addRow("xAI check model", self.xai_check_model)
        form.addRow("Local check model", self.local_check_model)
        self.vision_helper_model = ModelComboBox()
        self.vision_helper_model.setObjectName("visionHelperModel")
        self.vision_helper_model.setToolTip(
            "Watches videos for agents whose own model can't see pictures. "
            "Pick a vision-capable llama.cpp GGUF (one with an mmproj is listed first).")
        form.addRow("Vision helper model", self.vision_helper_model)
        self.imagine_check = QComboBox()
        self.imagine_check.setObjectName("imagineCheck")
        self.imagine_check.addItem("Local vision model (default)", "local")
        self.imagine_check.addItem("Grok (xAI key needed)", "grok")
        form.addRow("Check Imagine output with", self.imagine_check)
        self.upload_style_check = QComboBox()
        self.upload_style_check.setObjectName("uploadStyleCheck")
        self.upload_style_check.addItem("Automatic: Grok with an xAI key, else the local check model", "auto")
        self.upload_style_check.addItem("Grok (xAI key needed)", "grok")
        self.upload_style_check.addItem("Local check model", "local")
        self.upload_style_check.addItem("The agent's chat model (if it can see pictures)", "chat")
        self.upload_style_check.setToolTip(
            "Scores how realistic an uploaded picture is before a sexual or nude edit of it. Only a clearly drawn or "
            "stylized picture can be edited that way; photos and realistic images stay blocked.")
        form.addRow("Safety checker", self.upload_style_check)
        form.addRow("Max agent hops", self.max_hops)
        self.llamacpp_server = QLineEdit()
        self.llamacpp_server.setObjectName("llamacppServerPath")
        self.llamacpp_server.setToolTip("Path to llama-server. Empty uses the one on PATH.")
        self.llamacpp_ctx = QSpinBox()
        self.llamacpp_ctx.setObjectName("llamacppCtx")
        self.llamacpp_ctx.setRange(512, 1048576)
        self.llamacpp_ctx.setValue(32768)
        self.llamacpp_ctx.setToolTip("llama.cpp context length.")
        form.addRow("llama.cpp server", self.llamacpp_server)
        form.addRow("llama.cpp context", self.llamacpp_ctx)
        self._llamacpp_id = ""
        self.local_planning = QCheckBox("Plan local tool use")
        self.local_planning.setObjectName("localPlanning")
        self.local_planning.setToolTip("Before a local agent acts, list the tools it will use so GPU work can be grouped.")
        form.addRow("", self.local_planning)
        form.addRow("", self.remote)
        form.addRow("", self.close_to_tray)
        form.addRow("", self.warning)
        root.addLayout(form)

        root.addWidget(self._title("Collaboration mode"))
        collab = QFormLayout()
        self._collab_form = collab
        self.collab_max_turns = QSpinBox()
        self.collab_max_turns.setObjectName("collabMaxTurns")
        self.collab_max_turns.setRange(1, 200)
        self.collab_max_tools = QSpinBox()
        self.collab_max_tools.setObjectName("collabMaxTools")
        self.collab_max_tools.setRange(1, 100)
        self.collab_max_cloud_usd = QDoubleSpinBox()
        self.collab_max_cloud_usd.setObjectName("collabMaxCloudUsd")
        self.collab_max_cloud_usd.setRange(0.0, 100.0)
        self.collab_max_cloud_usd.setDecimals(2)
        self.collab_max_cloud_usd.setSingleStep(0.05)
        self.collab_max_depth = QSpinBox()
        self.collab_max_depth.setObjectName("collabMaxDepth")
        self.collab_max_depth.setRange(0, 20)
        self.collab_no_progress = QSpinBox()
        self.collab_no_progress.setObjectName("collabNoProgress")
        self.collab_no_progress.setRange(1, 50)
        self.collab_repeat = QDoubleSpinBox()
        self.collab_repeat.setObjectName("collabRepeatThreshold")
        self.collab_repeat.setRange(0.0, 1.0)
        self.collab_repeat.setDecimals(2)
        self.collab_repeat.setSingleStep(0.05)
        # turn and reply-depth caps were removed: the widgets stay hidden so saved values round-trip unchanged
        for removed in (self.collab_max_turns, self.collab_max_depth):
            removed.setParent(self)
            removed.hide()
        collab_note = QLabel("No turn, reply-depth or time cap: a run goes on until nobody replies, the tool or cost "
                             "cap below, a repeated message or tool call, or Stop.")
        self._collab_note = collab_note
        collab_note.setObjectName("Muted")
        collab_note.setWordWrap(True)
        collab.addRow("", collab_note)
        collab.addRow("Max tools per agent", self.collab_max_tools)
        collab.addRow("Max cloud USD (when measurable)", self.collab_max_cloud_usd)
        self.collab_no_progress.setToolTip("Process swarm: rounds without progress before it stops. Collaboration "
                                           "chat has no cap on turns without a tool call.")
        collab.addRow("Swarm no-progress rounds", self.collab_no_progress)
        collab.addRow("Repeat threshold", self.collab_repeat)
        root.addLayout(collab)

        self._swarm_title = self._title("Process swarm")
        root.addWidget(self._swarm_title)
        swarm = QFormLayout()
        self._swarm_form = swarm
        self.swarm_worker_model = QLineEdit()
        self.swarm_worker_model.setObjectName("swarmWorkerModel")
        self.swarm_worker_model.setToolTip(
            "The small local llama-server GGUF the workers use (0.5B-8B) when no agent is marked Swarm worker. "
            "An older Ollama-style name (qwen2.5:3b) works only if that model was copied to a GGUF.")
        self.swarm_max_rounds = QSpinBox()
        self.swarm_max_rounds.setObjectName("swarmMaxRounds")
        self.swarm_max_rounds.setRange(1, 50)
        self.swarm_max_workers = QSpinBox()
        self.swarm_max_workers.setObjectName("swarmMaxWorkers")
        self.swarm_max_workers.setRange(1, 64)
        self.swarm_max_minutes = QSpinBox()
        self.swarm_max_minutes.setObjectName("swarmMaxMinutes")
        self.swarm_max_minutes.setRange(1, 600)
        self.swarm_task_timeout = QSpinBox()
        self.swarm_task_timeout.setObjectName("swarmTaskTimeout")
        self.swarm_task_timeout.setRange(10, 3600)
        self.swarm_round_cap = QSpinBox()
        self.swarm_round_cap.setObjectName("swarmRoundCap")
        self.swarm_round_cap.setRange(1, 20)
        self.swarm_vram_margin = QDoubleSpinBox()
        self.swarm_vram_margin.setObjectName("swarmVramMargin")
        self.swarm_vram_margin.setRange(0.0, 64.0)
        self.swarm_vram_margin.setSingleStep(0.5)
        self.swarm_ram_margin = QDoubleSpinBox()
        self.swarm_ram_margin.setObjectName("swarmRamMargin")
        self.swarm_ram_margin.setRange(0.0, 256.0)
        self.swarm_ram_margin.setSingleStep(0.5)
        self.swarm_command_timeout = QSpinBox()
        self.swarm_command_timeout.setObjectName("swarmCommandTimeout")
        self.swarm_command_timeout.setRange(5, 3600)
        self.swarm_orchestrator_timeout = QSpinBox()
        self.swarm_orchestrator_timeout.setObjectName("swarmOrchestratorTimeout")
        self.swarm_orchestrator_timeout.setRange(30, 3600)
        self.swarm_orchestrator_timeout.setToolTip(
            "How long the orchestrating agent may go without producing output while it writes a plan or a review. "
            "A cloud model's answer is streamed, so a long plan that keeps coming is not cut off; it is capped at "
            "15 minutes in total (or this limit, if higher)."
        )
        self.swarm_worker_model.setToolTip(
            "A local llama-server GGUF used when no agent is marked \"Swarm worker\". Marked local agents replace "
            "it with their own models. An older Ollama-style name works only if that model was copied to a GGUF."
        )
        swarm.addRow("Worker model", self.swarm_worker_model)
        swarm.addRow("Max rounds", self.swarm_max_rounds)
        swarm.addRow("Max workers", self.swarm_max_workers)
        swarm.addRow("Max minutes", self.swarm_max_minutes)
        swarm.addRow("Task timeout (s)", self.swarm_task_timeout)
        swarm.addRow("Rounds per task", self.swarm_round_cap)
        swarm.addRow("VRAM margin (GB)", self.swarm_vram_margin)
        swarm.addRow("RAM margin (GB)", self.swarm_ram_margin)
        swarm.addRow("Command time limit (s)", self.swarm_command_timeout)
        swarm.addRow("Orchestrator time limit (s)", self.swarm_orchestrator_timeout)
        root.addLayout(swarm)

        self._local_title = self._title("Local media")
        root.addWidget(self._local_title)
        local = QFormLayout()
        self._local_form = local
        self.local_status = QLabel("…")
        self.local_status.setObjectName("localMediaStatus")
        self.local_status.setWordWrap(True)
        local.addRow("Status", self.local_status)
        self.install_local = QPushButton("Install local image support")
        self.install_local.setObjectName("installLocalMedia")
        self.install_local.clicked.connect(self._install_local)
        local.addRow("", self.install_local)
        self.local_progress = QPlainTextEdit()
        self.local_progress.setObjectName("localProgress")
        self.local_progress.setReadOnly(True)
        self.local_progress.setFixedHeight(72)
        local.addRow("", self.local_progress)
        # Model manager: every model, with its own Download button. Which one an agent uses is set in the agent window.
        self.model_buttons: dict[str, QPushButton] = {}
        self.model_state: dict[str, QLabel] = {}
        from waerhouse.localgen.models import (
            AUDIO_PRESETS, IMAGE_PRESETS, LIPSYNC_PRESETS, LISTEN_PRESETS, MASK_PRESETS, MUSIC_PRESETS, VIDEO_PRESETS,
            VOICE_PRESETS,
        )

        tables = {"image": IMAGE_PRESETS, "video": VIDEO_PRESETS, "audio": AUDIO_PRESETS, "music": MUSIC_PRESETS,
                  "listen": LISTEN_PRESETS, "voice": VOICE_PRESETS, "lipsync": LIPSYNC_PRESETS,
                  "mask": MASK_PRESETS}
        # Two groups: Media (pictures, clips, lip sync on a clip, and Whisper for hearing them) and Audio (sound, music
        # and voice).
        groups = (
            ("Media models", (("image", ("sdxl-base", "sdxl-turbo", "sdxl-lightning", "chroma1-hd", "z-image-turbo")),
                              ("video", ("wan-2.2-ti2v-5b", "wan-1.3b", "wan-14b")),
                              ("mask", ("clipseg",)), ("lipsync", ("latentsync",)), ("listen", ("whisper-small",)))),
            ("Audio models", (("audio", ("mmaudio",)), ("music", ("acestep",)), ("voice", ("kokoro",)))),
        )
        self.model_groups = {
            title: [key for kind, keys in rows for key in keys if key in tables[kind]]
            for title, rows in groups
        }
        shown = {"lipsync": "Lip sync", "mask": "Inpaint mask"}
        self._model_headings = []
        for title, kinds in groups:
            heading = self._title(title)
            self._model_headings.append(heading)
            local.addRow(heading)
            for kind, keys in kinds:
                for key in keys:
                    table = tables[kind]
                    if key not in table:
                        continue
                    size = float((table.get(key) or {}).get("size_gb") or 0)
                    button = QPushButton(f"Download (~{size:g} GB)")
                    button.setObjectName(f"download_{key}")
                    button.setEnabled(False)
                    button.clicked.connect(lambda _checked=False, k=kind, m=key: self._download_model(k, m))
                    self.model_buttons[key] = button
                    row = table.get(key) or {}
                    if row.get("licence"):
                        button.setToolTip(f"{row.get('label') or key}. About {size:g} GB to download, about "
                                          f"{float(row.get('vram_gb') or 0):g} GB of graphics memory. Licence: {row['licence']}.")
                    local.addRow(f"{shown.get(kind, kind.capitalize())}: {key}", button)
        self._model_kinds = {key: kind for kind, keys in tables.items() for key in keys}
        self.model_note = QLabel("Each agent picks its image, video, sound, music, voice and lip-sync model in its own window (Edit agent); "
                                 "the listening model (Whisper) lets agents hear what is said in a video, and the inpaint mask model "
                                 "(CLIPSeg) lets an edit change only the part of a picture you name. "
                                 "Nothing downloads until you press its button.")
        self.model_note.setObjectName("Muted")
        local.addRow("", self.model_note)
        self.models_dir = QLineEdit()
        self.models_dir.setObjectName("modelsDir")
        self.models_dir.setPlaceholderText("Default: Waerhouse data folder\\models")
        self.models_browse = QPushButton("Browse…")
        self.models_browse.setObjectName("modelsBrowse")
        self.models_browse.clicked.connect(self._browse_models)
        models_row = QHBoxLayout()
        models_row.addWidget(self.models_dir, 1)
        models_row.addWidget(self.models_browse)
        models_wrap = QWidget()
        self._models_wrap = models_wrap
        models_wrap.setLayout(models_row)
        models_row.setContentsMargins(0, 0, 0, 0)
        local.addRow("Models folder", models_wrap)
        self.local_need = QLabel("")
        self.local_need.setObjectName("localNeed")
        self.local_need.setWordWrap(True)
        local.addRow("", self.local_need)
        self.cpu_offload = QCheckBox("Always offload to CPU")
        self.cpu_offload.setToolTip(
            "Off (recommended): the model sits fully on the GPU, and uses CPU offload only when it "
            "doesn't fit in free VRAM or runs out of memory."
        )
        self.cpu_offload.setObjectName("cpuOffload")
        self.check_on_cpu = QCheckBox("Run the backup check model on the CPU (temporary workaround)")
        self.check_on_cpu.setObjectName("checkOnCpu")
        self.check_on_cpu.setToolTip(
            "Temporary: the safety check model starts a llama-server on the CPU (no GPU layers) so it can't "
            "fault the GPU or evict the chat model. Slower. Turn it off to run the check on the GPU."
        )
        self.check_with_chat = QCheckBox("Use the chat model for safety checks when it has vision")
        self.check_with_chat.setObjectName("checkWithChatModel")
        self.check_with_chat.setToolTip(
            "When the agent's own chat model can read images (like a Qwen VL model), it is already loaded, so it "
            "does the safety check first instead of loading the smaller check model. The check model, then Grok, "
            "are the fallbacks. A real block from any of them is final."
        )
        self.safe_mode = QCheckBox("GPU safe mode (recommended on AMD)")
        self.safe_mode.setObjectName("gpuSafeMode")
        self.safe_mode.setToolTip(
            "Keeps 4 GB of VRAM free for the desktop and your stream, uses CPU offload when it is tight, "
            "always slices and tiles the VAE, caps video at 49 frames, and keeps chat context small. "
            "Slower, but avoids GPU driver timeouts."
        )
        self.attention = QCheckBox("Attention slicing")
        self.attention.setObjectName("attentionSlicing")
        local.addRow("", self.safe_mode)
        local.addRow("", self.check_with_chat)
        local.addRow("", self.check_on_cpu)
        local.addRow("", self.cpu_offload)
        local.addRow("", self.attention)
        self.idle_unload = QSpinBox()
        self.idle_unload.setObjectName("idleUnload")
        self.idle_unload.setRange(0, 86400)
        self.idle_unload.setValue(300)
        local.addRow("Unload idle local models after", self.idle_unload)
        root.addLayout(local)
        self._local_vram = 0.0
        self._local_installed = False

        pair_row = QHBoxLayout()
        self.pair_btn = QPushButton("Show pairing code")
        self.pair_btn.clicked.connect(self._pair)
        self.pair_code = QLabel("")
        self.pair_code.setObjectName("Title")
        pair_row.addWidget(self.pair_btn)
        pair_row.addWidget(self.pair_code)
        pair_row.addStretch(1)
        root.addLayout(pair_row)

        self._devices_title = self._title("Paired devices")
        root.addWidget(self._devices_title)
        self.devices = QListWidget()
        self.devices.setFixedHeight(120)
        root.addWidget(self.devices)
        revoke = QPushButton("Revoke")
        self.revoke_btn = revoke
        revoke.setObjectName("danger")
        revoke.clicked.connect(self._revoke)
        root.addWidget(revoke)

        save = QPushButton("Save")
        self.save_btn = save
        save.setObjectName("primary")
        save.clicked.connect(self._save)
        outer.addWidget(save)
        self._show_progress("")  # hidden until there is output
        self._hide_legacy_rows()
        fit_widgets(self)
        if self._autoload:
            self._load()

    @staticmethod
    def setting_width() -> int:
        return 520

    @staticmethod
    def default_height() -> int:
        """About 70% of the usable screen height, at most 720 px."""
        screen = QGuiApplication.primaryScreen()
        available = screen.availableGeometry().height() if screen else 900
        return max(320, min(720, int(available * 0.7)))

    def _title(self, text: str) -> QLabel:
        label = QLabel(text.upper())
        label.setObjectName("PanelTitle")
        return label

    def _hide_row(self, form, widget) -> None:
        widget.hide()
        label = form.labelForField(widget)
        if label is not None:
            label.hide()
        try:
            form.setRowVisible(widget, False)
        except Exception:
            pass

    def _hide_legacy_rows(self) -> None:
        """Keep the widgets (tests find them) but show only the rows the dialog still offers."""
        top = self._top_form
        for widget in (
            self.data_dir,
            self.imagine_check,
            self.local_planning,
        ):
            self._hide_row(top, widget)
        collab = self._collab_form
        for widget in (
            self._collab_note,
            self.collab_max_tools,
            self.collab_no_progress,
            self.collab_repeat,
        ):
            self._hide_row(collab, widget)
        self._swarm_title.hide()
        for widget in (
            self.swarm_worker_model,
            self.swarm_max_rounds,
            self.swarm_max_workers,
            self.swarm_max_minutes,
            self.swarm_task_timeout,
            self.swarm_round_cap,
            self.swarm_vram_margin,
            self.swarm_ram_margin,
            self.swarm_command_timeout,
            self.swarm_orchestrator_timeout,
        ):
            self._hide_row(self._swarm_form, widget)
        for widget in (self.safe_mode, self.check_with_chat, self.check_on_cpu, self.cpu_offload, self.attention):
            self._hide_row(self._local_form, widget)
        # llama.cpp, the model folder, and the downloads live on the Models tab. The widgets stay
        # on this dialog so a settings save and the existing tests can still reach them.
        self._local_title.hide()
        for heading in self._model_headings:
            heading.hide()
            try:
                self._local_form.setRowVisible(heading, False)
            except Exception:
                pass
        for widget in (self.llamacpp_server, self.llamacpp_ctx):
            self._hide_row(self._top_form, widget)
        for widget in (
            self.local_status,
            self.install_local,
            self.local_progress,
            self.model_note,
            self._models_wrap,
            self.local_need,
            self.idle_unload,
            *self.model_buttons.values(),
        ):
            self._hide_row(self._local_form, widget)

    def _load(self) -> None:
        def work():
            local = {}
            providers = []
            try:
                local = self.client.local_media_status()
            except Exception:
                local = {}
            try:
                providers = self.client.list_providers()
            except Exception:
                providers = []
            try:
                settings = self.client.get_settings()
            except Exception:
                settings = {}
            return {
                "settings": settings,
                "devices": self.client.list_devices(),
                "profile": self.client.get_profile(),
                "local": local,
                "providers": providers,
            }

        self._run(work, self._fill)

    def _fill(self, payload) -> None:
        settings = payload.get("settings") or {}
        self.data_dir.setText(settings.get("data_dir") or "")
        profile = payload.get("profile")
        if isinstance(profile, dict):
            self.profile_name.setText(profile.get("name") or "")
            self._fill_dob(settings.get("data_dir") or "")
            self._profile_ready = True
        self.checker_model.setText(settings.get("checker_model") or settings.get("xai_check_model") or DEFAULT_XAI_CHECK_MODEL)
        self.xai_check_model.setText(settings.get("xai_check_model") or DEFAULT_XAI_CHECK_MODEL)
        self.local_check_model.setText(settings.get("local_check_model") or DEFAULT_LOCAL_CHECK_MODEL)
        self.vision_helper_model.setText(settings.get("vision_helper_model") or DEFAULT_LOCAL_CHECK_MODEL)
        self.imagine_check.setCurrentIndex(max(0, self.imagine_check.findData(settings.get("imagine_output_checker") or "local")))
        self.upload_style_check.setCurrentIndex(
            max(0, self.upload_style_check.findData(settings.get("upload_style_checker") or "auto")))
        self.max_hops.setValue(int(settings.get("max_hops") or 2))
        self.local_planning.setChecked(bool(settings.get("local_planning", True)))
        self.collab_max_turns.setValue(int(settings.get("collab_max_turns") or 12))
        self.collab_max_tools.setValue(int(settings.get("collab_max_tools_per_agent") or 8))
        self.collab_max_cloud_usd.setValue(float(settings.get("collab_max_cloud_usd") if settings.get("collab_max_cloud_usd") is not None else 0.50))
        depth = settings.get("collab_max_depth")
        self.collab_max_depth.setValue(int(3 if depth is None else depth))
        self.collab_no_progress.setValue(int(
            settings.get("swarm_no_progress_rounds") or settings.get("collab_no_progress_turns") or 3))
        self.collab_repeat.setValue(float(settings.get("collab_repeat_threshold") if settings.get("collab_repeat_threshold") is not None else 0.9))
        self.swarm_worker_model.setText(str(settings.get("swarm_worker_model") or "qwen2.5:3b"))
        self.swarm_max_rounds.setValue(int(settings.get("swarm_max_rounds") or 4))
        self.swarm_max_workers.setValue(int(settings.get("swarm_max_workers") or 8))
        self.swarm_max_minutes.setValue(int(settings.get("swarm_max_minutes") or 20))
        self.swarm_task_timeout.setValue(int(settings.get("swarm_task_timeout_s") or 120))
        self.swarm_round_cap.setValue(int(settings.get("swarm_worker_round_cap") or 3))
        vram_margin = settings.get("swarm_vram_margin_gb")
        self.swarm_vram_margin.setValue(float(2.0 if vram_margin is None else vram_margin))
        ram_margin = settings.get("swarm_ram_margin_gb")
        self.swarm_ram_margin.setValue(float(4.0 if ram_margin is None else ram_margin))
        self.swarm_command_timeout.setValue(int(settings.get("swarm_command_timeout_s") or 120))
        self.swarm_orchestrator_timeout.setValue(int(settings.get("swarm_orchestrator_timeout_s") or 300))
        llama = next((row for row in (payload.get("providers") or []) if row.get("kind") == "llamacpp"), None)
        if llama:
            self._llamacpp_id = str(llama.get("id") or "")
            self.llamacpp_server.setText(str(llama.get("server_path") or ""))
            try:
                self.llamacpp_ctx.setValue(int(llama.get("ctx") or 32768))
            except (TypeError, ValueError):
                self.llamacpp_ctx.setValue(32768)
        self.remote.setChecked(bool(settings.get("allow_remote")))
        if "close_to_tray" in settings:
            self.close_to_tray.setChecked(bool(settings.get("close_to_tray")))
        self.warning.setText(settings.get("remote_warning") or "")
        self.check_on_cpu.setChecked(bool(settings.get("local_check_on_cpu", True)))
        self.check_with_chat.setChecked(bool(settings.get("check_with_chat_model", True)))
        if "models_dir" in settings:
            self.models_dir.setText(settings.get("models_dir") or "")
            self.attention.setChecked(bool(settings.get("local_attention_slicing")))
            try:
                self.idle_unload.setValue(int(settings.get("local_idle_unload_s") if settings.get("local_idle_unload_s") is not None else 300))
            except (TypeError, ValueError):
                self.idle_unload.setValue(300)
            offload = settings.get("local_cpu_offload", None)
            self._stored_offload = offload
        if "local" in payload:
            self._apply_local_status(payload.get("local") or {})
        self.devices.clear()
        for row in payload.get("devices") or []:
            self.devices.addItem(f"{row.get('name') or 'Device'}  {row.get('id') or ''}")
            self.devices.item(self.devices.count() - 1).setData(Qt.ItemDataRole.UserRole, row.get("id"))
        self._apply_safety_models(payload.get("safety_models") or self._safety_model_lists(settings))

    def _safety_model_lists(self, settings: dict | None = None) -> dict:
        """xAI and llama.cpp names for the Safety dropdowns. Cached xAI list if a key is set, else the static fallback."""
        from waerhouse.safety.check_runtime import FALLBACK_XAI_MODELS, list_local_check_models, list_xai_check_models

        settings = settings or {}
        xai = []
        if callable(getattr(self.client, "cloud_models", None)):
            try:
                data = self.client.cloud_models("xai", refresh=0) or {}
                xai = [str(n).strip() for n in (data.get("models") or []) if str(n).strip()]
            except Exception:
                xai = []
        if not xai:
            xai = list_xai_check_models()
        return {"local": list_local_check_models(settings), "xai": xai or list(FALLBACK_XAI_MODELS)}

    def _apply_safety_models(self, payload: dict | None) -> None:
        payload = payload or {}
        xai = payload.get("xai") or []
        local = payload.get("local") or []
        fill_model_combo(self.checker_model, xai, current_model(self.checker_model), loaded=True)
        fill_model_combo(self.xai_check_model, xai, current_model(self.xai_check_model), loaded=True)
        fill_model_combo(self.local_check_model, local, current_model(self.local_check_model), loaded=True)
        fill_model_combo(self.vision_helper_model, local, current_model(self.vision_helper_model), loaded=True)

    def _fill_dob(self, data_dir: str) -> None:
        from waerhouse.profile import load_profile

        profile = load_profile(data_dir) if data_dir else None
        if profile is None:
            return
        self.profile_dob.setDate(QDate(profile.dob.year, profile.dob.month, profile.dob.day))

    def _select_data(self, combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index < 0:
            combo.addItem(value, value)
            index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _apply_local_status(self, status: dict) -> None:
        gpu = status.get("gpu") or {}
        name = gpu.get("name") or gpu.get("vendor") or "no GPU"
        vram = float(gpu.get("vram_gb") or 0)
        self._local_vram = vram
        installed = bool(status.get("installed"))
        self._local_installed = installed
        self.safe_mode.setChecked(bool(status.get("gpu_safe_mode")))
        free = float(status.get("free_disk_gb") or 0)
        drive = status.get("models_drive") or "the models drive"
        state = "installed" if installed else "not installed"
        self.local_status.setText(
            f"{state} · {name}\n"
            f"GPU memory (VRAM): {vram:g} GB\n"
            f"Disk space free on {drive} (Models folder): {free:.1f} GB"
        )
        self._local_present = status.get("present") or {}
        offload = getattr(self, "_stored_offload", None)
        # Off means automatic: fully on the GPU, CPU offload only when it doesn't fit.
        self.cpu_offload.setChecked(bool(offload))
        self._refresh_model_buttons()

    def _refresh_model_buttons(self) -> None:
        """Every model keeps its own Download button: grayed out once downloaded, otherwise it downloads that model."""
        from waerhouse.localgen.models import (
            AUDIO_PRESETS, IMAGE_PRESETS, LIPSYNC_PRESETS, LISTEN_PRESETS, MASK_PRESETS, MUSIC_PRESETS, VIDEO_PRESETS,
            VOICE_PRESETS,
        )

        tables = {"image": IMAGE_PRESETS, "video": VIDEO_PRESETS, "audio": AUDIO_PRESETS, "music": MUSIC_PRESETS,
                  "listen": LISTEN_PRESETS, "voice": VOICE_PRESETS, "lipsync": LIPSYNC_PRESETS,
                  "mask": MASK_PRESETS}
        present = getattr(self, "_local_present", {}) or {}
        for key, button in self.model_buttons.items():
            kind = self._model_kinds[key]
            have = bool((present.get(kind) or {}).get(key))
            size = float((tables[kind].get(key) or {}).get("size_gb") or 0)
            button.setEnabled(bool(self._local_installed) and not have)
            button.setText("Downloaded" if have else f"Download (~{size:g} GB)")
            if key == "wan-14b":  # too big for most cards: shown only where the card can run it
                show = self._local_vram >= 20 or have
                form = self._form_holding(button)
                try:
                    form.setRowVisible(button, show)
                except Exception:
                    button.setVisible(show)

    def _browse_models(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        start = self.models_dir.text().strip() or ""
        picked = QFileDialog.getExistingDirectory(self, "Models folder", start)
        if picked:
            self.models_dir.setText(picked)
            self.local_need.setText("Press Save, then reopen Settings to see free space for this folder.")

    def _local_fields(self) -> dict:
        return {
            "models_dir": self.models_dir.text().strip(),
            "local_cpu_offload": self.cpu_offload.isChecked(),
            "local_gpu_safe_mode": self.safe_mode.isChecked(),
            "local_check_on_cpu": self.check_on_cpu.isChecked(),
            "check_with_chat_model": self.check_with_chat.isChecked(),
            "local_attention_slicing": self.attention.isChecked(),
            "local_idle_unload_s": int(self.idle_unload.value()),
        }

    def _form_holding(self, widget):
        for form in (
            getattr(self, "_storage_form", None),
            *getattr(self, "_group_forms", ()),
            getattr(self, "_media_form", None),
            getattr(self, "_local_models_form", None),
            getattr(self, "_local_form", None),
            getattr(self, "_top_form", None),
        ):
            if form is not None and form.indexOf(widget) >= 0:
                return form
        return self._local_form

    def _take_row(self, source, widget, dest) -> None:
        label = source.labelForField(widget)
        text = label.text() if label is not None else ""
        if label is not None:
            label.hide()
        try:
            source.setRowVisible(widget, False)
        except Exception:
            pass
        widget.setVisible(True)
        dest.addRow(text, widget)

    def place_on_models(self, local_form, media_form, group_forms=None, storage_form=None) -> None:
        """Show the llama.cpp and local-media rows on the Models tab. This dialog keeps the widgets."""
        self._local_models_form = local_form
        self._media_form = media_form
        groups = group_forms or {}
        self._group_forms = list(groups.values())
        store = storage_form or media_form
        self._storage_form = store
        for widget in (self.llamacpp_server, self.llamacpp_ctx):
            self._take_row(self._top_form, widget, local_form)
        self._take_row(self._local_form, self.idle_unload, local_form)
        for widget in (self.local_status, self.install_local, self.local_progress):
            self._take_row(self._local_form, widget, media_form)
        for title, keys in self.model_groups.items():
            dest = groups.get(title, media_form)
            if dest is media_form:
                dest.addRow(self._title(title))
            for key in keys:
                self._take_row(self._local_form, self.model_buttons[key], dest)
        for widget in (self.model_note, self._models_wrap, self.local_need, self.cpu_offload, self.attention):
            self._take_row(self._local_form, widget, store)
        self._show_progress("")

    def place_on_settings(
        self, general_form, safety_form, runs_form, devices_form, devices_layout,
        collab_form=None, swarm_form=None, *, devices_titled: bool = True,
    ) -> None:
        """Show the settings rows on the Settings tab. Model rows stay on the Models tab."""
        collab_dest = collab_form or runs_form
        swarm_dest = swarm_form or runs_form
        for widget in (self.profile_name, self.profile_dob, self.data_dir, self.close_to_tray):
            self._take_row(self._top_form, widget, general_form)
        for widget in (
            self.checker_model, self.xai_check_model, self.local_check_model, self.vision_helper_model,
            self.imagine_check, self.upload_style_check,
        ):
            self._take_row(self._top_form, widget, safety_form)
        for widget in (self.safe_mode, self.check_with_chat, self.check_on_cpu):
            self._take_row(self._local_form, widget, safety_form)
        for widget in (self.max_hops, self.local_planning):
            self._take_row(self._top_form, widget, runs_form)
        if collab_form is None:
            runs_form.addRow(self._title("Collaboration mode"))
        for widget in (
            self._collab_note, self.collab_max_tools, self.collab_max_cloud_usd, self.collab_no_progress, self.collab_repeat,
        ):
            self._take_row(self._collab_form, widget, collab_dest)
        if swarm_form is None:
            runs_form.addRow(self._title("Process swarm"))
        for widget in (
            self.swarm_worker_model, self.swarm_max_rounds, self.swarm_max_workers, self.swarm_max_minutes,
            self.swarm_task_timeout, self.swarm_round_cap, self.swarm_vram_margin, self.swarm_ram_margin,
            self.swarm_command_timeout, self.swarm_orchestrator_timeout,
        ):
            self._take_row(self._swarm_form, widget, swarm_dest)
        for widget in (self.remote, self.warning):
            self._take_row(self._top_form, widget, devices_form)
        self.pair_btn.setVisible(True)
        self.pair_code.setVisible(True)
        pair = QHBoxLayout()
        pair.addWidget(self.pair_btn)
        pair.addWidget(self.pair_code)
        pair.addStretch(1)
        devices_layout.addLayout(pair)
        self.devices.setVisible(True)
        self.revoke_btn.setVisible(True)
        if devices_titled:
            self._devices_title.setVisible(True)
            devices_layout.addWidget(self._devices_title)
        devices_layout.addWidget(self.devices)
        devices_layout.addWidget(self.revoke_btn)

    def save_local_models(self, extra: dict | None = None) -> None:
        """llama.cpp server, context, idle unload, and the local-runtime controls."""
        llamacpp_id = self._llamacpp_id
        server_path = self.llamacpp_server.text().strip()
        ctx = int(self.llamacpp_ctx.value())
        idle = int(self.idle_unload.value())
        runtime = dict(extra or {})

        def work():
            if llamacpp_id and callable(getattr(self.client, "update_provider", None)):
                self.client.update_provider(llamacpp_id, server_path=server_path, ctx=ctx)
            return self.client.update_settings(local_idle_unload_s=idle, **runtime)

        self._run(work, lambda _settings: self.changed.emit())

    def save_media_models(self) -> None:
        """Models folder, CPU offload, and attention slicing. The safety toggles stay on Settings."""
        fields = {
            "models_dir": self.models_dir.text().strip(),
            "local_cpu_offload": self.cpu_offload.isChecked(),
            "local_attention_slicing": self.attention.isChecked(),
        }

        def work():
            return self.client.update_settings(**fields)

        self._run(work, lambda _settings: self.changed.emit())

    def _show_progress(self, text: str) -> None:
        """The install/download log: hidden while empty."""
        self.local_progress.setPlainText(text)
        self._form_holding(self.local_progress).setRowVisible(self.local_progress, bool(text))

    def _install_local(self) -> None:
        self._show_progress("")

        def work():
            return self.client.local_media_install()

        self._run(work, lambda job: self._watch_job((job or {}).get("id") or ""))

    def _download_model(self, kind: str, key: str) -> None:
        if not self._local_installed:
            return
        self._show_progress("")

        def work():
            return self.client.local_media_download(kind, key, "")

        thread = CallThread(work)
        self._threads.append(thread)
        thread.done.connect(lambda job: self._watch_job((job or {}).get("id") or ""))
        # The exact reason (needed vs free space, locked folder) goes right under the buttons.
        thread.failed.connect(lambda message: self._show_progress(str(message)))
        thread.start()

    def _watch_job(self, job_id: str) -> None:
        if not job_id:
            return

        def work():
            return self.client.local_media_job(job_id)

        def done(row):
            row = row or {}
            lines = list(row.get("lines") or [])
            if row.get("progress") and row.get("status") == "running":
                lines.append(str(row.get("progress")))
            if row.get("summary") and row.get("summary") != row.get("error"):
                lines.append(str(row.get("summary")))
            if row.get("error") and row.get("status") != "running":
                lines.append(str(row.get("error")))
            self._show_progress("\n".join(lines))
            if row.get("status") == "running":
                QTimer.singleShot(400, lambda: self._watch_job(job_id))
                return
            if row.get("ok"):
                self._show_progress(self.local_progress.toPlainText() + "\nRestart the app to use local image support.")
            self._load()

        self._run(work, done)

    def _save(self) -> None:
        turning_on = self.remote.isChecked()
        if turning_on:
            answer = QMessageBox.warning(
                self,
                "Remote access",
                self.warning.text() or "LAN only, unencrypted; don't enable on public Wi-Fi",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self.remote.setChecked(False)
        fields = {
            "checker_model": self.checker_model.text().strip() or DEFAULT_XAI_CHECK_MODEL,
            "xai_check_model": self.xai_check_model.text().strip() or DEFAULT_XAI_CHECK_MODEL,
            "local_check_model": self.local_check_model.text().strip() or DEFAULT_LOCAL_CHECK_MODEL,
            "vision_helper_model": self.vision_helper_model.text().strip() or DEFAULT_LOCAL_CHECK_MODEL,
            "upload_style_checker": self.upload_style_check.currentData() or "auto",
            "max_hops": int(self.max_hops.value()),
            "allow_remote": self.remote.isChecked(),
            "close_to_tray": self.close_to_tray.isChecked(),
            "local_planning": self.local_planning.isChecked(),
            "collab_max_tools_per_agent": int(self.collab_max_tools.value()),
            "collab_max_cloud_usd": float(self.collab_max_cloud_usd.value()),
            "swarm_no_progress_rounds": int(self.collab_no_progress.value()),
            "collab_repeat_threshold": float(self.collab_repeat.value()),
            "swarm_worker_model": self.swarm_worker_model.text().strip() or "qwen2.5:3b",
            "swarm_max_rounds": int(self.swarm_max_rounds.value()),
            "swarm_max_workers": int(self.swarm_max_workers.value()),
            "swarm_max_minutes": int(self.swarm_max_minutes.value()),
            "swarm_task_timeout_s": int(self.swarm_task_timeout.value()),
            "swarm_worker_round_cap": int(self.swarm_round_cap.value()),
            "swarm_vram_margin_gb": float(self.swarm_vram_margin.value()),
            "swarm_ram_margin_gb": float(self.swarm_ram_margin.value()),
            "swarm_command_timeout_s": int(self.swarm_command_timeout.value()),
            "swarm_orchestrator_timeout_s": int(self.swarm_orchestrator_timeout.value()),
        }
        # models_dir, CPU offload, attention slicing, and idle unload are saved from the Models tab.
        local = self._local_fields()
        fields["local_gpu_safe_mode"] = local["local_gpu_safe_mode"]
        fields["local_check_on_cpu"] = local["local_check_on_cpu"]
        fields["check_with_chat_model"] = local["check_with_chat_model"]

        name = self.profile_name.text()
        dob = self.profile_dob.date().toString("yyyy-MM-dd")
        ready = self._profile_ready

        def work():
            if ready:
                self.client.update_profile(name, dob)
            return self.client.update_settings(**fields)

        def done(settings):
            self._fill({"settings": settings, "devices": []})
            self._load()
            self.changed.emit()

        self._run(work, done)

    def _pair(self) -> None:
        def work():
            return self.client.create_pairing_code()

        def done(row):
            self.pair_code.setText(str((row or {}).get("code") or ""))

        self._run(work, done)

    def _revoke(self) -> None:
        item = self.devices.currentItem()
        if item is None:
            return
        device_id = item.data(Qt.ItemDataRole.UserRole)
        if not device_id:
            return

        def work():
            self.client.revoke_device(device_id)
            return self.client.list_devices()

        def done(rows):
            self._fill({"settings": {"data_dir": self.data_dir.text(), "checker_model": self.checker_model.text(),
                                     "xai_check_model": self.xai_check_model.text(),
                                     "local_check_model": self.local_check_model.text(),
                                     "max_hops": self.max_hops.value(), "allow_remote": self.remote.isChecked(),
                                     "remote_warning": self.warning.text()}, "devices": rows})

        self._run(work, done)

    def _run(self, fn, callback) -> None:
        thread = CallThread(fn)
        self._threads.append(thread)
        thread.done.connect(callback)
        thread.failed.connect(self._warn_failed)
        thread.start()

    def attach_mobile(self, service) -> None:
        """The standalone Settings window gets the same Mobile section as the Settings tab."""
        panel = getattr(self, "_mobile_panel", None)
        if panel is None:
            from waerhouse.ui.mobile_settings import MobileSettingsPanel

            self._body.addWidget(self._title("Mobile"))
            panel = MobileSettingsPanel(service, self)
            self._mobile_panel = panel
            self._body.addWidget(panel)
            return
        panel.bind(service)

    def _warn_failed(self, message: str) -> None:
        # The reply can arrive after the dialog (or the window holding the hidden binder) is gone.
        # Showing a message box for a deleted widget aborts the process, so drop it instead.
        if not shiboken6.isValid(self):
            return
        # The hidden binders inside the main window (autoload=False, never shown) are not dialogs the user opened.
        # A message box parented to one while its window is being torn down aborts the process (seen in CI on Linux),
        # and nobody would see it anyway.
        if not self._autoload or not self.isVisible():
            return
        QMessageBox.warning(self, "Settings", message)

    def closeEvent(self, event) -> None:
        for thread in self._threads:
            thread.wait(1500)
        super().closeEvent(event)
