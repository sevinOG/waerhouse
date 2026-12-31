"""Eche tab settings. Secrets stay empty on screen. Only edited fields are sent."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from waerhouse.ui.model_combo import fill_model_combo, current_model

RESTART_NOTICE = "applies on the next Eche start"

# Slots follow Eche 2.2.0. "cloud" is Groq. A blank xAI, Meta, or llama.cpp model means none is saved.
_MODEL_KEYS = {
    "cloud": "cloud_model",
    "ollama": "ollama_model",
    "openrouter": "openrouter_model",
    "xai": "xai_model",
    "meta": "meta_model",
    "llamacpp": "llamacpp_model",
}
_MODEL_LABELS = {
    "cloud": "Groq model",
    "ollama": "Ollama model",
    "openrouter": "OpenRouter model",
    "xai": "xAI model",
    "meta": "Meta model",
    "llamacpp": "llama.cpp model",
}
_MODEL_PLACEHOLDERS = {
    "cloud": "qwen/qwen3.8-27b",
    "ollama": "llama3",
    "openrouter": "openrouter/free",
    "xai": "no model saved",
    "meta": "no model saved",
    "llamacpp": "no model saved",
}
_SECRET_KEYS = {
    "cloud": "inf_api_key",
    "openrouter": "openrouter_api_key",
    "meta": "meta_api_key",
}
_SECRET_LABELS = {
    "cloud": "Groq API key",
    "openrouter": "OpenRouter API key",
    "meta": "Meta API key",
}
_REASONING_KEYS = {
    "cloud": "reasoning_cloud",
    "xai": "reasoning_cloud",
    "meta": "reasoning_cloud",
    "openrouter": "reasoning_openrouter",
    "ollama": "reasoning_ollama",
    "llamacpp": "reasoning_ollama",
}
_CHAT_CTX_DEFAULT = 4096
_CHAT_CTX_MIN = 2048
_CHAT_CTX_MAX = 8192
_RUNTIME_BACKENDS = ("", "auto", "vulkan", "hip")
_SAVED = "Saved — type to replace"
_MISSING = "Not set"
_MODEL_SENTINELS = {"no model saved"}


def _clean_secret(value) -> str:
    """The same key the provider store would keep. A mask or a blank is not sent."""
    from waerhouse.secrets import is_masked_placeholder, normalize_api_key

    cleaned = normalize_api_key(value)
    if not cleaned or is_masked_placeholder(cleaned):
        return ""
    return cleaned


def _clean_chat_ctx(value) -> str:
    """Blank stays blank at the call site. A number is clamped to 2048–8192."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = _CHAT_CTX_DEFAULT
    if number < _CHAT_CTX_MIN:
        number = _CHAT_CTX_MIN
    if number > _CHAT_CTX_MAX:
        number = _CHAT_CTX_MAX
    return str(number)


def _clean_gb(text, high: float) -> str:
    """Blank, junk, and out-of-range sizes are stored as nothing."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    try:
        number = float(raw)
    except ValueError:
        return ""
    if not (0 < number <= high):
        return ""
    if number == int(number):
        return str(int(number))
    return str(number)


def _gb_message(text, high: float) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    try:
        number = float(raw)
    except ValueError:
        return "Enter a number or leave this blank."
    if not (0 < number <= high):
        return "That value is outside its range."
    return ""


def _flag(value, default: bool) -> bool:
    text = str(value if value is not None else "").strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


class EcheSettings(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("echeSettings")
        self._dirty: set[str] = set()
        self._blank: dict[str, bool] = {}
        self._secrets_set: dict[str, bool] = {}
        self._shown = "cloud"
        self._model_text = {name: "" for name in _MODEL_KEYS}
        self._model_loaded = dict(self._model_text)
        self._secret_draft = {name: "" for name in _SECRET_KEYS}
        self._reasoning = {key: False for key in dict.fromkeys(_REASONING_KEYS.values())}
        self._cols = 0
        self._cards: list[QFrame] = []

        self.discord_token = self._secret("echeDiscordToken")
        self.home_server = QLineEdit()
        self.home_server.setObjectName("echeHomeServer")
        self.provider = QComboBox()
        self.provider.setObjectName("echeProvider")
        self.provider.addItem("Groq", "cloud")
        self.provider.addItem("OpenRouter", "openrouter")
        self.provider.addItem("Ollama", "ollama")
        self.provider.addItem("xAI", "xai")
        self.provider.addItem("Meta", "meta")
        self.provider.addItem("llama.cpp", "llamacpp")
        self.model_list = QComboBox()
        self.model_list.setObjectName("echeModelList")
        self.model_list.setEditable(True)
        self.model_list.setMinimumHeight(34)
        self.model_list.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model = self.model_list.lineEdit()
        self.model.setObjectName("echeModel")
        self.model.setClearButtonEnabled(True)
        self.refresh_models = QPushButton("Refresh")
        self.refresh_models.setObjectName("echeRefreshModels")
        self.refresh_models.setToolTip("Fetch this provider's model list.")
        self.model_error = QLabel("")
        self.model_error.setObjectName("echeModelError")
        self.model_error.setWordWrap(True)
        self.model_error.setVisible(False)
        self.model_row = QWidget()
        self.model_row.setObjectName("echeModelRow")
        model_row = QHBoxLayout(self.model_row)
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(8)
        model_row.addWidget(self.model_list, 1)
        model_row.addWidget(self.refresh_models)
        self.model_box = QWidget()
        self.model_box.setObjectName("echeModelBox")
        model_col = QVBoxLayout(self.model_box)
        model_col.setContentsMargins(0, 0, 0, 0)
        model_col.setSpacing(4)
        model_col.addWidget(self.model_row)
        model_col.addWidget(self.model_error)
        self.model_key = self._secret("echeModelKey")
        self.xai_slot = self._secret("echeXaiSlot")
        self.channel_tokens = self._spin("channel_completion_tokens", 64, 16, 8192, 1, "echeChannelTokens")
        self.thread_tokens = self._spin("thread_completion_tokens", 316, 16, 8192, 1, "echeThreadTokens")
        self.chat_ctx = self._spin("chat_ctx", _CHAT_CTX_DEFAULT, _CHAT_CTX_MIN, _CHAT_CTX_MAX, 512, "echeChatCtx")
        chat_line = self.chat_ctx.lineEdit()
        if chat_line is not None:
            chat_line.setPlaceholderText(str(_CHAT_CTX_DEFAULT))
        self.use_runtime = QCheckBox("Use Waerhouse's runtime for Eche's Ollama slot")
        self.use_runtime.setObjectName("echeUseRuntime")
        self.runtime_model = QComboBox()
        self.runtime_model.setObjectName("echeRuntimeModel")
        self.runtime_note = QLabel("Eche's image check still uses Ollama on 11434 (or its cloud checker).")
        self.runtime_note.setObjectName("Muted")
        self.runtime_note.setWordWrap(True)
        self._runtime_dirty = False
        self._runtime_previous: dict = {}
        self._loaded_backend = "cloud"
        self._loaded_ollama = ""

        self.admin_ids = QLineEdit()
        self.admin_ids.setObjectName("echeAdminIds")
        self.admin_ids.setToolTip("Discord user ids allowed to use admin commands. The Owner UID is always included.")
        self.owner_uid = QLineEdit()
        self.owner_uid.setObjectName("echeOwnerUid")
        self.owner_uid.setToolTip("The one Discord user who can send prompts into Waerhouse. 17 to 20 digits.")
        self.admin_tools = QCheckBox("Admin tools")
        self.admin_tools.setObjectName("echeAdminTools")
        self.admin_tools.setToolTip("Turn Eche's admin tools on or off.")

        self.reasoning = QCheckBox("Reasoning")
        self.reasoning.setObjectName("echeReasoning")
        self.reasoning.setToolTip("On, the selected provider may think. The trace stays out of chat.")
        self.reasoning_budget = self._spin("reasoning_budget", 1024, 0, 8192, 128, "echeReasoningBudget")
        self.reasoning_temperature = QLineEdit()
        self.reasoning_temperature.setObjectName("echeReasoningTemperature")
        self.reasoning_temperature.setPlaceholderText("0.6")
        self.reasoning_top_p = QLineEdit()
        self.reasoning_top_p.setObjectName("echeReasoningTopP")
        self.reasoning_top_p.setPlaceholderText("0.95")
        self.reasoning_top_k = QLineEdit()
        self.reasoning_top_k.setObjectName("echeReasoningTopK")
        self.reasoning_top_k.setPlaceholderText("20")
        self.reasoning_models = QLineEdit()
        self.reasoning_models.setObjectName("echeReasoningModels")
        self.reasoning_models.setPlaceholderText("tag=auto|on|off|low|medium|high; …")

        self.search = QComboBox()
        self.search.setObjectName("echeSearch")
        self.search.addItem("Grok (xAI)", "grok")
        self.search.addItem("Gemini", "gemini")
        self.xai_key = self._secret("echeXaiKey")
        self.gemini_key = self._secret("echeGeminiKey")

        self.default_tools = QCheckBox("Default tools")
        self.default_tools.setObjectName("echeDefaultTools")
        self.default_tools.setToolTip("Turn Eche's default tools on or off.")
        self.default_tools.setChecked(True)
        self.tool_web_search = QCheckBox("Web search")
        self.tool_web_search.setObjectName("echeToolWebSearch")
        self.tool_web_search.setChecked(True)
        self.tool_thread = QCheckBox("Thread")
        self.tool_thread.setObjectName("echeToolThread")
        self.tool_thread.setChecked(True)
        self.tool_context_raw = QCheckBox("Own context")
        self.tool_context_raw.setObjectName("echeToolContextRaw")
        self.tool_context_raw.setChecked(True)
        self.prompt_episodic = QCheckBox("Episodic memory")
        self.prompt_episodic.setObjectName("echePromptEpisodic")
        self.prompt_episodic.setChecked(True)

        self.summarizer_model = QLineEdit()
        self.summarizer_model.setObjectName("echeSummarizerModel")
        self.summarizer_model.setPlaceholderText("Blank uses the chat model")
        self.summarizer_prompt = QLineEdit()
        self.summarizer_prompt.setObjectName("echeSummarizerPrompt")
        self.summarizer_prompt.setPlaceholderText("Blank uses the built-in prompt file")
        self.memory_mask_slurs = QCheckBox("Mask slurs in memory")
        self.memory_mask_slurs.setObjectName("echeMaskSlurs")
        self.memory_mask_slurs.setChecked(True)

        self.runtime_backend = QComboBox()
        self.runtime_backend.setObjectName("echeRuntimeBackend")
        self.runtime_backend.addItem("Blank", "")
        self.runtime_backend.addItem("Auto", "auto")
        self.runtime_backend.addItem("Vulkan", "vulkan")
        self.runtime_backend.addItem("HIP", "hip")
        self.gpu_vram = QLineEdit()
        self.gpu_vram.setObjectName("echeGpuVram")
        self.gpu_vram.setPlaceholderText("GB")
        self.gpu_reserve = QLineEdit()
        self.gpu_reserve.setObjectName("echeGpuReserve")
        self.gpu_reserve.setPlaceholderText("GB")
        self.runtime_server_path = QLineEdit()
        self.runtime_server_path.setObjectName("echeRuntimeServerPath")
        self.runtime_server_path.setReadOnly(True)
        self.runtime_extra_dirs = QLineEdit()
        self.runtime_extra_dirs.setObjectName("echeRuntimeExtraDirs")
        self.runtime_extra_dirs.setPlaceholderText("Additional GGUF folders, separated by ;")

        self.us_access = self._secret("echeUsAccess")
        self.us_secret = self._secret("echeUsSecret")

        self.asset_enabled = QCheckBox("Enable ?asset")
        self.asset_owner_only = QCheckBox("Owner only")
        self.asset_adult = QCheckBox("18+ (age-restricted channels only)")
        self.asset_approval = QCheckBox("Require owner approval")
        for box, name in (
            (self.asset_enabled, "echeAssetEnabled"),
            (self.asset_owner_only, "echeAssetOwnerOnly"),
            (self.asset_adult, "echeAssetAdult"),
            (self.asset_approval, "echeAssetApproval"),
        ):
            box.setObjectName(name)
        self.asset_owner_only.setChecked(True)
        self.asset_approval.setChecked(True)

        self.install_btn = QPushButton("Install")
        self.install_btn.setObjectName("echeInstall")
        self.install_btn.setToolTip("Download and install the latest Eche backend.")
        self.update_btn = QPushButton("Update")
        self.update_btn.setObjectName("echeUpdate")
        self.update_btn.setToolTip("Install the latest Eche backend.")
        self.rollback_btn = QPushButton("Roll back")
        self.rollback_btn.setObjectName("echeRollback")
        self.rollback_btn.setToolTip("Restore the previous Eche backend.")
        self.progress = QLabel("")
        self.progress.setObjectName("echeInstallProgress")
        self.version_label = QLabel("")
        self.version_label.setObjectName("echeBackendVersions")
        self.version_label.setWordWrap(True)

        self._cards = [
            self._discord_card(),
            self._admins_card(),
            self._provider_card(),
            self._runtime_card(),
            self._reasoning_card(),
            self._search_card(),
            self._prompt_card(),
            self._summarizer_card(),
            self._media_card(),
            self._asset_card(),
            self._backend_card(),
            self._voice_card(),
        ]
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(12, 12, 12, 12)
        self._grid.setSpacing(12)
        self._reflow()

        self.notice = QLabel("")
        self.notice.setObjectName("Muted")
        self.notice.setWordWrap(True)
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("echeSave")
        self._checks = (
            ("asset_enabled", self.asset_enabled),
            ("asset_owner_only", self.asset_owner_only),
            ("asset_adult_enabled", self.asset_adult),
            ("asset_approval_enabled", self.asset_approval),
            ("default_tools", self.default_tools),
            ("admin_tools", self.admin_tools),
            ("tool_web_search", self.tool_web_search),
            ("tool_thread", self.tool_thread),
            ("tool_context_raw", self.tool_context_raw),
            ("prompt_episodic", self.prompt_episodic),
            ("memory_mask_slurs", self.memory_mask_slurs),
        )
        self._watch()
        self._sync_rows()
        self._sync_search()

    def _secret(self, name: str) -> QLineEdit:
        field = QLineEdit()
        field.setEchoMode(QLineEdit.EchoMode.Password)
        field.setObjectName(name)
        field.setPlaceholderText(_MISSING)
        return field

    def _spin(self, key: str, default: int, low: int, high: int, step: int, name: str) -> QSpinBox:
        spin = QSpinBox()
        spin.setObjectName(name)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(default)
        self._blank[key] = True
        spin.valueChanged.connect(lambda _value, item=key: self._touch_spin(item))
        return spin

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        return form

    def _card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setProperty("card", "true")
        frame.setProperty("cardTitle", title)
        box = QVBoxLayout(frame)
        box.setContentsMargins(12, 12, 12, 12)
        box.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("PanelTitle")
        box.addWidget(label)
        return frame, box

    def _discord_card(self) -> QFrame:
        frame, box = self._card("Discord")
        form = self._form()
        form.addRow("Discord Token", self.discord_token)
        form.addRow("Home Server ID", self.home_server)
        box.addLayout(form)
        return frame

    def _admins_card(self) -> QFrame:
        frame, box = self._card("Admins")
        form = self._form()
        form.addRow("Admin IDs", self.admin_ids)
        form.addRow("Owner UID", self.owner_uid)
        box.addLayout(form)
        box.addWidget(self.admin_tools)
        return frame

    def _provider_card(self) -> QFrame:
        frame, box = self._card("Provider & model")
        self._provider_form = self._form()
        self._provider_form.addRow("Provider backend", self.provider)
        self._provider_form.addRow(_MODEL_LABELS["cloud"], self.model_box)
        self._provider_form.addRow(_SECRET_LABELS["cloud"], self.model_key)
        self._provider_form.addRow("xAI API key (shared with web search)", self.xai_slot)
        self._provider_form.addRow("Channel output tokens", self.channel_tokens)
        self._provider_form.addRow("Thread output tokens", self.thread_tokens)
        self._provider_form.addRow("Chat context (tokens)", self.chat_ctx)
        box.addLayout(self._provider_form)
        return frame

    def _runtime_card(self) -> QFrame:
        frame, box = self._card("Runtime")
        form = self._form()
        form.addRow("Runtime backend", self.runtime_backend)
        form.addRow("GPU VRAM (GB)", self.gpu_vram)
        form.addRow("GPU reserve (GB)", self.gpu_reserve)
        form.addRow("Server path", self.runtime_server_path)
        form.addRow("Extra dirs", self.runtime_extra_dirs)
        box.addLayout(form)
        box.addWidget(self.use_runtime)
        box.addWidget(self.runtime_model)
        box.addWidget(self.runtime_note)
        return frame

    def _reasoning_card(self) -> QFrame:
        frame, box = self._card("Reasoning")
        box.addWidget(self.reasoning)
        form = self._form()
        form.addRow("Thinking budget", self.reasoning_budget)
        form.addRow("Thinking Temperature", self.reasoning_temperature)
        form.addRow("Thinking Top P", self.reasoning_top_p)
        form.addRow("Thinking Top K", self.reasoning_top_k)
        form.addRow("Reasoning for this model", self.reasoning_models)
        box.addLayout(form)
        return frame

    def _search_card(self) -> QFrame:
        frame, box = self._card("Web search")
        self._search_form = self._form()
        self._search_form.addRow("Search provider", self.search)
        self._search_form.addRow("xAI API key", self.xai_key)
        self._search_form.addRow("Gemini API key", self.gemini_key)
        box.addLayout(self._search_form)
        return frame

    def _prompt_card(self) -> QFrame:
        frame, box = self._card("In the prompt")
        for box_widget in (
            self.default_tools, self.tool_web_search, self.tool_thread,
            self.tool_context_raw, self.prompt_episodic,
        ):
            box.addWidget(box_widget)
        return frame

    def _summarizer_card(self) -> QFrame:
        frame, box = self._card("Memory summarizer")
        form = self._form()
        form.addRow("Summarizer model", self.summarizer_model)
        form.addRow("Summarizer prompt file", self.summarizer_prompt)
        box.addLayout(form)
        box.addWidget(self.memory_mask_slurs)
        return frame

    def _media_card(self) -> QFrame:
        frame, box = self._card("Media APIs")
        form = self._form()
        form.addRow("Unsplash Access Token", self.us_access)
        form.addRow("Unsplash Secret Token", self.us_secret)
        box.addLayout(form)
        return frame

    def _asset_card(self) -> QFrame:
        frame, box = self._card("Asset safety")
        for box_widget in (self.asset_enabled, self.asset_owner_only, self.asset_adult, self.asset_approval):
            box.addWidget(box_widget)
        return frame

    def _backend_card(self) -> QFrame:
        frame, box = self._card("Backend")
        box.addWidget(self.install_btn)
        box.addWidget(self.update_btn)
        box.addWidget(self.rollback_btn)
        box.addWidget(self.version_label)
        box.addWidget(self.progress)
        return frame

    def _touch_spin(self, key: str) -> None:
        self._blank[key] = False
        self._dirty.add(key)

    def _backend(self) -> str:
        backend = str(self.provider.currentData() or "cloud")
        return backend if backend in _MODEL_KEYS else "cloud"

    def _placeholder(self, key: str) -> str:
        return _SAVED if self._secrets_set.get(key) else _MISSING

    def _sync_rows(self) -> None:
        backend = self._backend()
        model_label = self._provider_form.labelForField(self.model_box)
        if model_label is not None:
            model_label.setText(_MODEL_LABELS[backend])
        key_label = self._provider_form.labelForField(self.model_key)
        show_key = backend in _SECRET_KEYS
        self.model_key.setVisible(show_key)
        if key_label is not None:
            key_label.setVisible(show_key)
            if show_key:
                key_label.setText(_SECRET_LABELS[backend])
        self.model_key.setPlaceholderText(self._placeholder(_SECRET_KEYS.get(backend, "")))
        show_xai = backend == "xai"
        self.xai_slot.setVisible(show_xai)
        xai_label = self._provider_form.labelForField(self.xai_slot)
        if xai_label is not None:
            xai_label.setVisible(show_xai)
        self.xai_slot.setPlaceholderText(self._placeholder("xai_api_key"))
        self.model.setPlaceholderText(_MODEL_PLACEHOLDERS.get(backend, ""))
        self.reasoning.setVisible(backend in _REASONING_KEYS)
        ollama = backend == "ollama"
        self.use_runtime.setEnabled(ollama)
        self.runtime_model.setEnabled(ollama)

    def _sync_search(self) -> None:
        show = str(self.search.currentData() or "") == "gemini"
        self.gemini_key.setVisible(show)
        label = self._search_form.labelForField(self.gemini_key)
        if label is not None:
            label.setVisible(show)

    def typed_slot_key(self) -> str:
        """An unsaved key typed in this tile. Empty when the saved key is left in place."""
        backend = self._backend()
        if backend == "xai":
            return (self.xai_slot.text() or self.xai_key.text()).strip()
        if backend in _SECRET_KEYS:
            return self.model_key.text().strip()
        return ""

    def apply_model_list(self, models, error: str = "") -> None:
        """Fill the dropdown. The typed or saved id is kept, even when it is not in the list."""
        ids = []
        seen = set()
        sentinels = {item.lower() for item in _MODEL_SENTINELS}
        sentinels.update(value.lower() for value in _MODEL_PLACEHOLDERS.values() if value.lower() in sentinels)
        for raw in models or []:
            name = str(raw or "").strip()
            if not name or name.lower() in _MODEL_SENTINELS or name in seen:
                continue
            seen.add(name)
            ids.append(name)
        current = self.model.text().strip()
        if current.lower() in _MODEL_SENTINELS:
            current = ""
        self.model_list.blockSignals(True)
        self.model.blockSignals(True)
        try:
            fill_model_combo(self.model_list, ids, current, loaded=True)
        finally:
            self.model.blockSignals(False)
            self.model_list.blockSignals(False)
        shown = str(error or "").strip()
        self.model_error.setText(shown)
        self.model_error.setVisible(bool(shown))

    def _on_provider(self, *_args) -> None:
        previous = self._shown
        backend = self._backend()
        if previous in self._model_text:
            self._model_text[previous] = self.model.text()
        if previous in self._secret_draft:
            self._secret_draft[previous] = self.model_key.text()
            if self.model_key.text():
                self._dirty.add("secret:" + previous)
        prev_reasoning_key = _REASONING_KEYS.get(previous)
        if prev_reasoning_key:
            self._reasoning[prev_reasoning_key] = self.reasoning.isChecked()
        self._shown = backend
        self.model_list.blockSignals(True)
        self.model.blockSignals(True)
        self.model_list.clear()
        self.model.setText(self._model_text.get(backend, ""))
        self.model.blockSignals(False)
        self.model_list.blockSignals(False)
        self.model_error.clear()
        self.model_error.setVisible(False)
        self.model_key.blockSignals(True)
        self.model_key.setText(self._secret_draft.get(backend, ""))
        self.model_key.blockSignals(False)
        self.reasoning.blockSignals(True)
        self.reasoning.setChecked(bool(self._reasoning.get(_REASONING_KEYS.get(backend, ""), False)))
        self.reasoning.blockSignals(False)
        self._dirty.add("provider_backend")
        self._sync_rows()

    def _on_search(self, *_args) -> None:
        self._dirty.add("search_provider")
        self._sync_search()

    def _on_reasoning(self, checked: bool) -> None:
        key = _REASONING_KEYS.get(self._backend())
        if not key:
            return
        self._reasoning[key] = bool(checked)
        self._dirty.add(key)

    def reasoning_key(self) -> str:
        return _REASONING_KEYS.get(self._backend(), "reasoning_ollama")

    def set_reasoning_live(self, checked: bool) -> None:
        """Sync the Settings checkbox when the quick header toggle saves live."""
        key = self.reasoning_key()
        self._reasoning[key] = bool(checked)
        self.reasoning.blockSignals(True)
        try:
            self.reasoning.setChecked(bool(checked))
        finally:
            self.reasoning.blockSignals(False)
        self._dirty.discard(key)

    def _mirror_xai(self, source: QLineEdit, text: str) -> None:
        other = self.xai_slot if source is self.xai_key else self.xai_key
        if other.text() != text:
            other.blockSignals(True)
            other.setText(text)
            other.blockSignals(False)
        self._dirty.add("xai_api_key")

    def _on_model(self, text: str) -> None:
        self._model_text[self._backend()] = text
        self._dirty.add("model")

    def _watch(self) -> None:
        pairs = (
            (self.discord_token, "discord_token"),
            (self.home_server, "home_server_id"),
            (self.model_key, "model_key"),
            (self.gemini_key, "gemini_api_key"),
            (self.admin_ids, "owner_id"),
            (self.owner_uid, "eche_owner_uid"),
            (self.us_access, "us_access_token"),
            (self.us_secret, "us_secret_token"),
            (self.summarizer_model, "summarizer_model"),
            (self.summarizer_prompt, "summarizer_prompt_path"),
            (self.reasoning_temperature, "reasoning_temperature"),
            (self.reasoning_top_p, "reasoning_top_p"),
            (self.reasoning_top_k, "reasoning_top_k"),
            (self.reasoning_models, "reasoning_models"),
            (self.runtime_extra_dirs, "runtime_extra_dirs"),
        )
        for widget, key in pairs:
            widget.textChanged.connect(lambda _text, name=key: self._dirty.add(name))
        self.model.textChanged.connect(self._on_model)
        self.xai_key.textChanged.connect(lambda text: self._mirror_xai(self.xai_key, text))
        self.xai_slot.textChanged.connect(lambda text: self._mirror_xai(self.xai_slot, text))
        self.gpu_vram.textChanged.connect(lambda _text: self._dirty.add("gpu_vram_gb"))
        self.gpu_reserve.textChanged.connect(lambda _text: self._dirty.add("gpu_reserve_gb"))
        self.runtime_backend.currentIndexChanged.connect(lambda _index: self._dirty.add("runtime_backend"))
        self.provider.currentIndexChanged.connect(self._on_provider)
        self.search.currentIndexChanged.connect(self._on_search)
        self.reasoning.toggled.connect(self._on_reasoning)
        self.use_runtime.toggled.connect(lambda _checked: self._mark_runtime())
        self.runtime_model.currentIndexChanged.connect(lambda _index: self._mark_runtime())
        for key, box in self._checks:
            box.toggled.connect(lambda _checked, name=key: self._dirty.add(name))

    def _inputs(self) -> list:
        widgets = [
            self.discord_token, self.home_server, self.provider, self.model_list, self.model, self.model_key, self.xai_slot,
            self.channel_tokens, self.thread_tokens, self.chat_ctx, self.admin_ids, self.owner_uid,
            self.admin_tools, self.reasoning, self.reasoning_budget, self.reasoning_temperature,
            self.reasoning_top_p, self.reasoning_top_k, self.reasoning_models, self.search, self.xai_key,
            self.gemini_key, self.default_tools, self.tool_web_search, self.tool_thread,
            self.tool_context_raw, self.prompt_episodic, self.summarizer_model, self.summarizer_prompt,
            self.memory_mask_slurs, self.us_access, self.us_secret, self.asset_enabled,
            self.asset_owner_only, self.asset_adult, self.asset_approval,
            self.use_runtime, self.runtime_model, self.runtime_backend, self.gpu_vram, self.gpu_reserve,
            self.runtime_server_path, self.runtime_extra_dirs,
        ]
        return widgets

    def load(self, values, secrets_set=None, owner_uid=None) -> None:
        """Fill public fields. Secret boxes stay empty. Loading does not mark anything edited."""
        values = dict(values or {})
        self._secrets_set = {str(key): bool(flag) for key, flag in dict(secrets_set or {}).items()}
        widgets = self._inputs()
        for widget in widgets:
            widget.blockSignals(True)
        try:
            self._fill(values, owner_uid)
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._dirty.clear()
        self.clear_invalid()

    def _fill_spin(self, key: str, spin: QSpinBox, default: int, values: dict) -> None:
        raw = str(values.get(key) or "").strip()
        if not raw:
            spin.setValue(default)
            self._blank[key] = True
            return
        try:
            number = int(float(raw))
        except (TypeError, ValueError):
            spin.setValue(default)
            self._blank[key] = True
            return
        spin.setValue(number)
        self._blank[key] = False

    def _fill(self, values: dict, owner_uid) -> None:
        for widget in (
            self.discord_token, self.model_key, self.xai_key, self.xai_slot, self.gemini_key,
            self.us_access, self.us_secret,
        ):
            widget.clear()
        self._secret_draft = {name: "" for name in _SECRET_KEYS}
        self.discord_token.setPlaceholderText(self._placeholder("discord_token"))
        self.xai_key.setPlaceholderText(self._placeholder("xai_api_key"))
        self.xai_slot.setPlaceholderText(self._placeholder("xai_api_key"))
        self.gemini_key.setPlaceholderText(self._placeholder("gemini_api_key"))
        self.us_access.setPlaceholderText(self._placeholder("us_access_token"))
        self.us_secret.setPlaceholderText(self._placeholder("us_secret_token"))
        backend = str(values.get("provider_backend") or "cloud").strip().lower()
        if backend not in _MODEL_KEYS:
            backend = "cloud"
        index = self.provider.findData(backend)
        self.provider.setCurrentIndex(index if index >= 0 else 0)
        self._shown = backend
        for name, key in _MODEL_KEYS.items():
            self._model_text[name] = str(values.get(key) or "")
        self._model_loaded = dict(self._model_text)
        self.model.setText(self._model_text[backend])
        for key in dict.fromkeys(_REASONING_KEYS.values()):
            self._reasoning[key] = _flag(values.get(key), False)
        self.reasoning.setChecked(bool(self._reasoning.get(_REASONING_KEYS.get(backend, ""), False)))
        search = str(values.get("search_provider") or "grok").strip().lower()
        if search not in {"grok", "gemini"}:
            search = "grok"
        found = self.search.findData(search)
        self.search.setCurrentIndex(found if found >= 0 else 0)
        self.home_server.setText(str(values.get("home_server_id") or ""))
        self.admin_ids.setText(str(values.get("owner_id") or ""))
        if owner_uid is not None:
            self.owner_uid.setText(str(owner_uid))
        self.summarizer_model.setText(str(values.get("summarizer_model") or ""))
        self.summarizer_prompt.setText(str(values.get("summarizer_prompt_path") or ""))
        self.reasoning_models.setText(str(values.get("reasoning_models") or ""))
        self.reasoning_temperature.setText(str(values.get("reasoning_temperature") or ""))
        self.reasoning_top_p.setText(str(values.get("reasoning_top_p") or ""))
        self.reasoning_top_k.setText(str(values.get("reasoning_top_k") or ""))
        self.asset_enabled.setChecked(_flag(values.get("asset_enabled"), False))
        self.asset_owner_only.setChecked(_flag(values.get("asset_owner_only"), True))
        self.asset_adult.setChecked(_flag(values.get("asset_adult_enabled"), False))
        self.asset_approval.setChecked(_flag(values.get("asset_approval_enabled"), True))
        self.default_tools.setChecked(_flag(values.get("default_tools"), True))
        self.admin_tools.setChecked(_flag(values.get("admin_tools"), False))
        self.tool_web_search.setChecked(_flag(values.get("tool_web_search"), True))
        self.tool_thread.setChecked(_flag(values.get("tool_thread"), True))
        self.tool_context_raw.setChecked(_flag(values.get("tool_context_raw"), True))
        self.prompt_episodic.setChecked(_flag(values.get("prompt_episodic"), True))
        self.memory_mask_slurs.setChecked(_flag(values.get("memory_mask_slurs"), True))
        self._fill_spin("channel_completion_tokens", self.channel_tokens, 64, values)
        self._fill_spin("thread_completion_tokens", self.thread_tokens, 316, values)
        self._fill_spin("chat_ctx", self.chat_ctx, _CHAT_CTX_DEFAULT, values)
        self._fill_spin("reasoning_budget", self.reasoning_budget, 1024, values)
        runtime_backend = str(values.get("runtime_backend") or "").strip().lower()
        if runtime_backend not in _RUNTIME_BACKENDS:
            runtime_backend = ""
        found_runtime = self.runtime_backend.findData(runtime_backend)
        self.runtime_backend.setCurrentIndex(found_runtime if found_runtime >= 0 else 0)
        self.gpu_vram.setText(str(values.get("gpu_vram_gb") or ""))
        self.gpu_reserve.setText(str(values.get("gpu_reserve_gb") or ""))
        self.runtime_server_path.setText(str(values.get("runtime_server_path") or ""))
        self.runtime_extra_dirs.setText(str(values.get("runtime_extra_dirs") or ""))
        self._loaded_backend = backend
        self._loaded_ollama = str(self._model_text.get("ollama") or "")
        self._sync_rows()
        self._sync_search()
        self._runtime_dirty = False

    def values(self) -> dict:
        """Only fields the user edited. Empty secrets are left untouched."""
        backend = self._backend()
        current = self.model.text().strip()
        if current.lower() in _MODEL_SENTINELS:
            current = ""
        self._model_text[backend] = current
        out = {}
        if "discord_token" in self._dirty:
            cleaned = _clean_secret(self.discord_token.text())
            if cleaned:
                out["discord_token"] = cleaned
        if "home_server_id" in self._dirty:
            out["home_server_id"] = self.home_server.text().strip()
        if "provider_backend" in self._dirty:
            out["provider_backend"] = backend
        for name, key in _MODEL_KEYS.items():
            if self._model_text.get(name, "") != self._model_loaded.get(name, ""):
                out[key] = self._model_text.get(name, "").strip()
        drafts = dict(self._secret_draft)
        if backend in drafts:
            drafts[backend] = self.model_key.text()
        for name, key in _SECRET_KEYS.items():
            wanted = ("secret:" + name) in self._dirty or (name == backend and "model_key" in self._dirty)
            if wanted and drafts.get(name):
                cleaned = _clean_secret(drafts[name])
                if cleaned:
                    out[key] = cleaned
        if "xai_api_key" in self._dirty:
            cleaned = _clean_secret(self.xai_key.text())
            if cleaned:
                out["xai_api_key"] = cleaned
        if "search_provider" in self._dirty:
            out["search_provider"] = str(self.search.currentData() or "grok")
        if "gemini_api_key" in self._dirty and self.search.currentData() == "gemini":
            cleaned = _clean_secret(self.gemini_key.text())
            if cleaned:
                out["gemini_api_key"] = cleaned
        if "owner_id" in self._dirty:
            out["owner_id"] = self.admin_ids.text().strip()
        if "us_access_token" in self._dirty:
            cleaned = _clean_secret(self.us_access.text())
            if cleaned:
                out["us_access_token"] = cleaned
        if "us_secret_token" in self._dirty:
            cleaned = _clean_secret(self.us_secret.text())
            if cleaned:
                out["us_secret_token"] = cleaned
        if "summarizer_model" in self._dirty:
            out["summarizer_model"] = self.summarizer_model.text().strip()
        if "summarizer_prompt_path" in self._dirty:
            out["summarizer_prompt_path"] = self.summarizer_prompt.text().strip()
        if "reasoning_models" in self._dirty:
            out["reasoning_models"] = self.reasoning_models.text().strip()
        for key, field in (
            ("reasoning_temperature", self.reasoning_temperature),
            ("reasoning_top_p", self.reasoning_top_p),
            ("reasoning_top_k", self.reasoning_top_k),
        ):
            if key in self._dirty:
                out[key] = field.text().strip()
        for key in dict.fromkeys(_REASONING_KEYS.values()):
            if key in self._dirty:
                out[key] = "1" if self._reasoning.get(key) else "0"
        for key, box in self._checks:
            if key in self._dirty:
                out[key] = "1" if box.isChecked() else "0"
        spins = (
            ("channel_completion_tokens", self.channel_tokens),
            ("thread_completion_tokens", self.thread_tokens),
            ("chat_ctx", self.chat_ctx),
            ("reasoning_budget", self.reasoning_budget),
        )
        for key, spin in spins:
            if key in self._dirty:
                if key == "chat_ctx":
                    out[key] = "" if self._blank.get(key) else _clean_chat_ctx(spin.value())
                else:
                    out[key] = "" if self._blank.get(key) else str(spin.value())
        if "runtime_backend" in self._dirty:
            out["runtime_backend"] = str(self.runtime_backend.currentData() or "")
        if "gpu_vram_gb" in self._dirty:
            out["gpu_vram_gb"] = _clean_gb(self.gpu_vram.text(), 256)
        if "gpu_reserve_gb" in self._dirty:
            out["gpu_reserve_gb"] = _clean_gb(self.gpu_reserve.text(), 64)
        if "runtime_extra_dirs" in self._dirty:
            out["runtime_extra_dirs"] = self.runtime_extra_dirs.text().strip()
        return out

    def validate(self) -> str:
        """A reason to refuse the save, or an empty string when the form can be sent."""
        self.clear_invalid()
        if self.owner_edited():
            uid = self.owner()
            if uid and not (uid.isdigit() and 17 <= len(uid) <= 20):
                self.mark_invalid(self.owner_uid)
                return "Owner UID must be 17 to 20 digits."
        if "owner_id" in self._dirty and not self.admin_ids.text().strip():
            self.mark_invalid(self.admin_ids)
            return "Admin IDs can't be blank."
        for field, high, label in (
            (self.gpu_vram, 256, "GPU VRAM"),
            (self.gpu_reserve, 64, "GPU reserve"),
        ):
            message = _gb_message(field.text(), high)
            if message:
                self.mark_invalid(field)
                return f"{label}: {message}"
        for field, low, high, whole in (
            (self.reasoning_temperature, 0.0, 2.0, False),
            (self.reasoning_top_p, 0.0, 1.0, False),
            (self.reasoning_top_k, 0, 1000, True),
        ):
            text = field.text().strip()
            if not text:
                continue
            try:
                number = int(text) if whole else float(text)
            except ValueError:
                self.mark_invalid(field)
                return "Enter a number or leave this blank."
            if isinstance(number, bool) or number < low or number > high:
                self.mark_invalid(field)
                return "That value is outside its range."
        return ""

    def mark_invalid(self, widget, bad: bool = True) -> None:
        widget.setProperty("invalid", "true" if bad else "false")
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def clear_invalid(self) -> None:
        for widget in self._inputs():
            if widget.property("invalid") in {"true", True}:
                self.mark_invalid(widget, False)

    def owner(self) -> str:
        return self.owner_uid.text().strip()

    def has_unsaved(self) -> bool:
        """True while any field has an edit that was not saved yet."""
        return bool(self._dirty) or bool(self._runtime_dirty)

    def _mark_runtime(self) -> None:
        self._runtime_dirty = True

    def runtime_dirty(self) -> bool:
        return bool(self._runtime_dirty)

    def set_runtime(self, enabled, aliases, previous=None, selected: str = "") -> None:
        """Fill the runtime toggle from saved settings. This is not an edit."""
        self.use_runtime.blockSignals(True)
        self.runtime_model.blockSignals(True)
        try:
            self.use_runtime.setChecked(bool(enabled))
            fill_model_combo(self.runtime_model, aliases or [], str(selected or ""), loaded=True)
            self._runtime_previous = {
                "provider_backend": str((previous or {}).get("provider_backend") or ""),
                "ollama_model": str((previous or {}).get("ollama_model") or ""),
            }
        finally:
            self.use_runtime.blockSignals(False)
            self.runtime_model.blockSignals(False)
        self._runtime_dirty = False

    def runtime_plan(self) -> dict:
        """What to send Eche, and the values to restore later."""
        enabled = self.use_runtime.isChecked()
        alias = str(self.runtime_model.currentText() or "").strip()
        stored = {
            "provider_backend": str((self._runtime_previous or {}).get("provider_backend") or "").strip().lower(),
            "ollama_model": str((self._runtime_previous or {}).get("ollama_model") or ""),
        }
        if enabled and not stored["provider_backend"]:
            stored = {
                "provider_backend": str(self._loaded_backend or self._backend() or "cloud"),
                "ollama_model": str(self._loaded_ollama or ""),
            }
        if enabled:
            changes = {"provider_backend": "ollama", "ollama_model": alias}
        else:
            changes = {
                "provider_backend": stored["provider_backend"] or "cloud",
                "ollama_model": stored["ollama_model"],
            }
        return {"enabled": enabled, "changes": changes, "previous": stored}

    def apply_runtime(self, client, *, current: dict | None = None, previous: dict | None = None) -> dict:
        """Turn the runtime on or off through SettingsClient. The restart notice comes back with the result."""
        if current is not None:
            self._loaded_backend = str(current.get("provider_backend") or "cloud")
            self._loaded_ollama = str(current.get("ollama_model") or "")
        if previous is not None:
            self._runtime_previous = dict(previous)
        plan = self.runtime_plan()
        result = client.apply(plan["changes"])
        self._runtime_previous = dict(plan["previous"])
        self._runtime_dirty = False
        return {
            "result": result,
            "previous": dict(plan["previous"]),
            "enabled": plan["enabled"],
            "changes": dict(plan["changes"]),
            "notice": str((result or {}).get("notice") or ""),
        }

    def owner_edited(self) -> bool:
        return "eche_owner_uid" in self._dirty

    def show_notice(self, text: str) -> None:
        self.notice.setText(text or "")

    def set_versions(self, installed: str = "", latest: str = "") -> None:
        """Show the installed backend SHA next to the latest one, both shortened."""
        have = (installed or "").strip().lower()[:12]
        tip = (latest or "").strip().lower()[:12]
        if have and tip:
            text = f"Installed: {have} (latest)" if have == tip else f"Installed: {have}  Latest: {tip}"
        elif have:
            text = f"Installed: {have}"
        elif tip:
            text = f"Not installed  Latest: {tip}"
        else:
            text = ""
        self.version_label.setText(text)

    def _voice_card(self):
        from waerhouse.ui.eche_voice_settings import VoiceSettingsCard

        self.voice_card = VoiceSettingsCard()
        return self.voice_card

    def show_progress(self, text: str) -> None:
        self.progress.setText(text or "")

    def card_titles(self) -> list[str]:
        return [str(card.property("cardTitle") or "") for card in self._cards]

    def columns(self) -> int:
        return self._cols

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._reflow()

    def _reflow(self) -> None:
        cols = 2 if self.width() >= 760 else 1
        if cols == self._cols:
            return
        self._cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for index, card in enumerate(self._cards):
            self._grid.addWidget(card, index // cols, index % cols)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1 if cols == 2 else 0)
