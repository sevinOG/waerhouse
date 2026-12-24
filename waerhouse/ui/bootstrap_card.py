"""First-run card: friendly Bring-Your-Own-Model prompt when no model is configured."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from waerhouse.ui.workers import CallThread


def should_show(settings: dict | None, agents: list | None, providers: list | None) -> bool:
    """True when Hero is on the local runtime, has no model, and the card has not been finished."""
    settings = dict(settings or {})
    if settings.get("hero_bootstrap_done"):
        return False
    agent_id = str(settings.get("main_agent_id") or "")
    if not agent_id:
        return False
    agent = next((row for row in (agents or []) if str((row or {}).get("id") or "") == agent_id), None)
    if not agent or str(agent.get("model") or "").strip():
        return False
    provider_id = str(agent.get("provider_id") or "")
    provider = next((row for row in (providers or []) if str((row or {}).get("id") or "") == provider_id), None)
    return bool(provider) and str(provider.get("kind") or "") == "llamacpp"


class BootstrapCard(QDialog):
    """Friendly first-run prompt: pick a local llama.cpp GGUF, add a GGUF folder, or connect an API provider."""

    def __init__(self, client, parent=None):
        super().__init__(parent)
        self.client = client
        self.setObjectName("bootstrapCard")
        self.setWindowTitle("Add a Model")
        self.setModal(False)
        self.setMinimumWidth(500)
        self._closing = False
        self._marked = False
        self._busy_on = False
        self._threads: list[CallThread] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(10)

        title = QLabel("Add a model to start chatting")
        title.setObjectName("bootstrapLabel")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")
        title.setWordWrap(True)
        root.addWidget(title)

        intro = QLabel(
            "Waerhouse does not bundle or auto-download AI models. "
            "Bring your own local llama.cpp GGUF file, or connect an API provider "
            "(OpenAI-compatible, xAI, Ollama, etc.)."
        )
        intro.setObjectName("bootstrapIntro")
        intro.setWordWrap(True)
        intro.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        intro.setMinimumHeight(48)
        root.addWidget(intro)

        self.models = QComboBox()
        self.models.setObjectName("bootstrapModels")
        self.models.setMinimumContentsLength(8)
        self.models.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.models.setMinimumWidth(0)
        self.models.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        root.addWidget(self.models)

        primary = QHBoxLayout()
        self.use_btn = QPushButton("Use a GGUF I already have")
        self.use_btn.setObjectName("bootstrapUseExisting")
        self.use_btn.setAutoDefault(False)
        self.use_btn.setEnabled(False)
        self.use_btn.clicked.connect(lambda _checked=False: self._use_existing())

        self.add_folder_btn = QPushButton("Add GGUF folder…")
        self.add_folder_btn.setObjectName("bootstrapAddFolder")
        self.add_folder_btn.setAutoDefault(False)
        self.add_folder_btn.clicked.connect(lambda _checked=False: self._add_folder())

        primary.addWidget(self.use_btn)
        primary.addWidget(self.add_folder_btn)
        primary.addStretch(1)
        root.addLayout(primary)

        secondary = QHBoxLayout()
        self.provider_btn = QPushButton("Connect an API provider…")
        self.provider_btn.setObjectName("bootstrapAddProvider")
        self.provider_btn.setAutoDefault(False)
        self.provider_btn.clicked.connect(lambda _checked=False: self._open_providers())

        self.skip_btn = QPushButton("Skip for now")
        self.skip_btn.setObjectName("bootstrapSkip")
        self.skip_btn.setAutoDefault(False)
        self.skip_btn.clicked.connect(lambda _checked=False: self._skip())

        secondary.addWidget(self.provider_btn)
        secondary.addWidget(self.skip_btn)
        secondary.addStretch(1)
        root.addLayout(secondary)

        self.status = QLabel("")
        self.status.setObjectName("bootstrapStatus")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self._load()

    def _alive(self) -> bool:
        try:
            return not self._closing
        except RuntimeError:
            return False

    def _run(self, fn, callback) -> None:
        def safe():
            try:
                return fn()
            except Exception as exc:
                return {"_error": str(exc)[:300]}

        window = self.window()
        run = getattr(window, "_run", None) if window is not None and window is not self else None

        def done(payload):
            if not self._alive():
                return
            callback(payload)

        if callable(run):
            run(safe, done, failed=lambda _message: None)
            return
        thread = CallThread(safe)
        self._threads.append(thread)
        thread.done.connect(done)
        thread.failed.connect(lambda _message: None)
        thread.start()

    def _load(self) -> None:
        def work():
            settings = {}
            getter = getattr(self.client, "get_settings", None)
            if callable(getter):
                try:
                    settings = dict(getter() or {})
                except Exception:
                    settings = {}
            rows = []
            try:
                from waerhouse.ui.runtime_page import list_entries

                rows = list(list_entries(settings) or [])
            except Exception:
                rows = []
            return {"rows": rows}

        self._run(work, self._apply)

    def _apply(self, payload: dict) -> None:
        if not self._alive():
            return
        payload = payload or {}
        self.models.blockSignals(True)
        self.models.clear()
        for row in payload.get("rows") or []:
            alias = str((row or {}).get("alias") or "")
            if not alias:
                continue
            source = str((row or {}).get("source") or "")
            label = f"{alias} (Ollama, read-only)" if source == "ollama" else alias
            self.models.addItem(label, alias)
        if self.models.count() == 0:
            self.models.addItem("No local GGUF files found yet", "")
        self.models.blockSignals(False)
        has_model = bool(self.models.currentData())
        if not self._busy_on:
            self.use_btn.setEnabled(has_model)

    def _set_busy(self, on: bool) -> None:
        self._busy_on = on
        self.skip_btn.setEnabled(not on)
        self.add_folder_btn.setEnabled(not on)
        self.provider_btn.setEnabled(not on)
        self.use_btn.setEnabled((not on) and bool(self.models.currentData()))

    def _add_folder(self) -> None:
        if self._busy_on:
            return
        chosen = QFileDialog.getExistingDirectory(self, "Choose folder with .gguf models")
        if not chosen:
            return
        self._set_busy(True)
        self.status.setText("Adding folder and scanning for GGUF files…")

        def work():
            settings = {}
            getter = getattr(self.client, "get_settings", None)
            if callable(getter):
                settings = dict(getter() or {})
            extra = list(settings.get("runtime_extra_dirs") or [])
            if chosen not in extra:
                extra.append(chosen)
            updater = getattr(self.client, "update_settings", None)
            if callable(updater):
                updater(runtime_extra_dirs=extra)
            return {"ok": True}

        def done(payload):
            self._set_busy(False)
            if (payload or {}).get("_error"):
                self.status.setText(str(payload["_error"]))
                return
            self.status.setText(f"Added {chosen}. Pick a GGUF above or open the Models tab.")
            self._load()

        self._run(work, done)

    def _open_providers(self) -> None:
        if self._busy_on:
            return
        self._mark_done()
        parent = self.parent()
        if parent is not None:
            opener = getattr(parent, "show_providers_tab", None) or getattr(parent, "open_providers", None)
            if callable(opener):
                try:
                    opener()
                except Exception:
                    pass
            else:
                tabs = getattr(parent, "main_tabs", None)
                models_page = getattr(parent, "models_page", None)
                if tabs is not None and models_page is not None:
                    idx = tabs.indexOf(models_page)
                    if idx >= 0:
                        tabs.setCurrentIndex(idx)
        self.accept()

    def _use_existing(self) -> None:
        if self._busy_on:
            return
        alias = str(self.models.currentData() or "").strip()
        if not alias:
            return
        self._set_busy(True)

        def work():
            settings = dict(self.client.get_settings() or {})
            agent_id = str(settings.get("main_agent_id") or "")
            if agent_id:
                agent = next(
                    (row for row in (self.client.list_agents() or []) if str((row or {}).get("id") or "") == agent_id),
                    None,
                )
                if agent and not str(agent.get("model") or "").strip():
                    updated = dict(agent)
                    updated["model"] = alias
                    self.client.update_agent(agent_id, updated)
            return self.client.update_settings(hero_bootstrap_done=True)

        def done(payload):
            if (payload or {}).get("_error"):
                self.status.setText(str(payload["_error"]))
                self._set_busy(False)
                return
            self._marked = True
            self._refresh_window()
            self.accept()

        self._run(work, done)

    def _skip(self) -> None:
        if self._busy_on:
            return
        self._set_busy(True)

        def work():
            return self.client.update_settings(hero_bootstrap_done=True)

        def done(_payload):
            self._marked = True
            self.accept()

        self._run(work, done)

    def _mark_done(self) -> None:
        if self._marked:
            return
        self._marked = True
        client = self.client

        def work():
            try:
                client.update_settings(hero_bootstrap_done=True)
            except Exception:
                pass

        self._run(work, lambda _payload: None)

    def _refresh_window(self) -> None:
        parent = self.parent()
        refresh = getattr(parent, "refresh", None) if parent is not None else None
        if callable(refresh):
            try:
                refresh()
            except Exception:
                pass

    def closeEvent(self, event) -> None:
        self._closing = True
        for thread in list(self._threads):
            try:
                thread.wait(1500)
            except RuntimeError:
                pass
        super().closeEvent(event)
