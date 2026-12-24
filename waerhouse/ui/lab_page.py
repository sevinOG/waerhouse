"""Lab tab: merge, quantize, fine-tune, and A/B eval. Nothing here starts llama-server.

Clicks that can take a while run on a CallThread. The page does not probe WSL or pip on open.
"""

from __future__ import annotations

import html
import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

_NOT_OFFERED = "DirectML is not offered. AMD PyTorch on Windows is not offered."
_CARD_BREAK = 760  # same as Eche settings: two columns when the page is at least this wide


def _disk_free_gb(dest) -> float:
    """Free bytes at dest, or at the nearest parent that exists."""
    path = Path(dest)
    cursor = path
    while not cursor.exists():
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent
    try:
        return float(shutil.disk_usage(cursor).free) / float(1024 ** 3)
    except OSError:
        return 0.0


def _disk_line(dest, estimates) -> str:
    try:
        need = float((estimates or {}).get("disk_gb") or 0)
    except (TypeError, ValueError):
        need = 0.0
    free = _disk_free_gb(dest)
    if free < need:
        return (
            f'<span style="color:#b00020">Not enough free disk '
            f"({free:.1f} GB free, about {need:.1f} GB needed).</span>"
        )
    return f"Free disk {free:.1f} GB. Estimated need {need:.1f} GB."


def _runtime_block_reason() -> str:
    """Empty when a llama-server build is on disk. Does not start or contact the server."""
    told = (
        "The local runtime is not available. Lab does not start llama-server. "
        "On the Models tab, use Refresh to list GGUF files, then load one in Chat."
    )
    line = ""
    try:
        from waerhouse.status_probe import snapshot

        line = str((snapshot(session=None, use_cache=False).get("runtime") or {}).get("error") or "").strip()
    except Exception:
        line = ""
    if line:
        return line + " Lab does not start llama-server. On the Models tab, use Refresh, then load the GGUF in Chat."
    try:
        from waerhouse.providers.llamacpp_server import find_server_exe

        exe = find_server_exe()
    except Exception:
        exe = ""
    if not exe:
        return told
    return ""


def _confirm_job(kind, summary_lines, estimates, dest_path) -> bool:
    """Yes starts the job. No or closing the dialog starts nothing. Paths and names only."""
    lines = [html.escape(str(line)) for line in (summary_lines or []) if str(line or "").strip()]
    note = html.escape(str((estimates or {}).get("note") or ""))
    parts = list(lines)
    if note:
        parts.append(note)
    parts.append(_disk_line(dest_path, estimates))
    answer = QMessageBox.question(
        None,
        f"Start {kind}",
        "<br>".join(parts),
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


class LabPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self._window = window
        self.setObjectName("labPage")
        shell = QVBoxLayout(self)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("labScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        body = QWidget()
        body.setObjectName("labBody")
        root = QVBoxLayout(body)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        root.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        self.hint = QLabel("")
        self.hint.setObjectName("labHint")
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)

        extras = QHBoxLayout()
        self.install_extras = QPushButton("Install Lab extras")
        self.install_extras.setObjectName("installExtras")
        self.install_extras.setAutoDefault(False)
        self.install_extras.clicked.connect(self._install_extras)
        self.install_wsl = QPushButton("Install WSL training extras")
        self.install_wsl.setObjectName("installWslExtras")
        self.install_wsl.setAutoDefault(False)
        self.install_wsl.clicked.connect(self._install_wsl)
        self.distro = QLineEdit()
        self.distro.setObjectName("wslDistro")
        self.distro.setPlaceholderText("WSL distro (blank = default)")
        self.distro_note = QLabel("")
        self.distro_note.setObjectName("wslDistroNote")
        self.distro_note.setWordWrap(True)
        try:
            from waerhouse.store import Store

            self.distro.setText(str(Store().settings().get("lab_wsl_distro") or ""))
        except Exception:
            pass
        self.distro.editingFinished.connect(self._save_distro)
        extras.addWidget(self.install_extras)
        extras.addWidget(self.install_wsl)
        extras.addWidget(self.distro, 1)
        root.addLayout(extras)
        root.addWidget(self.distro_note)

        self._cols = 0
        self._grid_host = QWidget()
        self._grid_host.setObjectName("labGrid")
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(12)
        self._cards = [
            self._merge_card(),
            self._quantize_card(),
            self._training_card(),
            self._train_card(),
            self._adapter_card(),
            self._eval_card(),
            self._eval_results_card(),
            self._jobs_card(),
        ]
        root.addWidget(self._grid_host, 1)
        self._reflow()
        self.scroll.setWidget(body)
        shell.addWidget(self.scroll, 1)
        self._job_timer = QTimer(self)
        self._job_timer.setInterval(3000)
        self._job_timer.timeout.connect(self._on_job_timer)
        self.refresh_jobs()
        self._apply_reasons()


    def _hold_card(self, frame: QFrame, *, expanding: bool = False) -> QFrame:
        """Keep a card at its natural height. Expanding cards can grow when there is leftover space."""
        vertical = QSizePolicy.Policy.MinimumExpanding if expanding else QSizePolicy.Policy.Preferred
        frame.setSizePolicy(QSizePolicy.Policy.Preferred, vertical)
        return frame

    def _card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        """A Lab tile with the same chrome as an Eche settings card."""
        frame = QFrame()
        frame.setProperty("card", "true")
        frame.setProperty("cardTitle", title)
        box = QVBoxLayout(frame)
        box.setContentsMargins(12, 12, 12, 12)
        box.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("PanelTitle")
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        box.addWidget(label)
        box.setAlignment(Qt.AlignmentFlag.AlignTop)
        return self._hold_card(frame), box

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        return form

    def card_titles(self) -> list[str]:
        return [str(card.property("cardTitle") or "") for card in self._cards]

    def columns(self) -> int:
        return self._cols

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._reflow()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._reflow()

    def _reflow(self) -> None:
        # Use the page width, not the scroll viewport. During resize the viewport
        # still has the old size, so a viewport check would keep a single column.
        width = self.width()
        cols = 2 if width >= _CARD_BREAK else 1
        if cols == self._cols:
            return
        self._cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for index, card in enumerate(self._cards):
            self._grid.addWidget(card, index // cols, index % cols)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1 if cols == 2 else 0)

    def _merge_card(self) -> QFrame:
        frame, box = self._card("Merge")
        form = self._form()
        self.merge_a = QLineEdit()
        self.merge_a.setPlaceholderText("First Hugging Face folder")
        self.merge_b = QLineEdit()
        self.merge_b.setPlaceholderText("Second Hugging Face folder")
        self.merge_preset = QComboBox()
        self.merge_preset.addItems(["linear", "slerp", "ties", "dare"])
        self.merge_preset.currentTextChanged.connect(lambda _text: self._preview_yaml())
        self.merge_t = QSlider(Qt.Orientation.Horizontal)
        self.merge_t.setRange(0, 100)
        self.merge_t.setValue(50)
        self.merge_gpu = QCheckBox("GPU merge (only if torch already sees a GPU)")
        self.merge_yaml = QPlainTextEdit()
        self.merge_yaml.setPlaceholderText("YAML preview. Edit it before you start.")
        self.merge_yaml.setFixedHeight(90)
        self.merge_start = QPushButton("Start merge")
        self.merge_start.setObjectName("mergeStart")
        self.merge_start.setAutoDefault(False)
        self.merge_start.clicked.connect(self._start_merge)
        form.addRow("Folder A", self.merge_a)
        form.addRow("Folder B", self.merge_b)
        form.addRow("Preset", self.merge_preset)
        form.addRow("SLERP t", self.merge_t)
        form.addRow(self.merge_gpu)
        form.addRow(self.merge_yaml)
        form.addRow(self.merge_start)
        box.addLayout(form)
        return frame

    def _quantize_card(self) -> QFrame:
        frame, box = self._card("Quantize")
        form = self._form()
        self.quant_source = QLineEdit()
        self.quant_source.setPlaceholderText("Hugging Face folder")
        self.quant_kind = QComboBox()
        self.quant_kind.addItems(["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"])
        self.quant_name = QLineEdit()
        self.quant_name.setPlaceholderText("output-name.gguf")
        self.quant_start = QPushButton("Start quantize")
        self.quant_start.setObjectName("quantStart")
        self.quant_start.setAutoDefault(False)
        self.quant_start.clicked.connect(self._start_quantize)
        form.addRow("Folder", self.quant_source)
        form.addRow("Quant", self.quant_kind)
        form.addRow("File name", self.quant_name)
        form.addRow(self.quant_start)
        box.addLayout(form)
        return frame

    def _train_card(self) -> QFrame:
        frame, box = self._card("Fine-tune (experimental)")
        form = self._form()
        note = QLabel(
            "The default is WSL2 with Linux ROCm and PEFT. Vulkan is the fallback. " + _NOT_OFFERED
        )
        note.setWordWrap(True)
        self.train_base = QLineEdit()
        self.train_base.setPlaceholderText("HF folder for WSL, or a models-folder GGUF alias for Vulkan")
        self.train_data = QLineEdit()
        self.train_data.setPlaceholderText("JSONL dataset")
        self.train_data.textChanged.connect(lambda _text: self._apply_reasons())
        self.train_pick = QComboBox()
        self.train_pick.setObjectName("trainDatasetPick")
        self.train_pick.setToolTip("Datasets from evaluation chats (Lab datasets folder)")
        self.train_pick.activated.connect(self._train_picked)
        self.train_backend = QComboBox()
        self.train_backend.addItems(["auto", "wsl", "vulkan"])
        self.train_backend.currentTextChanged.connect(self._show_backend)
        self.backend_label = QLabel("")
        self.backend_label.setObjectName("backendLabel")
        self.backend_label.setWordWrap(True)
        self.train_start = QPushButton("Start fine-tune")
        self.train_start.setObjectName("trainStart")
        self.train_start.setAutoDefault(False)
        self.train_start.clicked.connect(self._preview_train)
        self.vulkan_download = QPushButton("Download Vulkan trainer")
        self.vulkan_download.setObjectName("vulkanDownload")
        self.vulkan_download.setAutoDefault(False)
        self.vulkan_download.clicked.connect(self._download_vulkan)
        form.addRow(note)
        form.addRow("Base", self.train_base)
        form.addRow("Dataset", self.train_data)
        form.addRow("Eval-chat data", self.train_pick)
        form.addRow("Backend", self.train_backend)
        form.addRow(self.backend_label)
        form.addRow(self.vulkan_download)
        form.addRow(self.train_start)
        self._show_backend(self.train_backend.currentText())
        box.addLayout(form)
        return frame

    def _adapter_card(self) -> QFrame:
        frame, box = self._card("Adapters")
        form = self._form()
        note = QLabel("A PEFT folder is exported to GGUF. A Vulkan adapter is already GGUF and can be merged as it is.")
        note.setWordWrap(True)
        self.adapter_pick = QComboBox()
        self.adapter_pick.setEditable(True)
        self.adapter_pick.setObjectName("adapterPick")
        self.adapter_pick.setPlaceholderText("Trained adapter, or a path")
        browse = QPushButton("Browse...")
        browse.setObjectName("adapterBrowse")
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse_adapter)
        pick_row = QHBoxLayout()
        pick_row.addWidget(self.adapter_pick, 1)
        pick_row.addWidget(browse)
        self.adapter_base = QLineEdit()
        self.adapter_base.setObjectName("adapterBase")
        self.adapter_base.setPlaceholderText("HF folder to export, or a models-folder GGUF to merge")
        self.adapter_name = QLineEdit()
        self.adapter_name.setObjectName("adapterName")
        self.adapter_name.setPlaceholderText("output-name.gguf")
        self.adapter_quant = QComboBox()
        self.adapter_quant.setObjectName("adapterQuant")
        self.adapter_quant.addItems(["", "F16", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"])
        self.adapter_quant.setToolTip("Export: none, F16 or Q8_0. Merge: none (same as the base) or a K-quant that llama-quantize runs after the merge.")
        self.stack = QTableWidget(0, 2)
        self.stack.setObjectName("adapterStack")
        self.stack.setHorizontalHeaderLabels(["Adapter", "Scale"])
        self.stack.horizontalHeader().setStretchLastSection(True)
        self.stack.setMinimumHeight(88)
        self.stack.setMaximumHeight(160)
        stack_buttons = QHBoxLayout()
        add = QPushButton("Add adapter")
        add.setObjectName("adapterAdd")
        add.setAutoDefault(False)
        add.clicked.connect(self._add_adapter_row)
        remove = QPushButton("Remove adapter")
        remove.setObjectName("adapterRemove")
        remove.setAutoDefault(False)
        remove.clicked.connect(self._remove_adapter_row)
        stack_buttons.addWidget(add)
        stack_buttons.addWidget(remove)
        stack_buttons.addStretch(1)
        actions = QHBoxLayout()
        self.adapter_export = QPushButton("Export adapter to GGUF")
        self.adapter_export.setObjectName("adapterExport")
        self.adapter_export.setAutoDefault(False)
        self.adapter_export.clicked.connect(self._export_adapter)
        self.adapter_merge = QPushButton("Merge into base")
        self.adapter_merge.setObjectName("adapterMerge")
        self.adapter_merge.setAutoDefault(False)
        self.adapter_merge.clicked.connect(self._merge_adapter)
        actions.addWidget(self.adapter_export)
        actions.addWidget(self.adapter_merge)
        actions.addStretch(1)
        form.addRow(note)
        form.addRow("Adapter", pick_row)
        form.addRow("Base", self.adapter_base)
        form.addRow("File name", self.adapter_name)
        form.addRow("Quant", self.adapter_quant)
        form.addRow("Stack", self.stack)
        form.addRow(stack_buttons)
        form.addRow(actions)
        self._fill_adapters()
        box.addLayout(form)
        return frame

    def _eval_card(self) -> QFrame:
        frame, box = self._card("Evaluate")
        form = self._form()
        note = QLabel(
            "The eval calls one model at a time through the local runtime. Lab does not start llama-server. "
            "If it is not loaded, use Refresh on the Models tab, then load the GGUF in Chat."
        )
        note.setWordWrap(True)
        self.eval_a = QComboBox()
        self.eval_a.setEditable(True)
        self.eval_a.setObjectName("evalModelA")
        self.eval_b = QComboBox()
        self.eval_b.setEditable(True)
        self.eval_b.setObjectName("evalModelB")
        self._fill_model_combos()
        self.eval_file = QLineEdit()
        self.eval_file.setObjectName("evalPrompts")
        self.eval_file.setPlaceholderText("Prompt file")
        browse = QPushButton("Browse...")
        browse.setObjectName("evalBrowse")
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse_prompts)
        file_row = QHBoxLayout()
        file_row.addWidget(self.eval_file, 1)
        file_row.addWidget(browse)
        self.eval_start = QPushButton("Start eval")
        self.eval_start.setObjectName("evalStart")
        self.eval_start.setAutoDefault(False)
        self.eval_start.clicked.connect(self._start_eval)
        form.addRow(note)
        form.addRow("A", self.eval_a)
        form.addRow("B", self.eval_b)
        self.eval_holdout = QComboBox()
        self.eval_holdout.setObjectName("evalHoldoutPick")
        self.eval_holdout.setToolTip("Holdout sets from evaluation chats: prompts with the chosen reply as reference")
        self.eval_holdout.activated.connect(self._holdout_picked)
        form.addRow("Prompts", file_row)
        form.addRow("Holdout", self.eval_holdout)
        form.addRow(self.eval_start)
        self.refresh_datasets()
        box.addLayout(form)
        return frame

    def _training_card(self) -> QFrame:
        """Training: make an evaluation chat from one sentence of what to train, and list the ones that exist."""
        frame, layout = self._card("Training")
        frame.setObjectName("trainingCard")
        note = QLabel(
            "Say what you want to train. The Evaluator writes the brief, the Worker answers, and the Evaluator grades "
            "each reply in a locked evaluation chat. Passing replies and thumbs up go to the training data, about 1 in "
            "10 to a holdout set for Evaluate; failing replies and thumbs down go to a rejected file kept for "
            "preference data. Keys and pictures are never written."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = self._form()
        self.train_worker = QComboBox()
        self.train_worker.setObjectName("trainWorker")
        self.train_worker.setToolTip("The model being trained: it answers in the evaluation chat")
        self.train_evaluator = QComboBox()
        self.train_evaluator.setObjectName("trainEvaluator")
        self.train_evaluator.setToolTip("The model that writes the brief and grades each reply")
        self.train_suggest = QLabel("")
        self.train_suggest.setObjectName("trainSuggestion")
        self.train_suggest.setWordWrap(True)
        self.train_rounds = QSpinBox()
        self.train_rounds.setObjectName("trainRounds")
        self.train_rounds.setRange(1, 50)
        self.train_rounds.setValue(5)
        self.train_dataset = QComboBox()
        self.train_dataset.setObjectName("trainDataset")
        self.train_dataset.setEditable(True)
        self.train_dataset.setToolTip("Where the graded replies go: <name>_sft / _holdout / _rejected .jsonl")
        self.train_goal = QPlainTextEdit()
        self.train_goal.setObjectName("trainGoal")
        self.train_goal.setPlaceholderText("What do you want to train?")
        self.train_goal.setFixedHeight(72)
        form.addRow("Worker model", self.train_worker)
        form.addRow("Evaluator model", self.train_evaluator)
        form.addRow(self.train_suggest)
        form.addRow("Round cap", self.train_rounds)
        form.addRow("Target dataset", self.train_dataset)
        from waerhouse.ui.workspace_bar import WorkspaceBar

        self.train_workspace = WorkspaceBar(sandbox=False)
        self.train_workspace.setObjectName("trainWorkspace")
        self.train_workspace.browse.setObjectName("trainWorkspaceBrowse")
        self.train_workspace.reset.setObjectName("trainWorkspaceReset")
        self.train_workspace.path.setObjectName("trainWorkspacePath")
        self._train_workspace_path = ""
        self._show_train_workspace()
        self.train_workspace.browse_clicked.connect(self._browse_train_workspace)
        self.train_workspace.reset_clicked.connect(self._reset_train_workspace)
        form.addRow("Workspace", self.train_workspace)
        form.addRow("What do you want to train?", self.train_goal)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.training_start = QPushButton("Start")
        self.training_start.setObjectName("trainingStart")
        self.training_start.setAutoDefault(False)
        self.training_start.clicked.connect(self._start_training)
        self.train_status = QLabel("")
        self.train_status.setObjectName("trainStatus")
        self.train_status.setWordWrap(True)
        row.addWidget(self.training_start)
        row.addWidget(self.train_status, 1)
        layout.addLayout(row)
        self.eval_chat_counts = QLabel("")
        self.eval_chat_counts.setObjectName("evalChatCounts")
        self.eval_chat_counts.setWordWrap(True)
        layout.addWidget(self.eval_chat_counts)
        self.train_chats = QWidget()
        self.train_chats.setObjectName("trainChats")
        self.train_chats_layout = QVBoxLayout(self.train_chats)
        self.train_chats_layout.setContentsMargins(0, 0, 0, 0)
        self.train_chats_layout.setSpacing(2)
        layout.addWidget(self.train_chats)
        self.train_worker.currentIndexChanged.connect(self._train_worker_changed)
        self.train_evaluator.currentIndexChanged.connect(lambda _i: self._train_suggestion())
        self.refresh_training()
        return frame

    def _train_agents(self) -> list[dict]:
        rows = list(getattr(self._window, "_agents", None) or [])
        return [row for row in rows if row.get("enabled", True) is not False]

    def refresh_training(self) -> None:
        """Fill the model pickers from the agents, the dataset names from the Lab files, and the eval chat list."""
        from waerhouse import delegation
        from waerhouse.ui.new_chat import beaker_icon

        agents = self._train_agents()
        keep_worker = str(self.train_worker.currentData() or "")
        keep_eval = str(self.train_evaluator.currentData() or "")
        for combo in (self.train_worker, self.train_evaluator):
            combo.blockSignals(True)
            combo.clear()
            for agent in agents:
                label = f"{agent.get('name') or 'Agent'} \u00b7 {agent.get('model') or ''}".strip(" \u00b7")
                combo.addItem(label, agent.get("id"))
        index = self.train_worker.findData(keep_worker)
        self.train_worker.setCurrentIndex(index if index >= 0 else 0)
        suggested = delegation.suggest_delegator(agents, str(self.train_worker.currentData() or ""))
        index = self.train_evaluator.findData(keep_eval) if keep_eval and keep_eval != str(
            self.train_worker.currentData() or "") else -1
        if index < 0:
            index = self.train_evaluator.findData(suggested)
        self.train_evaluator.setCurrentIndex(index if index >= 0 else 0)
        for combo in (self.train_worker, self.train_evaluator):
            combo.blockSignals(False)
        self._train_suggestion()
        typed = self.train_dataset.currentText().strip() or delegation.DEFAULT_DATASET
        try:
            from waerhouse.lab import datasets

            names = datasets.dataset_names()
            counts = datasets.room_counts()
        except Exception:
            names, counts = [], {}
        self.train_dataset.blockSignals(True)
        self.train_dataset.clear()
        for name in sorted({delegation.DEFAULT_DATASET, *names}):
            self.train_dataset.addItem(name)
        self.train_dataset.setCurrentText(typed)
        self.train_dataset.blockSignals(False)
        while self.train_chats_layout.count():
            item = self.train_chats_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        rooms = [r for r in (getattr(self._window, "_rooms", None) or []) if delegation.is_eval_room(r)]
        if rooms:
            head = QLabel("Evaluation chats")
            head.setObjectName("trainChatsHead")
            self.train_chats_layout.addWidget(head)
        for room in rooms:
            line = QWidget()
            line.setObjectName("trainChatRow")
            row = QHBoxLayout(line)
            row.setContentsMargins(0, 0, 0, 0)
            icon = QLabel()
            icon.setPixmap(beaker_icon().pixmap(16, 16))
            name = QLabel(str(room.get("name") or "Evaluation"))
            name.setObjectName("trainChatName")
            row_counts = counts.get(str(room.get("id") or ""), {"sft": 0, "holdout": 0, "rejected": 0})
            dataset = delegation.dataset_of(room)
            detail = QLabel(f"{dataset} \u00b7 sft {row_counts['sft']} \u00b7 holdout {row_counts['holdout']} "
                            f"\u00b7 rejected {row_counts['rejected']}")
            detail.setObjectName("trainChatCounts")
            open_button = QPushButton("Open")
            open_button.setObjectName("trainOpen")
            open_button.setAutoDefault(False)
            room_id = str(room.get("id") or "")
            open_button.clicked.connect(lambda _checked=False, rid=room_id: self._open_chat(rid))
            row.addWidget(icon)
            row.addWidget(name, 1)
            row.addWidget(detail)
            row.addWidget(open_button)
            self.train_chats_layout.addWidget(line)

    def _train_worker_changed(self, _index: int = 0) -> None:
        from waerhouse import delegation

        worker = str(self.train_worker.currentData() or "")
        suggested = delegation.suggest_delegator(self._train_agents(), worker)
        if suggested and self.train_evaluator.currentData() == worker:
            index = self.train_evaluator.findData(suggested)
            if index >= 0:
                self.train_evaluator.setCurrentIndex(index)
        self._train_suggestion()

    def _train_suggestion(self) -> None:
        from waerhouse import delegation

        agents = self._train_agents()
        worker_id = str(self.train_worker.currentData() or "")
        suggested = delegation.suggest_delegator(agents, worker_id)
        pick = next((a for a in agents if str(a.get("id") or "") == suggested), None)
        worker = next((a for a in agents if str(a.get("id") or "") == worker_id), None)
        chosen = next((a for a in agents if str(a.get("id") or "") == str(self.train_evaluator.currentData() or "")),
                      None)
        if pick is None:
            self.train_suggest.setText("Add a second agent to use as the Evaluator.")
            return
        text = f"Suggested Evaluator: {pick.get('name')} (a different model grades more fairly)."
        if worker and chosen and str(chosen.get("model") or "") == str(worker.get("model") or ""):
            text += " The Evaluator you picked runs the same model as the Worker."
        self.train_suggest.setText(text)

    def _show_train_workspace(self) -> None:
        """Empty means the new chat's own folder under workspaces, same as Reset on the room bar."""
        raw = str(getattr(self, "_train_workspace_path", "") or "").strip()
        self.train_workspace.set_path(raw or "workspaces/rooms/(new chat)")

    def _browse_train_workspace(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        picked = QFileDialog.getExistingDirectory(self, "Workspace", str(self._train_workspace_path or ""))
        if not picked:
            return
        self._train_workspace_path = picked
        self._show_train_workspace()

    def _reset_train_workspace(self) -> None:
        self._train_workspace_path = ""
        self._show_train_workspace()

    def _start_training(self) -> None:
        """Only this button, pressed in the desktop app, starts a training run."""
        goal = self.train_goal.toPlainText().strip()
        worker = str(self.train_worker.currentData() or "")
        evaluator = str(self.train_evaluator.currentData() or "")
        if not goal:
            self.train_status.setText("Say what you want to train.")
            return
        if not worker or not evaluator or worker == evaluator:
            self.train_status.setText("Pick two different agents: one to train and one to evaluate.")
            return
        starter = getattr(self._window, "start_training", None)
        if not callable(starter):
            return
        self.training_start.setEnabled(False)
        self.train_status.setText("Starting\u2026")

        def done(row, error):
            self.training_start.setEnabled(True)
            if error or not isinstance(row, dict):
                self.train_status.setText(error or "Could not start.")
                return
            self.train_goal.clear()
            self.train_status.setText(f"Started \u201c{row.get('name') or 'Training'}\u201d. Open it from the list below.")
            self.refresh_training()

        starter(worker, evaluator, goal, max_rounds=int(self.train_rounds.value()),
                dataset=self.train_dataset.currentText().strip(),
                workspace=str(getattr(self, "_train_workspace_path", "") or ""), done=done)

    def _open_chat(self, room_id: str) -> None:
        opener = getattr(self._window, "open_room", None)
        if callable(opener):
            opener(room_id)

    def refresh_datasets(self) -> None:
        """Fill the fine-tune and holdout pickers from lab/datasets. Reads file names and line counts only."""
        try:
            from waerhouse.lab.datasets import list_datasets

            rows = list_datasets()
        except Exception:
            rows = []
        train_pick = getattr(self, "train_pick", None)
        if train_pick is not None:
            train_pick.clear()
            train_pick.addItem("Pick a dataset\u2026", "")
            for row in rows:
                if row["kind"] == "holdout":
                    continue
                label = f"{row['name']} ({row['rows']} rows)"
                if row["kind"] == "rejected":
                    label += " \u2014 rejected, for preference data"
                train_pick.addItem(label, row["path"])
        holdout = getattr(self, "eval_holdout", None)
        if holdout is not None:
            holdout.clear()
            holdout.addItem("Pick a holdout set\u2026", "")
            for row in rows:
                if row["kind"] == "holdout":
                    holdout.addItem(f"{row['name']} ({row['rows']} prompts)", row["path"])
        counts = getattr(self, "eval_chat_counts", None)
        if counts is not None:
            by_kind = {"sft": 0, "rejected": 0, "holdout": 0}
            for row in rows:
                by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + int(row["rows"])
            counts.setText(f"All datasets: training rows {by_kind['sft']} \u00b7 holdout {by_kind['holdout']} "
                           f"\u00b7 rejected {by_kind['rejected']}")

    def _train_picked(self, _index: int) -> None:
        path = str(self.train_pick.currentData() or "")
        if path:
            self.train_data.setText(path)

    def _holdout_picked(self, _index: int) -> None:
        path = str(self.eval_holdout.currentData() or "")
        if path:
            self.eval_file.setText(path)

    def _eval_results_card(self) -> QFrame:
        frame, layout = self._card("Eval results")
        frame.setObjectName("evalResults")
        self.eval_pick = QComboBox()
        self.eval_pick.setObjectName("evalPick")
        self.eval_pick.currentIndexChanged.connect(lambda _index: self._show_eval())
        self.eval_scores = QLabel("")
        self.eval_scores.setObjectName("evalScores")
        self.eval_scores.setTextFormat(Qt.TextFormat.PlainText)
        self.eval_scores.setWordWrap(True)
        self.eval_scores.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.eval_rows = QWidget()
        self.eval_rows.setObjectName("evalRows")
        self.eval_rows_layout = QVBoxLayout(self.eval_rows)
        self.eval_rows_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.eval_rows)
        scroll.setObjectName("evalRowsScroll")
        scroll.setMinimumHeight(140)
        scroll.setMaximumHeight(240)
        layout.addWidget(self.eval_pick)
        layout.addWidget(self.eval_scores)
        layout.addWidget(scroll)
        self._reload_eval_results()
        return frame

    def _jobs_card(self) -> QFrame:
        frame, layout = self._card("Jobs")
        self.job_list = QListWidget()
        self.job_list.setObjectName("jobList")
        self.job_list.setMinimumHeight(120)
        self.job_list.setMaximumHeight(200)
        self.job_log = QLabel("")
        self.job_log.setWordWrap(True)
        self.job_log.setMinimumHeight(36)
        self.job_list.currentRowChanged.connect(lambda _row: self._show_tail())
        row = QHBoxLayout()
        refresh = QPushButton("Refresh")
        refresh.setObjectName("jobRefresh")
        refresh.setAutoDefault(False)
        refresh.clicked.connect(self.refresh_jobs)
        self.job_cancel = QPushButton("Cancel")
        self.job_cancel.setObjectName("jobCancel")
        self.job_cancel.setAutoDefault(False)
        self.job_cancel.clicked.connect(self._cancel_selected)
        self.job_resume = QPushButton("Resume")
        self.job_resume.setObjectName("jobResume")
        self.job_resume.setAutoDefault(False)
        self.job_resume.clicked.connect(self._resume_selected)
        row.addWidget(refresh)
        row.addWidget(self.job_cancel)
        row.addWidget(self.job_resume)
        row.addStretch(1)
        layout.addWidget(self.job_list)
        layout.addWidget(self.job_log)
        layout.addLayout(row)
        return frame

    def _show(self, text: str) -> None:
        self.hint.setText(str(text or "").strip())

    def _show_backend(self, choice: str) -> None:
        choice = str(choice or "auto")
        if choice == "vulkan":
            text = "Vulkan llama-finetune-lora will run. It is the experimental fallback. " + _NOT_OFFERED
        elif choice == "wsl":
            text = "WSL2 with Linux ROCm and PEFT will run if the preflight passes. " + _NOT_OFFERED
        else:
            text = "Auto uses WSL2 with Linux ROCm and PEFT when the preflight passes. Otherwise Vulkan. " + _NOT_OFFERED
        exe = ""
        try:
            from waerhouse.store import Store

            exe = str(Store().settings().get("lab_finetune_exe") or "").strip()
        except Exception:
            exe = ""
        if exe:
            text += " Trainer: " + Path(exe).name + "."
        self.backend_label.setText(text)

    def _apply_reasons(self) -> None:
        from waerhouse.lab.deps import extras_disk_note, missing_packages
        from waerhouse.lab.jobs import lab_busy

        busy = lab_busy()
        missing = missing_packages()
        reasons = []
        if busy:
            reasons.append("A Lab job is already running.")
        if "mergekit" in missing:
            reasons.append("Install Lab extras first.")
        if not self.train_data.text().strip():
            reasons.append("Pick a verified JSONL dataset before fine-tune.")
        self.install_extras.setToolTip(extras_disk_note())
        self.merge_start.setEnabled(not busy and "mergekit" not in missing)
        self.merge_start.setToolTip("Install Lab extras first." if "mergekit" in missing else "")
        self.quant_start.setEnabled(not busy)
        self.quant_start.setToolTip("A Lab job is already running." if busy else "")
        self.train_start.setEnabled(not busy and bool(self.train_data.text().strip()))
        if not self.train_data.text().strip():
            self.train_start.setToolTip("Pick a verified JSONL dataset.")
        elif busy:
            self.train_start.setToolTip("A Lab job is already running.")
        else:
            self.train_start.setToolTip("")
        self.eval_start.setEnabled(not busy)
        self.eval_start.setToolTip("A Lab job is already running." if busy else "")
        busy_tip = "A Lab job is already running." if busy else ""
        self.adapter_export.setEnabled(not busy)
        self.adapter_merge.setEnabled(not busy)
        self.adapter_export.setToolTip(busy_tip)
        self.adapter_merge.setToolTip(busy_tip)
        if reasons:
            self.hint.setText(reasons[0])

    def _preview_yaml(self) -> None:
        from waerhouse.lab.merge import LabError, build_yaml

        folders = [self.merge_a.text().strip(), self.merge_b.text().strip()]
        folders = [item for item in folders if item]
        if len(folders) < 2:
            return
        try:
            text = build_yaml(self.merge_preset.currentText(), folders, t=self.merge_t.value() / 100.0)
        except LabError as exc:
            self._show(str(exc))
            return
        self.merge_yaml.setPlainText(text)

    def _fill_adapters(self) -> None:
        from waerhouse.lab.adapters import list_trained

        current = self.adapter_pick.currentText().strip()
        self.adapter_pick.blockSignals(True)
        self.adapter_pick.clear()
        for row in list_trained():
            self.adapter_pick.addItem(str(row.get("path") or ""))
        if current:
            self.adapter_pick.setCurrentText(current)
        self.adapter_pick.blockSignals(False)

    def _adapter_path(self) -> str:
        return self.adapter_pick.currentText().strip()

    def _browse_adapter(self) -> None:
        from waerhouse.paths import data_dir

        start = str(data_dir() / "lab" / "adapters")
        path, _selected = QFileDialog.getOpenFileName(self, "Adapter", start, "GGUF (*.gguf);;All files (*)")
        if path:
            self.adapter_pick.setCurrentText(path)

    def _add_adapter_row(self) -> None:
        path = self._adapter_path()
        if not path:
            self._show("Pick an adapter first.")
            return
        row = self.stack.rowCount()
        self.stack.insertRow(row)
        self.stack.setItem(row, 0, QTableWidgetItem(path))
        self.stack.setItem(row, 1, QTableWidgetItem("1"))

    def _remove_adapter_row(self) -> None:
        row = self.stack.currentRow()
        if row >= 0:
            self.stack.removeRow(row)

    def _stack_pairs(self) -> list[tuple[str, str]]:
        pairs = []
        for row in range(self.stack.rowCount()):
            path_item = self.stack.item(row, 0)
            scale_item = self.stack.item(row, 1)
            path = path_item.text().strip() if path_item is not None else ""
            scale = scale_item.text().strip() if scale_item is not None else "1"
            if path:
                pairs.append((path, scale or "1"))
        return pairs

    def _export_adapter(self) -> None:
        path = self._adapter_path()
        base = self.adapter_base.text().strip()
        name = self.adapter_name.text().strip()
        quant = self.adapter_quant.currentText().strip()
        from waerhouse.lab.adapters import _export_outtype
        from waerhouse.lab.jobs import LabError, rough_estimates
        from waerhouse.paths import data_dir

        try:
            _export_outtype(quant)
        except LabError as exc:
            self._show(str(exc))
            return
        estimates = rough_estimates("adapter")
        dest = data_dir() / "lab" / "adapters"
        lines = [Path(path).name, Path(base).name, name]
        if not _confirm_job("adapter", lines, estimates, dest):
            self._show("Adapter export was not confirmed.")
            return

        def work():
            from waerhouse.lab.adapters import start_export

            return start_export(path, base, name, quant=quant)

        self._bg(work, lambda job: self._started(job))

    def _merge_adapter(self) -> None:
        pairs = self._stack_pairs()
        if not pairs and self._adapter_path():
            pairs = [(self._adapter_path(), "1")]
        base = self.adapter_base.text().strip()
        name = self.adapter_name.text().strip()
        quant = self.adapter_quant.currentText().strip()
        from waerhouse.lab.jobs import rough_estimates
        from waerhouse.localgen.models import models_dir

        estimates = rough_estimates("adapter", quant=quant)
        dest = models_dir() / "gguf"
        lines = [Path(base).name, name] + [f"{Path(path).name} x {scale}" for path, scale in pairs]
        if not _confirm_job("adapter", lines, estimates, dest):
            self._show("Adapter merge was not confirmed.")
            return

        def work():
            from waerhouse.lab.adapters import start_merge_adapters

            return start_merge_adapters(base, pairs, name, quant=quant)

        self._bg(work, lambda job: self._started(job))

    def _bg(self, fn, done) -> None:
        window = self._window
        if window is not None and hasattr(window, "_run"):
            window._run(fn, done, failed=lambda message: self._show(message))
            return
        from waerhouse.ui.workers import CallThread

        thread = CallThread(fn)
        thread.done.connect(done)
        thread.failed.connect(lambda message: self._show(message))
        thread.start()

    def _download_vulkan(self) -> None:
        from waerhouse.lab.train import vulkan_card

        answer = QMessageBox.question(
            self,
            "Download Vulkan trainer",
            vulkan_card().replace("\n", "<br>"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._show("The Vulkan download was not confirmed. Nothing was downloaded.")
            return

        def work():
            from waerhouse.lab.train import download_vulkan
            from waerhouse.paths import data_dir

            return str(download_vulkan(data_dir() / "lab" / "tools", confirmed=True))

        def done(path):
            self._show(f"Saved {Path(path).name}.")
            self._show_backend(self.train_backend.currentText())

        self._bg(work, done)

    def _install_extras(self) -> None:
        from waerhouse.lab.deps import extras_disk_note

        self._show(extras_disk_note())

        def work():
            from waerhouse.lab.deps import install_windows

            return install_windows()

        def done(payload):
            ok, notice = payload
            self._show(notice)
            if ok:
                self._apply_reasons()

        self._bg(work, done)

    def _save_distro(self) -> bool:
        """Write the box through the distro check. A rejected name is not saved."""
        from waerhouse.runtime.config import _lab_distro
        from waerhouse.store import Store

        raw = self.distro.text()
        clean = _lab_distro(raw)
        store = Store()
        current = str(store.settings().get("lab_wsl_distro") or "")
        if clean != raw.strip():
            self.distro.setText(current)
            self.distro_note.setText("That distro name was not saved.")
            return False
        if clean != current:
            store.save_settings({"lab_wsl_distro": clean})
        if self.distro.text() != clean:
            self.distro.setText(clean)
        self.distro_note.setText("")
        return True

    def _saved_distro(self) -> str:
        from waerhouse.store import Store

        return str(Store().settings().get("lab_wsl_distro") or "")

    def _install_wsl(self) -> None:
        """The button is the confirm. Pip runs in the distro, never in the Windows venv."""
        if not self._save_distro():
            return
        distro = self._saved_distro()
        if not distro:
            self._show("Type the WSL distro name first. This installs torch and peft in that distro only.")
            return
        self._show(f"Installing torch and peft in {distro}. The Windows app is not changed.")

        def work():
            from waerhouse.lab.deps import install_wsl

            return install_wsl(distro)

        self._bg(work, lambda payload: self._show(payload[1]))

    def _start_merge(self) -> None:
        folders = [self.merge_a.text().strip(), self.merge_b.text().strip()]
        preset = self.merge_preset.currentText()
        yaml_text = self.merge_yaml.toPlainText()
        gpu = self.merge_gpu.isChecked()
        t = self.merge_t.value() / 100.0
        from waerhouse.lab.jobs import rough_estimates
        from waerhouse.paths import data_dir

        estimates = rough_estimates("merge")
        lines = [Path(item).name for item in folders if item]
        lines.append(preset)
        if gpu:
            lines.append("GPU merge")
        if not _confirm_job("merge", lines, estimates, data_dir() / "lab"):
            self._show("Merge was not confirmed.")
            return

        def work():
            from waerhouse.lab.merge import start_merge

            return start_merge(folders, preset, yaml_text or None, gpu=gpu, t=t)

        self._bg(work, lambda job: self._started(job))

    def _start_quantize(self) -> None:
        source = self.quant_source.text().strip()
        kind = self.quant_kind.currentText()
        name = self.quant_name.text().strip()
        from waerhouse.lab.jobs import rough_estimates
        from waerhouse.localgen.models import models_dir

        estimates = rough_estimates("quantize", quant=kind)
        if not _confirm_job("quantize", [Path(source).name, kind, name], estimates, models_dir() / "gguf"):
            self._show("Quantize was not confirmed.")
            return

        def work():
            from waerhouse.lab.quantize import start_quantize

            return start_quantize(source, kind, name)

        self._bg(work, lambda job: self._started(job))

    def _preview_train(self) -> None:
        if not self._save_distro():
            return
        base = self.train_base.text().strip()
        dataset = self.train_data.text().strip()
        preference = self.train_backend.currentText()

        def work():
            from waerhouse.lab.jobs import rough_estimates
            from waerhouse.lab.train import choose_backend, find_finetune, validate_dataset
            from waerhouse.lab.wsl import preflight
            from waerhouse.store import Store

            rows = validate_dataset(dataset)
            cfg = Store().settings()
            checked = preflight(str(cfg.get("lab_wsl_distro") or ""))
            exe = find_finetune(cfg)
            decision = choose_backend(
                preference,
                wsl_ok=bool(checked.get("ok")),
                wsl_reason=str(checked.get("reason") or ""),
                vulkan_exe=exe,
                distro=str(checked.get("distro") or ""),
            )
            decision["rows"] = rows
            decision["estimates"] = rough_estimates("train")
            decision["base"] = base
            return decision

        def done(decision):
            if not decision.get("ok"):
                self.backend_label.setText(str(decision.get("reason") or "Fine-tune cannot start."))
                self.train_start.setEnabled(False)
                self.train_start.setToolTip(str(decision.get("reason") or ""))
                return
            reason = str(decision.get("reason") or "")
            note = str((decision.get("estimates") or {}).get("note") or "")
            self.backend_label.setText(reason + " " + note)
            from waerhouse.paths import data_dir

            disk = _disk_line(data_dir() / "lab", decision.get("estimates") or {})
            body = "<br><br>".join(html.escape(part) for part in (reason, note) if part) + "<br><br>" + disk
            answer = QMessageBox.question(
                self,
                "Start fine-tune",
                body,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._show("Fine-tune was not confirmed.")
                return
            self._bg(lambda: self._run_train(base, dataset, preference), lambda job: self._started(job))

        self._bg(work, done)

    def _run_train(self, base: str, dataset: str, preference: str) -> dict:
        from waerhouse.lab.train import start_train

        return start_train(base, dataset, preference=preference)

    def _fill_model_combos(self) -> None:
        from waerhouse.lab.eval import local_model_names

        names = local_model_names()
        for box in (self.eval_a, self.eval_b):
            current = box.currentText().strip()
            box.blockSignals(True)
            box.clear()
            box.addItems(names)
            if current:
                box.setCurrentText(current)
            box.blockSignals(False)

    def _browse_prompts(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(self, "Prompt file", "", "Text (*.txt *.jsonl);;All files (*)")
        if path:
            self.eval_file.setText(path)

    def _start_eval(self) -> None:
        name_a = self.eval_a.currentText().strip()
        name_b = self.eval_b.currentText().strip()
        path = self.eval_file.text().strip()
        from waerhouse.lab.eval import LabError, resolve_alias

        try:
            resolve_alias(name_a)
            resolve_alias(name_b)
        except LabError as exc:
            self._show(str(exc))
            return
        self.eval_start.setEnabled(False)
        self._show("Checking the local runtime...")

        def checked(blocked):
            self._apply_reasons()
            if blocked:
                self._show(str(blocked))
                return
            self._confirm_and_start_eval(name_a, name_b, path)

        def failed(message):
            self._apply_reasons()
            self._show(message)

        window = self._window
        if window is not None and hasattr(window, "_run"):
            window._run(_runtime_block_reason, checked, failed=failed)
            return
        from waerhouse.ui.workers import CallThread

        thread = CallThread(_runtime_block_reason)
        thread.done.connect(checked)
        thread.failed.connect(failed)
        self._eval_check = thread
        thread.start()

    def _confirm_and_start_eval(self, name_a: str, name_b: str, path: str) -> None:
        from waerhouse.lab.jobs import rough_estimates
        from waerhouse.paths import data_dir

        estimates = rough_estimates("eval")
        lines = [name_a, name_b, Path(path).name, "One model at a time. Lab does not start llama-server."]
        if not _confirm_job("eval", lines, estimates, data_dir() / "lab" / "evals"):
            self._show("Eval was not confirmed.")
            return

        def work():
            from waerhouse.lab.eval import start_eval

            return start_eval(name_a, name_b, path)

        self._bg(work, lambda job: self._started(job))

    def _selected_eval_id(self) -> str:
        index = self.eval_pick.currentIndex()
        if index < 0:
            return ""
        return str(self.eval_pick.itemData(index) or "")

    def _reload_eval_results(self) -> None:
        from waerhouse.lab.eval import list_evals

        current = self._selected_eval_id()
        self.eval_pick.blockSignals(True)
        self.eval_pick.clear()
        for row in list_evals():
            label = f"{row.get('id') or ''}  {row.get('alias_a') or ''} vs {row.get('alias_b') or ''}".strip()
            self.eval_pick.addItem(label, row.get("id") or "")
        if current:
            for index in range(self.eval_pick.count()):
                if str(self.eval_pick.itemData(index) or "") == current:
                    self.eval_pick.setCurrentIndex(index)
                    break
        self.eval_pick.blockSignals(False)
        self._show_eval()

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _reply_box(self, title: str, text: str) -> QWidget:
        host = QWidget()
        column = QVBoxLayout(host)
        column.setContentsMargins(0, 0, 0, 0)
        heading = QLabel(title)
        heading.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(heading)
        box = QPlainTextEdit(text)
        box.setReadOnly(True)
        box.setMaximumHeight(120)
        column.addWidget(box)
        return host

    def _score_text(self, data: dict, totals: dict) -> str:
        return (
            f"{data.get('alias_a') or 'A'} wins {totals.get('wins_a')} "
            f"({float(totals.get('win_rate_a') or 0):.0%}). "
            f"{data.get('alias_b') or 'B'} wins {totals.get('wins_b')} "
            f"({float(totals.get('win_rate_b') or 0):.0%}). "
            f"Ties {totals.get('ties')}. Voted {totals.get('n')}."
        )

    def _show_eval(self) -> None:
        self._clear_layout(self.eval_rows_layout)
        eval_id = self._selected_eval_id()
        if not eval_id:
            self.eval_scores.setText("")
            return
        from waerhouse.lab.eval import LabError, load_eval, score

        try:
            data = load_eval(eval_id)
        except LabError as exc:
            self.eval_scores.setText(str(exc))
            return
        rows = list(data.get("rows") or [])
        self.eval_scores.setText(self._score_text(data, score(rows)))
        for index, row in enumerate(rows):
            self.eval_rows_layout.addWidget(self._eval_row(index, row))

    def _eval_row(self, index: int, row: dict) -> QWidget:
        host = QWidget()
        layout = QVBoxLayout(host)
        prompt = QLabel(str(row.get("prompt") or ""))
        prompt.setTextFormat(Qt.TextFormat.PlainText)
        prompt.setWordWrap(True)
        prompt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(prompt)
        replies = QHBoxLayout()
        replies.addWidget(self._reply_box("A", str(row.get("reply_a") or "")))
        replies.addWidget(self._reply_box("B", str(row.get("reply_b") or "")))
        layout.addLayout(replies)
        buttons = QHBoxLayout()
        for label, choice in (("A", "a"), ("B", "b"), ("Tie", "tie"), ("Skip", "skip")):
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _checked=False, slot=index, vote=choice: self._vote_eval(slot, vote))
            buttons.addWidget(button)
        if str(row.get("vote") or ""):
            voted = QLabel(f"Vote: {row.get('vote')}")
            voted.setTextFormat(Qt.TextFormat.PlainText)
            buttons.addWidget(voted)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        return host

    def _vote_eval(self, index: int, choice: str) -> None:
        eval_id = self._selected_eval_id()
        if not eval_id:
            return

        def work():
            from waerhouse.lab.eval import apply_vote

            apply_vote(eval_id, index, choice)
            return ""

        self._bg(work, lambda _ignored: self._show_eval())

    def _started(self, job: dict) -> None:
        self._show(f"Started {job.get('kind') or 'job'} {job.get('id') or ''}.")
        self.refresh_jobs()
        self._fill_adapters()
        self._fill_model_combos()
        self._reload_eval_results()
        page = getattr(self._window, "runtime_page", None)
        reload = getattr(page, "reload", None)
        if callable(reload):
            reload()

    def refresh_jobs(self) -> None:
        from waerhouse.lab.jobs import list_jobs, public_job

        selected = self._selected_id()
        self.job_list.clear()
        for job in list_jobs():
            row = public_job(job)
            percent = int(float(row.get("progress") or 0) * 100)
            loss = row.get("loss")
            extra = f" loss {loss}" if isinstance(loss, (int, float)) else ""
            label = f"{row.get('kind')} {row.get('status')} {percent}%{extra} {row.get('error') or ''}".strip()
            self.job_list.addItem(label)
            self.job_list.item(self.job_list.count() - 1).setData(Qt.ItemDataRole.UserRole, row.get("id"))
            if row.get("id") == selected:
                self.job_list.setCurrentRow(self.job_list.count() - 1)
        self._show_tail()
        self._apply_reasons()
        self._sync_job_timer()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self.refresh_datasets()
        self.refresh_training()
        if self._job_active():
            self.refresh_jobs()
            self._reload_eval_results()
        self._sync_job_timer()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._job_timer.stop()
        super().hideEvent(event)

    def _job_active(self) -> bool:
        from waerhouse.lab.jobs import lab_busy, list_jobs

        if lab_busy():
            return True
        for job in list_jobs():
            if str(job.get("status") or "") in {"queued", "running"}:
                return True
        return False

    def _sync_job_timer(self) -> None:
        if self.isVisible() and self._job_active():
            if not self._job_timer.isActive():
                self._job_timer.start()
            return
        self._job_timer.stop()

    def _on_job_timer(self) -> None:
        if not self.isVisible():
            self._job_timer.stop()
            return
        self.refresh_jobs()
        self._reload_eval_results()
        if not self._job_active():
            self._job_timer.stop()

    def _selected_id(self) -> str:
        item = self.job_list.currentItem()
        if item is None:
            return ""
        return str(item.data(Qt.ItemDataRole.UserRole) or "")

    def _show_tail(self) -> None:
        from waerhouse.lab.jobs import load_job, public_job, resume_allowed
        from waerhouse.lab.log import tail

        job_id = self._selected_id()
        if not job_id:
            self.job_log.setText("")
            self.job_resume.setEnabled(False)
            return
        job = load_job(job_id) or {}
        view = public_job(job)
        self.job_resume.setEnabled(resume_allowed(job))
        self.job_resume.setToolTip("" if resume_allowed(job) else "Resume needs a checkpoint.")
        self.job_log.setText(tail(job_id, limit=12) or str(view.get("error") or ""))

    def _cancel_selected(self) -> None:
        job_id = self._selected_id()
        if not job_id:
            self._show("Select a job to cancel.")
            return

        def work():
            from waerhouse.lab.jobs import cancel_job

            return cancel_job(job_id)

        self._bg(work, lambda _job: self.refresh_jobs())

    def _resume_selected(self) -> None:
        job_id = self._selected_id()
        if not job_id:
            self._show("Select a job to resume.")
            return
        from waerhouse.lab.jobs import rough_estimates
        from waerhouse.paths import data_dir

        if not _confirm_job(
            "fine-tune resume",
            [f"Resume fine-tune {job_id} from its checkpoint.", _NOT_OFFERED],
            rough_estimates("train"),
            data_dir() / "lab",
        ):
            self._show("Resume was not confirmed.")
            return

        def work():
            from waerhouse.lab.jobs import load_job
            from waerhouse.lab.train import resume_train

            job = load_job(job_id) or {}
            if str(job.get("kind") or "") != "train":
                from waerhouse.lab.jobs import LabError

                raise LabError("Resume is for a fine-tune that still has a checkpoint.")
            return resume_train(job_id)

        self._bg(work, lambda job: self._started(job))
