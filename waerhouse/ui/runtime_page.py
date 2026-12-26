"""Models → Local runtime. Discovery is read-only. Copy never moves or deletes a file."""

from __future__ import annotations

import os
import re
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor

from waerhouse.ui.theme import SUCCESS_TEXT, TEXT_MUTED
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from waerhouse.ui.workers import CallThread

_BACKENDS = (("Auto", "auto"), ("Vulkan", "vulkan"), ("HIP", "hip"))
_FLASH = (("On", "on"), ("Auto", "auto"), ("Off", "off"))
_KV = (("F16", "f16"), ("Q8_0", "q8_0"), ("Q4_0", "q4_0"))
# Ollama-style keep_alive: how long a loaded model stays after its last request
_KEEP_ALIVE = (("Unload right away", 0), ("1 minute", 60), ("5 minutes", 300), ("15 minutes", 900),
               ("30 minutes", 1800), ("1 hour", 3600), ("Keep loaded", -1))


def keep_alive_label(seconds: int) -> str:
    for label, value in _KEEP_ALIVE:
        if value == seconds:
            return label
    if seconds % 60 == 0:
        return f"{seconds // 60} minutes"
    return f"{seconds} seconds"


def list_entries(settings: dict | None) -> list[dict]:
    """Discovered models as plain rows. Tests set WAERHOUSE_NO_STRAY_SCAN so this returns nothing."""
    if os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):
        return []
    from waerhouse.runtime.gguf import discover, estimate_vram_gb, invalidate_ollama_discovery, read_header

    invalidate_ollama_discovery()
    settings = dict(settings or {})
    ctx = int(settings.get("runtime_ctx") or 16384)
    kv = str(settings.get("runtime_kv_type") or "q8_0")
    rows = []
    for entry in discover(settings):
        header = {}
        if entry.path:
            header = read_header(entry.path)
        copied = ""
        if entry.source == "ollama" and getattr(entry, "sha256", ""):
            from waerhouse.runtime.ollama_transfer import find_verified_copy

            found = find_verified_copy(entry)
            copied = str(found) if found is not None else ""
        rows.append({
            "alias": entry.alias,
            "path": entry.path,
            "mmproj": entry.mmproj,
            "size": entry.size,
            "source": entry.source,
            "read_only": entry.read_only,
            "stem": entry.stem,
            "filename": entry.filename,
            "sha256": str(getattr(entry, "sha256", "") or ""),
            "ollama_name": str(getattr(entry, "ollama_name", "") or ""),
            "copied": copied,
            "vram_gb": estimate_vram_gb(header, entry.size, ctx, kv),
        })
    return rows


def match_alias(model: str, entries: list[dict] | None) -> str:
    """The discovered alias an Ollama model name points at, or ''."""
    wanted = str(model or "").strip()
    if not wanted:
        return ""
    low = wanted.lower()
    folded = "ollama-" + re.sub(r"[^a-z0-9._-]+", "-", low.replace(":", "-")).strip("-._")
    for entry in entries or []:
        alias = str((entry or {}).get("alias") or "")
        if not alias:
            continue
        if alias.lower() == low or str(entry.get("stem") or "").lower() == low:
            return alias
        filename = str(entry.get("filename") or "").lower()
        if filename and filename in {low, f"{low}.gguf"}:
            return alias
        if str(entry.get("source") or "") == "ollama" and alias.lower() == folded:
            return alias
    return ""


def folder_aliases(entries: list[dict] | None) -> list[str]:
    """Aliases from local GGUF files only — not read-only Ollama refs."""
    names: list[str] = []
    for item in entries or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("source") or "") == "ollama":
            continue
        alias = str(item.get("alias") or "").strip()
        if alias and alias not in names:
            names.append(alias)
    return names


def _free_name(folder: Path, name: str) -> Path:
    target = folder / name
    if not target.exists():
        return target
    stem = Path(name).stem
    suffix = Path(name).suffix
    number = 2
    while True:
        candidate = folder / f"{stem}-{number}{suffix}"
        if not candidate.exists():
            return candidate
        number += 1


def copy_into_models(src, dest_dir, progress=None) -> Path:
    """Copy one .gguf into the models folder. The source is left where it is."""
    source = Path(src)
    if not source.is_file():
        raise ValueError("That file is not there.")
    if source.suffix.lower() != ".gguf":
        raise ValueError("Only a .gguf file can be copied.")
    folder = Path(dest_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = _free_name(folder, source.name)
    try:
        if source.resolve() == target.resolve():
            raise ValueError("That file is already in the models folder.")
    except OSError:
        pass
    total = source.stat().st_size
    done = 0
    created = False
    try:
        with source.open("rb") as inp, target.open("xb") as out:
            created = True
            while True:
                chunk = inp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
    except Exception:
        if created:
            try:
                target.unlink()
            except OSError:
                pass
        raise
    return target


def _size(n) -> str:
    try:
        value = float(n or 0)
    except (TypeError, ValueError):
        value = 0.0
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024
    return "0 B"


class RuntimePage(QWidget):
    """The local-runtime table and its controls. The Download card is filled in later."""

    copy_progress = Signal(int, int)

    def __init__(self, client, parent=None):
        super().__init__(parent)
        self.client = client
        self.setObjectName("runtimePage")
        self._closing = False
        self._threads: list[CallThread] = []
        self._settings: dict = {}
        self._rows: list[dict] = []
        self.copy_progress.connect(self._show_progress)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        table_card, table_box = _card("Models")
        self.table = QTableWidget(0, 8)
        self.table.setObjectName("runtimeModels")
        self.table.setHorizontalHeaderLabels(["Alias", "Size", "Source", "mmproj", "Est. VRAM", "Status", "Load", ""])
        self._loaded: dict[str, dict] = {}
        self._busy_alias = ""
        from PySide6.QtCore import QTimer
        self._loaded_timer = QTimer(self)
        self._loaded_timer.setInterval(4000)
        self._loaded_timer.timeout.connect(self._refresh_loaded)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setMinimumWidth(0)
        self.table.setMinimumHeight(120)
        self.table.horizontalHeader().setMinimumSectionSize(16)
        self.table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)  # full model names, never cut off
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        table_box.addWidget(self.table)
        row = QHBoxLayout()
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("runtimeRefresh")
        self.refresh_btn.clicked.connect(lambda _checked=False: self.reload())
        self.open_btn = QPushButton("Open models folder")
        self.open_btn.setObjectName("openModelsFolder")
        self.open_btn.clicked.connect(self._open_folder)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.open_btn)
        row.addStretch(1)
        table_box.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setObjectName("copyProgress")
        self.progress.setVisible(False)
        self.progress.setMinimumWidth(0)
        table_box.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setObjectName("runtimeStatus")
        self.status.setWordWrap(True)
        table_box.addWidget(self.status)
        root.addWidget(table_card)

        controls, form = _card_form("Runtime")
        self.backend = _combo("runtimeBackend", _BACKENDS)
        self.flash = _combo("runtimeFlashAttn", _FLASH)
        self.kv = _combo("runtimeKvType", _KV)
        self.ctx = QSpinBox()
        self.ctx.setObjectName("runtimeCtx")
        self.ctx.setRange(2048, 131072)
        self.ctx.setSingleStep(1024)
        self.ctx.setValue(16384)
        self.ctx.setMinimumWidth(0)
        form.addRow("Backend", self.backend)
        form.addRow("Flash attention", self.flash)
        form.addRow("KV cache", self.kv)
        form.addRow("Context", self.ctx)
        self.keep_alive = _combo("runtimeKeepAlive", _KEEP_ALIVE)
        self.keep_alive.setToolTip(
            "Like Ollama: no model is loaded until a chat needs one. After the last request it stays loaded this "
            "long, then the llama-server Waerhouse started is stopped and the GPU is free again.")
        self._set_keep_alive(300)
        form.addRow("Unload when idle", self.keep_alive)
        self._set_combo(self.kv, "q8_0")  # combo order starts at f16; the setting default is q8_0
        self.import_ollama = QCheckBox("Show Ollama models (read-only)")
        self.import_ollama.setObjectName("runtimeImportOllama")
        self.import_ollama.setChecked(True)
        self.import_ollama.toggled.connect(lambda _on: self.reload())
        form.addRow("", self.import_ollama)
        note = QLabel(
            "Ollama's files stay where they are. Copy to Waerhouse writes a new file in the models folder. "
            "Remove from Ollama is only offered after that copy is verified, and only when you confirm."
        )
        note.setObjectName("Muted")
        note.setWordWrap(True)
        form.addRow("", note)
        self.extra = QListWidget()
        self.extra.setObjectName("runtimeExtraDirs")
        self.extra.setMinimumHeight(48)
        self.extra.setMaximumHeight(96)
        form.addRow("Extra folders", self.extra)
        extra_buttons = QHBoxLayout()
        add = QPushButton("Add folder")
        add.setObjectName("runtimeAddDir")
        add.clicked.connect(self._add_dir)
        remove = QPushButton("Remove")
        remove.setObjectName("runtimeRemoveDir")
        remove.clicked.connect(self._remove_dir)
        extra_buttons.addWidget(add)
        extra_buttons.addWidget(remove)
        extra_buttons.addStretch(1)
        form.addRow("", extra_buttons)
        root.addWidget(controls)

        download, download_box = _card("Download")
        download.setObjectName("runtimeDownload")
        hint = QLabel("A model download shows here.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        download_box.addWidget(hint)
        root.addWidget(download)
        self.reload()

    def fields(self) -> dict:
        dirs = []
        for index in range(self.extra.count()):
            text = self.extra.item(index).text().strip()
            if text and text not in dirs:
                dirs.append(text)
        return {
            "runtime_backend": str(self.backend.currentData() or "auto"),
            "runtime_flash_attn": str(self.flash.currentData() or "on"),
            "runtime_kv_type": str(self.kv.currentData() or "q8_0"),
            "runtime_ctx": int(self.ctx.value()),
            "llamacpp_keep_alive_s": int(self.keep_alive.currentData() if self.keep_alive.currentData() is not None
                                         else 300),
            "runtime_extra_dirs": dirs,
            "runtime_import_ollama": bool(self.import_ollama.isChecked()),
        }

    def add_dir(self, path: str) -> None:
        text = str(path or "").strip()
        if not text:
            return
        have = [self.extra.item(i).text() for i in range(self.extra.count())]
        if text not in have:
            self.extra.addItem(text)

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

    def reload(self) -> None:
        snapshot = self.fields()

        def work():
            settings = {}
            getter = getattr(self.client, "get_settings", None)
            if callable(getter):
                try:
                    settings = dict(getter() or {})
                except Exception:
                    settings = {}
            settings.update(snapshot)
            return {"settings": settings, "rows": list_entries(settings)}

        self._run(work, self._apply)

    def _apply(self, payload: dict) -> None:
        if not self._alive():
            return
        payload = payload or {}
        if payload.get("_error") and "rows" not in payload:
            self.status.setText(str(payload.get("_error") or ""))
            return
        settings = dict(payload.get("settings") or {})
        self._settings = settings
        self._set_combo(self.backend, settings.get("runtime_backend") or "auto")
        self._set_combo(self.flash, settings.get("runtime_flash_attn") or "on")
        self._set_combo(self.kv, settings.get("runtime_kv_type") or "q8_0")
        try:
            ctx = int(settings.get("runtime_ctx") or 16384)
        except (TypeError, ValueError):
            ctx = 16384
        self.ctx.setValue(max(2048, min(131072, ctx)))
        try:
            keep = int(settings.get("llamacpp_keep_alive_s") if settings.get("llamacpp_keep_alive_s") is not None
                       else 300)
        except (TypeError, ValueError):
            keep = 300
        self._set_keep_alive(keep)
        self.import_ollama.blockSignals(True)
        self.import_ollama.setChecked(settings.get("runtime_import_ollama", True) is not False)
        self.import_ollama.blockSignals(False)
        self.extra.clear()
        for item in settings.get("runtime_extra_dirs") or []:
            text = str(item or "").strip()
            if text:
                self.extra.addItem(text)
        self._fill(payload.get("rows") or [])

    def _set_keep_alive(self, seconds: int) -> None:
        seconds = -1 if int(seconds) < 0 else int(seconds)
        index = self.keep_alive.findData(seconds)
        if index < 0:  # a value saved elsewhere (settings file, Hero): shown as its own entry
            self.keep_alive.addItem(keep_alive_label(seconds), seconds)
            index = self.keep_alive.count() - 1
        self.keep_alive.setCurrentIndex(index)

    def _set_combo(self, box: QComboBox, value: str) -> None:
        index = box.findData(str(value or ""))
        if index >= 0:
            box.setCurrentIndex(index)

    def _fill(self, rows) -> None:
        self._rows = [dict(row) for row in rows or [] if isinstance(row, dict)]
        self.table.setRowCount(len(self._rows))
        for index, row in enumerate(self._rows):
            mmproj = "yes" if str(row.get("mmproj") or "").strip() else ""
            vram = row.get("vram_gb")
            try:
                vram_text = "" if vram in (None, "") else f"{float(vram):.1f} GB"
            except (TypeError, ValueError):
                vram_text = ""
            values = [
                str(row.get("alias") or ""),
                _size(row.get("size")),
                str(row.get("source") or ""),
                mmproj,
                vram_text,
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(index, column, item)
            alias = str(row.get("alias") or "")
            item = self.table.item(index, 0)
            if item is not None:
                item.setToolTip(alias)
            self.table.setItem(index, 5, QTableWidgetItem(""))
            self.table.setCellWidget(index, 6, self._load_cell(index, row))
            if str(row.get("source") or "") == "ollama" or row.get("read_only"):
                self.table.setCellWidget(index, 7, self._row_actions(index, row))
            else:
                self.table.removeCellWidget(index, 7)
        self._refresh_loaded()
        rows_height = self.table.horizontalHeader().sizeHint().height() + 4
        for r in range(self.table.rowCount()):
            rows_height += max(self.table.rowHeight(r), 34)
        self.table.setMinimumHeight(max(120, rows_height))

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._loaded_timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._loaded_timer.stop()
        super().hideEvent(event)

    @staticmethod
    def _loaded_now() -> dict[str, dict]:
        """Alias (lower case) -> llama-server status row, for models this app has loaded."""
        found: dict[str, dict] = {}
        try:
            from waerhouse.providers import llamacpp_server as ls

            for row in ls.get_manager().status() or []:
                if isinstance(row, dict) and row.get("loaded") and row.get("model"):
                    found[str(row["model"]).lower()] = dict(row)
        except Exception:
            pass
        return found

    def _refresh_loaded(self) -> None:
        if not self._alive():
            return
        self._loaded = self._loaded_now()
        for index, row in enumerate(self._rows):
            if index >= self.table.rowCount():
                break
            alias = str(row.get("alias") or "")
            status = self._loaded.get(alias.lower())
            cell = self.table.item(index, 5)
            if cell is not None:
                if self._busy_alias and self._busy_alias == alias:
                    cell.setText("Working\u2026")
                elif status:
                    port = str(status.get("port") or "")
                    cell.setText(f"\u25cf Loaded{(' :' + port) if port else ''}")
                    cell.setForeground(QColor(SUCCESS_TEXT))
                else:
                    cell.setText("On disk")
                    cell.setForeground(QColor(TEXT_MUTED))
            button = self.table.findChild(QPushButton, f"loadModel_{index}")
            if button is not None:
                button.setText("Unload" if status else "Load")
                button.setEnabled(not self._busy_alias)

    def _load_cell(self, index: int, row: dict) -> QWidget:
        box = QWidget()
        layout = QHBoxLayout(box)
        layout.setContentsMargins(4, 2, 4, 2)
        button = QPushButton("Load")
        button.setObjectName(f"loadModel_{index}")
        alias = str(row.get("alias") or "")
        button.setToolTip(f"Load {alias} into llama-server, or unload it if it is loaded.")
        button.clicked.connect(lambda _checked=False, row_index=index: self._toggle_load(row_index))
        layout.addWidget(button)
        return box

    def _toggle_load(self, index: int) -> None:
        if index < 0 or index >= len(self._rows) or self._busy_alias:
            return
        row = self._rows[index]
        alias = str(row.get("alias") or "")
        if not alias:
            return
        unload = alias.lower() in self._loaded
        self._busy_alias = alias
        self.status.setText(f"{'Unloading' if unload else 'Loading'} {alias}\u2026")
        self._refresh_loaded()

        def work():
            if unload:
                from waerhouse.providers import llamacpp_server as ls

                stopped = 0
                for srv in ls.get_manager().running():
                    if srv.serves(alias):
                        stopped += 1 if srv.stop("unloaded from the Models tab") else 0
                return {"alias": alias, "unload": True, "stopped": stopped}
            from waerhouse.providers.llamacpp import LlamaCppProvider

            profile = {}
            lister = getattr(self.client, "list_providers", None)
            if callable(lister):
                try:
                    for item in lister() or []:
                        if isinstance(item, dict) and item.get("kind") == "llamacpp":
                            profile = item
                            break
                except Exception:
                    profile = {}
            import requests

            provider = LlamaCppProvider(
                requests.Session(), base_url=str(profile.get("base_url") or "") or None,
                models_dir=str(profile.get("models_dir") or ""),
                launch_dir=str(profile.get("launch_dir") or ""),
                provider_id=str(profile.get("id") or "llamacpp"),
                server_path=str(profile.get("server_path") or ""),
            )
            srv = provider._ensure_server(alias)
            return {"alias": alias, "unload": False, "started": srv is not None}

        def done(payload):
            self._busy_alias = ""
            payload = payload or {}
            if payload.get("_error"):
                self.status.setText(str(payload.get("_error")))
            elif payload.get("unload"):
                self.status.setText(f"Unloaded {alias}." if payload.get("stopped") else f"{alias} was not loaded.")
            elif payload.get("started"):
                self.status.setText(f"Loaded {alias}.")
            else:
                self.status.setText(f"{alias} could not be loaded here (an outside llama-server may own the port).")
            self._refresh_loaded()

        self._run(work, done)

    def _row_actions(self, index: int, row: dict) -> QWidget:
        box = QWidget()
        box.setObjectName(f"ollamaActions_{index}")
        layout = QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        copy_btn = QPushButton("Copy to Waerhouse")
        copy_btn.setObjectName(f"copyModel_{index}")
        copy_btn.clicked.connect(lambda _checked=False, row_index=index: self._copy(row_index))
        layout.addWidget(copy_btn)
        remove_btn = QPushButton("Remove from Ollama")
        remove_btn.setObjectName(f"removeOllama_{index}")
        remove_btn.setEnabled(bool(row.get("copied")))
        remove_btn.clicked.connect(lambda _checked=False, row_index=index: self._remove_ollama(row_index))
        layout.addWidget(remove_btn)
        layout.addStretch(1)
        return box

    def _copy(self, index: int) -> None:
        if index < 0 or index >= len(self._rows):
            return
        row = dict(self._rows[index])
        self.status.setText("Copying…")
        self.progress.setVisible(True)
        self.progress.setValue(0)

        def work():
            from waerhouse.localgen.models import models_dir
            from waerhouse.runtime.ollama_transfer import TransferError, copy_ollama_blob, repoint_agents

            name = str(row.get("ollama_name") or row.get("alias") or "")
            alias = str(row.get("alias") or "")
            try:
                dest = copy_ollama_blob(row, Path(models_dir()) / "gguf", self._emit_progress)
            except TransferError as exc:
                return {"_error": str(exc)}
            try:
                changed = repoint_agents(self.client, name, alias)
            except TransferError as exc:
                return {"copied": str(dest), "repoint_error": str(exc), "agents": []}
            return {"copied": str(dest), "agents": list(changed or [])}

        def done(payload):
            if not self._alive():
                return
            payload = payload if isinstance(payload, dict) else {}
            if payload.get("_error"):
                self.status.setText(str(payload["_error"]))
                self.progress.setVisible(False)
                self.reload()
                return
            agents = list(payload.get("agents") or [])
            if payload.get("repoint_error"):
                self.status.setText(
                    "Copied, but agents could not be pointed at it: " + str(payload["repoint_error"])
                )
            elif agents:
                n = len(agents)
                who = "1 agent" if n == 1 else f"{n} agents"
                self.status.setText(f"Copied. Pointed {who} at the local copy.")
            else:
                self.status.setText("Copied.")
            self.progress.setVisible(False)
            self.reload()

        self._run(work, done)

    def _remove_ollama(self, index: int) -> None:
        """Only after a verified copy, and only if the owner confirms. Never runs on its own."""
        from PySide6.QtWidgets import QMessageBox

        from waerhouse.runtime.ollama_transfer import confirm_remove_text

        if index < 0 or index >= len(self._rows):
            return
        row = dict(self._rows[index])
        if not row.get("copied"):
            self.status.setText("Copy the model into the models folder first.")
            return
        name = str(row.get("ollama_name") or row.get("alias") or "")
        alias = str(row.get("alias") or "")
        answer = QMessageBox.question(
            self,
            "Remove from Ollama",
            confirm_remove_text(name, alias),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.status.setText("Removing from Ollama…")

        def work():
            from waerhouse.localgen.models import models_dir
            from waerhouse.runtime.ollama_transfer import (
                TransferError,
                find_verified_copy,
                ollama_rm,
                repoint_agents,
            )

            try:
                from waerhouse.runtime.eventlog import record as log_event

                if find_verified_copy(row, Path(models_dir()) / "gguf") is None:
                    try:
                        log_event("ollama_verify", required=True, outcome="error", model=name)
                    except Exception:
                        pass
                    raise TransferError("The copied file could not be verified. Copy it again first.")
                log_event("ollama_verify", required=False, outcome="ok", model=name)
                changed = repoint_agents(self.client, name, alias)
                ollama_rm(name)
            except TransferError as exc:
                return {"_error": str(exc)}
            return {"removed": name, "agents": changed}

        def done(payload):
            if not self._alive():
                return
            if isinstance(payload, dict) and payload.get("_error"):
                self.status.setText(str(payload["_error"]))
                self.reload()
                return
            self.status.setText("Removed from Ollama.")
            self.reload()

        self._run(work, done)

    def _emit_progress(self, done: int, total: int) -> None:
        self.copy_progress.emit(int(done), int(total))

    def _show_progress(self, done: int, total: int) -> None:
        if not self._alive():
            return
        self.progress.setVisible(True)
        self.progress.setMaximum(max(1, int(total)))
        self.progress.setValue(min(int(done), max(1, int(total))))

    def _open_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from waerhouse.localgen.models import models_dir

        folder = Path(models_dir()) / "gguf"
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.status.setText("The models folder could not be opened.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _add_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Extra models folder")
        if path:
            self.add_dir(path)

    def _remove_dir(self) -> None:
        row = self.extra.currentRow()
        if row >= 0:
            self.extra.takeItem(row)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._closing = True
        for thread in list(self._threads):
            thread.wait(1500)
        super().closeEvent(event)


def _card(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setProperty("card", "true")
    frame.setMinimumWidth(0)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)
    label = QLabel(title.upper())
    label.setObjectName("PanelTitle")
    layout.addWidget(label)
    return frame, layout


def _card_form(title: str) -> tuple[QFrame, QFormLayout]:
    frame, layout = _card(title)
    form = QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setSpacing(6)
    layout.addLayout(form)
    return frame, form


def _combo(object_name: str, items: tuple) -> QComboBox:
    box = QComboBox()
    box.setObjectName(object_name)
    box.setMinimumContentsLength(8)
    box.setMinimumWidth(0)
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    for label, value in items:
        box.addItem(label, value)
    return box
