"""Settings → Cloud: one key slot per built-in cloud provider. Keys are write-only."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QCompleter,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from waerhouse.providers.cloud_slots import SLOT_ORDER, SLOTS, base_for
from waerhouse.ui.workers import CallThread
from waerhouse.ui.model_combo import fill_model_combo, current_model

_PLACEHOLDER = "Leave blank to keep the saved key"


class _Slot:
    def __init__(self, slot_id: str):
        self.slot_id = slot_id
        self.provider_id = ""
        self.key_set = False


def _shown(fetched_at: str) -> str:
    text = str(fetched_at or "").strip()
    if len(text) >= 10:
        return f"Showing list from {text[:10]}"
    return ""


class CloudKeysCard(QWidget):
    """Cloud API keys, model lists, and the other providers that were already saved."""

    def __init__(self, client, parent=None):
        super().__init__(parent)
        self.client = client
        self.setObjectName("cloudKeys")
        self._closing = False
        self._threads: list[CallThread] = []
        self._rows: list[dict] = []
        self._slots: dict[str, _Slot] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        card = QFrame()
        card.setProperty("card", "true")
        box = QVBoxLayout(card)
        box.setContentsMargins(12, 12, 12, 12)
        box.setSpacing(8)
        title = QLabel("CLOUD API KEYS")
        title.setObjectName("PanelTitle")
        box.addWidget(title)
        self._forms = {}
        for slot_id in SLOT_ORDER:
            box.addWidget(self._build_slot(slot_id))
        root.addWidget(card)

        other = QFrame()
        other.setProperty("card", "true")
        other_box = QVBoxLayout(other)
        other_box.setContentsMargins(12, 12, 12, 12)
        other_box.setSpacing(8)
        other_title = QLabel("OTHER PROVIDERS (EXISTING)")
        other_title.setObjectName("PanelTitle")
        other_box.addWidget(other_title)
        note = QLabel("These stay as they are. New providers can't be added.")
        note.setObjectName("Muted")
        note.setWordWrap(True)
        other_box.addWidget(note)
        self.others = QListWidget()
        self.others.setObjectName("otherProviders")
        self.others.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.others.setEditTriggers(QListWidget.EditTrigger.NoEditTriggers)
        self.others.setMinimumHeight(72)
        other_box.addWidget(self.others)
        edit = QPushButton("Edit")
        edit.setObjectName("otherProviderEdit")
        edit.clicked.connect(self._edit_other)
        other_box.addWidget(edit)
        root.addWidget(other)
        self._load()

    def _build_slot(self, slot_id: str) -> QWidget:
        spec = SLOTS[slot_id]
        state = _Slot(slot_id)
        self._slots[slot_id] = state
        host = QWidget()
        host.setObjectName(f"cloudSlot_{slot_id}")
        form = QFormLayout(host)
        form.setContentsMargins(0, 8, 0, 0)
        form.setSpacing(6)
        name = QLabel(spec.label)
        name.setObjectName("Title")
        form.addRow(name)
        key = QLineEdit()
        key.setObjectName(f"cloudKey_{slot_id}")
        key.setEchoMode(QLineEdit.EchoMode.Password)
        key.setPlaceholderText(_PLACEHOLDER)
        key.setMinimumWidth(0)
        status = QLabel("not set")
        status.setObjectName(f"cloudStatus_{slot_id}")
        models = QComboBox()
        models.setObjectName(f"cloudModels_{slot_id}")
        models.setEditable(True)
        models.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        models.setMinimumContentsLength(8)
        models.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        models.setMinimumWidth(0)
        models.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        completer = QCompleter([], models)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        models.setCompleter(completer)
        when = QLabel("")
        when.setObjectName(f"cloudWhen_{slot_id}")
        when.setWordWrap(True)
        error = QLabel("")
        error.setObjectName(f"cloudError_{slot_id}")
        error.setWordWrap(True)
        base = None
        if spec.alternates:
            base = QComboBox()
            base.setObjectName(f"cloudBase_{slot_id}")
            for url in (spec.base, *spec.alternates):
                base.addItem(url, url)
            form.addRow("Base", base)
        buttons = QHBoxLayout()
        test = QPushButton("Test")
        test.setObjectName(f"cloudTest_{slot_id}")
        test.clicked.connect(lambda _checked=False, slot=slot_id: self._test(slot))
        clear = QPushButton("Clear key")
        clear.setObjectName(f"cloudClear_{slot_id}")
        clear.clicked.connect(lambda _checked=False, slot=slot_id: self._clear(slot))
        refresh = QPushButton("Refresh")
        refresh.setObjectName(f"cloudRefresh_{slot_id}")
        refresh.clicked.connect(lambda _checked=False, slot=slot_id: self._refresh(slot))
        buttons.addWidget(test)
        buttons.addWidget(clear)
        buttons.addWidget(refresh)
        buttons.addStretch(1)
        wrap = QWidget()
        wrap.setLayout(buttons)
        form.addRow("API key", key)
        form.addRow("Key", status)
        form.addRow("Model", models)
        form.addRow("", when)
        form.addRow("", error)
        form.addRow("", wrap)
        self._forms[slot_id] = {
            "key": key, "status": status, "models": models, "when": when, "error": error, "base": base,
        }
        return host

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
            if isinstance(payload, dict) and payload.get("_error") and "rows" not in payload and "models" not in payload:
                self._banner(str(payload.get("_error") or ""))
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

    def _banner(self, text: str) -> None:
        if not self._alive():
            return
        for slot_id in SLOT_ORDER:
            self._forms[slot_id]["error"].setText(text)

    def _load(self) -> None:
        def work():
            rows = list(self.client.list_providers() or [])
            lists = {}
            for slot_id in SLOT_ORDER:
                lists[slot_id] = self._read_models(slot_id, 0)
            return {"rows": rows, "models": lists}

        self._run(work, self._apply)

    def _read_models(self, slot_id: str, refresh: int) -> dict:
        fn = getattr(self.client, "cloud_models", None)
        if not callable(fn):
            return {"models": [], "fetched_at": "", "error": "", "key_set": False}
        data = fn(slot_id, refresh=refresh) or {}
        return {
            "models": list(data.get("models") or []),
            "fetched_at": str(data.get("fetched_at") or ""),
            "error": str(data.get("error") or ""),
            "key_set": bool(data.get("key_set")),
        }

    def _apply(self, payload: dict) -> None:
        if not self._alive():
            return
        payload = payload or {}
        self._rows = list(payload.get("rows") or [])
        by_kind = {}
        for row in self._rows:
            kind = str(row.get("kind") or "")
            if kind in SLOTS and kind not in by_kind:
                by_kind[kind] = row
        lists = payload.get("models") or {}
        for slot_id in SLOT_ORDER:
            row = by_kind.get(slot_id) or {}
            state = self._slots[slot_id]
            state.provider_id = str(row.get("id") or "")
            form = self._forms[slot_id]
            listed = lists.get(slot_id) or {}
            state.key_set = bool(row.get("key_set")) or bool(listed.get("key_set")) or str(row.get("key_status") or "") == "set"
            form["status"].setText("set" if state.key_set else "not set")
            form["key"].clear()
            base = form["base"]
            if base is not None:
                chosen = base_for(slot_id, str(row.get("base_url") or ""))
                index = base.findData(chosen)
                if index >= 0:
                    base.setCurrentIndex(index)
            self._fill_models(slot_id, listed.get("models") or [], listed.get("fetched_at") or "",
                              listed.get("error") or "", prefer=str(row.get("default_model") or ""))
        self.others.clear()
        for row in self._rows:
            if str(row.get("kind") or "") in SLOTS:
                continue
            label = str(row.get("name") or row.get("id") or "provider")
            if str(row.get("kind") or "") == "ollama":
                label = "Ollama (legacy)"
            self.others.addItem(label)
            self.others.item(self.others.count() - 1).setData(Qt.ItemDataRole.UserRole, row.get("id"))

    def _fill_models(self, slot_id: str, names, fetched_at: str, error: str, prefer: str = "") -> None:
        form = self._forms[slot_id]
        box = form["models"]
        current = prefer or current_model(box)
        box.setInsertPolicy(box.InsertPolicy.NoInsert)
        fill_model_combo(box, names or [], current, loaded=True)
        labels = [box.itemText(i) for i in range(box.count())]
        completer = QCompleter(labels, box)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        box.setCompleter(completer)
        form["when"].setText(_shown(fetched_at))
        form["error"].setText(str(error or ""))

    def _refresh(self, slot_id: str) -> None:
        def work():
            return self._read_models(slot_id, 1)

        def done(payload):
            if not self._alive():
                return
            payload = payload or {}
            if payload.get("_error"):
                self._forms[slot_id]["error"].setText(str(payload["_error"]))
                return
            self._fill_models(slot_id, payload.get("models") or [], payload.get("fetched_at") or "",
                              payload.get("error") or "")
            if "key_set" in payload:
                self._slots[slot_id].key_set = bool(payload.get("key_set"))
                self._forms[slot_id]["status"].setText("set" if payload.get("key_set") else "not set")

        self._run(work, done)

    def _test(self, slot_id: str) -> None:
        provider_id = self._slots[slot_id].provider_id
        form = self._forms[slot_id]
        if not provider_id or not callable(getattr(self.client, "test_provider", None)):
            form["error"].setText("Save the key first.")
            return
        form["error"].setText("Testing…")

        def work():
            # The field wins over the saved key. A blank field still tests whatever is saved.
            return self.client.test_provider(provider_id, form["key"].text())

        def done(result):
            if not self._alive():
                return
            if isinstance(result, dict) and result.get("_error"):
                form["error"].setText(str(result["_error"]))
                return
            ok = "Connected." if (result or {}).get("ok") else "Not connected."
            form["error"].setText(f"{ok} {(result or {}).get('detail') or ''}".strip())

        self._run(work, done)

    def _clear(self, slot_id: str) -> None:
        provider_id = self._slots[slot_id].provider_id
        form = self._forms[slot_id]
        if not provider_id:
            return

        def work():
            if callable(getattr(self.client, "clear_key", None)):
                return self.client.clear_key(provider_id)
            return self.client.set_key(provider_id, "")

        def done(result):
            if not self._alive():
                return
            if isinstance(result, dict) and result.get("_error"):
                form["error"].setText(str(result["_error"]))
                return
            form["key"].clear()
            form["status"].setText("not set")
            self._slots[slot_id].key_set = False
            form["error"].setText("Key cleared.")

        self._run(work, done)

    def save(self) -> None:
        """Write keys that were typed, the chosen model, and Meta's base. A blank key is kept."""
        jobs = []
        for slot_id in SLOT_ORDER:
            state = self._slots[slot_id]
            form = self._forms[slot_id]
            if not state.provider_id:
                continue
            key = form["key"].text().strip()
            fields = {}
            model = form["models"].currentText().strip()
            if model:
                fields["default_model"] = model
            base = form["base"]
            if base is not None:
                fields["base_url"] = str(base.currentData() or base.currentText() or "")
            if key or fields:
                jobs.append((state.provider_id, key, fields, slot_id))
        if not jobs:
            return

        def work():
            for provider_id, key, fields, slot_id in jobs:
                if fields and callable(getattr(self.client, "update_provider", None)):
                    self.client.update_provider(provider_id, **fields)
                if key and callable(getattr(self.client, "set_key", None)):
                    self.client.set_key(provider_id, key)
            return {"ok": True}

        def done(_payload):
            if not self._alive():
                return
            for _provider_id, key, _fields, slot_id in jobs:
                if key:
                    self._forms[slot_id]["key"].clear()
                    self._forms[slot_id]["status"].setText("set")
                    self._slots[slot_id].key_set = True

        self._run(work, done)

    def _edit_other(self) -> None:
        item = self.others.currentItem()
        if item is None:
            return
        provider_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not provider_id:
            return
        from waerhouse.ui.dialogs import ProvidersDialog

        dialog = ProvidersDialog(self.client, self.window(), edit_id=provider_id)
        dialog.show()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._closing = True
        for thread in list(self._threads):
            thread.wait(1500)
        super().closeEvent(event)
