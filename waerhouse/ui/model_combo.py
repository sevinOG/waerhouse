"""Editable model dropdowns that rebuild from the models that exist now.

A saved selection that is no longer in the discovered list stays selected and is
marked " (missing)" so it is visible, but it is not kept as a regular item and is
never silently replaced by another model.
"""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox

MISSING_SUFFIX = " (missing)"


class ModelComboBox(QComboBox):
    """Editable combo with setText/text like a line edit, for Settings and tests."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setMinimumContentsLength(8)
        self.setMinimumWidth(0)

    def setText(self, text: str) -> None:
        fill_model_combo(self, _item_values(self), text or "", loaded=False)

    def text(self) -> str:
        return current_model(self)


def current_model(box: QComboBox) -> str:
    """The model id the combo holds, without a missing marker.

    A value typed in the edit box wins when it no longer matches the highlighted item
    (so a newly typed name is not overwritten by the previous item's data).
    """
    typed = strip_missing((box.currentText() if callable(getattr(box, "currentText", None)) else "") or "")
    index = box.currentIndex() if callable(getattr(box, "currentIndex", None)) else -1
    data = box.itemData(index) if index >= 0 else None
    label = strip_missing(box.itemText(index) or "") if index >= 0 else ""
    value = str(data).strip() if data is not None and str(data).strip() else ""
    known = {s.casefold() for s in (value, label) if s}
    if typed and typed.casefold() not in known:
        return typed
    return value or typed


def strip_missing(text: str) -> str:
    value = str(text or "").strip()
    if value.endswith(MISSING_SUFFIX):
        return value[: -len(MISSING_SUFFIX)].strip()
    return value


def missing_label(name: str) -> str:
    value = strip_missing(name)
    return f"{value}{MISSING_SUFFIX}" if value else ""


def _item_values(box: QComboBox) -> list[str]:
    values = []
    for index in range(box.count()):
        data = box.itemData(index)
        label = box.itemText(index) or ""
        if label.endswith(MISSING_SUFFIX):
            continue
        value = str(data).strip() if data is not None and str(data).strip() else strip_missing(label)
        if value:
            values.append(value)
    return values


def find_model_index(box: QComboBox, name: str) -> int:
    want = strip_missing(name).casefold()
    if not want:
        return -1
    for index in range(box.count()):
        data = box.itemData(index)
        label = strip_missing(box.itemText(index) or "")
        value = str(data).strip() if data is not None and str(data).strip() else label
        if value.casefold() == want or label.casefold() == want:
            if (box.itemText(index) or "").endswith(MISSING_SUFFIX):
                continue
            return index
    return -1


def fill_model_combo(box: QComboBox, names, current: str = "", *, loaded: bool = True) -> None:
    """Rebuild `box` from `names` (strings or (label, value) pairs).

    When `loaded` is true, only those names are regular items. A current value that is
    not among them is added once as "name (missing)" and stays selected. When `loaded`
    is false (the list has not been fetched yet), the current value is shown as-is.
    """
    if not isinstance(box, QComboBox):
        return
    box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    if not box.isEditable():
        box.setEditable(True)
        box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    current = strip_missing(current if current is not None else current_model(box))
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in names or []:
        if isinstance(raw, (tuple, list)) and raw:
            label, value = str(raw[0]), str(raw[1] if len(raw) > 1 else raw[0])
        else:
            label = value = str(raw or "")
        label, value = label.strip(), value.strip()
        if not value:
            continue
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        items.append((label, value))
    blocked = box.blockSignals(True)
    try:
        box.clear()
        for label, value in items:
            box.addItem(label, value)
        if current:
            index = find_model_index(box, current)
            if index >= 0:
                box.setCurrentIndex(index)
            elif loaded:
                box.addItem(missing_label(current), current)
                box.setCurrentIndex(box.count() - 1)
                box.setEditText(current)
            else:
                box.setEditText(current)
        elif box.count():
            box.setCurrentIndex(0)
        else:
            box.setEditText("")
    finally:
        box.blockSignals(blocked)
