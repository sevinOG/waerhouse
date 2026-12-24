"""Small app-wide window behaviour: the mouse wheel never changes a value, edits are tracked so a window can warn about
unsaved ones, and a window that is already open is raised instead of opened twice.

Wheel policy: never. Dropdowns, spin boxes and sliders change only by a click, a drag or the keyboard. Over one of them the wheel
scrolls whatever scrolls behind it (the dialog's scroll area). The alternative, "only when focused by a click", still lets a
scroll through a form change a value the moment the pointer rests on a focused field, so the simple rule is the safe one.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDial,
    QLineEdit,
    QPlainTextEdit,
    QSlider,
    QTextEdit,
    QWidget,
)

_VALUE_WIDGETS = (QComboBox, QAbstractSpinBox, QSlider, QDial)


def _guarded(widget):
    """The dropdown / spin box / slider this wheel event is really for (its text field counts as part of it), or None."""
    if isinstance(widget, _VALUE_WIDGETS):
        return widget
    parent = widget.parentWidget() if isinstance(widget, QWidget) else None
    if isinstance(widget, QLineEdit) and isinstance(parent, QAbstractSpinBox | QComboBox):
        return parent
    return None


class WheelGuard(QObject):
    def eventFilter(self, obj, event) -> bool:
        if event.type() != QEvent.Type.Wheel:
            return False
        target = _guarded(obj)
        if target is None:
            return False
        # Hand the wheel to whatever is behind the field, up the parents until something takes it (the dialog's scroll
        # area; at the end of its range it passes it on to the next one out). The value itself never sees it.
        widget = target.parentWidget()
        while widget is not None:
            event.setAccepted(False)
            QApplication.sendEvent(widget, event)
            if event.isAccepted() or widget.isWindow():
                break
            widget = widget.parentWidget()
        event.accept()
        return True


def install_wheel_guard(app=None) -> WheelGuard:
    """Once per application (calling it again returns the same guard)."""
    app = app or QApplication.instance()
    guard = getattr(app, "_wheel_guard", None)
    if guard is None:
        guard = WheelGuard(app)
        app.installEventFilter(guard)
        app._wheel_guard = guard
    return guard


def track_user_edits(root: QWidget, changed) -> int:
    """Call `changed()` when the PERSON edits a field under `root` (typing, choosing, ticking, a spin button), never for a value
    set by the program. Returns how many fields are watched."""
    count = 0
    for combo in root.findChildren(QComboBox):
        combo.activated.connect(lambda *_a: changed())
        count += 1
    for spin in root.findChildren(QAbstractSpinBox):
        spin.valueChanged.connect(lambda *_a, s=spin: changed() if s.hasFocus() or s.lineEdit().hasFocus() else None)
        count += 1
    for edit in root.findChildren(QLineEdit):
        if isinstance(edit.parentWidget(), QAbstractSpinBox | QComboBox):
            continue
        edit.textEdited.connect(lambda *_a: changed())
        count += 1
    for box in root.findChildren(QPlainTextEdit) + root.findChildren(QTextEdit):
        box.textChanged.connect(lambda b=box: changed() if b.hasFocus() else None)
        count += 1
    for button in root.findChildren(QAbstractButton):
        if button.isCheckable():
            button.clicked.connect(lambda *_a: changed())
            count += 1
    return count


def raise_window(window: QWidget) -> None:
    """Bring an already-open window to the front and give it the keyboard focus."""
    if window.isMinimized():
        window.showNormal()
    window.show()
    window.raise_()
    window.activateWindow()
    window.setFocus()
