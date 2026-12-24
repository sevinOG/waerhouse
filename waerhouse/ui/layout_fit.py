"""Layout helpers so dialogs never grow wider than their window, at any font size or display scale.

A QCheckBox can't wrap, a QComboBox is as wide as its longest item, and a QLabel without word wrap is as
wide as its text. Each of those lifts the dialog's minimum width above the window, and inside a scroll area
the right edge is then clipped (and the scrollbar looks like it sits on top of the fields). These helpers give
every such widget a small minimum width and let it grow, shrink, wrap or elide instead.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QFontMetrics, QPainter, QTextOption
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QFrame,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QWidget,
)

SCROLLBAR_GUTTER = 6  # extra right margin inside a scroll area, on top of the scrollbar's own width


class WrapCheckBox(QCheckBox):
    """A check box whose text wraps onto more lines instead of making the window wider."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _indent(self) -> int:
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, opt, self)
        return max(rect.right() + 1, 14) + 8  # the style sheet's 8 px spacing

    def hasHeightForWidth(self) -> bool:
        return True

    def _text_height(self, width: int) -> int:
        metrics = QFontMetrics(self.font())
        box = metrics.boundingRect(QRect(0, 0, max(40, width), 10000),
                                   int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft), self.text())
        return box.height()

    def heightForWidth(self, width: int) -> int:
        return max(self._text_height(width - self._indent()) + 6, 22)

    def sizeHint(self) -> QSize:
        metrics = QFontMetrics(self.font())
        return QSize(self._indent() + metrics.horizontalAdvance(self.text()) + 4, self.heightForWidth(10000))

    def minimumSizeHint(self) -> QSize:
        metrics = QFontMetrics(self.font())
        longest_word = max((metrics.horizontalAdvance(w) for w in self.text().split()), default=20)
        return QSize(self._indent() + min(longest_word, 160), self.heightForWidth(self._indent() + 160))

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        text = opt.text
        opt.text = ""
        opt.rect = QRect(0, 0, self._indent(), self.height())
        self.style().drawControl(QStyle.ControlElement.CE_CheckBox, opt, painter, self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        if not self.isEnabled():
            painter.setPen(self.palette().color(self.palette().ColorGroup.Disabled, self.foregroundRole()))
        option = QTextOption(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        option.setWrapMode(QTextOption.WrapMode.WordWrap)
        painter.drawText(QRectF(self._indent(), 3, max(10, self.width() - self._indent()), self.height() - 3),
                         text, option)
        painter.end()


class ElidedLabel(QLabel):
    """One line of text that ends in "…" when the space is short, and never forces the window wider.

    text() still returns the whole text (the tooltip shows it too); only the painting is cut."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt name)
        super().setText(text)
        self.setToolTip(text if len(text) > 24 else "")

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), 40), hint.height())

    def paintEvent(self, event) -> None:  # noqa: N802
        QFrame.paintEvent(self, event)  # the frame / stylesheet background, no text
        painter = QPainter(self)
        rect = self.contentsRect()
        text = QFontMetrics(self.font()).elidedText(self.text(), Qt.TextElideMode.ElideRight, max(0, rect.width()))
        self.style().drawItemText(painter, rect, int(self.alignment()), self.palette(), self.isEnabled(), text,
                                  self.foregroundRole())


class WrapLabel(QLabel):
    """A label that wraps anywhere (even inside a long path or model id) and never forces the window wider."""

    _FLAGS = int(Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextWrapAnywhere | Qt.AlignmentFlag.AlignLeft
                 | Qt.AlignmentFlag.AlignTop)

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setWordWrap(True)
        self.setMinimumWidth(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def _height(self, width: int) -> int:
        if not self.text():
            return 0
        box = QFontMetrics(self.font()).boundingRect(QRect(0, 0, max(20, width), 100000), self._FLAGS, self.text())
        return box.height() + 2

    def heightForWidth(self, width: int) -> int:
        return self._height(width)

    def sizeHint(self) -> QSize:
        wide = QFontMetrics(self.font()).horizontalAdvance(self.text()) if self.text() else 0
        width = min(wide + 2, 420)
        return QSize(width, self._height(width))

    def minimumSizeHint(self) -> QSize:
        return QSize(40, QFontMetrics(self.font()).height() + 2 if self.text() else 0)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        super().setText(text)
        self.updateGeometry()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.setFont(self.font())
        option = QTextOption(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        painter.drawText(QRectF(0, 0, self.width(), self.height()), self.text(), option)
        painter.end()


class FlowLayout(QLayout):
    """Widgets side by side that wrap onto the next line when the row is too narrow."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 - Qt API
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 - Qt API
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802 - Qt API
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self._lay_out(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._lay_out(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt API
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    def _lay_out(self, rect: QRect, *, apply: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y, line = area.x(), area.y(), 0
        for item in self._items:
            if item.widget() is not None and not item.widget().isVisibleTo(item.widget().parentWidget()):
                continue
            hint = item.sizeHint()
            if x + hint.width() > area.right() + 1 and line > 0:
                x = area.x()
                y += line + self._spacing
                line = 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            line = max(line, hint.height())
        return y + line - rect.y() + margins.bottom()


def tune_form(form: QFormLayout) -> None:
    """Fields use the width they are given; rows that don't fit wrap the field under its label."""
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)


def fit_widgets(root: QWidget) -> None:
    """Give the widgets under `root` a small minimum width so none of them can force the window wider."""
    for form in root.findChildren(QFormLayout):
        tune_form(form)
    for combo in root.findChildren(QComboBox):
        # Its hint is its longest item (so a long one moves the row under its label); it can still shrink to 120 px.
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        combo.setMinimumWidth(120)
        combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    for edit in root.findChildren(QLineEdit):
        if edit.parent() is not None and not isinstance(edit.parent(), QAbstractSpinBox | QComboBox):
            edit.setMinimumWidth(40)
            edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    for label in root.findChildren(QLabel):
        if not isinstance(label, WrapLabel) and label.pixmap().isNull() and not label.objectName().startswith("Title"):
            label.setWordWrap(True)
            label.setMinimumWidth(0)
            label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    for box in root.findChildren(QPlainTextEdit):
        box.setMinimumWidth(0)
    for button in root.findChildren(QPushButton):
        if button.minimumWidth() == 0:
            button.setMinimumWidth(min(button.sizeHint().width(), 140))  # a long label is clipped, not the window
        policy = button.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Preferred)
        button.setSizePolicy(policy)


def overflow_report(widget: QWidget, viewport: QWidget | None = None) -> list[str]:
    """For tests: every visible child whose right edge passes `viewport` (default: `widget`), and any clipped text."""
    problems: list[str] = []
    ref = viewport or widget
    limit = ref.width()
    for child in widget.findChildren(QWidget):
        if not child.isVisibleTo(widget) or child.width() <= 0:
            continue
        right = child.mapTo(widget, child.rect().topRight()).x()
        if right > limit + 1:
            text = child.text()[:30] if hasattr(child, "text") and callable(child.text) else ""
            problems.append(f"{type(child).__name__}#{child.objectName()} '{text}' right={right} > {limit} "
                            f"w={child.width()} min={child.minimumSizeHint().width()} hint={child.sizeHint().width()}")
    return problems
