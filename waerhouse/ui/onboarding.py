"""First-run name and date of birth. The date stays on this PC."""

from __future__ import annotations

from datetime import date

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QDateEdit,
    QPushButton,
    QVBoxLayout,
)

from waerhouse.profile import ProfileError, parse_profile
from waerhouse.ui.layout_fit import WrapLabel as QLabel
from waerhouse.ui.layout_fit import fit_widgets
from waerhouse.ui.theme import APP_TITLE
from waerhouse.ui.workers import CallThread


def _minimum_date() -> QDate:
    """One day past the oldest valid birthday, used as the empty value."""
    today = date.today()
    try:
        floor = today.replace(year=today.year - 121)
    except ValueError:
        floor = today.replace(year=today.year - 121, day=28)
    return QDate(floor.year, floor.month, floor.day)


class OnboardingDialog(QDialog):
    def __init__(self, client=None, parent=None):
        super().__init__(parent)
        self.client = client
        self.setObjectName("onboarding")
        self.setWindowTitle(APP_TITLE)
        self.setModal(True)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(460)
        self._threads: list[CallThread] = []
        self._chosen = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)
        title = QLabel(APP_TITLE)
        title.setObjectName("Title")
        root.addWidget(title)

        form = QFormLayout()
        form.setSpacing(8)
        self.name = QLineEdit()
        self.name.setObjectName("profileName")
        self.name.setPlaceholderText("Name")
        self.name.textChanged.connect(self._refresh_button)
        form.addRow("Name", self.name)

        today = QDate.currentDate()
        self.dob = QDateEdit()
        self.dob.setObjectName("profileDob")
        self.dob.setCalendarPopup(True)
        self.dob.setDisplayFormat("yyyy-MM-dd")
        self.dob.setMinimumDate(_minimum_date())
        self.dob.setMaximumDate(today)
        self.dob.setSpecialValueText(" ")
        self.dob.blockSignals(True)
        self.dob.setDate(self.dob.minimumDate())
        self.dob.blockSignals(False)
        self.dob.dateChanged.connect(self._date_changed)
        form.addRow("Date of birth", self.dob)
        root.addLayout(form)

        self.error = QLabel("")
        self.error.setObjectName("Muted")
        self.error.setWordWrap(True)
        root.addWidget(self.error)

        row = QHBoxLayout()
        row.addStretch(1)
        self.continue_btn = QPushButton("Continue")
        self.continue_btn.setObjectName("continueButton")
        self.continue_btn.setEnabled(False)
        self.continue_btn.clicked.connect(self._submit)
        row.addWidget(self.continue_btn)
        root.addLayout(row)
        fit_widgets(self)

    def _date_changed(self, qdate: QDate) -> None:
        self._chosen = qdate != self.dob.minimumDate()
        self._refresh_button()

    def _parsed(self):
        if not self._chosen:
            raise ProfileError("invalid_dob")
        qdate = self.dob.date()
        return parse_profile(self.name.text(), date(qdate.year(), qdate.month(), qdate.day()))

    def _refresh_button(self) -> None:
        try:
            self._parsed()
        except ProfileError:
            self.continue_btn.setEnabled(False)
            return
        self.continue_btn.setEnabled(True)

    def _submit(self) -> None:
        try:
            profile = self._parsed()
        except ProfileError:
            self.continue_btn.setEnabled(False)
            return
        if self.client is None:
            self.accept()
            return
        self.continue_btn.setEnabled(False)
        self.error.setText("")

        def work():
            return self.client.update_profile(profile.name, profile.dob.isoformat())

        def done(_payload):
            self.accept()

        thread = CallThread(work)
        self._threads.append(thread)
        thread.done.connect(done)
        thread.failed.connect(self._fail)
        thread.start()

    def _fail(self, message: str) -> None:
        self.error.setText(message)
        self._refresh_button()

    def closeEvent(self, event) -> None:
        for thread in self._threads:
            thread.wait(1500)
        super().closeEvent(event)
