"""Delegation pieces for the chat window: the evaluation-chat beaker and the mode-switch dialog.

New rooms are plain chats. Delegation is a reply mode on any chat; switching to it with no Delegator set asks for
one here. Evaluation chats are made only from the Lab's Training card.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from waerhouse import delegation

def beaker_icon(size: int = 16, color: str = "#38BDF8") -> QIcon:
    """The evaluation-chat mark beside a chat name: a small lab beaker, drawn (no emoji font needed)."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = float(size)
    pen = QPen(QColor(color))
    pen.setWidthF(max(1.0, s / 12.0))
    painter.setPen(pen)
    path = QPainterPath()
    path.moveTo(QPointF(s * 0.30, s * 0.10))
    path.lineTo(QPointF(s * 0.30, s * 0.42))
    path.lineTo(QPointF(s * 0.10, s * 0.88))
    path.lineTo(QPointF(s * 0.90, s * 0.88))
    path.lineTo(QPointF(s * 0.70, s * 0.42))
    path.lineTo(QPointF(s * 0.70, s * 0.10))
    painter.drawPath(path)
    painter.drawLine(QPointF(s * 0.22, s * 0.10), QPointF(s * 0.78, s * 0.10))
    liquid = QPainterPath()
    liquid.moveTo(QPointF(s * 0.21, s * 0.64))
    liquid.lineTo(QPointF(s * 0.79, s * 0.64))
    liquid.lineTo(QPointF(s * 0.88, s * 0.86))
    liquid.lineTo(QPointF(s * 0.12, s * 0.86))
    liquid.closeSubpath()
    painter.fillPath(liquid, QColor(color))
    painter.end()
    return QIcon(pix)


class DelegationFields(QWidget):
    """Worker, Delegator and round cap. The Delegator writes the brief from the owner's reply.

    member_ids None lists every agent (a new chat). A list lists those members first, then the other
    agents marked "(add to chat)".
    """

    def __init__(self, agents: list[dict], parent=None, *, member_ids: list | None = None):
        super().__init__(parent)
        self.setObjectName("delegationFields")
        self._agents = [a for a in (agents or []) if a.get("enabled", True) is not False]
        self._member_ids = None if member_ids is None else [str(item) for item in member_ids]
        self._delegator_touched = False
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.worker = QComboBox()
        self.worker.setObjectName("delegationWorker")
        self.delegator = QComboBox()
        self.delegator.setObjectName("delegationDelegator")
        self._fill_agents()
        self.suggest = QLabel("")
        self.suggest.setObjectName("delegatorSuggestion")
        self.suggest.setWordWrap(True)
        self.rounds = QSpinBox()
        self.rounds.setObjectName("delegationRounds")
        self.rounds.setRange(1, delegation.MAX_ROUNDS)
        self.rounds.setValue(delegation.DEFAULT_ROUNDS)
        form.addRow("Worker", self.worker)
        form.addRow("Delegator", self.delegator)
        form.addRow(self.suggest)
        form.addRow("Round cap", self.rounds)
        self.worker.currentIndexChanged.connect(self._worker_changed)
        self.delegator.activated.connect(self._delegator_picked)
        self.delegator.currentIndexChanged.connect(lambda _i: self._show_suggestion())
        self._worker_changed()

    def _fill_agents(self) -> None:
        by_id = {str(agent.get("id") or ""): agent for agent in self._agents}
        if self._member_ids is None:
            ordered = list(self._agents)
            members = set(by_id)
        else:
            ordered = []
            members = set()
            for agent_id in self._member_ids:
                agent = by_id.get(agent_id)
                if agent is not None and agent_id not in members:
                    ordered.append(agent)
                    members.add(agent_id)
            for agent in self._agents:
                agent_id = str(agent.get("id") or "")
                if agent_id not in members:
                    ordered.append(agent)
        for agent in ordered:
            agent_id = str(agent.get("id") or "")
            label = f"{agent.get('name') or 'Agent'} \u00b7 {agent.get('model') or ''}".strip(" \u00b7")
            if self._member_ids is not None and agent_id not in members:
                label = f"{label} (add to chat)"
            self.worker.addItem(label, agent.get("id"))
            self.delegator.addItem(label, agent.get("id"))

    def _delegator_picked(self, _index: int) -> None:
        self._delegator_touched = True

    def _worker_changed(self, _index: int = 0) -> None:
        worker_id = str(self.worker.currentData() or "")
        suggested = delegation.suggest_delegator(self._agents, worker_id)
        if suggested and (not self._delegator_touched or self.delegator.currentData() == worker_id):
            index = self.delegator.findData(suggested)
            if index >= 0:
                self.delegator.setCurrentIndex(index)
        self._show_suggestion()

    def _show_suggestion(self) -> None:
        worker_id = str(self.worker.currentData() or "")
        suggested = delegation.suggest_delegator(self._agents, worker_id)
        agent = next((a for a in self._agents if str(a.get("id") or "") == suggested), None)
        worker = next((a for a in self._agents if str(a.get("id") or "") == worker_id), None)
        if agent is None:
            self.suggest.setText("Add a second agent to use as the Delegator.")
            return
        text = f"Suggested Delegator: {agent.get('name')} (a different model reviews more fairly)."
        chosen = next((a for a in self._agents if str(a.get("id") or "") == str(self.delegator.currentData() or "")),
                      None)
        if worker and chosen and str(chosen.get("model") or "") == str(worker.get("model") or ""):
            text += " The Delegator you picked runs the same model as the Worker."
        self.suggest.setText(text)

    def config(self) -> dict:
        """A normalize_config result (the brief is empty: the Delegator writes it). Raises ValueError."""
        return delegation.normalize_config({
            "worker_id": self.worker.currentData() or "",
            "delegator_id": self.delegator.currentData() or "",
            "max_rounds": int(self.rounds.value()),
            "auto_brief": True,
            "brief": {},
        })


class DelegationSwitchDialog(QDialog):
    """Pick a Delegator (and confirm the Worker) when a chat is switched to Delegation."""

    def __init__(self, agents: list[dict], member_ids: list | None = None, parent=None, *,
                 worker_id: str = "", rounds=None):
        super().__init__(parent)
        self.setObjectName("delegationSwitchDialog")
        self.setWindowTitle("Delegation")
        root = QVBoxLayout(self)
        note = QLabel("Pick a Delegator (and confirm the Worker). The Delegator will ask you what to do, write the "
                      "brief from your answer, and start the Worker.")
        note.setWordWrap(True)
        root.addWidget(note)
        self.fields = DelegationFields(agents, member_ids=list(member_ids or []), parent=self)
        if worker_id:
            index = self.fields.worker.findData(worker_id)
            if index >= 0:
                self.fields.worker.setCurrentIndex(index)
        if rounds:
            try:
                self.fields.rounds.setValue(int(rounds))
            except (TypeError, ValueError):
                pass
        root.addWidget(self.fields)
        self.error = QLabel("")
        self.error.setObjectName("delegationSwitchError")
        self.error.setStyleSheet("color: #F87171;")
        self.error.setWordWrap(True)
        self.error.setVisible(False)
        root.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Switch")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def config(self) -> dict:
        return self.fields.config()

    def _accept(self) -> None:
        try:
            self.config()
        except ValueError as exc:
            self.error.setText(str(exc))
            self.error.setVisible(True)
            return
        self.error.setVisible(False)
        self.accept()
