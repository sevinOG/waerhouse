"""Window behaviour: the wheel never changes a dropdown / spin box / slider (it scrolls the window), Save keeps the agent window
open and says "Saved", closing with unsaved edits asks, and each window opens once (a second open raises the first)."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tests.test_ui import _host, _window
from waerhouse.client import HostClient
from waerhouse.ui import window_guard as wg
from waerhouse.ui.dialogs import AgentEditor, ProvidersDialog, SettingsDialog


@pytest.fixture(autouse=True)
def _never_block_on_the_unsaved_changes_question(monkeypatch):
    """A test that leaves an edited window open must not hang on the (modal) question when the fixture closes it."""
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard))


def _wheel(widget, delta=-120):
    event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, delta), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


class _Form(QDialog):
    """A tall scrolling form with one of each value widget."""

    def __init__(self):
        super().__init__()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        body = QWidget()
        col = QVBoxLayout(body)
        self.combo = QComboBox()
        self.combo.addItems(["a", "b", "c"])
        self.spin = QSpinBox()
        self.spin.setRange(0, 100)
        self.spin.setValue(10)
        self.dspin = QDoubleSpinBox()
        self.dspin.setValue(1.5)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 10)
        self.slider.setValue(3)
        self.text = QPlainTextEdit()
        for widget in (self.combo, self.spin, self.dspin, self.slider):
            col.addWidget(widget)
        col.addWidget(self.text)
        filler = QLabel("x")
        filler.setMinimumHeight(1500)  # taller than the window: it scrolls
        col.addWidget(filler)
        outer = QVBoxLayout(self)
        outer.addWidget(self.scroll)
        self.scroll.setWidget(body)
        self.resize(300, 300)


def test_the_wheel_scrolls_the_window_and_never_changes_a_value(qtbot):
    wg.install_wheel_guard()
    form = _Form()
    qtbot.addWidget(form)
    form.show()
    qtbot.waitExposed(form)
    bar = form.scroll.verticalScrollBar()
    assert bar.maximum() > 0
    before = (form.combo.currentIndex(), form.spin.value(), form.dspin.value(), form.slider.value())
    for widget in (form.combo, form.spin, form.spin.lineEdit(), form.dspin, form.slider):
        start = bar.value()
        _wheel(widget, -120)   # down
        _wheel(widget, -120)
        assert bar.value() > start, type(widget).__name__          # the dialog scrolled instead
    for widget in (form.combo, form.spin, form.dspin, form.slider):
        _wheel(widget, 120)    # and back up
    assert (form.combo.currentIndex(), form.spin.value(), form.dspin.value(), form.slider.value()) == before


def test_the_wheel_guard_is_installed_once_and_leaves_other_widgets_and_the_keyboard_alone(qtbot):
    assert wg.install_wheel_guard() is wg.install_wheel_guard()
    form = _Form()
    qtbot.addWidget(form)
    form.show()
    qtbot.waitExposed(form)
    form.text.setPlainText("\n".join(str(i) for i in range(200)))
    top = form.text.verticalScrollBar().value()
    _wheel(form.text, -120)
    assert form.text.verticalScrollBar().value() >= top                  # a text box still scrolls itself
    form.spin.setFocus()
    QTest.keyClick(form.spin, Qt.Key.Key_Up)
    assert form.spin.value() == 11                                      # keyboard and arrows still change a value
    form.combo.setFocus()
    QTest.keyClick(form.combo, Qt.Key.Key_Down)
    assert form.combo.currentIndex() == 1


class _Offline:
    def __getattr__(self, name):
        def call(*a, **k):
            raise RuntimeError("offline")
        return call


def test_the_agent_editors_own_dropdowns_ignore_the_wheel(qtbot):
    wg.install_wheel_guard()
    editor = AgentEditor(_Offline(), {"id": "a", "name": "A", "toolsets_v": 1, "tool_media": True})
    qtbot.addWidget(editor)
    editor.resize(520, 380)
    editor.show()
    qtbot.waitExposed(editor)
    for thread in list(editor._threads):
        thread.wait(2000)
    bar = editor.scroll.verticalScrollBar()
    assert bar.maximum() > 0
    combos = [c for c in editor.findChildren(QComboBox) if c.isVisibleTo(editor) and c.count() > 1]
    spins = [s for s in editor.findChildren(QSpinBox) if s.isVisibleTo(editor)]
    assert combos and spins
    before = [c.currentIndex() for c in combos] + [s.value() for s in spins]
    for widget in combos + spins:
        _wheel(widget, -120)
    assert [c.currentIndex() for c in combos] + [s.value() for s in spins] == before
    assert bar.value() > 0                                              # and the wheel scrolled the dialog
    assert not editor.has_unsaved_changes()                             # a wheel is not an edit


# --- Save keeps the window open ----------------------------------------------------------------------------------------

def _editor(qtbot, host, agent=None):
    client = HostClient(host.base_url(), host.token)
    editor = AgentEditor(client, agent, None, media_allowed=True)
    qtbot.addWidget(editor)
    editor.show()
    qtbot.waitExposed(editor)
    for thread in list(editor._threads):
        thread.wait(3000)
    qtbot.wait(100)
    return client, editor


def test_save_keeps_the_window_open_shows_saved_and_a_close_button_closes(qtbot, tmp_path):
    host = _host(tmp_path)
    try:
        client, editor = _editor(qtbot, host)
        assert editor.close_btn.text() == "Close" and editor.save_btn.text() == "Save"
        assert editor.save_status.text() == ""
        editor.name.setText("Ada")
        qtbot.keyClicks(editor.name, "!")
        assert editor.has_unsaved_changes()
        saves = []
        editor.saved.connect(lambda: saves.append(1))
        editor.save_btn.click()
        qtbot.waitUntil(lambda: editor.save_status.text() == "Saved", timeout=8000)
        assert editor.isVisible() and saves == [1] and editor.save_btn.isEnabled()
        assert not editor.has_unsaved_changes() and editor.delete_btn.isVisibleTo(editor)   # now an existing agent
        assert [a["name"] for a in client.list_agents()] == ["Ada!"]
        editor.save_timer.timeout.emit()                               # the confirmation is brief
        assert editor.save_status.text() == ""
        editor.name.setText("Ada 2")                                   # saving again updates, it does not add another
        qtbot.keyClicks(editor.name, "x")
        editor.save_btn.click()
        qtbot.waitUntil(lambda: editor.save_status.text() == "Saved", timeout=8000)
        assert [a["name"] for a in client.list_agents()] == ["Ada 2x"] and editor.isVisible()
        editor.close_btn.click()                                       # nothing unsaved: closes without a question
        assert not editor.isVisible()
    finally:
        host.stop()


def test_a_failed_save_stays_open_and_says_so(qtbot, tmp_path):
    editor = AgentEditor(_Offline(), None)
    qtbot.addWidget(editor)
    editor.show()
    for thread in list(editor._threads):
        thread.wait(2000)
    editor.save_btn.click()
    qtbot.waitUntil(lambda: editor.save_btn.isEnabled() and bool(editor.test_result.text()), timeout=5000)
    assert editor.isVisible() and editor.save_btn.isEnabled() and editor.save_status.text() == ""


def test_edits_by_the_person_count_but_values_set_by_the_program_do_not(qtbot):
    editor = AgentEditor(_Offline(), {"id": "a", "name": "A", "toolsets_v": 1, "tool_media": True})
    qtbot.addWidget(editor)
    editor.show()
    editor.name.setText("changed by the program")
    editor.provider.setCurrentIndex(0)
    assert not editor.has_unsaved_changes()
    combo = next(c for c in editor.findChildren(QComboBox) if c.count() > 1)
    combo.setCurrentIndex(1)
    assert not editor.has_unsaved_changes()
    combo.activated.emit(1)                                            # the person chose it
    assert editor.has_unsaved_changes()


@pytest.mark.parametrize("answer, closes, saved", [
    (QMessageBox.StandardButton.Cancel, False, False),
    (QMessageBox.StandardButton.Discard, True, False),
    (QMessageBox.StandardButton.Save, True, True),
])
def test_closing_with_unsaved_changes_asks(qtbot, tmp_path, monkeypatch, answer, closes, saved):
    host = _host(tmp_path)
    try:
        client, editor = _editor(qtbot, host)
        asked = []
        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a[1]) or answer))
        editor.name.setText("Bram")
        qtbot.keyClicks(editor.name, "!")
        editor.close_btn.click()
        if saved:
            qtbot.waitUntil(lambda: not editor.isVisible(), timeout=8000)
        assert asked == ["Unsaved changes"] and editor.isVisible() is (not closes)
        assert [a["name"] for a in client.list_agents()] == (["Bram!"] if saved else [])
    finally:
        host.stop()


def test_escape_and_the_window_close_button_ask_too_and_quitting_does_not(qtbot, tmp_path, monkeypatch):
    host = _host(tmp_path)
    try:
        _client, editor = _editor(qtbot, host)
        asked = []
        monkeypatch.setattr(QMessageBox, "question",
                            staticmethod(lambda *a, **k: asked.append(1) or QMessageBox.StandardButton.Cancel))
        QTest.keyClick(editor, Qt.Key.Key_Escape)
        assert asked == [] and not editor.isVisible()                  # nothing changed: Esc just closes
        editor.show()
        qtbot.keyClicks(editor.name, "x")
        QTest.keyClick(editor, Qt.Key.Key_Escape)
        assert asked == [1] and editor.isVisible()                     # unsaved: Esc asks, Cancel keeps it
        editor.close()
        assert asked == [1, 1] and editor.isVisible()                  # the window's own close button too
        editor.discard_and_close()                                     # the app quitting: no question
        assert asked == [1, 1] and not editor.isVisible()
    finally:
        host.stop()


# --- one window of each kind -------------------------------------------------------------------------------------------

def test_each_window_opens_once_and_a_second_open_raises_the_first(qtbot, tmp_path, monkeypatch):
    host = _host(tmp_path)
    window = None
    try:
        client, window = _window(qtbot, host)
        ada = client.create_agent(name="Ada", kind="chat", reply_mode="always", provider_id="xai", model="grok-4",
                                  personality="x")
        bram = client.create_agent(name="Bram", kind="chat", reply_mode="always", provider_id="xai", model="grok-4",
                                   personality="x")
        raised = []
        monkeypatch.setattr(wg, "raise_window", lambda w: raised.append(w) or w.raise_())
        # the agent editor: one per agent
        window.open_agent(ada)
        first = window._editor
        window.open_agent(ada)
        assert window._editor is first and len(window._editors) == 1 and raised == [first]
        window.open_agent(bram)                                         # another agent: its own window, side by side
        assert len(window._editors) == 2 and window._editor is not first
        window.open_agent(ada)
        assert window._editor is first and len(window._editors) == 2
        first.close()                                                   # closed: the next open is a fresh window
        window.open_agent(ada)
        assert window._editor is not first and len(window._editors) == 2
        # a new agent is one window of its own, and once saved it is that agent
        window.open_agent(None)
        new = window._editor
        window.open_agent(None)
        assert window._editor is new and len([e for e in window._editors if not e.agent.get("id")]) == 1
        new.name.setText("Cora")
        new.save_btn.click()
        qtbot.waitUntil(lambda: bool(new.agent.get("id")) and new.save_status.text() == "Saved", timeout=8000)
        window.open_agent(new.agent)
        assert window._editor is new
        before = len(window._editors)
        window.open_agent(None)                                         # a fresh "new agent" is allowed again
        assert len(window._editors) == before + 1
        # settings (the model manager lives in it) and providers
        window._open_settings()
        settings = window._settings
        window._open_settings()
        assert window._settings is settings and [w for w in window.findChildren(SettingsDialog) if w.isVisible()] == [settings]
        window._open_providers()
        assert window.main_tabs.currentWidget() is window.settings_page
        assert window.settings_tabs.tabText(window.settings_tabs.currentIndex()) == "Cloud"
        window._open_providers()
        assert window.settings_tabs.tabText(window.settings_tabs.currentIndex()) == "Cloud"
        assert [w for w in window.findChildren(ProvidersDialog) if w.isVisible()] == []
        settings.close()
        window._open_settings()
        assert window._settings is not settings and window._settings.isVisible()
        # quitting the app closes dirty editors without asking
        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: pytest.fail("asked while quitting")))
        qtbot.keyClicks(window._editors[0].name, "z")
        window.close()
        assert not any(e.isVisible() for e in window._editors)
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_a_media_viewer_for_the_same_item_is_raised_not_duplicated(qtbot, monkeypatch):
    from waerhouse.ui.media_browser import MediaBrowser

    raised = []
    monkeypatch.setattr(wg, "raise_window", lambda w: raised.append(w))

    class Viewer:
        media_id = "m1"

        def isVisible(self):
            return True

    class Fake:
        _tiles = {"m1": object()}
        _viewers = [Viewer()]
        called = []

        def _call(self, *a):
            self.called.append(a)

    fake = Fake()
    MediaBrowser.open_item(fake, "m1")
    assert raised == [fake._viewers[0]] and fake.called == []


def test_a_background_answer_after_the_window_closed_touches_nothing(qtbot):
    """The model panels ask the host for their status in the background; closing the window first must not let the late
    answer reach widgets that are gone (that raised in the Qt event loop)."""
    editor = AgentEditor(_Offline(), {"id": "a", "name": "A", "toolsets_v": 1, "tool_media": True, "tool_audio": True})
    qtbot.addWidget(editor)
    editor.show()
    seen = []
    for panel in (editor.gen_panel, editor.audio_panel):
        panel.apply_status = lambda status, p=panel: seen.append(p)
    editor.discard_and_close()
    for panel in (editor.gen_panel, editor.audio_panel):
        panel._guard(panel.apply_status)({})                              # the late answer
    assert seen == []
