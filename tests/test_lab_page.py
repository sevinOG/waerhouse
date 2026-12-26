"""The Lab tab sits between Models and Settings. Extras and the guide stay local."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication, QFrame, QLabel, QScrollArea, QTabWidget

from waerhouse.lab.jobs import new_job, save_job
from waerhouse.main_agent.tab_guides import GUIDES, TABS
from waerhouse.ui.main_window import MainWindow
from tests.test_tabbed_ui import _Quiet, _settle


def _window(qtbot, client=None):
    window = MainWindow(client or _Quiet())
    qtbot.addWidget(window)
    window.show()
    return window


def test_lab_tab_is_between_models_and_settings(qtbot):
    window = _window(qtbot)
    tabs = window.findChild(QTabWidget, "mainTabs")
    labels = [tabs.tabText(i) for i in range(tabs.count())]
    assert labels[labels.index("Models") + 1] == "Lab"
    assert labels[labels.index("Lab") + 1] == "Resources"  # Resources tab sits between Lab and Settings
    assert TABS[4] == "lab"
    window.main_tabs.setCurrentWidget(window.lab_page)
    assert window._tab_key() == "lab"
    page = window.lab_page
    assert page.objectName() == "labPage"
    assert page.findChild(type(page.install_extras), "installExtras") is page.install_extras
    assert "experimental" in page.backend_label.text().lower() or "WSL2" in page.backend_label.text()
    _settle(window)


def test_jobs_list_shows_saved_records(qtbot):
    window = _window(qtbot)
    save_job(new_job("merge", names=["alpha"], status="running", progress=0.5))
    window.lab_page.refresh_jobs()
    assert window.lab_page.job_list.count() == 1
    text = window.lab_page.job_list.item(0).text()
    assert "merge" in text and "running" in text
    _settle(window)


def test_extras_button_runs_mocked_pip(qtbot, monkeypatch):
    seen = []

    class Popen:
        def __init__(self, argv, **kwargs):
            seen.append((list(argv), kwargs.get("shell")))
            self.stdout = ["ok\n"]

        def wait(self, timeout=None):
            return 0

        def kill(self):
            return None

    monkeypatch.setattr("waerhouse.lab.deps.subprocess.Popen", Popen)
    monkeypatch.setattr("waerhouse.lab.deps.torch_present", lambda finder=None: True)
    monkeypatch.setattr("waerhouse.lab.deps.missing_packages", lambda finder=None: ["mergekit"])
    window = _window(qtbot)
    window.lab_page.install_extras.click()
    _settle(window)
    assert seen
    argv, shell = seen[0]
    assert shell is False
    assert argv[0] == sys.executable
    assert argv[1:4] == ["-m", "pip", "install"]


def test_wsl_extras_button_does_not_pip_windows(qtbot, monkeypatch):
    seen = []

    class Popen:
        def __init__(self, argv, **kwargs):
            seen.append((list(argv), kwargs.get("shell")))
            self.stdout = ["ok\n"]

        def wait(self, timeout=None):
            return 0

        def kill(self):
            return None

    monkeypatch.setattr("waerhouse.lab.deps.subprocess.Popen", Popen)
    window = _window(qtbot)
    window.lab_page.distro.setText("Ubuntu")
    window.lab_page.install_wsl.click()
    _settle(window)
    assert seen
    argv, shell = seen[0]
    assert shell is False
    assert argv[0] == "wsl.exe"
    assert sys.executable not in argv


def test_merge_is_disabled_when_extras_are_missing(qtbot, monkeypatch):
    monkeypatch.setattr("waerhouse.lab.deps.missing_packages", lambda finder=None: ["mergekit"])
    window = _window(qtbot)
    button = window.lab_page.merge_start
    assert button.isEnabled() is False
    assert "Install Lab extras" in button.toolTip()
    _settle(window)


def test_lab_guide_posts_once(qtbot):
    from tests.test_hero_drawer import _window as hero_window

    window, client = hero_window(qtbot)
    window.main_tabs.setCurrentWidget(window.lab_page)
    window.ask_hero.click()
    _settle(window)
    window.ask_hero.click()
    _settle(window)
    lab_guides = [item for item in client.guides if item == ("dm", "lab")]
    assert lab_guides == [("dm", "lab")]
    assert GUIDES["lab"].splitlines()[0] == "This is the Lab tab."


def _grid_pos(page, index: int) -> tuple[int, int]:
    at = page._grid.indexOf(page._cards[index])
    row, col, _row_span, _col_span = page._grid.getItemPosition(at)
    return row, col


def test_lab_cards_keep_their_height_in_a_small_window(qtbot):
    """A short window must scroll the Lab page, not squash the cards into each other."""
    window = _window(qtbot)
    window.resize(1000, 450)
    window.main_tabs.setCurrentWidget(window.lab_page)
    window.show()
    for _ in range(8):
        QApplication.processEvents()
    page = window.lab_page
    scroll = page.findChild(QScrollArea, "labScroll")
    assert scroll is page.scroll
    assert scroll.widgetResizable() is True
    body = scroll.widget()
    assert body is not None and body.objectName() == "labBody"
    cards = [frame for frame in page.findChildren(QFrame) if frame.property("card") == "true" and body.isAncestorOf(frame)]
    titles = {str(frame.property("cardTitle") or "") for frame in cards}
    assert titles == {
        "Merge",
        "Quantize",
        "Training",
        "Fine-tune (experimental)",
        "Adapters",
        "Evaluate",
        "Eval results",
        "Jobs",
    }
    short = []
    for frame in cards:
        needed = frame.minimumSizeHint().height()
        if frame.height() + 1 < needed:
            short.append((frame.property("cardTitle"), frame.height(), needed))
    assert short == [], short
    # A shorter tile in a tall row must keep its header at the top, not stretched and centered.
    for frame in cards:
        headers = [child for child in frame.findChildren(QLabel) if child.objectName() == "PanelTitle"]
        assert headers, frame.property("cardTitle")
        for header in headers:
            assert header.height() <= header.sizeHint().height() + 2, (
                frame.property("cardTitle"), header.height(), header.sizeHint().height()
            )
            assert header.y() <= frame.layout().contentsMargins().top() + 2
    assert body.height() >= body.minimumSizeHint().height()
    assert scroll.verticalScrollBar().maximum() > 0
    assert page.job_list.minimumHeight() >= 120
    _settle(window)


def test_the_lab_card_grid_follows_the_width(qtbot):
    """Lab uses the same two-column card grid as Eche settings, and drops to one column when narrow."""
    window = _window(qtbot)
    page = window.lab_page
    window.resize(1280, 800)
    window.main_tabs.setCurrentWidget(page)
    window.show()
    for _ in range(8):
        QApplication.processEvents()
    qtbot.waitUntil(lambda: page.columns() == 2, timeout=2000)
    assert _grid_pos(page, 0) == (0, 0)
    assert _grid_pos(page, 1) == (0, 1)
    assert page.card_titles() == [
        "Merge",
        "Quantize",
        "Training",
        "Fine-tune (experimental)",
        "Adapters",
        "Evaluate",
        "Eval results",
        "Jobs",
    ]
    window.resize(480, 800)
    for _ in range(8):
        QApplication.processEvents()
    qtbot.waitUntil(lambda: page.columns() == 1, timeout=2000)
    assert _grid_pos(page, 1) == (1, 0)
    assert page.columns() == 1
    _settle(window)
