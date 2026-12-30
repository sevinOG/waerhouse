"""Side-menu tabs: drag to reorder (order persists) and drag out to open a standalone app."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QLabel

from waerhouse import standalone as sa


# --- order persistence -----------------------------------------------------------------

def test_merge_keeps_saved_order_and_places_new_tabs_beside_default_neighbours():
    default = ["chat", "agents", "eche", "resources", "models", "lab", "trade", "settings"]
    saved = ["lab", "chat", "gone", "agents", "agents"]
    merged = sa.merge_tab_order(default, saved)
    assert merged[:3] == ["lab", "chat", "agents"]
    assert "gone" not in merged
    assert sorted(merged) == sorted(default)
    # new tabs keep their default place relative to the tabs around them
    assert merged.index("eche") > merged.index("agents")
    assert merged[-1] == "settings"


def test_merge_without_saved_order_is_the_default():
    default = ["chat", "agents", "settings"]
    assert sa.merge_tab_order(default, []) == default
    assert sa.merge_tab_order(default, None) == default


def test_absent_tabs_keep_their_remembered_place():
    previous = ["chat", "media", "agents", "settings"]
    stored = sa.keep_absent_keys(["agents", "chat", "settings"], previous)
    assert stored == ["agents", "chat", "media", "settings"]
    assert sa.merge_tab_order(["chat", "agents", "media", "settings"], stored) == ["agents", "chat", "media", "settings"]


def test_tab_order_round_trips_through_the_settings_file(tmp_path):
    path = tmp_path / "ui_tab_order.json"
    assert sa.load_tab_order(path) == []
    sa.save_tab_order(["lab", "chat"], path)
    assert sa.load_tab_order(path) == ["lab", "chat"]
    path.write_text("{not json", encoding="utf-8")
    assert sa.load_tab_order(path) == []


# --- drag-out decision -----------------------------------------------------------------

def _trade_dir(tmp_path: Path, installed: bool) -> Path:
    folder = tmp_path / "Trade"
    folder.mkdir()
    if installed:
        (folder / "launch_trade.pyw").write_text("# launcher\n", encoding="utf-8")
    return folder


def _trade_spec(folder: Path) -> sa.StandaloneSpec:
    return sa.StandaloneSpec(
        key="trade", label="Trade", launch=("{pythonw}", "{dir}/launch_trade.pyw"),
        cwd="{dir}", detect=("{dir}/launch_trade.pyw",), repo="owner/private-app", private=True,
        app_dir=str(folder),
    )


def test_drag_out_decision_installed_missing_and_no_standalone(tmp_path):
    installed = _trade_spec(_trade_dir(tmp_path, True))
    missing = _trade_spec(_trade_dir(tmp_path / "other", False) if (tmp_path / "other").mkdir() is None else tmp_path)
    assert installed.installed()
    assert not missing.installed()
    assert sa.decide_drag_out(installed) == sa.LAUNCH
    assert sa.decide_drag_out(missing) == sa.OFFER_INSTALL
    assert sa.decide_drag_out(None) == sa.SNAP_BACK
    assert sa.decide_drag_out(installed, already_out=True) == sa.ALREADY_OUT


def test_extension_manifest_standalone_fields_are_parsed(tmp_path):
    from waerhouse.extensions import extension_from_manifest

    manifest = {
        "id": "notes",
        "label": "Notes",
        "base_url": "http://127.0.0.1:18500",
        "standalone": {
            "launch": ["{pythonw}", "{dir}/launch_notes.pyw"],
            "detect": ["launch_notes.pyw"],
            "install_url": "https://example.com/notes",
        },
    }
    ext = extension_from_manifest(manifest, base_dir=tmp_path)
    spec = sa.spec_for_extension(ext)
    assert spec is not None and spec.key == "notes"
    assert spec.app_dir == str(tmp_path)
    assert not spec.installed()
    (tmp_path / "launch_notes.pyw").write_text("", encoding="utf-8")
    assert spec.installed()
    assert spec.download_url() == "https://example.com/notes"
    plain = extension_from_manifest({"id": "plain", "label": "Plain", "base_url": "http://127.0.0.1:1"})
    assert sa.spec_for_extension(plain) is None
    assert sa.decide_drag_out(sa.spec_for_extension(plain)) == sa.SNAP_BACK


def test_trade_without_declared_standalone_uses_its_launcher(tmp_path, monkeypatch):
    folder = _trade_dir(tmp_path, True)
    monkeypatch.setenv("TRADE_APP_DIR", str(folder))
    from waerhouse.extensions import Extension

    spec = sa.spec_for_extension(Extension(id="trade", label="Trade", base_url="http://127.0.0.1:18421"))
    assert spec is not None and spec.private
    assert spec.installed()
    assert spec.download_url() == ""


def test_download_urls_never_carry_credentials():
    assert sa.safe_install_url("https://user:secret@example.com/x") == ""
    assert sa.safe_install_url("file:///etc/passwd") == ""
    assert sa.safe_install_url("https://example.com/x") == "https://example.com/x"


# --- launch arguments ------------------------------------------------------------------

def test_launch_uses_pythonw_and_hidden_console_flags(tmp_path, monkeypatch):
    spec = _trade_spec(_trade_dir(tmp_path, True))
    calls = []

    class Proc:
        pid = 4321

    def fake_popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return Proc()

    monkeypatch.setattr(sa, "hidden_kwargs", lambda nt=None: {"creationflags": 0x08000000})
    sa.launch_standalone(spec, popen=fake_popen)
    argv, kwargs = calls[0]
    assert Path(argv[0]).name.lower() != "python.exe"
    # The manifest joins {dir} with a forward slash; Windows accepts either separator.
    assert Path(argv[1]) == tmp_path / "Trade" / "launch_trade.pyw"
    assert kwargs["creationflags"] == 0x08000000
    assert kwargs["cwd"] == str(tmp_path / "Trade")
    assert kwargs["stdout"] == subprocess.DEVNULL
    assert not any(str(a).lower().endswith(".bat") for a in argv)


def test_python_exe_in_a_manifest_is_swapped_for_pythonw(tmp_path, monkeypatch):
    monkeypatch.setattr(sa.os, "name", "nt")
    spec = sa.StandaloneSpec(key="x", label="X", launch=("C:/Py/python.exe", "app.pyw"), app_dir=str(tmp_path))
    assert spec.resolved_launch()[0].lower().endswith("pythonw.exe")


def test_bat_launchers_are_refused(tmp_path):
    spec = sa.StandaloneSpec(key="x", label="X", launch=("{dir}/RUN.bat",), app_dir=str(tmp_path))
    assert spec.launch_problem()
    with pytest.raises(RuntimeError):
        sa.launch_standalone(spec, popen=lambda *a, **k: None)


def test_new_launch_code_hides_its_console():
    text = Path(sa.__file__).read_text(encoding="utf-8")
    assert "hidden_kwargs()" in text
    assert ".bat" not in text.split("def launch_standalone")[1]


# --- UI --------------------------------------------------------------------------------

class _QuietClient:
    def list_agents(self):
        return []

    def list_rooms(self):
        return []

    def get_profile(self):
        return {"onboarded": True, "is_adult": True, "name": "Ada"}

    def get_settings(self):
        return {}



def _window(qtbot):
    from waerhouse.ui.main_window import MainWindow

    window = MainWindow(_QuietClient())
    qtbot.addWidget(window)
    window.resize(1100, 720)
    window.show()
    qtbot.waitExposed(window)
    return window


def _drag(qtbot, button, end_global: QPoint, mid_global: QPoint | None = None):
    start = button.rect().center()
    qtbot.mousePress(button, Qt.MouseButton.LeftButton, pos=start)
    start_global = button.mapToGlobal(start)
    steps = [mid_global] if mid_global is not None else []
    steps.append(end_global)
    for g in steps:
        qtbot.mouseMove(button, pos=start + (g - start_global))
    qtbot.mouseRelease(button, Qt.MouseButton.LeftButton, pos=start + (end_global - start_global))


def _button(window, key):
    for b in window.nav_rail.items.values():
        if getattr(b, "tab_key", "") == key:
            return b
    raise AssertionError(key)


def test_dragging_a_tab_within_the_menu_reorders_and_persists(qtbot):
    window = _window(qtbot)
    rail = window.nav_rail
    before = rail.ordered_keys()
    assert before[0] == "chat"
    lab = _button(window, "lab")
    chat = _button(window, "chat")
    target = chat.mapToGlobal(QPoint(chat.width() // 2, 2))
    _drag(qtbot, lab, target)
    after = rail.ordered_keys()
    assert after[0] == "lab"
    assert sorted(after) == sorted(before)
    assert sa.load_tab_order() == after or sa.load_tab_order()[: len(after)] == after
    # survives a rebuild, like a restart
    rail.saved_order = sa.load_tab_order()
    rail.rebuild()
    assert rail.ordered_keys() == after
    assert window.main_tabs.currentWidget() is window.chat_page  # a drag does not switch tabs


def test_dragging_a_plain_tab_outside_the_window_snaps_back(qtbot):
    window = _window(qtbot)
    before = window.nav_rail.ordered_keys()
    chat = _button(window, "chat")
    outside = window.mapToGlobal(QPoint(window.width() + 200, 100))
    _drag(qtbot, chat, outside)
    qtbot.wait(10)
    assert window.nav_rail.ordered_keys() == before
    assert window._popped_tabs == {}


def test_dragging_eche_out_when_not_installed_offers_install(qtbot, monkeypatch):
    window = _window(qtbot)
    seen = []
    monkeypatch.setattr(window, "_offer_standalone_install", lambda spec: seen.append(spec.key) or "")
    monkeypatch.setattr(sa, "eche_managed_installed", lambda: False)
    eche = _button(window, "eche")
    outside = window.mapToGlobal(QPoint(window.width() + 200, 100))
    _drag(qtbot, eche, outside)
    qtbot.wait(20)
    assert seen == ["eche"]
    assert window._popped_tabs == {}


class _FakeProc:
    pid = 4242

    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


def _fake_eche_gui(monkeypatch, calls, lock_ok=True):
    from waerhouse.eche import gui_app

    class Lock:
        def __init__(self, home):
            self.released = False

        def acquire(self):
            calls.append("lock")
            return lock_ok

        def release(self):
            self.released = True
            calls.append("unlock")

    proc = _FakeProc()
    monkeypatch.setattr(gui_app, "ensure_gui", lambda home, **k: calls.append("ensure_gui"))
    monkeypatch.setattr(gui_app, "launch_gui", lambda home, **k: calls.append("launch_gui") or proc)
    monkeypatch.setattr(gui_app, "WindowLock", Lock)
    monkeypatch.setattr(gui_app, "write_state", lambda home, **k: calls.append(("state", k.get("resume_hosted"))))
    monkeypatch.setattr(gui_app, "clear_state", lambda home: calls.append("clear_state"))
    return proc


class _EcheClient:
    def __init__(self, running):
        self.running = running
        self.calls = []

    def list_agents(self):
        return []

    def list_rooms(self):
        return []

    def get_profile(self):
        return {"onboarded": True, "is_adult": True, "name": "Ada"}

    def get_settings(self):
        return {}

    def eche_status(self):
        return {"running": self.running, "installed": True}

    def eche_stop(self):
        self.calls.append("stop")
        self.running = False
        return {}

    def eche_start(self):
        self.calls.append("start")
        self.running = True
        return {}


def _eche_window_setup(qtbot, monkeypatch, running):
    from waerhouse.ui.main_window import MainWindow

    client = _EcheClient(running)
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.resize(1100, 720)
    window.show()
    calls = []
    proc = _fake_eche_gui(monkeypatch, calls)
    monkeypatch.setattr(sa, "eche_managed_installed", lambda: True)
    return window, client, calls, proc


def test_dragging_eche_out_opens_eches_window_and_shows_placeholder(qtbot, monkeypatch):
    window, client, calls, proc = _eche_window_setup(qtbot, monkeypatch, running=False)
    eche = _button(window, "eche")
    outside = window.mapToGlobal(QPoint(window.width() + 200, 100))
    _drag(qtbot, eche, outside)
    qtbot.wait(20)
    assert "launch_gui" in calls and "lock" in calls
    assert client.calls == []  # hosted Eche was not running, nothing to stop
    assert "eche" in window._popped_tabs
    placeholder = window._popped_tabs["eche"][1]
    assert window.main_tabs.indexOf(placeholder) >= 0
    assert window.main_tabs.indexOf(window.eche_page) < 0
    proc.code = 0  # the window closes: the tab comes back and the lock is released
    window._check_popped_tabs()
    assert "eche" not in window._popped_tabs
    assert window.main_tabs.indexOf(window.eche_page) >= 0
    assert "unlock" in calls
    assert "start" not in client.calls


def test_eche_window_replaces_running_hosted_eche_and_restores_it_after(qtbot, monkeypatch):
    window, client, calls, proc = _eche_window_setup(qtbot, monkeypatch, running=True)
    assert window._launch_standalone(sa.eche_spec())
    assert client.calls == ["stop"]
    assert calls.index("stop" if "stop" in calls else "lock") < calls.index("launch_gui")
    assert ("state", True) in calls
    proc.code = 0
    window._check_popped_tabs()
    assert client.calls == ["stop", "start"]
    assert "unlock" in calls


def test_bring_back_while_eche_window_open_keeps_lock_until_it_closes(qtbot, monkeypatch):
    window, client, calls, proc = _eche_window_setup(qtbot, monkeypatch, running=True)
    assert window._launch_standalone(sa.eche_spec())
    placeholder = window._popped_tabs["eche"][1]
    placeholder.bring_back_btn.click()
    assert "eche" not in window._popped_tabs
    assert window.main_tabs.indexOf(window.eche_page) >= 0
    assert "unlock" not in calls and "start" not in client.calls
    proc.code = 0
    window._check_popped_tabs()
    assert "unlock" in calls
    qtbot.waitUntil(lambda: client.calls == ["stop", "start"], timeout=3000)


def test_eche_window_not_opened_when_data_lock_is_held(qtbot, monkeypatch):
    window, client, calls, proc = _eche_window_setup(qtbot, monkeypatch, running=False)
    from waerhouse.eche import gui_app

    class Busy:
        def __init__(self, home):
            pass

        def acquire(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(gui_app, "WindowLock", Busy)
    assert not window._launch_standalone(sa.eche_spec())
    assert "launch_gui" not in calls
    assert "eche" not in window._popped_tabs


def test_install_dialog_for_private_trade_offers_the_download_page(qtbot, tmp_path):
    from waerhouse.ui.tab_popout import StandaloneInstallDialog

    spec = _trade_spec(tmp_path / "nowhere")
    dialog = StandaloneInstallDialog(spec)
    qtbot.addWidget(dialog)
    assert dialog.download_btn is not None
    assert "private" in " ".join(l.text() for l in dialog.findChildren(QLabel))
    dialog.download_btn.click()
    assert dialog.choice == "download"
