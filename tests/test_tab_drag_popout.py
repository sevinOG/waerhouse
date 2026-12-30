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
        cwd="{dir}", detect=("{dir}/launch_trade.pyw",), repo="sevinOG/trade", private=True,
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
    assert spec is not None and not spec.private and spec.can_auto_install()
    assert spec.installed()
    assert spec.download_url() == "https://github.com/sevinOG/trade"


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