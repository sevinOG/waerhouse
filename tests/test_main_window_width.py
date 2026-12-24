"""The main window can shrink to a laptop-sized width even with the reply bar and a full row of attachments showing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MAX_MIN_WIDTH = 900


@pytest.mark.parametrize("scale", ["1", "1.25"])
def test_main_window_minimum_width_with_reply_bar_and_attachments(scale):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR=scale,
               QT_SCALE_FACTOR_ROUNDING_POLICY="PassThrough", PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, str(ROOT / "tests" / "_window_probe.py")], env=env, cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["attach_visible"] and report["reply_visible"] and report["attachments"] >= 4
    assert report["min_width"] <= MAX_MIN_WIDTH, f"minimum width {report['min_width']}: {report['tree']}"


def test_elided_label_keeps_its_text_and_asks_for_little_room(qtbot):
    from waerhouse.ui.layout_fit import ElidedLabel

    text = "A room with a very long name " * 6
    label = ElidedLabel(text)
    qtbot.addWidget(label)
    label.resize(120, 24)
    label.show()
    assert label.text() == text and label.toolTip() == text
    assert label.minimumSizeHint().width() <= 40 < label.sizeHint().width()
    assert not label.grab().isNull()  # paints (elided) without error


def test_default_window_size_is_cut_to_the_screen(qtbot, monkeypatch):
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication

    from waerhouse.ui import main_window as mw

    class Screen:
        def availableGeometry(self):
            return QRect(0, 0, 1000, 600)

    monkeypatch.setattr(QApplication, "primaryScreen", staticmethod(lambda: Screen()))
    assert mw.fit_to_screen(1200, 760) == (976, 576)
    assert mw.fit_to_screen(800, 500) == (800, 500)
