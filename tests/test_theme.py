"""Slate theme: 6px on controls, 2px on a status dot."""

from __future__ import annotations

import re

from PIL import Image

from waerhouse.paths import package_dir
from waerhouse.ui import theme


def test_border_radius_is_sharp():
    found = [int(value) for value in re.findall(r"border-radius:\s*(\d+)px", theme.APP_STYLESHEET)]
    assert 6 in found
    assert 2 in found
    assert "* {" in theme.APP_STYLESHEET
    star = theme.APP_STYLESHEET.split("* {", 1)[1].split("}", 1)[0]
    assert "border-radius" not in star
    assert theme.BG == "#0b0d13"
    assert theme.BG_ALT == "#0e1018"
    assert theme.BG_ELEVATED == "#1b1826"
    assert theme.BG_INPUT == "#0d0c14"
    assert theme.BORDER == "#28263b"
    assert theme.BORDER_LIGHT == "#35324a"
    assert theme.ACCENT == "#8b5cf6"
    assert theme.BORDER_FOCUS == theme.ACCENT
    assert theme.ACCENT_HOVER == "#7c4fe0"
    assert theme.ACCENT_SOFT == "#b4a4fa"
    assert 'QFrame[card="true"]' in theme.APP_STYLESHEET
    assert "[invalid=\"true\"]" in theme.APP_STYLESHEET
    assert "QTabWidget#mainTabs::pane" in theme.APP_STYLESHEET
    assert "Segoe UI" in theme.APP_STYLESHEET


def test_icon_is_a_mark():
    path = package_dir() / "assets" / "icon.png"
    assert path.is_file()
    image = Image.open(path)
    assert image.size == (256, 256)
    colors = image.getcolors(maxcolors=200000)
    assert any(item[1][:3] == (139, 92, 246) for item in colors)
    assert any(item[1][:3] == (11, 13, 19) for item in colors)
