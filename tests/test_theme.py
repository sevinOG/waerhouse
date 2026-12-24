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
    assert theme.BG == "#0f1117"
    assert theme.BG_ALT == "#12151d"
    assert theme.BG_ELEVATED == "#161922"
    assert theme.BG_INPUT == "#0c0e14"
    assert theme.BORDER == "#262b38"
    assert theme.BORDER_LIGHT == "#323848"
    assert theme.ACCENT == "#7c6df2"
    assert theme.BORDER_FOCUS == theme.ACCENT
    assert theme.ACCENT_HOVER == "#6b5ce0"
    assert theme.ACCENT_SOFT == "#a99ff7"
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
    assert any(item[1][:3] == (7, 9, 13) for item in colors)
