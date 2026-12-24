"""Dark slate theme. Corners are 6px on cards, buttons, inputs, combos, the composer and a hovered or selected tab. A status dot stays 2px, and a message color bar stays square."""

from __future__ import annotations

import os
import sys

APP_NAME = "Waerhouse"
APP_VERSION = "1.0.0"
APP_TITLE = f"{APP_NAME} v{APP_VERSION}"

BG = "#0f1117"
BG_ALT = "#12151d"
BG_ELEVATED = "#161922"
BG_INPUT = "#0c0e14"
BORDER = "#262b38"
BORDER_LIGHT = "#323848"
BORDER_FOCUS = "#7c6df2"
TEXT = "#E4E4EA"
TEXT_MUTED = "#85869A"
TEXT_DIM = "#5F6070"
TEXT_BRIGHT = "#F4F4F8"
ACCENT = "#7c6df2"
ACCENT_HOVER = "#6b5ce0"
ACCENT_SOFT = "#a99ff7"
DANGER = "#2A181C"
DANGER_BORDER = "#5A2836"
DANGER_TEXT = "#E0B0B8"
SUCCESS = "#1E3328"
SUCCESS_BORDER = "#2F5C44"
SUCCESS_TEXT = "#A8D0B8"
AMBER = "#C48A2A"

APP_STYLESHEET = f"""
* {{
    font-family: "Segoe UI", "Segoe UI Variable", sans-serif;
    font-size: 13px;
}}
QMainWindow, QWidget, QDialog {{
    background-color: {BG};
    color: {TEXT};
}}
QToolTip {{
    background-color: {BG_ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px 8px;
}}
QLabel {{
    color: {TEXT};
    background: transparent;
}}
QLabel#Title {{
    color: {TEXT_BRIGHT};
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.6px;
}}
QLabel#PanelTitle {{
    color: {ACCENT_SOFT};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
}}
QLabel#Muted {{
    color: {TEXT_MUTED};
    font-size: 12px;
}}
QLabel#StatusDot {{
    border-radius: 2px;
    background-color: {ACCENT};
    min-width: 8px;
    max-width: 8px;
    min-height: 8px;
    max-height: 8px;
}}
QPushButton {{
    background-color: {BG_ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER_LIGHT};
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 18px;
}}
QPushButton:hover {{
    border-color: {ACCENT};
}}
QPushButton:disabled {{
    color: {TEXT_DIM};
    border-color: {BORDER};
}}
QPushButton#primary {{
    background-color: {ACCENT};
    border-color: {ACCENT_HOVER};
    color: {TEXT_BRIGHT};
    font-weight: 600;
}}
QPushButton#primary:hover {{
    background-color: {ACCENT_HOVER};
}}
QPushButton#danger {{
    background-color: {DANGER};
    border-color: {DANGER_BORDER};
    color: {DANGER_TEXT};
}}
QPushButton#toolHistoryButton {{
    padding: 0px;
    min-height: 0px;
    background-color: transparent;
    border: 1px solid {BORDER};
}}
QPushButton#ghost {{
    background-color: transparent;
    border: 1px solid {BORDER_LIGHT};
}}
QLineEdit, QTextEdit, QPlainTextEdit, QListWidget, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_INPUT};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 8px;
    selection-background-color: {ACCENT};
    selection-color: {TEXT_BRIGHT};
}}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{
    border: 1px solid {BORDER_FOCUS};
}}
QLineEdit[invalid="true"], QTextEdit[invalid="true"], QPlainTextEdit[invalid="true"], QComboBox[invalid="true"], QSpinBox[invalid="true"], QDoubleSpinBox[invalid="true"] {{
    border: 1px solid {DANGER_BORDER};
}}
QListWidget {{
    outline: none;
    padding: 0px;
}}
QListWidget::item {{
    padding: 8px 10px;
    margin: 0px;
}}
QListWidget::item:selected {{
    background-color: {BG_ELEVATED};
    color: {TEXT_BRIGHT};
    border-left: 2px solid {ACCENT};
}}
QListWidget::item:hover {{
    background-color: {BG_ALT};
}}
QCheckBox {{
    color: {TEXT};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {BORDER_LIGHT};
    background: {BG_INPUT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT_HOVER};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: {BG};
    width: 8px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_LIGHT};
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QSplitter::handle {{
    background-color: {BORDER};
}}
QTabWidget#mainTabs::pane {{
    border: none;
    border-top: 1px solid {BORDER};
    background: {BG};
}}
QTabBar::tab {{
    background: transparent;
    color: {TEXT_MUTED};
    padding: 7px 16px;
    border: none;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:hover {{
    color: {TEXT};
    border-radius: 6px;
}}
QTabBar::tab:selected {{
    color: {TEXT_BRIGHT};
    border-bottom: 2px solid {ACCENT};
    border-radius: 6px;
}}
QFrame[card="true"] {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
QFrame#Side, QFrame#Rail {{
    background-color: {BG_ALT};
    border: none;
}}
QFrame#Composer {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
QFrame#Bubble {{
    background-color: {BG_ALT};
    border: none;
}}
QFrame#replyQuote {{
    background-color: {BG};
    border: none;
    border-left: 2px solid {ACCENT};
}}
QFrame#replyQuote:hover {{
    background-color: {BG_ELEVATED};
}}
QLabel#replyQuoteText, QLabel#replyTarget {{
    color: {TEXT_MUTED};
    background: transparent;
}}
QLabel#replyThumb {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_LIGHT};
}}
QFrame#ToolLine {{
    background-color: {BG};
    border: none;
}}
QMessageBox {{
    background-color: {BG_ELEVATED};
}}
QWidget#windowTitleBar {{
    background-color: {BG};
    border-bottom: 1px solid {BORDER};
}}
QLabel#windowTitleLabel {{
    color: {TEXT};
    font-weight: 600;
    background: transparent;
}}
QPushButton#windowTrayBtn, QPushButton#windowMinBtn, QPushButton#windowMaxBtn, QPushButton#windowCloseBtn {{
    background: transparent;
    border: none;
    border-radius: 0px;
    padding: 0px;
    min-height: 32px;
    max-height: 36px;
    min-width: 46px;
    max-width: 46px;
    color: {TEXT};
    font-size: 14px;
}}
QPushButton#windowTrayBtn:hover, QPushButton#windowMinBtn:hover, QPushButton#windowMaxBtn:hover {{
    background-color: {BORDER_LIGHT};
}}
QPushButton#windowCloseBtn:hover {{
    background-color: #e81123;
    color: #ffffff;
}}
"""


def icon_path() -> str | None:
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = os.path.dirname(here)
    candidates = [
        os.path.join(pkg, "assets", "icon.png"),
        os.path.join(os.path.dirname(pkg), "assets", "icon.png"),
    ]
    if getattr(sys, "frozen", False):
        candidates.insert(0, os.path.join(os.path.dirname(sys.executable), "assets", "icon.png"))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def apply_theme(app) -> None:
    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Waerhouse.App.1")
        except Exception:
            pass
    app.setStyle("Fusion")
    from waerhouse.ui.window_guard import install_wheel_guard

    install_wheel_guard(app)  # the wheel scrolls a window; it never changes a dropdown, spin box or slider
    app.setStyleSheet(APP_STYLESHEET)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    path = icon_path()
    if not path:
        return
    try:
        from PySide6.QtGui import QIcon

        app.setWindowIcon(QIcon(path))
    except Exception:
        pass
