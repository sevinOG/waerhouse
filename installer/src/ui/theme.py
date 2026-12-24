"""Installer look, matched to the Waerhouse app palette (waerhouse/ui/theme.py)."""

BG = "#0f1117"
BG_ELEVATED = "#161922"
BG_INPUT = "#0c0e14"
BORDER = "#262b38"
BORDER_FOCUS = "#7c6df2"
TEXT = "#E4E4EA"
TEXT_MUTED = "#85869A"
ACCENT = "#7c6df2"
ACCENT_HOVER = "#6b5ce0"
DANGER_TEXT = "#E0B0B8"

STYLESHEET = f"""
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-size: 13px;
}}
QLabel#TitleLabel {{
    font-size: 24px;
    font-weight: 800;
    letter-spacing: 1px;
}}
QLabel#MutedLabel {{
    color: {TEXT_MUTED};
}}
QFrame#Card {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QLineEdit, QPlainTextEdit {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px;
    selection-background-color: {ACCENT};
}}
QLineEdit:focus {{
    border: 1px solid {BORDER_FOCUS};
}}
QPushButton {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 7px 16px;
}}
QPushButton:hover {{
    border: 1px solid {BORDER_FOCUS};
}}
QPushButton:disabled {{
    color: {TEXT_MUTED};
}}
QPushButton#Primary {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT};
    color: white;
    font-weight: 600;
}}
QPushButton#Primary:hover {{
    background-color: {ACCENT_HOVER};
}}
QProgressBar {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    text-align: center;
    height: 16px;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 5px;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {BORDER};
    border-radius: 3px;
    background: {BG_INPUT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
}}
"""
