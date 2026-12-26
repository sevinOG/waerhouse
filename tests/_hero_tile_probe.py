"""Subprocess probe: the Hero tile stays inside itself at one display scale. Prints one JSON line."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect, Qt  # noqa: E402
from PySide6.QtGui import QRegion  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402

QMessageBox.warning = staticmethod(lambda *a, **k: None)
app = QApplication(sys.argv)
from waerhouse.ui.theme import apply_theme  # noqa: E402

apply_theme(app)

from waerhouse.ui.main_window import MainWindow  # noqa: E402


class Quiet:
    def list_agents(self):
        return [{"id": "main", "name": "Hero", "model": "grok-4", "enabled": True, "avatar_color": "#7c6df2"}]

    def list_rooms(self):
        return [{"id": "dm", "name": "Main", "kind": "dm", "member_ids": ["main"], "sandbox_locked": True}]

    def queue(self):
        return {}

    def get_profile(self):
        return {"onboarded": True, "is_adult": True, "name": "Ada"}

    def get_settings(self):
        return {"main_agent_id": "main"}

    def status(self):
        return {}

    def list_providers(self):
        return []

    def list_devices(self):
        return []

    def local_media_status(self):
        return {"installed": False, "gpu": {"vram_gb": 0}}

    def list_messages(self, *_args, **_kwargs):
        return []


def main() -> None:
    window = MainWindow(Quiet())
    window.show()
    window.main_tabs.setCurrentWidget(window.agents_page)
    for _ in range(40):
        QTest.qWait(10)
        app.processEvents()
    tabs = window.main_tabs
    tile = window.main_card
    outside = []
    for child in tile.findChildren(QWidget):
        if not child.isVisible():
            continue
        mapped = QRect(child.mapTo(tile, QPoint(0, 0)), child.size())
        if not tile.rect().contains(mapped):
            outside.append({"name": child.objectName(), "geo": [mapped.x(), mapped.y(), mapped.width(), mapped.height()],
                            "tile": [tile.rect().width(), tile.rect().height()]})
    report = {
        "left": tabs.cornerWidget(Qt.Corner.TopLeftCorner) is None,
        "right": (
            # redesign: the top tab bar is hidden and Hero sits in the left side menu
            window.ask_hero.parentWidget() is window.nav_rail
            and window.ask_hero.objectName() == "askHero"
            and window.ask_hero.text() == "Hero"
        ),
        "outside": outside,
        "dm": window.main_card_dm.visibleRegion() == QRegion(window.main_card_dm.rect()),
        "settings": window.main_card_settings.visibleRegion() == QRegion(window.main_card_settings.rect()),
        "dm_size": [window.main_card_dm.width(), window.main_card_dm.height()],
        "settings_size": [window.main_card_settings.width(), window.main_card_settings.height()],
    }
    print(json.dumps(report))
    window.close()
    ok = report["left"] and report["right"] and not outside and report["dm"] and report["settings"]
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
