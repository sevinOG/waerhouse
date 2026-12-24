"""Run in a subprocess (QT_SCALE_FACTOR set first): the main window's minimum width with the reply bar, the attachment
chips and a long status line showing. Prints JSON {min_width, screen, chain, ...}."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402

QMessageBox.warning = staticmethod(lambda *a, **k: None)
app = QApplication(sys.argv)
from waerhouse.ui.theme import apply_theme  # noqa: E402

apply_theme(app)

from tests.test_ui import _host  # noqa: E402
from waerhouse.client import HostClient  # noqa: E402
from waerhouse.ui.main_window import MainWindow  # noqa: E402


def png(size=(64, 48)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, "red").save(buf, "PNG")
    return buf.getvalue()


def settle(ms=400):
    for _ in range(ms // 10):
        QTest.qWait(10)
        app.processEvents()


def widest(widget: QWidget, depth=0, limit=1, rows=None):
    """Children (and so on, down) whose minimumSizeHint is the biggest part of their parent's: the inflating chain."""
    rows = [] if rows is None else rows
    best, best_w = None, -1
    for child in widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
        if not child.isVisibleTo(widget):
            continue
        w = child.minimumSizeHint().width()
        if child.minimumWidth() > w:
            w = child.minimumWidth()
        if w > best_w:
            best, best_w = child, w
    if best is not None:
        rows.append({"depth": depth, "class": type(best).__name__, "name": best.objectName(), "min_hint": best_w,
                     "text": (best.text()[:40] if hasattr(best, "text") and callable(best.text) else "")})
        widest(best, depth + 1, limit, rows)
    return rows


def tree(widget, depth=0, rows=None):
    rows = [] if rows is None else rows
    for child in widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
        if child.isVisibleTo(widget):
            rows.append((depth, type(child).__name__, child.objectName(), child.minimumSizeHint().width(), child.minimumWidth()))
            if depth < 2:
                tree(child, depth + 1, rows)
    return rows


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    host = _host(tmp)
    try:
        client = HostClient(host.base_url(), host.token)
        agents = [client.create_agent(name=n, kind="chat", reply_mode="always", provider_id="xai", model="grok-4",
                                      personality="Be brief.") for n in ("Ada", "Bram", "Cora")]
        client.create_room("A room with a fairly long name to see how it behaves", [a["id"] for a in agents])
        window = MainWindow(client)
        window.show()
        settle(800)
        client.get_media = lambda media_id: (png(), "image/png")
        window._media_ok = True
        rooms = client.list_rooms()
        window._room_id = rooms[0]["id"]
        window.set_reply_target({"speaker_id": agents[0]["id"], "speaker_name": "Ada with a long agent name",
                                 "media_id": "m1", "media_kind": "image"})
        from waerhouse.attachments import MAX_ATTACHMENTS

        window._add_pending([{"name": f"p{i}.png", "mime": "image/png", "raw": png()} for i in range(MAX_ATTACHMENTS)])
        settle(800)
        hint = window.minimumSizeHint().width()
        screen = app.primaryScreen()
        out = {"scale": os.environ.get("QT_SCALE_FACTOR", "1"), "min_width": hint, "min_size_width": window.minimumWidth(),
               "attachments": len(window._pending), "attach_visible": window.attach_bar.isVisibleTo(window),
               "reply_visible": not window.reply_label.isHidden(),
               "screen": [screen.availableGeometry().width(), screen.availableGeometry().height()], "dpr": screen.devicePixelRatio(),
               "chain": widest(window.centralWidget()) if window.centralWidget() else []}
        cw = window.centralWidget()
        out["central"] = cw.minimumSizeHint().width() if cw else None
        out["tree"] = tree(cw) if cw else []
        out["other_children"] = [(type(c).__name__, c.objectName(), c.minimumSizeHint().width()) for c in window.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)]
        print(json.dumps(out))
        window.close()
    finally:
        host.stop()


main()
