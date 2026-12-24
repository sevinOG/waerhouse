"""Run in a subprocess (QT_SCALE_FACTOR set before Qt starts): lay the dialogs out at several widths and print the problems as JSON."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
scale = float(os.environ.get("PROBE_FONT_SCALE", "1"))

from PySide6.QtWidgets import QApplication, QMessageBox, QScrollArea, QWidget  # noqa: E402

QMessageBox.warning = staticmethod(lambda *a, **k: None)  # the offline client fails every call

app = QApplication(sys.argv)
from waerhouse.ui.theme import apply_theme  # noqa: E402

apply_theme(app)
import re  # noqa: E402

# Text bigger relative to the window, as with a large Windows text-size setting on top of the display scale.
extra = float(os.environ.get("PROBE_TEXT", "1.0"))
app.setStyleSheet(re.sub(r"font-size: (\d+)px", lambda m: "font-size: %dpx" % round(int(m.group(1)) * extra), app.styleSheet()))
font = app.font()
app.setFont(font)

from waerhouse.ui.dialogs import AgentEditor, ProvidersDialog, SettingsDialog  # noqa: E402
from waerhouse.ui.layout_fit import overflow_report  # noqa: E402
from waerhouse.ui.media_browser import MediaBrowser  # noqa: E402
from waerhouse.ui.onboarding import OnboardingDialog  # noqa: E402


class _Client:
    def __getattr__(self, name):
        def call(*a, **k):
            raise RuntimeError("offline probe")
        return call


LONG = "Wan 2.2 TI2V-5B (34.2 GB download, 1280x704 at 24 fps, about 30 minutes for 5 seconds)"
problems: list[str] = []


def settle():
    """Let the layout come to rest: events run until the sizes of every visible widget stay the same for a few turns in a
    row. A fixed handful of turns was enough on a quiet machine, but a loaded one delivers the window's resize and the
    first layout a few turns later, and the check then read a half-finished layout (a combo at its full text width)."""
    from PySide6.QtTest import QTest

    def shape():
        return tuple((w.objectName(), w.width(), w.height()) for w in app.allWidgets() if w.isVisible())

    last, same = None, 0
    for _ in range(300):
        QTest.qWait(10)
        app.processEvents()
        now = shape()
        same = same + 1 if now == last else 0
        last = now
        if same >= 5:
            return


def check_scroll(name, dialog, scroll: QScrollArea):
    content = scroll.widget()
    vp = scroll.viewport().width()
    if abs(content.width() - vp) > 1:
        problems.append(f"{name}: content {content.width()} != viewport {vp}")
    if content.minimumSizeHint().width() > vp:
        problems.append(f"{name}: content minimum {content.minimumSizeHint().width()} > viewport {vp}")
    if scroll.horizontalScrollBar().maximum() > 0 or scroll.horizontalScrollBar().isVisible():
        problems.append(f"{name}: horizontal scrolling")
    gutter = 6
    for child in content.findChildren(QWidget):
        if not child.isVisibleTo(content) or child.width() <= 0:
            continue
        right = child.mapTo(content, child.rect().topRight()).x()
        if right > content.width() - gutter + 1:
            problems.append(f"{name}: {type(child).__name__}#{child.objectName()} '{getattr(child, 'text', lambda: '')()[:30] if hasattr(child, 'text') and callable(child.text) else ''}' right {right} passes {content.width() - gutter} w={child.width()} min={child.minimumSizeHint().width()} hint={child.sizeHint().width()}")
        if child.mapTo(content, child.rect().topLeft()).x() < 0:
            problems.append(f"{name}: {type(child).__name__}#{child.objectName()} starts left of the content")


def run_settings(width):
    d = SettingsDialog(_Client())
    for t in list(d._threads):
        t.wait(2000)
    d.xai_check_model.setText("grok-4-fast-non-reasoning-with-a-very-long-model-name")
    d.local_check_model.setText("qwen2.5vl:7b-instruct-q4_K_M-and-then-some-more-text")
    d.models_dir.setText("C:\\Users\\someone\\AppData\\Local\\Waerhouse\\models\\and\\a\\very\\deep\\folder\\path")
    d.data_dir.setText("C:\\Users\\someone\\AppData\\Local\\Waerhouse\\" + "x" * 80)
    d._apply_local_status({"installed": False, "gpu": {"name": "AMD Radeon RX 7900 XTX with a long name", "vram_gb": 24},
                           "free_disk_gb": 200, "models_drive": "C:", "gpu_safe_mode": True})
    d.model_note.setText(LONG * 2)
    d.resize(width, 640)
    d.show()
    settle()
    check_scroll(f"settings@{width}", d, d.scroll)
    if d.local_progress.isVisibleTo(d):
        problems.append(f"settings@{width}: the empty install log is shown")
    d._show_progress("line one\nline two")
    settle()
    if not d.local_progress.isVisibleTo(d):
        problems.append(f"settings@{width}: the install log stays hidden with output")
    check_scroll(f"settings+log@{width}", d, d.scroll)
    if os.environ.get("PROBE_SHOT"):
        d.grab().save(os.environ["PROBE_SHOT"] + f"-settings-{width}.png")
    d.close()


def run_agent(width):
    d = AgentEditor(_Client(), {"id": "a", "name": "An agent", "toolsets_v": 1, "tool_media": True, "tool_search": True})
    for t in list(d._threads):
        t.wait(2000)
    panel = d.gen_panel
    panel.video_repo.setText("Wan-AI/Wan2.2-TI2V-5B-Diffusers-custom-and-very-long-repository-name")
    panel.image_repo.setText("someone/a-very-long-custom-image-model-repository-name-for-the-check")
    panel.video_preset.addItem(LONG, "long")
    panel.apply_status({"installed": True, "gpu": {"name": "AMD Radeon", "vram_gb": 24}, "free_disk_gb": 100,
                        "gpu_safe_mode": True, "present": {"image": {}, "video": {}}})
    panel.wan_estimate.setText("About 22 minutes for a 15 second video in 5 parts (safe mode caps each part at 49 frames). " * 2)
    panel.download_status.setText("Downloading wan-2.2-ti2v-5b: 12.3 of 34.2 GB (36%), a long progress line for the check")
    panel._form.setRowVisible(panel.download_status, True)
    d.resize(width, 640)
    d.show()
    settle()
    if not panel.isVisibleTo(d):
        problems.append(f"agent@{width}: the media generation part is hidden for a media agent")
    check_scroll(f"agent-gen@{width}", d, d.scroll)
    if os.environ.get("PROBE_SHOT"):
        d.scroll.verticalScrollBar().setValue(d.scroll.verticalScrollBar().maximum())
        settle()
        d.grab().save(os.environ["PROBE_SHOT"] + f"-agent-{width}.png")
    d.close()


def run_plain(name, make, width):
    d = make()
    d.resize(width, 600)
    d.show()
    settle()
    problems.extend(f"{name}@{width}: {p}" for p in overflow_report(d))
    if d.minimumSizeHint().width() > max(width, 600):
        problems.append(f"{name}@{width}: minimum width {d.minimumSizeHint().width()}")
    d.close()


def make_agent():
    d = AgentEditor(_Client(), {"id": "a", "name": "A very long agent name for the clipping check", "model": "x" * 60,
                                "toolsets_v": 1, "tool_search": True, "tool_media": True, "tool_shell": True})
    return d


def make_browser():
    d = MediaBrowser(_Client(), "r", "Room")
    for t in list(d._threads):
        t.wait(2000)
    d._got_list([{"id": f"m{i}", "kind": "image"} for i in range(9)])
    for t in list(d._threads):
        t.wait(2000)
    return d


def run_browser(width):
    d = make_browser()
    d.resize(width, 460)
    d.show()
    settle()
    vp = d.scroll.viewport().width()
    if d.scroll.horizontalScrollBar().maximum() > 0:
        problems.append(f"browser@{width}: horizontal scrolling")
    for mid, tile in d._tiles.items():
        right = tile.mapTo(d.holder, tile.rect().topRight()).x()
        if right > vp:
            problems.append(f"browser@{width}: tile {mid} right {right} > {vp}")
    d.close()


for w in (460, 520, 700):
    run_settings(w)
    run_agent(w)
    run_plain("agent", make_agent, w)
    run_plain("onboarding", lambda: OnboardingDialog(_Client()), w)
for w in (300, 420, 584):
    run_browser(w)
run_plain("providers", lambda: ProvidersDialog(_Client()), 640)
print(json.dumps(problems))
