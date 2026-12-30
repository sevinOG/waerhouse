"""Desktop Media tab: local media library, background render jobs, and EDL review/approval.

Private-build feature gated by waerhouse.features.media_editor_enabled().
Theme: #0b0d13 background, #1b1826 cards, #8b5cf6 accent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from waerhouse.media.jobs import MediaJobRunner
from waerhouse.media.library import MediaLibrary
from waerhouse.media.tools import get_media_services

_MEDIA_QSS = """
QWidget#mediaPage, QWidget#mediaPage QWidget {
    background: #0b0d13;
    color: #e6e8f0;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    background: #10121c;
    border: none;
}
QCheckBox {
    color: #e6e8f0;
    background: transparent;
}
QLabel {
    color: #e6e8f0;
    background: transparent;
}
QTabWidget#mediaSubTabs::pane {
    border: 1px solid #2a253d;
    border-radius: 10px;
    background: #10121c;
    top: -1px;
}
QTabBar::tab {
    background: #1b1826;
    color: #b4b7cc;
    padding: 8px 18px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #8b5cf6;
    color: #ffffff;
}
QFrame.mediaCard {
    background: #1b1826;
    border: 1px solid #2d2742;
    border-radius: 12px;
}
QFrame.mediaCard:hover {
    border-color: #8b5cf6;
}
QPushButton.accentBtn {
    background: #8b5cf6;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton.accentBtn:hover {
    background: #7c3aed;
}
QPushButton.subtleBtn {
    background: #231f33;
    color: #dcdfee;
    border: 1px solid #352f4d;
    border-radius: 8px;
    padding: 6px 12px;
}
QPushButton.subtleBtn:hover {
    border-color: #8b5cf6;
}
QPushButton.dangerBtn {
    background: #2c1824;
    color: #fca5a5;
    border: 1px solid #5b2336;
    border-radius: 8px;
    padding: 6px 12px;
}
QPushButton.dangerBtn:hover {
    background: #7f1d1d;
    color: #ffffff;
}
QProgressBar {
    background: #0b0d13;
    border: 1px solid #2d2742;
    border-radius: 6px;
    text-align: center;
    color: #e6e8f0;
    height: 18px;
}
QProgressBar::chunk {
    background: #8b5cf6;
    border-radius: 5px;
}
QLabel.pill {
    background: #25203a;
    color: #c4b5fd;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
QLabel.pillOk {
    background: #143326;
    color: #6ee7b7;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
QLabel.pillWarn {
    background: #3b2614;
    color: #fcd34d;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
"""


def _fmt_dur(sec: float) -> str:
    sec = max(0.0, float(sec or 0.0))
    m, s = divmod(int(round(sec)), 60)
    return f"{m}:{s:02d}"


def _fmt_size(n: int) -> str:
    n = int(n or 0)
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} B"


class MediaPreviewDialog(QDialog):
    """Modal preview dialog for a library clip, render, or contact sheet."""

    def __init__(self, item: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.item = item
        self.setWindowTitle(f"Preview — {item.get('name', 'Media')}")
        self.setMinimumSize(640, 460)
        self.setStyleSheet(_MEDIA_QSS + "QDialog { background: #0b0d13; color: #e6e8f0; }")

        lay = QVBoxLayout(self)
        title = QLabel(str(item.get("name") or "Media"))
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #f4f5fa;")
        lay.addWidget(title)

        img_lbl = QLabel()
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setStyleSheet("background: #1b1826; border: 1px solid #2d2742; border-radius: 10px; padding: 8px;")
        preview_src = item.get("path") if item.get("kind") in ("image", "sheet") else item.get("thumb_path")
        if preview_src and Path(preview_src).is_file():
            pix = QPixmap(str(preview_src))
            if not pix.isNull():
                img_lbl.setPixmap(pix.scaled(580, 326, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        else:
            img_lbl.setText("No preview available")
        lay.addWidget(img_lbl, 1)

        meta = QLabel(
            f"Kind: {item.get('kind', 'clip')}  •  "
            f"Duration: {_fmt_dur(item.get('duration', 0))}  •  "
            f"{item.get('width', 0)}×{item.get('height', 0)}  •  "
            f"{_fmt_size(item.get('size_bytes', 0))}"
        )
        meta.setStyleSheet("color: #9fa3bc; font-size: 12px;")
        lay.addWidget(meta)

        btns = QHBoxLayout()
        open_btn = QPushButton("Open in System Player")
        open_btn.setProperty("class", "accentBtn")
        open_btn.clicked.connect(self._open_external)
        close_btn = QPushButton("Close")
        close_btn.setProperty("class", "subtleBtn")
        close_btn.clicked.connect(self.accept)
        btns.addWidget(open_btn)
        btns.addStretch(1)
        btns.addWidget(close_btn)
        lay.addLayout(btns)

    def _open_external(self) -> None:
        p = self.item.get("path")
        if p and Path(p).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))


class MediaPage(QWidget):
    """Desktop Media tab with Library, Jobs, and EDL Review sub-tabs."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        library: MediaLibrary | None = None,
        runner: MediaJobRunner | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("mediaPage")
        self.setStyleSheet(_MEDIA_QSS)

        if library is not None and runner is not None:
            self.library = library
            self.runner = runner
        else:
            from waerhouse.store import Store

            store = Store()
            settings = store.settings()
            ffmpeg_path = str(settings.get("media_ffmpeg_path") or "").strip() or None
            self.library, self.runner = get_media_services(store.root, ffmpeg_path=ffmpeg_path)

        self._kind_filter = "all"
        self._build_ui()
        self.refresh_all()

        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Media Studio")
        title.setStyleSheet("font-size: 20px; font-weight: 700; color: #f5f6fb;")
        subtitle = QLabel("Local video library, ffmpeg editor jobs, and EDL approval (private build — nothing leaves this PC).")
        subtitle.setStyleSheet("font-size: 12px; color: #9fa3bc;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        hdr.addLayout(title_box, 1)

        upload_btn = QPushButton("+ Upload Media")
        upload_btn.setObjectName("mediaUploadBtn")
        upload_btn.setProperty("class", "accentBtn")
        upload_btn.clicked.connect(self.upload_media)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setProperty("class", "subtleBtn")
        refresh_btn.clicked.connect(self.refresh_all)
        hdr.addWidget(upload_btn)
        hdr.addWidget(refresh_btn)
        root.addLayout(hdr)

        # Sub-tabs
        self.tabs = QTabWidget()
        self.tabs.setObjectName("mediaSubTabs")
        root.addWidget(self.tabs, 1)

        # 1. Library tab
        lib_tab = QWidget()
        lib_lay = QVBoxLayout(lib_tab)
        lib_lay.setContentsMargins(12, 12, 12, 12)
        lib_lay.setSpacing(10)

        filter_row = QHBoxLayout()
        self._filter_btns: dict[str, QPushButton] = {}
        for key, label in (("all", "All"), ("clip", "Clips"), ("render", "Renders"), ("sheet", "Contact Sheets")):
            btn = QPushButton(label)
            btn.setProperty("class", "accentBtn" if key == "all" else "subtleBtn")
            btn.clicked.connect(lambda _c=False, k=key: self._set_filter(k))
            self._filter_btns[key] = btn
            filter_row.addWidget(btn)
        filter_row.addStretch(1)
        self.lib_count_lbl = QLabel("0 items")
        self.lib_count_lbl.setStyleSheet("color: #9fa3bc; font-size: 12px;")
        filter_row.addWidget(self.lib_count_lbl)
        lib_lay.addLayout(filter_row)

        self.lib_scroll = QScrollArea()
        self.lib_scroll.setWidgetResizable(True)
        self.lib_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.lib_container = QWidget()
        self.lib_grid = QGridLayout(self.lib_container)
        self.lib_grid.setSpacing(12)
        self.lib_grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lib_scroll.setWidget(self.lib_container)
        lib_lay.addWidget(self.lib_scroll, 1)
        self.tabs.addTab(lib_tab, "Library")

        # 2. Jobs tab
        jobs_tab = QWidget()
        jobs_lay = QVBoxLayout(jobs_tab)
        jobs_lay.setContentsMargins(12, 12, 12, 12)
        self.jobs_scroll = QScrollArea()
        self.jobs_scroll.setWidgetResizable(True)
        self.jobs_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.jobs_container = QWidget()
        self.jobs_list = QVBoxLayout(self.jobs_container)
        self.jobs_list.setSpacing(10)
        self.jobs_list.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.jobs_scroll.setWidget(self.jobs_container)
        jobs_lay.addWidget(self.jobs_scroll, 1)
        self.tabs.addTab(jobs_tab, "Jobs")

        # 3. EDL Review tab
        edl_tab = QWidget()
        edl_lay = QVBoxLayout(edl_tab)
        edl_lay.setContentsMargins(12, 12, 12, 12)
        self.edl_scroll = QScrollArea()
        self.edl_scroll.setWidgetResizable(True)
        self.edl_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.edl_container = QWidget()
        self.edl_list = QVBoxLayout(self.edl_container)
        self.edl_list.setSpacing(12)
        self.edl_list.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.edl_scroll.setWidget(self.edl_container)
        edl_lay.addWidget(self.edl_scroll, 1)
        self.tabs.addTab(edl_tab, "EDL Review")

    def _poll(self) -> None:
        if not self.isVisible():
            return
        self.refresh_jobs()

    def _set_filter(self, kind: str) -> None:
        self._kind_filter = kind
        for k, btn in self._filter_btns.items():
            btn.setProperty("class", "accentBtn" if k == kind else "subtleBtn")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.refresh_library()

    def upload_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Media into Local Library",
            "",
            "Media Files (*.mp4 *.mkv *.mov *.webm *.mp3 *.wav *.jpg *.png);;All Files (*)",
        )
        if not path:
            return
        try:
            self.library.import_file(path)
            self.refresh_library()
        except Exception as exc:
            QMessageBox.warning(self, "Import Failed", str(exc))

    def refresh_all(self) -> None:
        self.refresh_library()
        self.refresh_jobs()
        self.refresh_edls()

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def refresh_library(self) -> None:
        self._clear_layout(self.lib_grid)
        items = self.library.list_items(kind=self._kind_filter)
        self.lib_count_lbl.setText(f"{len(items)} item{'s' if len(items) != 1 else ''}")
        if not items:
            empty = QLabel("No media yet. Upload clips or drop videos in a room and ask an agent to edit them.")
            empty.setStyleSheet("color: #8b8fa8; padding: 28px; font-size: 13px;")
            self.lib_grid.addWidget(empty, 0, 0)
            return

        cols = 3
        for idx, item in enumerate(items):
            r, c = divmod(idx, cols)
            self.lib_grid.addWidget(self._make_media_card(item), r, c)

    def _make_media_card(self, item: dict[str, Any]) -> QFrame:
        card = QFrame()
        card.setProperty("class", "mediaCard")
        card.setFixedWidth(290)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)

        thumb_lbl = QLabel()
        thumb_lbl.setFixedSize(268, 150)
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setStyleSheet("background: #0b0d13; border-radius: 8px;")
        tp = item.get("thumb_path")
        if tp and Path(tp).is_file():
            pix = QPixmap(str(tp))
            if not pix.isNull():
                thumb_lbl.setPixmap(pix.scaled(268, 150, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation))
        lay.addWidget(thumb_lbl)

        name_lbl = QLabel(str(item.get("name") or "media"))
        name_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #f1f2f9;")
        name_lbl.setWordWrap(False)
        lay.addWidget(name_lbl)

        pills = QHBoxLayout()
        kind_pill = QLabel(str(item.get("kind") or "clip").upper())
        kind_pill.setProperty("class", "pill")
        pills.addWidget(kind_pill)
        if item.get("duration"):
            dur_pill = QLabel(_fmt_dur(item["duration"]))
            dur_pill.setProperty("class", "pill")
            pills.addWidget(dur_pill)
        if item.get("qa_passed") is True:
            qa_pill = QLabel("QA PASS")
            qa_pill.setProperty("class", "pillOk")
            pills.addWidget(qa_pill)
        elif item.get("qa_passed") is False:
            qa_pill = QLabel("QA WARN")
            qa_pill.setProperty("class", "pillWarn")
            pills.addWidget(qa_pill)
        pills.addStretch(1)
        lay.addLayout(pills)

        sub = QLabel(f"{item.get('width', 0)}×{item.get('height', 0)}  •  {_fmt_size(item.get('size_bytes', 0))}")
        sub.setStyleSheet("color: #9397b0; font-size: 11px;")
        lay.addWidget(sub)

        btns = QHBoxLayout()
        prev_btn = QPushButton("Preview")
        prev_btn.setProperty("class", "subtleBtn")
        prev_btn.clicked.connect(lambda _c=False, it=item: self._preview_item(it))
        del_btn = QPushButton("Delete")
        del_btn.setProperty("class", "dangerBtn")
        del_btn.clicked.connect(lambda _c=False, it=item: self._delete_item(it))
        btns.addWidget(prev_btn, 1)
        btns.addWidget(del_btn)
        lay.addLayout(btns)
        return card

    def _preview_item(self, item: dict[str, Any]) -> None:
        dlg = MediaPreviewDialog(item, self)
        dlg.exec()

    def _delete_item(self, item: dict[str, Any]) -> None:
        ans = QMessageBox.question(
            self,
            "Delete Media",
            f"Delete '{item.get('name')}' from the local Media Library?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.library.delete_item(str(item["id"]))
            self.refresh_library()

    def refresh_jobs(self) -> None:
        self._clear_layout(self.jobs_list)
        jobs = self.runner.list_jobs()
        if not jobs:
            empty = QLabel("No render jobs yet.")
            empty.setStyleSheet("color: #8b8fa8; padding: 24px;")
            self.jobs_list.addWidget(empty)
            return

        for job in jobs[:30]:
            card = QFrame()
            card.setProperty("class", "mediaCard")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(14, 12, 14, 12)
            lay.setSpacing(6)

            top = QHBoxLayout()
            title = QLabel(f"{job.get('title') or job['job_id']}  ({job.get('kind', 'edit')})")
            title.setStyleSheet("font-weight: 700; font-size: 13px;")
            st = str(job.get("status") or "queued").upper().replace("_", " ")
            badge = QLabel(st)
            if job.get("status") == "completed":
                badge.setProperty("class", "pillOk")
            elif job.get("status") in ("awaiting_approval", "failed"):
                badge.setProperty("class", "pillWarn")
            else:
                badge.setProperty("class", "pill")
            top.addWidget(title, 1)
            top.addWidget(badge)
            lay.addLayout(top)

            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(int(round(float(job.get("progress") or 0.0) * 100)))
            lay.addWidget(bar)

            msg = QLabel(str(job.get("message") or job.get("stage") or ""))
            msg.setStyleSheet("color: #9fa3bc; font-size: 12px;")
            lay.addWidget(msg)

            if job.get("status") in ("queued", "running", "awaiting_approval"):
                row = QHBoxLayout()
                row.addStretch(1)
                cancel_btn = QPushButton("Cancel Job")
                cancel_btn.setProperty("class", "dangerBtn")
                cancel_btn.clicked.connect(lambda _c=False, jid=job["job_id"]: self._cancel_job(jid))
                row.addWidget(cancel_btn)
                lay.addLayout(row)

            self.jobs_list.addWidget(card)

    def _cancel_job(self, job_id: str) -> None:
        self.runner.cancel_job(job_id)
        self.refresh_jobs()

    def refresh_edls(self) -> None:
        self._clear_layout(self.edl_list)
        edls = self.library.list_edls()
        if not edls:
            empty = QLabel("No EDLs awaiting review. Run video_auto_edit with require_approval=true or video_plan_edit.")
            empty.setStyleSheet("color: #8b8fa8; padding: 24px;")
            self.edl_list.addWidget(empty)
            return

        for edl in edls[:20]:
            card = QFrame()
            card.setProperty("class", "mediaCard")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(14, 12, 14, 12)
            lay.setSpacing(8)

            hdr = QHBoxLayout()
            t = QLabel(f"EDL: {edl.get('title') or edl.get('edl_id')}  •  style={edl.get('style', 'generic')}")
            t.setStyleSheet("font-weight: 700; font-size: 14px;")
            st = str(edl.get("status") or "draft").upper().replace("_", " ")
            st_lbl = QLabel(st)
            st_lbl.setProperty("class", "pillOk" if edl.get("status") in ("approved", "rendered") else "pillWarn")
            hdr.addWidget(t, 1)
            hdr.addWidget(st_lbl)
            lay.addLayout(hdr)

            # Optional contact sheet preview
            sheet_id = edl.get("contact_sheet")
            if sheet_id:
                s_item = self.library.get_item(str(sheet_id))
                if s_item and Path(s_item["path"]).is_file():
                    s_lbl = QLabel()
                    pix = QPixmap(str(s_item["path"]))
                    if not pix.isNull():
                        s_lbl.setPixmap(pix.scaledToWidth(560, Qt.TransformationMode.SmoothTransformation))
                    lay.addWidget(s_lbl)

            checks: list[tuple[QCheckBox, dict[str, Any]]] = []
            for clip in edl.get("clips") or []:
                dur = max(0.0, float(clip.get("end", 0)) - float(clip.get("start", 0)))
                why = ", ".join(clip.get("why") or []) or "-"
                cb = QCheckBox(
                    f"{clip['clip']} [{clip.get('role', 'body')}]  "
                    f"{clip['start']:.2f}s–{clip['end']:.2f}s ({dur:.1f}s)  —  {why}"
                )
                cb.setChecked(True)
                lay.addWidget(cb)
                checks.append((cb, clip))

            if edl.get("status") in ("draft", "pending_approval"):
                act = QHBoxLayout()
                act.addStretch(1)
                rej = QPushButton("Reject")
                rej.setProperty("class", "dangerBtn")
                rej.clicked.connect(lambda _c=False, eid=edl["edl_id"]: self._reject_edl(eid))
                app = QPushButton("Approve && Render")
                app.setProperty("class", "accentBtn")
                app.clicked.connect(lambda _c=False, eid=edl["edl_id"], ch=checks: self._approve_edl(eid, ch))
                act.addWidget(rej)
                act.addWidget(app)
                lay.addLayout(act)

            self.edl_list.addWidget(card)

    def _approve_edl(self, edl_id: str, checks: list[tuple[QCheckBox, dict[str, Any]]]) -> None:
        selected = [clip for cb, clip in checks if cb.isChecked()]
        if not selected:
            QMessageBox.warning(self, "No Clips Selected", "Keep at least one clip before rendering.")
            return
        try:
            self.runner.approve_and_render_edl(edl_id, clips=selected)
            self.refresh_all()
            self.tabs.setCurrentIndex(1)  # Jump to Jobs tab
        except Exception as exc:
            QMessageBox.warning(self, "Approve Failed", str(exc))

    def _reject_edl(self, edl_id: str) -> None:
        self.library.update_edl_status(edl_id, "rejected")
        self.refresh_edls()
