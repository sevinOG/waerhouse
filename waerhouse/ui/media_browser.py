"""Media browser for ONE chat: a grid of its images and video posters; click one to view or play it.

It is built for a single room id and asks the host only for that room's media, so another chat's
media cannot appear in it. Anything written to disk to show an item (a video file for the player,
a copy to pull a poster from) lives in a private temp folder that is overwritten and removed as
soon as it is no longer needed: right after the poster, and when the viewer closes.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from waerhouse.safety.burn import secure_delete_tree
from waerhouse.ui import media_actions as actions
from waerhouse.ui.video_embed import VideoEmbed, is_video, playable_file, poster_png
from waerhouse.ui.workers import CallThread

TILE = 120
COLUMNS = 4
VIEW_WIDTH = 640


def _fit(data: bytes, size: int) -> QPixmap:
    pix = QPixmap()
    if data and pix.loadFromData(data):
        return pix.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return QPixmap()


class MediaViewer(QDialog):
    """One item, large. A video is played from a private temp file that is burned on close."""

    def __init__(self, media_id: str, data: bytes, mime: str, parent=None, multimedia="auto",
                 chooser=None, on_delete=None):
        super().__init__(parent)
        self.setObjectName("mediaViewer")
        self.setWindowTitle("Media")
        self.media_id = media_id
        self._data, self._mime = data, mime
        self._chooser = chooser
        self._on_delete = on_delete
        self._tmp: str = ""
        self.video = None
        self.image_label = None
        layout = QVBoxLayout(self)
        if is_video(data, mime):
            self._tmp = tempfile.mkdtemp(prefix="waerhouse-view-")
            path = playable_file(media_id, data, mime, Path(self._tmp))
            self.video = VideoEmbed(path, poster_png(path), multimedia=multimedia)
            self.video.setMaximumWidth(16777215)
            layout.addWidget(self.video)
        else:
            self.image_label = QLabel()
            pix = QPixmap()
            if pix.loadFromData(data):
                self.image_label.setPixmap(pix.scaledToWidth(min(VIEW_WIDTH, max(pix.width(), 1)),
                                                             Qt.TransformationMode.SmoothTransformation))
            layout.addWidget(self.image_label)
        row = QHBoxLayout()
        self.save_button = QPushButton("Save a copy…")
        self.save_button.setObjectName("viewerSave")
        self.save_button.clicked.connect(self.save_copy)
        row.addWidget(self.save_button)
        self.copy_button = QPushButton("Copy image")
        self.copy_button.setObjectName("viewerCopy")
        self.copy_button.setVisible(self.image_label is not None)
        self.copy_button.clicked.connect(self.copy_image)
        row.addWidget(self.copy_button)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("viewerDelete")
        self.delete_button.clicked.connect(self.delete)
        row.addWidget(self.delete_button)
        row.addStretch(1)
        layout.addLayout(row)
        self.destroyed.connect(lambda *_: self.burn())

    def save_copy(self) -> str:
        return actions.save_copy(self, self.media_id, self._data, self._mime, chooser=self._chooser)

    def copy_image(self) -> bool:
        return actions.copy_image(self._data, self._mime)

    def delete(self) -> None:
        if self._on_delete is not None:
            self._on_delete(self.media_id)

    def burn(self) -> bool:
        """Overwrite and remove the temp copy. Safe to call twice."""
        if self.video is not None:
            self.video.stop()
        tmp, self._tmp = self._tmp, ""
        return secure_delete_tree(tmp) if tmp else True

    def done(self, result) -> None:
        self.burn()
        self._data = b""
        super().done(result)

    def closeEvent(self, event) -> None:
        self.burn()
        self._data = b""
        super().closeEvent(event)


class MediaBrowser(QDialog):
    deleted = Signal(str)

    def __init__(self, client, room_id: str, room_name: str = "", parent=None, multimedia="auto",
                 chooser=None, asker=None):
        super().__init__(parent)
        self._chooser = chooser
        self._asker = asker or actions.ask_delete
        self.setObjectName("mediaBrowser")
        self.setWindowTitle(f"Media: {room_name or 'this chat'}")
        self.resize(4 * (TILE + 16) + 40, 460)
        self.client = client
        self.room_id = room_id
        self._mm = multimedia
        self._threads: list[CallThread] = []
        self._tiles: dict[str, QPushButton] = {}
        self._viewers: list[MediaViewer] = []
        self._tmp = tempfile.mkdtemp(prefix="waerhouse-thumb-")  # poster extraction copies; burned right after use
        layout = QVBoxLayout(self)
        self.status = QLabel("Loading...")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        scroll = QScrollArea()
        self.scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(TILE + 12 + 60)
        self._order: list[str] = []
        self.holder = QWidget()
        self.grid = QGridLayout(self.holder)
        self.grid.setContentsMargins(4, 4, 4 + 8, 4)  # room for the scrollbar
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll.setWidget(self.holder)
        layout.addWidget(scroll, 1)
        self._call(self._list, self._got_list)

    # --- threads ------------------------------------------------------------------------------------------
    def _call(self, fn, done) -> None:
        thread = CallThread(fn)
        self._threads.append(thread)
        thread.done.connect(done)
        thread.failed.connect(self._failed)
        thread.start()

    def _failed(self, message: str) -> None:
        self.status.setText(message or "Could not load media.")

    # --- list and thumbnails ---------------------------------------------------------------------------------
    def _list(self):
        return self.client.list_room_media(self.room_id)

    def _got_list(self, items) -> None:
        items = list(items or [])
        self.status.setText(f"{len(items)} item(s) in this chat" if items else "No media in this chat yet.")
        for index, item in enumerate(items):
            mid = str(item.get("id") or "")
            if not mid or mid in self._tiles:
                continue
            tile = QPushButton("Video" if item.get("kind") == "video" else "")
            tile.setObjectName("mediaTile")
            tile.setProperty("media_id", mid)
            tile.setFixedSize(TILE + 12, TILE + 12)
            tile.setIconSize(QSize(TILE, TILE))
            tile.clicked.connect(lambda _c=False, m=mid: self.open_item(m))
            tile.setProperty("kind", item.get("kind") or "image")
            tile.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tile.customContextMenuRequested.connect(lambda pos, m=mid, t=tile: self._tile_menu(m, t.mapToGlobal(pos)))
            self._tiles[mid] = tile
            self._order.append(mid)
            self._call(lambda m=mid: self._thumb(m), lambda payload, m=mid: self._set_thumb(m, payload))
        self._relayout()

    def columns(self) -> int:
        """How many tiles fit the visible width (never more than COLUMNS), so nothing is clipped at any size."""
        spacing = max(self.grid.horizontalSpacing(), 6)
        margins = self.grid.contentsMargins()
        usable = self.scroll.viewport().width() - margins.left() - margins.right()
        return max(1, min(COLUMNS, (usable + spacing) // (TILE + 12 + spacing)))

    def _relayout(self) -> None:
        cols = self.columns()
        for index, mid in enumerate(self._order):
            tile = self._tiles.get(mid)
            if tile is not None:
                self.grid.addWidget(tile, index // cols, index % cols)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._relayout()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._relayout()

    def _thumb(self, media_id: str):
        data, mime = self.client.get_room_media(self.room_id, media_id)
        if data and is_video(data, mime):
            path = playable_file(media_id, data, mime, Path(self._tmp))
            try:
                return poster_png(path)
            finally:
                secure_delete_tree(path)  # the copy existed only to take the poster
        return data

    def _set_thumb(self, media_id: str, data: bytes) -> None:
        tile = self._tiles.get(media_id)
        pix = _fit(data, TILE)
        if tile is not None and not pix.isNull():
            tile.setIcon(QIcon(pix))
            if tile.text():
                tile.setText("")
                tile.setToolTip("Video")

    # --- viewer --------------------------------------------------------------------------------------------
    def open_item(self, media_id: str) -> None:
        if media_id not in self._tiles:
            return  # only what this chat's list returned can be opened
        for viewer in self._viewers:  # already open: raise it instead of a second window
            if viewer.media_id == media_id and viewer.isVisible():
                from waerhouse.ui.window_guard import raise_window

                raise_window(viewer)
                return
        self._call(lambda: self.client.get_room_media(self.room_id, media_id),
                   lambda payload: self._show(media_id, payload))

    def _show(self, media_id: str, payload) -> None:
        data, mime = payload
        viewer = MediaViewer(media_id, data, mime, parent=self, multimedia=self._mm,
                             chooser=self._chooser, on_delete=self.delete_item)
        self._viewers.append(viewer)
        viewer.finished.connect(lambda *_: self._viewers.remove(viewer) if viewer in self._viewers else None)
        viewer.show()

    # --- share / delete ---------------------------------------------------------------------------------------
    def menu_actions_for(self, media_id: str) -> list[str]:
        tile = self._tiles.get(media_id)
        if tile is None:
            return []
        names = ["Open", "Save a copy…"]
        if tile.property("kind") != "video":
            names.append("Copy image")
        names.append("Delete")
        return names

    def trigger(self, media_id: str, name: str) -> None:
        if media_id not in self._tiles:
            return
        if name == "Open":
            self.open_item(media_id)
        elif name == "Delete":
            self.delete_item(media_id)
        elif name in {"Save a copy…", "Copy image"}:
            def done(payload, n=name):
                data, mime = payload
                if n == "Copy image":
                    actions.copy_image(data, mime)
                else:
                    actions.save_copy(self, media_id, data, mime, chooser=self._chooser)

            self._call(lambda: self.client.get_room_media(self.room_id, media_id), done)

    def _tile_menu(self, media_id: str, global_pos) -> None:
        menu = QMenu(self)
        for name in self.menu_actions_for(media_id):
            menu.addAction(name).triggered.connect(lambda _c=False, n=name: self.trigger(media_id, n))
        menu.exec(global_pos)

    def delete_item(self, media_id: str) -> None:
        """Confirm, then the host burns the file, its metadata and cached copies."""
        if media_id not in self._tiles or not self._asker(self):
            return
        self._call(lambda: self.client.delete_room_media(self.room_id, media_id), lambda _r: self._deleted(media_id))

    def _deleted(self, media_id: str) -> None:
        self.remove_item(media_id)
        self.deleted.emit(media_id)

    def remove_item(self, media_id: str) -> None:
        """Take a deleted item out of the grid and close its viewer (which burns its temp copy)."""
        for viewer in list(self._viewers):
            if viewer.media_id == media_id:
                viewer.close()
        tile = self._tiles.pop(media_id, None)
        if tile is not None:
            tile.hide()
            tile.deleteLater()
        self.status.setText(f"{len(self._tiles)} item(s) in this chat" if self._tiles else "No media in this chat yet.")

    def burn(self) -> None:
        for viewer in list(self._viewers):
            viewer.burn()
        tmp, self._tmp = self._tmp, ""
        if tmp:
            secure_delete_tree(tmp)

    def done(self, result) -> None:
        for viewer in list(self._viewers):
            viewer.close()
        self.burn()
        super().done(result)

    def closeEvent(self, event) -> None:
        self.burn()
        super().closeEvent(event)
