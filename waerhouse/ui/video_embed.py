"""Inline video in a chat bubble: a poster you click to play, looping and muted, plus Open and Show in folder.

Stored media has no file extension (`media\\<id>` with a `.json` beside it), and players want one,
so the bytes are written once to `media_cache\\<id>.mp4` (the real container, from the MIME type or
the first bytes) and played from there. Without Qt multimedia the bubble keeps the poster and the
Open button, which hands the file to the system player.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPixmap, QPolygon
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

EMBED_WIDTH = 280  # same width the image thumbnails use
EMBED_MAX_HEIGHT = 360  # a tall (portrait) clip is scaled down to fit, not stretched down the chat
PLACEHOLDER_HEIGHT = 158
_EXT_BY_MIME = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/x-m4v": ".m4v",
}


def sniff_extension(data: bytes) -> str:
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ".mov" if data[8:12] == b"qt  " else ".mp4"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    return ""


def is_video(data: bytes, mime: str) -> bool:
    mime = str(mime or "").lower().split(";")[0].strip()
    if mime.startswith("video/"):
        return True
    if mime.startswith("image/"):
        return False
    return bool(sniff_extension(data or b""))


def video_extension(data: bytes, mime: str) -> str:
    mime = str(mime or "").lower().split(";")[0].strip()
    return _EXT_BY_MIME.get(mime) or sniff_extension(data or b"") or ".mp4"


def cache_dir() -> Path:
    try:
        from waerhouse.paths import data_dir

        folder = data_dir() / "media_cache"
    except Exception:
        folder = Path(tempfile.gettempdir()) / "Waerhouse" / "media_cache"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def clear_cache() -> bool:
    """Overwrite and remove every playable copy in the cache. Stuck files are retried later."""
    from waerhouse.safety.burn import secure_delete_tree

    ok = True
    try:
        for item in cache_dir().iterdir():
            ok = secure_delete_tree(item) and ok
    except OSError:
        return False
    return ok


_cache_locks: dict[str, threading.Lock] = {}
_cache_locks_guard = threading.Lock()


def _lock_for(target: Path) -> threading.Lock:
    """One lock per cache file: the bubble, the reply chip, the media browser and the viewer can all ask for the same
    media id at once, and only one of them should write it."""
    with _cache_locks_guard:
        return _cache_locks.setdefault(str(target), threading.Lock())


def _replace_with_retry(part: Path, target: Path, tries: int = 6, pause: float = 0.05) -> None:
    """os.replace, waiting a little when Windows says the file is in use (a player or ffmpeg has it open)."""
    for attempt in range(tries):
        try:
            os.replace(part, target)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(pause * (2 ** attempt))


def _log(what: str, exc: BaseException) -> None:
    try:
        from waerhouse import worker_log

        worker_log.log("media-cache", f"{what}: {type(exc).__name__}: {exc}"[:400])
    except Exception:
        pass


def playable_file(media_id: str, data: bytes, mime: str, folder: Path | None = None) -> Path:
    """The video as `<id>.mp4` (or its real container) so any player can open it.

    Safe to call from several threads for the same id: one writes, the others find the finished file. The copy is
    written under a name of its own and renamed into place; if the rename is refused (the file is open elsewhere) the
    finished copy is used under a second name, so a cache hiccup never becomes an error for the user."""
    safe = "".join(ch for ch in str(media_id) if ch.isalnum() or ch in "-_") or "video"
    ext = video_extension(data, mime)
    target = (folder or cache_dir()) / (safe + ext)

    def complete(path: Path) -> bool:
        try:
            return path.is_file() and path.stat().st_size == len(data)
        except OSError:
            return False

    with _lock_for(target):
        if complete(target):
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{target.name}.{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:6]}.part")
        try:
            part.write_bytes(data)
        except OSError as exc:
            _log(f"write {part.name}", exc)
            try:
                part.unlink()
            except OSError:
                pass
            raise
        try:
            _replace_with_retry(part, target)
            return target
        except OSError as exc:
            _log(f"rename {part.name} -> {target.name}", exc)
            if complete(target):  # someone else finished it meanwhile
                try:
                    part.unlink()
                except OSError:
                    pass
                return target
            alone = target.with_name(f"{safe}-{uuid.uuid4().hex[:6]}{ext}")  # a name nobody has open
            try:
                os.replace(part, alone)
                return alone
            except OSError as again:
                _log(f"fallback {alone.name}", again)
                return part  # complete and playable as it is (just not under the usual name)


def poster_png(path: Path) -> bytes:
    """First frame as PNG, via ffmpeg. Empty when there is no ffmpeg or it fails."""
    try:
        from waerhouse.safety.frames import _extract_one, find_ffmpeg

        exe = find_ffmpeg()
        if not exe:
            return b""
        return _extract_one(exe, str(path), 0.0)
    except Exception:
        return b""


def reveal_in_folder(path, runner=None, platform: str | None = None) -> bool:
    platform = platform or sys.platform
    path = str(path)
    extra: dict = {}
    if runner is None:
        from waerhouse.winproc import hidden_kwargs

        run = subprocess.Popen
        extra = hidden_kwargs()
        extra.update(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        run = runner
    try:
        if platform.startswith("win"):
            run(["explorer", "/select," + path], **extra)
        elif platform == "darwin":
            run(["open", "-R", path], **extra)
        else:
            run(["xdg-open", str(Path(path).parent)], **extra)
        return True
    except Exception:
        return False


def open_in_player(path) -> bool:
    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))))


def load_multimedia():
    """Qt multimedia classes, or None when this install does not have them."""
    try:
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink

        return SimpleNamespace(QMediaPlayer=QMediaPlayer, QAudioOutput=QAudioOutput, QVideoSink=QVideoSink)
    except Exception:
        return None


def _fit(pix: QPixmap) -> QPixmap:
    return pix.scaled(EMBED_WIDTH, EMBED_MAX_HEIGHT, Qt.AspectRatioMode.KeepAspectRatio,
                      Qt.TransformationMode.SmoothTransformation)


class _Surface(QLabel):
    def __init__(self, on_click):
        super().__init__()
        self._on_click = on_click
        self.setObjectName("videoSurface")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_click()


class VideoEmbed(QFrame):
    def __init__(self, path, poster: bytes = b"", multimedia="auto", on_open=None, on_reveal=None):
        super().__init__()
        self.setObjectName("videoEmbed")
        self.path = Path(path)
        self._mm = load_multimedia() if multimedia == "auto" else multimedia
        self._open = on_open or open_in_player
        self._reveal = on_reveal or reveal_in_folder
        self._player = None
        self._sink = None
        self._audio = None
        self._playing = False
        self._broken = False
        self._base: QPixmap | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(4)
        self.surface = _Surface(self.toggle)
        self.surface.setFixedSize(EMBED_WIDTH, PLACEHOLDER_HEIGHT)
        self.surface.setStyleSheet("background-color: #14141C; border: none;")
        layout.addWidget(self.surface)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.hint = QLabel("")
        self.hint.setObjectName("Muted")
        self.open_button = QPushButton("Open")
        self.open_button.setObjectName("videoOpen")
        self.open_button.setToolTip("Open in your default video player")
        self.open_button.clicked.connect(self.open_external)
        self.folder_button = QPushButton("Show in folder")
        self.folder_button.setObjectName("videoFolder")
        self.folder_button.clicked.connect(self.show_in_folder)
        row.addWidget(self.open_button)
        row.addWidget(self.folder_button)
        row.addWidget(self.hint, 1)
        layout.addLayout(row)
        self.setMaximumWidth(EMBED_WIDTH + 4)
        self.hint.setText("Click to play" if self._mm is not None else "Playback inline needs Qt multimedia; use Open")
        if poster:
            self.set_poster(poster)
        else:
            self._draw(None)

    # --- state ------------------------------------------------------------------------------------------
    @property
    def inline_available(self) -> bool:
        return self._mm is not None and not self._broken

    @property
    def playing(self) -> bool:
        return self._playing

    # --- drawing ----------------------------------------------------------------------------------------
    def set_poster(self, data: bytes) -> None:
        pix = QPixmap()
        if data and pix.loadFromData(data):
            self._show_pixmap(pix)

    def _show_pixmap(self, pix: QPixmap) -> None:
        self._base = _fit(pix)
        self.surface.setFixedSize(self._base.size())
        self._draw(self._base)

    def _draw(self, base: QPixmap | None) -> None:
        size = self.surface.size()
        canvas = QPixmap(size)
        canvas.fill(QColor("#14141C"))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if base is not None:
            painter.drawPixmap(0, 0, base)
        if not self._playing:
            cx, cy = size.width() // 2, size.height() // 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 150))
            painter.drawEllipse(QPoint(cx, cy), 24, 24)
            painter.setBrush(QColor(255, 255, 255, 230))
            painter.drawPolygon(QPolygon([QPoint(cx - 7, cy - 12), QPoint(cx - 7, cy + 12), QPoint(cx + 13, cy)]))
        painter.end()
        self.surface.setPixmap(canvas)

    # --- playback ---------------------------------------------------------------------------------------
    def _ensure_player(self) -> bool:
        if self._player is not None:
            return True
        if self._mm is None or self._broken:
            return False
        try:
            mm = self._mm
            player = mm.QMediaPlayer(self)
            try:
                audio = mm.QAudioOutput(self)
                audio.setMuted(True)
                audio.setVolume(0.0)
                player.setAudioOutput(audio)
                self._audio = audio
            except Exception:
                self._audio = None  # no sound device: the video is silent anyway
            sink = mm.QVideoSink(self)
            sink.videoFrameChanged.connect(self._on_frame)
            player.setVideoSink(sink)
            player.setLoops(mm.QMediaPlayer.Loops.Infinite)
            player.errorOccurred.connect(self._on_error)
            player.setSource(QUrl.fromLocalFile(str(self.path)))
            self._player, self._sink = player, sink
            return True
        except Exception:
            self._fail("Could not start the player; use Open")
            return False

    def toggle(self) -> None:
        if not self._ensure_player():
            self.open_external()  # no inline player: a click still gets the video playing
            return
        if self._playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._ensure_player():
            self._player.play()
            self._playing = True
            self.hint.setText("Click to pause")
            self._draw(self._base)

    def pause(self) -> None:
        if self._player is not None:
            self._player.pause()
        self._playing = False
        self.hint.setText("Click to play")
        self._draw(self._base)

    def _on_frame(self, frame) -> None:
        try:
            image = frame.toImage()
            if image.isNull():
                return
            pix = _fit(QPixmap.fromImage(image))
        except Exception:
            return
        self._base = pix
        if pix.size() != self.surface.size():
            self.surface.setFixedSize(pix.size())
        if self._playing:
            self.surface.setPixmap(pix)

    def _on_error(self, *args) -> None:
        self._fail("Can't play inline; use Open")

    def _fail(self, text: str) -> None:
        self._broken = True
        self._playing = False
        self.hint.setText(text)
        self._draw(self._base)

    def stop(self) -> None:
        if self._player is not None:
            try:
                self._player.stop()
            except Exception:
                pass
        self._playing = False

    # --- actions ----------------------------------------------------------------------------------------
    def open_external(self) -> None:
        if self._playing:
            self.pause()
        self._open(self.path)

    def show_in_folder(self) -> None:
        self._reveal(self.path)

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)

    def sizeHint(self) -> QSize:
        return QSize(EMBED_WIDTH, self.surface.height() + 34)
