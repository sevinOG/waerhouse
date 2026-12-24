"""Share and Delete for media in the chat: local only (a Save dialog and the clipboard, no uploads).

The stored bytes are the playable file itself, so a saved copy is a normal .png/.jpg/.mp4 any app opens.
Every dialog goes through a function the tests replace, so nothing here needs a person at the keyboard.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from waerhouse.ui.video_embed import is_video, sniff_extension

_IMAGE_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}
_FILTERS = {".png": "PNG image (*.png)", ".jpg": "JPEG image (*.jpg)", ".gif": "GIF (*.gif)", ".webp": "WebP (*.webp)",
            ".mp4": "MP4 video (*.mp4)", ".webm": "WebM video (*.webm)", ".mov": "QuickTime (*.mov)"}


def media_extension(data: bytes, mime: str) -> str:
    mime = str(mime or "").lower().split(";")[0].strip()
    if is_video(data, mime):
        from waerhouse.ui.video_embed import video_extension

        return video_extension(data, mime)
    if mime in _IMAGE_EXT:
        return _IMAGE_EXT[mime]
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    return sniff_extension(data) or ".png"


def is_image(data: bytes, mime: str) -> bool:
    if not data or is_video(data, mime):
        return False
    return str(mime or "").lower().startswith("image") or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff"


def default_name(media_id: str, data: bytes, mime: str) -> str:
    return f"waerhouse-{str(media_id)[:12] or 'media'}{media_extension(data, mime)}"


def choose_save_path(parent, suggested: str) -> str:
    ext = Path(suggested).suffix
    path, _filter = QFileDialog.getSaveFileName(parent, "Save a copy", str(Path.home() / suggested), _FILTERS.get(ext, "All files (*)"))
    return path or ""


def save_copy(parent, media_id: str, data: bytes, mime: str, chooser=None) -> str:
    """Write the playable file where the user picks. '' when they cancel. Nothing is uploaded."""
    if not data:
        return ""
    suggested = default_name(media_id, data, mime)
    target = (chooser or choose_save_path)(parent, suggested)
    if not target:
        return ""
    target = Path(target)
    if not target.suffix:
        target = target.with_suffix(Path(suggested).suffix)
    target.write_bytes(data)
    return str(target)


def copy_image(data: bytes, mime: str = "") -> bool:
    """Put an image on the clipboard. False for a video or bytes Qt cannot read."""
    if not is_image(data, mime):
        return False
    image = QImage()
    if not image.loadFromData(data):
        return False
    QApplication.clipboard().setImage(image)
    return True


def ask_delete(parent) -> bool:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Delete media")
    box.setText("Delete this media?")
    box.setInformativeText("The file is overwritten and removed from this computer. This cannot be undone.")
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    return box.exec() == QMessageBox.StandardButton.Yes
