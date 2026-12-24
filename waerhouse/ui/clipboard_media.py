"""Pictures and clips from the clipboard or a drop: a copied picture, copied files, or a file URL (also as text).

Returns plain dicts {"name", "mime", "raw"} so the composer can show a thumbnail, and the same checks as an attached
file (the real type is read from the bytes; the size limits are the host's) apply before anything is kept.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QUrl

from waerhouse.attachments import MAX_IMAGE_BYTES, MAX_VIDEO_BYTES, sniff

MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".m4v", ".mov", ".webm", ".mkv"}


def item_from_file(path: str | Path) -> tuple[dict | None, str]:
    """({name, mime, raw} | None, a readable problem when None)."""
    path = Path(path)
    if path.suffix.lower() not in MEDIA_SUFFIXES:
        return None, f"{path.name}: only pictures and clips can be attached."
    try:
        if path.stat().st_size > MAX_VIDEO_BYTES:
            return None, f"{path.name} is too large."
        raw = path.read_bytes()
    except OSError:
        return None, f"{path.name} couldn't be read."
    return item_from_bytes(raw, path.name)


def item_from_bytes(raw: bytes, name: str = "pasted") -> tuple[dict | None, str]:
    mime = sniff(raw)
    if not mime:
        return None, f"{name}: only pictures (png, jpg, gif, webp) and clips (mp4, webm, mov) can be attached."
    if len(raw) > (MAX_IMAGE_BYTES if mime.startswith("image") else MAX_VIDEO_BYTES):
        return None, f"{name} is too large."
    return {"name": name, "mime": mime, "raw": raw}, ""


def _local_files(urls) -> list[str]:
    out = []
    for url in urls:
        url = QUrl(url) if not isinstance(url, QUrl) else url
        if url.isLocalFile():
            out.append(url.toLocalFile())
    return out


def from_mime(source) -> tuple[list[dict], list[str]]:
    """(items, problems) for a QMimeData. Copied files (and a pasted file:// URL) first, else the clipboard picture."""
    files = _local_files(source.urls()) if source.hasUrls() else []
    if not files and source.hasText():
        text = source.text().strip()
        if text.lower().startswith("file:") and "\n" not in text:
            files = _local_files([QUrl(text)])
    items, problems = [], []
    for path in files:
        item, problem = item_from_file(path)
        (items.append(item) if item else problems.append(problem))
    if not files and source.hasImage():
        image = source.imageData()
        try:
            data = QByteArray()  # kept alive here: a QBuffer does not own its array
            buffer = QBuffer(data)
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            if image.save(buffer, "PNG"):
                item, problem = item_from_bytes(bytes(data), "pasted image.png")
                (items.append(item) if item else problems.append(problem))
        except Exception:
            problems.append("The pasted picture couldn't be read.")
    return items, problems


def wants(source) -> bool:
    """Does this clipboard content hold a picture, a clip file, or a file URL (so the composer takes it as an attachment)?"""
    if source.hasUrls() and _local_files(source.urls()):
        return True
    if source.hasText() and source.text().strip().lower().startswith("file:"):
        return True
    return bool(source.hasImage())
