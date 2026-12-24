"""Agent avatar files. A picture is checked, cropped, and stored as a 128px PNG. The original bytes are not kept."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter

from waerhouse.attachments import MAX_IMAGE_BYTES, sniff

_ALLOWED = {"image/png", "image/jpeg", "image/webp"}


def valid_agent_id(agent_id) -> bool:
    """An id that names a file inside the avatars folder: not empty, no separators, no parent step."""
    text = str(agent_id or "")
    return bool(text) and not any(part in text for part in ("/", "\\", ".."))


def avatar_path(home, agent_id: str) -> Path:
    return Path(home) / "avatars" / f"{agent_id}.png"


def save_avatar(home, agent_id: str, raw: bytes) -> str:
    """Validate, center-crop, and write `<home>/avatars/<agent_id>.png`. Returns sha256(png)[:12]."""
    if not valid_agent_id(agent_id):
        raise ValueError("that agent cannot have a picture")
    data = bytes(raw or b"")
    if not data:
        raise ValueError("the picture could not be read")
    mime = sniff(data)
    if mime == "image/gif":
        raise ValueError("gif pictures are not allowed")
    if mime.startswith("video/"):
        raise ValueError("a video is not a picture")
    if mime not in _ALLOWED:
        raise ValueError("only png, jpeg and webp pictures are allowed")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("the picture is too large")
    incoming = QImage.fromData(data)
    if incoming.isNull():
        raise ValueError("the picture could not be read")
    if incoming.width() < 16 or incoming.height() < 16:
        raise ValueError("the picture is smaller than 16×16")
    if incoming.width() > 8192 or incoming.height() > 8192:
        raise ValueError("the picture is larger than 8192×8192")
    side = min(incoming.width(), incoming.height())
    cropped = incoming.copy((incoming.width() - side) // 2, (incoming.height() - side) // 2, side, side)
    scaled = cropped.scaled(
        128, 128,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    fresh = QImage(128, 128, QImage.Format.Format_RGBA8888)
    fresh.fill(0)
    painter = QPainter(fresh)
    painter.drawImage(0, 0, scaled)
    painter.end()
    folder = Path(home) / "avatars"
    folder.mkdir(parents=True, exist_ok=True)
    dest = avatar_path(home, agent_id)
    tmp = folder / f".{agent_id}.{os.getpid()}.png.tmp"
    if not fresh.save(str(tmp), "PNG"):
        raise ValueError("the picture could not be saved")
    os.replace(tmp, dest)
    png = dest.read_bytes()
    return hashlib.sha256(png).hexdigest()[:12]


def delete_avatar(home, agent_id: str) -> None:
    try:
        avatar_path(home, agent_id).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass
