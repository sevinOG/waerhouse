"""Pictures and clips a user attaches or pastes into a message.

Any number (up to MAX_ATTACHMENTS) of images and videos. What the bytes really are is read from the bytes, not from the
name or the MIME type the sender claims. These then sit in the room like any other media: the age gate applies at the door
(no media without an adult profile) and every later use is behind the same safety check (a clip is checked before
anything watches it, a picture before it is edited or used).
"""

from __future__ import annotations

import base64
from urllib.parse import unquote

MAX_ATTACHMENTS = 6
MAX_IMAGE_BYTES = 8_000_000
MAX_VIDEO_BYTES = 100_000_000


def display_name(value) -> str:
    """A filename to show beside the bytes. The bytes are stored under their own id, never under this name."""
    text = unquote(str(value or "")).replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = [ch for ch in text if ch.isprintable() and ch not in "/\\\x00"]
    name = "".join(cleaned).strip().strip(".")
    if not name or name in {".", ".."}:
        return ""
    return name[:120]


def sniff(raw: bytes) -> str:
    """The MIME type the bytes are ('' when they are neither a picture nor a clip we take)."""
    head = bytes(raw[:16])
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:8] == b"ftyp":
        return "video/quicktime" if head[8:12] == b"qt  " else "video/mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    return ""


def clean(items) -> list[tuple[bytes, str]]:
    """[(bytes, mime)] for the attachments of one message, or ValueError with a readable reason."""
    items = [i for i in (items or []) if isinstance(i, dict)]
    if len(items) > MAX_ATTACHMENTS:
        raise ValueError(f"at most {MAX_ATTACHMENTS} attachments")
    out = []
    for item in items:
        try:
            raw = base64.b64decode(item.get("b64") or "", validate=False)
        except Exception as exc:
            raise ValueError("an attachment could not be read") from exc
        mime = sniff(raw)
        if not mime:
            raise ValueError("only pictures (png, jpg, gif, webp) and clips (mp4, webm, mov) can be attached")
        if len(raw) > (MAX_IMAGE_BYTES if mime.startswith("image") else MAX_VIDEO_BYTES):
            raise ValueError("an attachment is too large")
        out.append((raw, mime))
    return out
