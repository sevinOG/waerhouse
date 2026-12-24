"""Whether this profile may use pictures and video. One check for the whole app."""

from __future__ import annotations

import contextvars
import re

_IMAGES = contextvars.ContextVar("waerhouse_media_images", default=True)

_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_DATA_IMAGE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+", re.I)
_IMAGE_URL = re.compile(
    r"https?://\S+\.(?:png|jpe?g|gif|webp|bmp|svg|avif)(?:\?\S*)?",
    re.I,
)


def media_allowed(profile) -> bool:
    """True only for an adult profile. A missing or under-18 profile is refused."""
    if profile is None:
        return False
    if isinstance(profile, dict):
        if "onboarded" in profile and not profile.get("onboarded"):
            return False
        return bool(profile.get("is_adult"))
    return bool(getattr(profile, "is_adult", False))


def ensure_media(profile) -> None:
    """Refuse before any provider call. The audit row is `media blocked reason=minor-profile`."""
    if media_allowed(profile):
        return
    from waerhouse.safety.audit import AuditError, record
    from waerhouse.safety.prompts import SafetyRefusal

    try:
        record("media blocked", safety=True, reason="minor-profile")
    except AuditError as exc:
        raise SafetyRefusal("audit") from exc
    raise SafetyRefusal("minor-profile")


class media_images:
    """Bind whether provider calls on this thread may include images."""

    def __init__(self, allowed: bool):
        self.allowed = bool(allowed)
        self.token = None

    def __enter__(self):
        self.token = _IMAGES.set(self.allowed)
        return self

    def __exit__(self, *_args):
        if self.token is not None:
            _IMAGES.reset(self.token)
        return False


def bind_media(allowed: bool):
    return _IMAGES.set(bool(allowed))


def reset_media(token) -> None:
    _IMAGES.reset(token)


def images_allowed() -> bool:
    return bool(_IMAGES.get())


def model_images(images):
    """Drop attached images before they are placed on a provider request."""
    if not images_allowed():
        return None
    return images


def strip_message_images(messages):
    """Remove image parts already sitting on chat messages when media is off."""
    if images_allowed() or not messages:
        return messages
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        texts = []
        for part in content:
            if isinstance(part, str):
                if part.strip():
                    texts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            if part.get("type") in {"image_url", "image", "input_image"} or "image_url" in part:
                continue
            value = part.get("text") or part.get("content") or ""
            if isinstance(value, str) and value.strip():
                texts.append(value)
        row = dict(msg)
        row["content"] = "\n".join(texts)
        out.append(row)
    return out


def text_only(text: str) -> str:
    """Search and fetch text with picture payloads removed."""
    raw = _MD_IMAGE.sub(" ", str(text or ""))
    raw = _DATA_IMAGE.sub(" ", raw)
    raw = _IMAGE_URL.sub(" ", raw)
    return re.sub(r"[ \t]{2,}", " ", raw).strip()
