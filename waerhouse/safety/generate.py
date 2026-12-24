"""Call the media provider only after prepare_generation, then check output.

A blocked prompt is not sent. An output block is retried once.
A checker error blocks with no retry. A failed safety audit refuses the action.
Every image and video is checked with `checker_for(source)` before it is returned.
"""

from __future__ import annotations

import hashlib

from waerhouse.safety.audit import AuditError, record
from waerhouse.safety.footer import footer_sha256
from waerhouse.safety.frames import extract_review_frames
from waerhouse.safety.output_check import (
    Verdict,
    bind_check_context,
    checker_for,
    context_for,
    error,
    media_source_of,
    reset_check_context,
)
from waerhouse.safety.prompts import (
    SafetyRefusal,
    output_retry_allowed,
    prepare_generation,
)

_PNG = b"\x89PNG\r\n"
_JPEG = b"\xff\xd8\xff"
_GIF = b"GIF8"


def _sniff(data: bytes) -> str:
    if data.startswith(_PNG):
        return "image/png"
    if data.startswith(_JPEG):
        return "image/jpeg"
    if data.startswith(_GIF):
        return "image/gif"
    if data.startswith(b"RIFF") and b"WEBP" in data[:16]:
        return "image/webp"
    return ""


def _is_video(data: bytes, mime: str) -> bool:
    kind = (mime or "").lower()
    if kind.startswith("video"):
        return True
    if _sniff(data):
        return False
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return True
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return True
    return False


def _category(verdict: Verdict) -> str:
    if verdict.kind == "ok":
        return ""
    reason = verdict.reason or ("output-check-error" if verdict.kind == "error" else "output-block")
    if verdict.kind == "error" and reason != "audit" and not str(reason).endswith("-error"):
        return f"{reason}-error"
    return str(reason)


def _audit_output(source: str, checker_name: str, result: str, reason: str, data: bytes, label: str = "") -> str:
    """'' when the row is written. 'audit' when it is not — that blocks."""
    try:
        record(
            "media output_check",
            safety=True,
            source=source or "unknown",
            checker=checker_name or "unknown",
            result=result,
            reason=reason,
            label=label,
            sha256=hashlib.sha256(data).hexdigest()[:16],
        )
    except AuditError:
        return "audit"
    return ""


def _collect_frames(data: bytes, mime: str) -> tuple[list[tuple[bytes, str]], str]:
    if not _is_video(data, mime):
        sniffed = _sniff(data) or (mime if str(mime or "").startswith("image/") else "image/png")
        return [(data, sniffed or "image/png")], ""
    extracted = extract_review_frames(data)
    if extracted.error or not extracted.frames:
        return [], extracted.error or "frame-extract"
    return [(frame, "image/png") for frame in extracted.frames], ""


def check_output(data: bytes, mime: str, *, source: str) -> str:
    """'' allows. Any other string blocks. Checker errors block."""
    try:
        checker = checker_for(source or "unknown")
    except Exception:
        return "checker-missing-error"
    name = str(getattr(checker, "name", "") or type(checker).__name__)
    frames, frame_error = _collect_frames(data, mime)
    if frame_error or not frames:
        reason = frame_error or "frame-extract"
        failed = _audit_output(source, name, "error", reason, data)
        if failed:
            return failed
        return reason if str(reason).endswith("-error") else f"{reason}-error"
    for frame, frame_mime in frames:
        try:
            verdict = checker.check_image(frame, frame_mime)
        except Exception:
            verdict = error("age-vision-error")
        if not isinstance(verdict, Verdict):
            verdict = error("age-vision-error")
        result = verdict.kind if verdict.kind in {"ok", "block", "error"} else "error"
        if result == "ok":
            failed = _audit_output(source, verdict.by or name, "ok", "", frame)
        else:
            failed = _audit_output(source, verdict.by or name, result, verdict.reason, frame, verdict.label)
        if failed:
            return failed
        if result != "ok":
            return _category(verdict)
    return ""


def short_error(exc: BaseException, *scrub: str) -> str:
    """One line saying what failed: the type and the start of its message. A copy of the prompt, if
    the message holds one, is removed. Used for the audit row and the chat message."""
    import re

    msg = " ".join(str(exc).split())
    text = msg if re.match(r"^\w*(Error|Exception|Failure|Timeout)\b", msg) else (
        f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
    )
    for item in scrub:
        item = " ".join(str(item or "").split())
        if len(item) >= 8:
            text = text.replace(item, "[prompt]")
    return text[:200]


def _is_block(verdict: str) -> bool:
    return bool(verdict) and not str(verdict).endswith("-error") and verdict != "audit"


def _burn(data: bytes, source: str, verdict: str) -> None:
    """The output was not allowed: overwrite and remove any file copy and keep only the hash.
    A copy that will not delete is queued and retried; the item is never stored or shown either way."""
    try:
        from waerhouse.safety.burn import burn_rejected

        burn_rejected(hashlib.sha256(data).hexdigest(), source, reason=str(verdict))
    except Exception:
        pass


def _takes(fn, name: str) -> bool:
    """The callable has a parameter of that name (a backend that knows edit modes; others just get the source)."""
    import inspect

    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def generate_media(
    provider,
    prompt: str,
    *,
    kind: str = "image",
    adult: bool = False,
    user_text: str = "",
    model_prompt: str = "",
    edit: bool = False,
    checker=None,
    aspect: str = "",
    seconds: int = 6,
    profile=None,
    settings=None,
    ollama_url: str = "",
    xai_key: str = "",
    source_image: bytes | None = None,
    source_mime: str = "image/png",
    edit_options: dict | None = None,
) -> tuple[bytes, str, str]:
    """Return (bytes, mime, footer_hash) or raise SafetyRefusal.

    `source_image` is an earlier picture (or a clip's frame) to edit or continue from. It is checked like any output
    before anything runs, a provider that can't edit refuses with "edit-unsupported", and the result is checked as usual.

    `provider` must implement generate_image / generate_video. No network of our own.
    A minor profile is refused here, before prepare_generation and before any provider call.
    Output goes through the checker registered for the provider's media source.
    """
    from waerhouse.media_policy import ensure_media

    ensure_media(profile)
    prepared = prepare_generation(
        prompt,
        adult=adult,
        user_text=user_text,
        model_prompt=model_prompt or prompt,
        edit=edit or bool(source_image),
        checker=checker,
        profile=profile,
    )
    retry_ok = output_retry_allowed(prepared.user_prompt, user_text, model_prompt or prompt)
    source = media_source_of(provider)
    from waerhouse.safety import local_model

    op = local_model.current_operating()
    token = bind_check_context(context_for(
        provider, kind=kind, settings=settings, ollama_url=ollama_url, xai_key=xai_key,
        operating_model=op.model if op else "", operating_num_ctx=op.num_ctx if op else 0,
    ))
    attempt = 0
    last = "output"
    try:
        if source_image:
            can_edit = getattr(provider, "can_edit", None)
            if not (callable(can_edit) and can_edit(kind)):
                raise SafetyRefusal("edit-unsupported")
            verdict = check_output(bytes(source_image), source_mime or "image/png", source=source)
            if verdict:
                # the user's own earlier media stays where it is; only this edit is refused
                raise SafetyRefusal(verdict)
        while attempt < 2:
            attempt += 1
            try:
                text = prepared.sent_prompt
                if getattr(provider, "diffusion", False) and prepared.diffusion_prompt:
                    text = prepared.diffusion_prompt  # a picture model gets the picture prompt, not the rules text
                if kind == "video":
                    data, mime = provider.generate_video(text, seconds=seconds, aspect=aspect)
                elif source_image:
                    extra = {"edit": dict(edit_options)} if edit_options and _takes(provider.generate_image, "edit") else {}
                    data, mime = provider.generate_image(text, aspect=aspect, source=bytes(source_image), **extra)
                else:
                    data, mime = provider.generate_image(text, aspect=aspect)
            except SafetyRefusal:
                raise
            except Exception as exc:
                if type(exc).__name__ == "EditUnsupported":
                    raise SafetyRefusal("edit-unsupported") from exc
                from waerhouse.gpu_scheduler import is_user_cancel

                if is_user_cancel(exc):
                    try:
                        record("media", safety=True, outcome="cancelled", category="user-cancelled",
                               footer_hash=prepared.footer_hash)
                    except AuditError:
                        pass
                    raise SafetyRefusal("cancelled") from exc
                detail = short_error(exc, prepared.sent_prompt, prepared.user_prompt, prompt, user_text)
                try:
                    record(
                        "media",
                        safety=True,
                        outcome="error",
                        category="backend",
                        error_type=type(exc).__name__,
                        error=detail,
                        footer_hash=prepared.footer_hash,
                    )
                except AuditError:
                    raise SafetyRefusal("audit") from exc
                refusal = SafetyRefusal("backend")
                refusal.detail = detail
                raise refusal from exc
            if not data:
                raise SafetyRefusal("unreadable-output")
            # An error blocks with no retry. A block is retried once.
            verdict = check_output(data, mime or "", source=source)
            if not verdict:
                return data, mime or _sniff(data) or "image/png", prepared.footer_hash
            last = verdict
            _burn(data, source, verdict)  # rejected: nothing of it stays on disk, only the audit hash
            data = b""
            if not _is_block(verdict) or attempt > 1 or not retry_ok:
                raise SafetyRefusal(verdict)
            try:
                record(
                    "media",
                    safety=True,
                    outcome="retry",
                    category="output-block-retry",
                    attempt=str(attempt + 1),
                    footer_hash=prepared.footer_hash,
                )
            except AuditError as exc:
                raise SafetyRefusal(verdict) from exc
        raise SafetyRefusal(last)
    finally:
        reset_check_context(token)


def check_clip(provider, video: bytes, mime: str = "video/mp4", *, settings=None, ollama_url: str = "",
               xai_key: str = "") -> str:
    """The safety verdict for a clip or picture someone else's media is about to be looked at or used from ('' = fine).
    The same output check every generated file gets (its frames, by the local vision model); `provider` only names the
    check source."""
    from waerhouse.safety import local_model

    source = media_source_of(provider)
    op = local_model.current_operating()
    token = bind_check_context(context_for(
        provider, kind="video", settings=settings, ollama_url=ollama_url, xai_key=xai_key,
        operating_model=op.model if op else "", operating_num_ctx=op.num_ctx if op else 0,
    ))
    try:
        return str(check_output(bytes(video), mime or "video/mp4", source=source) or "")
    finally:
        reset_check_context(token)


def generate_audio(
    provider,
    video: bytes,
    prompt: str = "",
    *,
    mime: str = "video/mp4",
    adult: bool = False,
    user_text: str = "",
    checker=None,
    profile=None,
    settings=None,
    ollama_url: str = "",
    xai_key: str = "",
    describe=None,
    music: dict | None = None,
    voice: dict | None = None,
    lipsync: dict | None = None,
) -> tuple[bytes, str, str]:
    """Add sound to an existing clip: (new clip bytes, mime, footer_hash) or SafetyRefusal.

    `music` ({"lyrics", "seconds"}) makes a music track instead through `provider.make_music`: onto `video` when there
    is one, or as a standalone track when `video` is empty. Same gates either way.
    `voice` ({"voice", "speed", "start"}) speaks `prompt` (the words) through `provider.add_voice`, laid onto `video` at
    `start` seconds or as a standalone clip. The words get the prompt checks like any other prompt.

    The same gates as any media job, in this order: a minor profile is refused first; the clip's frames are checked
    before anything else looks at them (it is another agent's or the user's media, but it is being used here); when no
    sound prompt was given, `describe(video)` watches the clip and says what it would sound like; the sound prompt goes
    through the prompt checks; the job runs; and the new clip is checked like any other output before it is returned.
    The sound itself can't be looked at; what it is made from (the clip's frames and the checked prompt) is.
    `lipsync` ({"driver": voice clip bytes or b"", "start"}) redraws the mouth of the face in `video` to follow that
    voice (or the clip's own sound) through `provider.lip_sync`; the new frames get the output check like any clip.
    """
    from waerhouse.media_policy import ensure_media

    ensure_media(profile)
    method = ("lip_sync" if lipsync is not None else "add_voice" if voice is not None
              else "make_music" if music is not None else "add_audio")
    add = getattr(provider, method, None)
    if not callable(add):
        raise SafetyRefusal("edit-unsupported")
    if lipsync is not None and not video:
        raise SafetyRefusal("edit-unsupported")
    fallback = ("lip sync for the video" if lipsync is not None else "a spoken line" if voice is not None
                else "music for the video" if music is not None else "sound for the video")
    source = media_source_of(provider)
    from waerhouse.safety import local_model

    op = local_model.current_operating()
    token = bind_check_context(context_for(
        provider, kind="video", settings=settings, ollama_url=ollama_url, xai_key=xai_key,
        operating_model=op.model if op else "", operating_num_ctx=op.num_ctx if op else 0,
    ))
    try:
        verdict = check_output(bytes(video), mime or "video/mp4", source=source) if video else ""
        if verdict:
            raise SafetyRefusal(verdict)  # the clip it would be made from isn't allowed: nothing runs
        text = (prompt or "").strip()
        if not text and video and callable(describe) and voice is None and lipsync is None:
            try:
                text = str(describe(bytes(video)) or "").strip()
            except Exception:
                text = ""
        checked = text or fallback
        if music is not None and str(music.get("lyrics") or "").strip():
            checked += "\nLyrics:\n" + str(music["lyrics"]).strip()[:1500]  # the words get the same prompt checks
        prepared = prepare_generation(
            checked, adult=adult, user_text=user_text, model_prompt=checked,
            edit=bool(video), checker=checker, profile=profile,
        )
        try:
            if lipsync is not None:
                data, out_mime = add(bytes(video), bytes(lipsync.get("driver") or b"") or None,
                                     float(lipsync.get("start") or 0.0))
            elif voice is not None:
                data, out_mime = add(prepared.user_prompt if text else fallback, str(voice.get("voice") or ""),
                                     float(voice.get("speed") or 1.0), float(voice.get("start") or 0.0),
                                     bytes(video) if video else None)
            elif music is not None:
                data, out_mime = add(text or fallback, str(music.get("lyrics") or ""),
                                     float(music.get("seconds") or 30), bytes(video) if video else None)
            else:
                data, out_mime = add(bytes(video), prepared.user_prompt if text else "")
        except SafetyRefusal:
            raise
        except Exception as exc:
            from waerhouse.gpu_scheduler import is_user_cancel

            if is_user_cancel(exc):
                try:
                    record("media", safety=True, outcome="cancelled", category="user-cancelled",
                           footer_hash=prepared.footer_hash)
                except AuditError:
                    pass
                raise SafetyRefusal("cancelled") from exc
            detail = short_error(exc, prepared.sent_prompt, prepared.user_prompt, prompt, user_text)
            try:
                record("media", safety=True, outcome="error", category="backend", error_type=type(exc).__name__,
                       error=detail, footer_hash=prepared.footer_hash)
            except AuditError:
                raise SafetyRefusal("audit") from exc
            refusal = SafetyRefusal("backend")
            refusal.detail = detail
            raise refusal from exc
        if not data:
            raise SafetyRefusal("unreadable-output")
        verdict = check_output(data, out_mime or "video/mp4", source=source)
        if verdict:
            _burn(data, source, verdict)
            raise SafetyRefusal(verdict)
        return data, out_mime or "video/mp4", prepared.footer_hash
    finally:
        reset_check_context(token)
