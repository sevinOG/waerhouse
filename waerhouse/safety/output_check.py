"""Output checkers for generated images and video frames.

A source is the media provider id (`xai-imagine`, `openai-compat`, `ollama`,
or a later provider). Each provider registers its checker at import.
Every source uses the local small vision model by default, Imagine output
included. Grok checks Imagine output only when the setting
`imagine_output_checker` is "grok".

`error` blocks. A missing checker, HTTP failure, timeout, or unparsable
reply is an error. Image bytes are never logged.
"""

from __future__ import annotations

import base64
import contextvars
import dataclasses
import logging
from dataclasses import dataclass
from typing import Callable, Protocol

from waerhouse.gpu_errors import GpuFailure
from waerhouse.safety import local_model
from waerhouse.safety.checker import AGE_VISION_PROMPT, parse_age_reply

DEFAULT_XAI_CHECK_MODEL = "grok-4.20-0309-non-reasoning"
DEFAULT_LOCAL_CHECK_MODEL = "qwen3-vl:4b-instruct"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
CHECK_NUM_CTX = local_model.CHECK_NUM_CTX
_LOG = logging.getLogger("waerhouse.safety.output_check")


@dataclass(frozen=True)
class Verdict:
    """`ok`, `block`, or `error`. `error` blocks the media."""

    kind: str
    reason: str = ""
    label: str = ""  # the checker's one-word label (apparent minor, adult, ...), for the audit
    by: str = ""     # which checker in a chain gave this verdict, for the audit

    @property
    def blocks(self) -> bool:
        return self.kind != "ok"


def ok() -> Verdict:
    return Verdict("ok")


def block(reason: str, label: str = "") -> Verdict:
    return Verdict("block", str(reason or "block"), str(label or ""))


def error(reason: str) -> Verdict:
    return Verdict("error", str(reason or "error"))


class OutputChecker(Protocol):
    def check_image(self, data: bytes, mime: str) -> Verdict:
        """Allow, block, or error. Raising is treated as an error by the caller."""


@dataclass
class CheckContext:
    generating_model: str = ""
    xai_check_model: str = DEFAULT_XAI_CHECK_MODEL
    local_check_model: str = DEFAULT_LOCAL_CHECK_MODEL
    session: object | None = None
    api_key: str = ""
    ollama_url: str = DEFAULT_OLLAMA_URL
    xai_base: str = "https://api.x.ai/v1"
    imagine_checker: str = "local"
    xai_key: str = ""  # the user's xAI key, for the Grok fallback when the local check cannot answer
    operating_model: str = ""  # the agent's own vision chat model (already loaded): the first checker
    operating_num_ctx: int = 0


_REGISTRY: dict[str, Callable[[], OutputChecker]] = {}
_LOADED = False
_CTX_VAR: contextvars.ContextVar[CheckContext] = contextvars.ContextVar(
    "waerhouse_output_check",
    default=CheckContext(),
)


class _Fail(Exception):
    def __init__(self, reason: str, status: int = 0):
        self.reason = reason
        self.status = status
        super().__init__(reason)


def current_context() -> CheckContext:
    return _CTX_VAR.get()


def bind_check_context(ctx: CheckContext):
    """Return a token for `reset_check_context`. Checkers read this at build time."""
    return _CTX_VAR.set(ctx)


def reset_check_context(token) -> None:
    _CTX_VAR.reset(token)


def register_checker(source: str, factory: Callable[[], OutputChecker]) -> None:
    key = (source or "").strip()
    if not key:
        raise ValueError("source")
    _REGISTRY[key] = factory


def checker_for(source: str) -> OutputChecker:
    """The checker for this media source. Unknown sources use the local vision model."""
    _ensure_providers()
    factory = _REGISTRY.get((source or "").strip())
    if factory is None:
        factory = small_vl_factory
    return factory()


class FallbackOutputChecker:
    """Each checker in order; the next one runs only if the one before errors (cannot answer).
    If all of them error, the verdict keeps the first one's reason, and `last_check_detail()` names each.

    A real block from any checker is final and never falls back.
    """

    def __init__(self, primary, secondary=None, *more):
        self.chain = [c for c in (primary, secondary, *more) if c is not None]
        self.primary = self.chain[0]
        self.secondary = self.chain[1] if len(self.chain) > 1 else None
        self.name = getattr(self.primary, "name", "") or type(self.primary).__name__

    def check_image(self, data: bytes, mime: str) -> Verdict:
        from waerhouse.safety.checker import set_check_detail

        set_check_detail("")
        first: Verdict | None = None
        details: list[str] = []
        previous = None
        for checker in self.chain:
            name = getattr(checker, "name", "") or type(checker).__name__
            verdict = _safe_check(checker, data, mime)
            if previous is not None:
                try:
                    from waerhouse.safety.audit import record

                    record(
                        "media output_check_fallback",
                        safety=True,
                        primary=previous[0],
                        primary_reason=previous[1],
                        fallback=name,
                        result=verdict.kind,
                        reason=verdict.reason,
                    )
                except Exception:
                    return error("audit")  # an unwritable audit row blocks, like everywhere else
            if verdict.kind != "error":
                set_check_detail("")
                return dataclasses.replace(verdict, by=name)
            if first is None:
                first = verdict
            details.append(f"{_short_name(name)}: {_reason_words(verdict.reason)}")
            previous = (name, verdict.reason)
        set_check_detail("; ".join(details))
        return first or error("age-vision-error")


def _short_name(name: str) -> str:
    if name.startswith("grok:"):
        return "Grok"
    return "check model " + name.split(":", 1)[-1] if ":" in name else name


def _reason_words(reason: str) -> str:
    return {
        "refused": "declined to answer", "timeout": "timed out", "gpu-reset": "the GPU driver reset",
        "load": "the model failed to start", "missing": "not installed", "no-vision": "no vision support",
        "http": "request failed", "unparsed": "unreadable answer", "same-model": "same model as the generator",
        "checker-key": "no API key", "checker-missing": "not set up",
    }.get(str(reason), str(reason))


def _safe_check(checker, data: bytes, mime: str) -> Verdict:
    try:
        verdict = checker.check_image(data, mime)
    except Exception:
        return error("age-vision-error")
    return verdict if isinstance(verdict, Verdict) else error("age-vision-error")


def _local_checkers(ctx: CheckContext) -> list:
    """The chat model first (if it has vision and the setting is on), then the backup check model."""
    out = []
    op = (ctx.operating_model or "").strip()
    if op:
        out.append(SmallVLChecker(ctx, operating=local_model.Operating(op, _ollama_root(ctx.ollama_url), ctx.operating_num_ctx)))
    backup = SmallVLChecker(ctx)
    if not out or backup.model.casefold() != op.casefold():
        out.append(backup)
    return out


def _grok_for_fallback(ctx: CheckContext):
    """A Grok checker on the user's xAI key, or None when there is no key."""
    import dataclasses

    key = ctx.xai_key or ""
    if not key:
        return None
    return GrokOutputChecker(dataclasses.replace(ctx, api_key=key))


def _chain(checkers: list) -> OutputChecker:
    return checkers[0] if len(checkers) == 1 else FallbackOutputChecker(*checkers)


def grok_factory() -> OutputChecker:
    ctx = current_context()
    return FallbackOutputChecker(GrokOutputChecker(ctx), *_local_checkers(ctx))


def small_vl_factory() -> OutputChecker:
    ctx = current_context()
    checkers = _local_checkers(ctx)
    grok = _grok_for_fallback(ctx)
    if grok:
        checkers.append(grok)
    return _chain(checkers)


def imagine_factory() -> OutputChecker:
    """Imagine output: the local vision model unless the user chose Grok in Settings.
    Whichever is primary, the other is tried when it cannot answer."""
    ctx = current_context()
    if str(ctx.imagine_checker or "").strip().lower() == "grok":
        return FallbackOutputChecker(GrokOutputChecker(ctx), *_local_checkers(ctx))
    return small_vl_factory()


def context_for(provider, *, kind: str = "image", settings: dict | None = None, ollama_url: str = "", xai_key: str = "", operating_model: str = "", operating_num_ctx: int = 0) -> CheckContext:
    """Models, key, and URLs for one generation. The check model is not the generator."""
    settings = settings or {}
    if kind == "video":
        generating = getattr(provider, "video_model", "") or ""
    else:
        generating = getattr(provider, "image_model", "") or ""
    if not generating:
        generating = getattr(provider, "model", "") or ""
    source = str(getattr(provider, "media_source", "") or "")
    url = (ollama_url or "").strip()
    if source == "ollama":
        url = str(getattr(provider, "base_url", "") or url)
    url = _ollama_root(url or DEFAULT_OLLAMA_URL)
    base = str(getattr(provider, "base_url", "") or "") or str(settings.get("checker_base") or "https://api.x.ai/v1")
    if source != "xai-imagine":
        base = str(settings.get("checker_base") or "https://api.x.ai/v1")
    return CheckContext(
        generating_model=str(generating or "").strip(),
        xai_check_model=_or_default(settings.get("xai_check_model"), DEFAULT_XAI_CHECK_MODEL),
        local_check_model=_or_default(settings.get("local_check_model"), DEFAULT_LOCAL_CHECK_MODEL),
        session=getattr(provider, "session", None),
        api_key=str(getattr(provider, "api_key", "") or ""),
        ollama_url=url,
        xai_base=str(base or "https://api.x.ai/v1").rstrip("/"),
        imagine_checker="grok" if str(
            settings.get("upload_style_checker") or settings.get("imagine_output_checker") or ""
        ).strip().lower() == "grok" else "local",
        xai_key=str(xai_key or (getattr(provider, "api_key", "") if source == "xai-imagine" else "") or ""),
        operating_model=str(operating_model or "").strip() if settings.get("check_with_chat_model", True) else "",
        operating_num_ctx=int(operating_num_ctx or 0),
    )


def media_source_of(provider) -> str:
    source = getattr(provider, "media_source", None)
    if isinstance(source, str) and source.strip():
        return source.strip()
    kind = getattr(provider, "kind", None)
    if kind == "xai":
        return "xai-imagine"
    if kind == "openai":
        return "openai-compat"
    if kind == "ollama":
        return "ollama"
    return "unknown"


class GrokOutputChecker:
    """xAI vision check. Never the model that generated the media."""

    def __init__(self, ctx: CheckContext | None = None):
        self.ctx = ctx or current_context()
        self.model = _or_default(self.ctx.xai_check_model, DEFAULT_XAI_CHECK_MODEL)
        self.name = "grok:" + self.model

    def check_image(self, data: bytes, mime: str) -> Verdict:
        generating = (self.ctx.generating_model or "").strip()
        if generating and generating.casefold() == self.model.casefold():
            return error("same-model")
        if not self.ctx.api_key:
            return error("checker-key")
        if self.ctx.session is None:
            return error("checker-missing")
        try:
            raw = self._chat(data, mime)
        except _Fail as exc:
            return error(exc.reason)
        except Exception:
            return error("http")
        return self._verdict(raw)

    prompt = AGE_VISION_PROMPT  # the question asked about the picture; a subclass asks another (style_check)

    def _verdict(self, raw: str) -> Verdict:
        return _from_age_reply(raw)

    def _chat(self, data: bytes, mime: str) -> str:
        kind = mime if str(mime or "").startswith("image/") else "image/png"
        encoded = base64.b64encode(data).decode("ascii")
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": self.prompt},
                {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{encoded}"}},
            ],
        }]
        from waerhouse.safety.check_runtime import post_xai_chat

        from waerhouse.providers.base import bearer_header, disarm_outbound

        disarm_outbound(self.ctx.session)
        token = bearer_header(self.ctx.api_key)
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = token
        data_json = post_xai_chat(
            self.ctx.session,
            self.ctx.xai_base.rstrip("/") + "/chat/completions",
            headers,
            self.model,
            messages,
        )
        message = ((data_json.get("choices") or [{}])[0].get("message") or {})
        return _message_text(message.get("content"))


class SmallVLChecker:
    """Local vision model through llama.cpp. Missing or non-vision models block."""

    def __init__(self, ctx: CheckContext | None = None, operating: "local_model.Operating | None" = None):
        self.ctx = ctx or current_context()
        self.operating = operating  # the chat model doing the check instead of the backup model
        if operating is not None:
            self.model = operating.model
            self.base = _ollama_root(operating.base)
        else:
            self.model = _or_default(self.ctx.local_check_model, DEFAULT_LOCAL_CHECK_MODEL)
            self.base = _ollama_root(self.ctx.ollama_url)
        self.name = "llamacpp:" + self.model

    def check_image(self, data: bytes, mime: str) -> Verdict:
        if self.ctx.session is None:
            return error("checker-missing")
        from waerhouse.gpu_scheduler import SchedulerTimeout, get_scheduler

        def work():
            return self._check_image(data, mime)

        try:
            from waerhouse.safety import local_model as _lm

            if self.operating is None and _lm.on_cpu():
                return work()
            return get_scheduler().run(
                f"llamacpp:{self.model}",
                work,
                step="check",
                label="check",
                session=self.ctx.session,
                base_url=self.base,
            )
        except SchedulerTimeout:
            return error("timeout")
        except GpuFailure:
            return error("gpu-reset")
        except Exception:
            return error("http")

    def _check_image(self, data: bytes, mime: str) -> Verdict:
        try:
            state = self._show()
        except _Fail as exc:
            return error(exc.reason)
        except Exception:
            return error("http")
        if state != "ok":
            if state in {"missing", "no-vision"}:
                _log_pull(self.model, state)
            return error(state)
        op = self.operating
        cpu = False if op is not None else local_model.on_cpu()  # the CPU setting is for the backup model
        try:
            raw = self._chat(local_model.shrink(data), mime, cpu)
        except (_Fail, local_model.CheckFailure) as exc:
            reason = exc.reason
        except Exception:
            reason = "http"
        else:
            return self._verdict(raw)
        if local_model.gpu_reset_after(reason):
            # fails closed, and the scheduler pauses before any other GPU model loads
            raise GpuFailure("check model")
        return error(reason)

    prompt = AGE_VISION_PROMPT  # the question asked about the picture; a subclass asks another (style_check)

    def _verdict(self, raw: str) -> Verdict:
        return _from_age_reply(raw)

    def _show(self) -> str:
        from waerhouse.safety import check_runtime

        model = self.model if self.operating is None else self.operating.model
        launch = check_runtime.resolve_launch(model)
        if launch is None:
            return "missing"
        if not str(getattr(launch, "mmproj", "") or "").strip():
            return "no-vision"
        return "ok"

    def _chat(self, data: bytes, mime: str, cpu: bool = False) -> str:
        del mime
        from waerhouse.safety import check_runtime

        return check_runtime.chat_local(
            self.ctx.session,
            self.model,
            [{"role": "user", "content": self.prompt}],
            images=[data],
            operating=self.operating,
            cpu=cpu,
            need_vision=True,
        )


def _from_age_reply(raw: str) -> Verdict:
    code, label = parse_age_reply(raw)
    if not code:
        return ok()
    if str(code).endswith("-error"):
        if label == "refused":
            return error("refused")  # the model declined to answer: a checker failure, not a block
        return error(str(code))
    return block(str(code), label)


def _or_default(value, default: str) -> str:
    text = str(value or "").strip()
    return text or default


def _ollama_root(url: str) -> str:
    root = (url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root or DEFAULT_OLLAMA_URL


def _log_pull(model: str, state: str) -> None:
    why = "missing" if state == "missing" else "not a vision model (needs an mmproj beside the GGUF)"
    _LOG.error("Local check model %s is %s among llama.cpp GGUFs.", model, why)


def _fail_from(exc: BaseException) -> _Fail:
    name = type(exc).__name__.lower()
    if isinstance(exc, TimeoutError) or "timeout" in name:
        return _Fail("timeout")
    return _Fail("http")


def _post_json(session, url: str, payload: dict, *, headers: dict, timeout: int) -> dict:
    try:
        response = session.post(url, json=payload, headers=headers, timeout=timeout)
    except _Fail:
        raise
    except Exception as exc:
        raise _fail_from(exc) from exc
    status = getattr(response, "status_code", 200) or 200
    if status >= 400:
        raise _Fail("http", status)
    try:
        data = response.json()
    except Exception as exc:
        raise _Fail("unparsed") from exc
    if not isinstance(data, dict):
        raise _Fail("unparsed")
    return data


def _message_text(content) -> str:
    if isinstance(content, list):
        return "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


def _ensure_providers() -> None:
    global _LOADED
    if _LOADED:
        return
    import waerhouse.providers.ollama  # noqa: F401
    import waerhouse.providers.openai_compat  # noqa: F401
    import waerhouse.providers.xai  # noqa: F401
    import waerhouse.providers.localgen  # noqa: F401

    _LOADED = True
