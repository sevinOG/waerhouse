"""Shared provider types and HTTP helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from waerhouse.safety.audit import redact

_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_BEARER = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
USER_AGENT = "Waerhouse/1.0"  # a single plain token; sent as-is, never with a key in it


def disarm_outbound(session) -> None:
    """Stop requests from swapping in netrc basic auth or an env proxy.

    With trust_env left on, requests treats a netrc hit as authentication and overwrites the
    Authorization header (HTTPBasicAuth sets it to ``Basic ...``). xAI then sees a credential
    that is not the key and answers HTTP 400 "Incorrect API key provided". A plain urllib
    request does not apply netrc, so the same key works there.
    """
    if session is None:
        return
    try:
        if hasattr(session, "trust_env"):
            session.trust_env = False
    except Exception:
        return


def bearer_header(key: str) -> str:
    """``Bearer <key>`` for a real key, or ``""`` when there is nothing safe to send."""
    from waerhouse.secrets import is_masked_placeholder, normalize_api_key

    cleaned = normalize_api_key(key)
    if not cleaned or is_masked_placeholder(cleaned):
        return ""
    return "Bearer " + cleaned


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, status: int = 0, kind: str = ""):
        self.status = status
        self.kind = kind  # "key", "quota", "rate", "server" or "other" when it came from an HTTP error; else ""
        super().__init__(public_error(message))


def public_error(message: str, limit: int = 180) -> str:
    text = redact(_BEARER.sub("Bearer [redacted]", str(message or "")))
    text = " ".join(text.split())
    return text[:limit]


def visible_text(content, thinking: str = "") -> str:
    """Drop thinking traces. The thinking field is not the reply."""
    del thinking
    if isinstance(content, list):
        bits = []
        for part in content:
            if isinstance(part, str):
                bits.append(part)
            elif isinstance(part, dict) and part.get("type") in {None, "text"}:
                bits.append(str(part.get("text") or ""))
        content = "\n".join(bits)
    text = _THINK.sub("", "" if content is None else str(content)).strip()
    return text


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)
    reasoning: str = ""  # the model's thinking that came with this call; only a local model's own prompt gets it back


@dataclass
class Turn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""  # never shown: kept so a local Gemma 4 gets it back with its tool call (its template needs it)
    finish_reason: str = ""  # OpenAI "length" when the reply was cut off at the token limit


def parse_tool_calls(raw_calls) -> list[ToolCall]:
    calls = []
    for index, item in enumerate(raw_calls or []):
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = str(fn.get("name") or item.get("name") or "").strip()
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append(ToolCall(id=str(item.get("id") or f"call_{index}"), name=name, arguments=args))
    return calls


def image_parts(images: list | None) -> list[dict]:
    """OpenAI-style image parts. `images` items are {mime, b64} or {mime, url}."""
    from waerhouse.media_policy import model_images

    images = model_images(images)
    parts = []
    for item in images or []:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or ""
        if not url and item.get("b64"):
            mime = item.get("mime") or "image/png"
            url = f"data:{mime};base64,{item['b64']}"
        if url:
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


# --- how providers report a failed request --------------------------------------------------------------------
# xAI: a wrong key is HTTP 400 "Incorrect API key provided" (401 only when no key was sent). OpenAI, Groq, Meta and
# OpenRouter: 401. Anthropic: 401 authentication_error (403 permission_error). Google: 400 API_KEY_INVALID or 403
# PERMISSION_DENIED. Money problems are their own thing: OpenAI 429 insufficient_quota / spend limits, OpenRouter 402,
# Anthropic 402 billing_error or a 429 spend cap. A plain 429 is a rate limit, 5xx is the provider's.
KEY_HINTS = (
    "incorrect api key", "invalid api key", "invalid key", "api key provided", "api key not valid",
    "invalid x-api-key", "invalid credentials", "unauthorized", "unauthenticated", "no credentials",
    "authentication", "forbidden", "access denied", "permission denied", "leaked",
)
KEY_CODES = (
    "invalid_api_key", "api_key_invalid", "incorrect_api_key", "invalid_key", "authentication", "unauthenticated",
    "permission_denied", "permission_error",
)
QUOTA_CODES = (
    "insufficient_quota", "credit_balance_exhausted", "billing_error", "payment_required", "spend_limit",
    "usage_limit_exceeded", "quota_exceeded", "enforced_spend_limit_reached",
)
_NOT_SECRET_TEXT = ("bearer ", "sk-", "xai-", "gsk_", "api_key", "api-key")


def error_info(source) -> dict:
    """{"message", "codes"} from a response (or JSON text) in any of the providers' error shapes. The message is
    shortened and dropped when it looks like it holds a secret; `codes` is the lower-case code/type/status/reason
    text used to classify the failure."""
    payload = source
    if hasattr(source, "json") or hasattr(source, "text"):
        payload = None
        try:
            payload = source.json()
        except Exception:
            payload = None
        if payload is None:
            try:
                payload = json.loads(getattr(source, "text", "") or "")
            except Exception:
                payload = None
    elif isinstance(source, (str, bytes)):
        try:
            payload = json.loads(source)
        except Exception:
            payload = None
    codes: list[str] = []
    message = ""

    def take(node) -> None:
        nonlocal message
        if isinstance(node, dict):
            for field_name in ("code", "type", "status", "reason", "error_code", "error_type"):
                value = node.get(field_name)
                if isinstance(value, (str, int)) and str(value):
                    codes.append(str(value))
            text = node.get("message")
            if isinstance(text, str) and text.strip() and not message:
                message = text
            for field_name in ("details", "metadata"):
                inner = node.get(field_name)
                if isinstance(inner, list):
                    for item in inner:
                        take(item)
                elif isinstance(inner, dict):
                    take(inner)
            inner = node.get("error")
            if isinstance(inner, dict):
                take(inner)
            elif isinstance(inner, str) and inner.strip() and not message:
                message = inner

    take(payload)
    message = " ".join(message.split())
    classify_text = message.lower()[:400]  # used only to classify; never shown (xAI's own text holds a masked key)
    if any(part in classify_text for part in _NOT_SECRET_TEXT):
        message = ""
    return {"message": message[:180].rstrip(), "codes": " ".join(codes).lower(), "text": classify_text}


def classify_http(status: int, info: dict | None) -> str:
    """"key" (the key was refused), "quota" (out of credit or over a spend limit), "rate", "server" or "other"."""
    info = info or {}
    codes = str(info.get("codes") or "")
    message = str(info.get("text") or info.get("message") or "").lower()
    if status == 402 or any(part in codes for part in QUOTA_CODES):
        return "quota"
    if status == 429:
        return "rate"
    if status in (401, 403):
        return "key"
    if status == 400 and (any(part in codes for part in KEY_CODES) or any(part in message for part in KEY_HINTS)):
        return "key"
    if status >= 500:
        return "server"
    return "other"


def plain_http_error(status: int, kind: str, message: str = "", what: str = "The provider returned an error") -> str:
    if kind == "key":
        return f"The key was refused (HTTP {status}). Check it and try again."
    if kind == "quota":
        return f"The account is out of credit or over its spend limit (HTTP {status})."
    if kind == "rate":
        return f"The provider is rate limiting (HTTP {status}). Wait a moment and try again."
    if kind == "server":
        return f"The provider had an error (HTTP {status}). Try again later."
    return f"{what} (HTTP {status})" + (f": {message}" if message else "")


def describe_http(response, what: str = "The provider returned an error") -> tuple[str, str]:
    """(kind, plain text) for a failed HTTP response."""
    status = int(getattr(response, "status_code", 0) or 0)
    info = error_info(response)
    kind = classify_http(status, info)
    return kind, plain_http_error(status, kind, info["message"], what)


def describe_exception(exc: BaseException) -> str:
    """One plain line for any failure, a bad key, a network problem or anything else. Never a key or a trace."""
    if isinstance(exc, ProviderError):
        kind = str(getattr(exc, "kind", "") or "")
        if kind in {"key", "quota", "rate", "server"} and getattr(exc, "status", 0):
            return plain_http_error(int(exc.status), kind)
        return str(exc) or "provider error"
    name = type(exc).__name__.lower()
    low = str(exc).lower()
    if "ssl" in name or "certificate" in low:
        return "Could not reach the provider (TLS or certificate error)."
    if "timeout" in name or "timed out" in low:
        return "The provider did not answer in time (timed out)."
    if "proxy" in name:
        return "Could not reach the provider (proxy error)."
    if "connection" in name or "connect" in low or "resolution" in low or "dns" in low:
        return "Could not reach the provider (network error)."
    return public_error(str(exc) or type(exc).__name__)


def log_provider_failure(where: str, exc: BaseException | str, **fields) -> None:
    """One redacted line in logs/worker.log: where it failed, the HTTP status and kind, and the plain reason.
    Never a key, a prompt or a body. Never raises."""
    try:
        from waerhouse import worker_log

        status = int(getattr(exc, "status", 0) or 0)
        kind = str(getattr(exc, "kind", "") or "")
        reason = exc if isinstance(exc, str) else describe_exception(exc)
        worker_log.log("provider-error", reason, where=where, status=status or "", kind=kind,
                       error=type(exc).__name__ if not isinstance(exc, str) else "", **fields)
    except Exception:
        pass


def raise_for_status(response) -> dict:
    status = getattr(response, "status_code", 200) or 200
    if status >= 400:
        body = getattr(response, "text", "") or ""
        kind = classify_http(int(status), error_info(response))
        raise ProviderError(f"HTTP {status}: {body[:400]}", status=status, kind=kind)
    try:
        data = response.json()
    except Exception as exc:
        raise ProviderError("The provider returned unreadable JSON.") from exc
    if not isinstance(data, dict):
        raise ProviderError("The provider returned an unexpected payload.")
    inner = data.get("error")
    if isinstance(inner, dict) and not data.get("choices") and not data.get("data"):
        # OpenRouter reports some failures inside a 200 body: {"error": {"code": 402, "message": "..."}}
        info = error_info(data)
        try:
            code = int(inner.get("code") or 0)
        except (TypeError, ValueError):
            code = 0
        kind = classify_http(code or 500, info)
        raise ProviderError(f"HTTP {code or 200}: {info['message'] or 'the provider reported an error'}",
                            status=code, kind=kind)
    return data


def iter_utf8_lines(response):
    """Lines of a streamed reply, always decoded as UTF-8.

    requests decodes `text/event-stream` without a charset as ISO-8859-1 (llama-server sends no charset), which turned
    every em dash and curly apostrophe into mojibake ('thanksâ€”glad'). Raw bytes go through an incremental decoder,
    so a character split across two network chunks is joined first; only a truncated tail at the very end is replaced.
    """
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    content = getattr(response, "iter_content", None)
    if callable(content):
        chunks = content(chunk_size=512, decode_unicode=False)  # as iter_lines read before: chunked SSE arrives at once
    else:
        chunks = (line + (b"\n" if isinstance(line, bytes) else "\n")
                  for line in response.iter_lines(decode_unicode=False))
    buffer = ""
    for chunk in chunks:
        if not chunk:
            continue
        if isinstance(chunk, str):
            buffer += chunk
        else:
            try:
                buffer += decoder.decode(chunk)
            except UnicodeDecodeError:
                buffer += bytes(chunk).decode("utf-8", "replace")
                decoder.reset()
        while True:
            cut = min((i for i in (buffer.find("\n"), buffer.find("\r")) if i >= 0), default=-1)
            if cut < 0:
                break
            line, buffer = buffer[:cut], buffer[cut + 1:]
            yield line  # a \r\n pair gives one extra empty line: callers skip empty lines
    try:
        buffer += decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        buffer += "\ufffd"
    if buffer:
        yield buffer


def build_provider(profile: dict, api_key: str, session):
    kind = (profile or {}).get("kind") or "xai"
    base = (profile or {}).get("base_url") or ""
    if kind == "ollama":
        from waerhouse.providers.ollama import OllamaProvider

        return OllamaProvider(session, base_url=base or "http://localhost:11434")
    if kind == "llamacpp":
        from waerhouse.providers.llamacpp import DEFAULT_BASE, LlamaCppProvider

        return LlamaCppProvider(session, api_key=api_key, base_url=base or DEFAULT_BASE,
                                models_dir=str((profile or {}).get("models_dir") or ""),
                                launch_dir=str((profile or {}).get("launch_dir") or ""),
                                provider_id=str((profile or {}).get("id") or ""),
                                server_path=str((profile or {}).get("server_path") or ""),
                                auto_start=(profile or {}).get("auto_start", True) is not False,
                                idle_min=(profile or {}).get("idle_min"), ctx=(profile or {}).get("ctx"),
                                ngl=(profile or {}).get("ngl"), parallel=(profile or {}).get("parallel"),
                                keep_alive_s=(profile or {}).get("keep_alive_s"))
    if kind == "bridge":
        from waerhouse.providers.bridge import BridgeProvider

        return BridgeProvider(session, api_key=api_key, base_url=base,
                              reply_timeout_s=(profile or {}).get("reply_timeout_s"))
    if kind == "eche":
        from waerhouse.providers.eche import EcheProvider

        return EcheProvider(session, reply_timeout_s=(profile or {}).get("reply_timeout_s") or 300)
    if kind == "openai":
        from waerhouse.providers.openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(session, api_key=api_key, base_url=base or "https://api.openai.com/v1")
    if kind in {"xai", "meta", "groq", "openrouter"}:
        from waerhouse.providers.cloud_slots import base_for

        base = base_for(kind, base)
    if kind in {"meta", "groq", "openrouter"}:
        from waerhouse.providers.openai_compat import OpenAICompatProvider

        # OpenRouter lists models without a key, so its Test also asks /key, which refuses a bad one
        return OpenAICompatProvider(session, api_key=api_key, base_url=base,
                                    key_check_path="/key" if kind == "openrouter" else "")
    from waerhouse.providers.xai import XaiProvider

    return XaiProvider(session, api_key=api_key, base_url=base or "https://api.x.ai/v1")
