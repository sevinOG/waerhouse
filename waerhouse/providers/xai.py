"""xAI chat completions, plus image and video generation."""

from __future__ import annotations

import base64

from waerhouse.providers.base import (
    iter_utf8_lines,
    USER_AGENT,
    ProviderError,
    Turn,
    bearer_header,
    classify_http,
    describe_exception,
    disarm_outbound,
    error_info,
    image_parts,
    parse_tool_calls,
    raise_for_status,
    visible_text,
)

DEFAULT_BASE = "https://api.x.ai/v1"


def xai_get_headers(api_key: str) -> dict:
    """Headers for GET https://api.x.ai/v1/models and GET /v1/language-models.

    No Content-Type and no body. Authorization is exactly ``Bearer <key>`` when a real key is set.
    """
    headers = {
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    token = bearer_header(api_key)
    if token:
        headers["Authorization"] = token
    return headers


class StreamTimeout(ProviderError):
    """A streamed answer ran past its total deadline (the per-chunk wait is the HTTP read timeout)."""
DEFAULT_MODEL = "grok-4"
IMAGE_MODEL = "grok-imagine-image-2.0"
VIDEO_MODEL = "grok-imagine-video-1.5-lite"


class XaiProvider:
    kind = "xai"
    connect_timeout_s = 10.0  # a streamed answer's connect limit (a local server uses a short one)
    media_source = "xai-imagine"
    image_model = IMAGE_MODEL
    video_model = VIDEO_MODEL

    def __init__(self, session, api_key: str = "", base_url: str = DEFAULT_BASE):
        disarm_outbound(session)
        self.session = session
        token = bearer_header(api_key)
        self.api_key = token[7:] if token.startswith("Bearer ") else ""
        self.base_url = (base_url or DEFAULT_BASE).rstrip("/")

    def _headers(self, *, body: bool = True) -> dict:
        """POST/JSON calls send Content-Type. A GET must not: no body and no Content-Type."""
        disarm_outbound(self.session)
        if not body:
            return xai_get_headers(self.api_key)
        headers = xai_get_headers(self.api_key)
        headers["Content-Type"] = "application/json"
        return headers

    def chat(self, messages, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model: str = "",
             timeout: float | None = None, stream: bool = False, total_timeout: float | None = None) -> Turn:
        """`timeout`: seconds to wait for the whole answer (default 60). A long job such as a swarm plan passes more.
        `stream`: the answer arrives in chunks and `timeout` is the longest wait between two chunks (a long plan that
        keeps producing never times out half way); `total_timeout` still caps the whole answer."""
        from waerhouse.media_policy import model_images, strip_message_images

        from waerhouse.reply_stream import current_tap

        tap = current_tap()
        if tap is not None and not stream:
            # One request, streamed, so the phone can show the same tokens the desktop is generating.
            stream = True
        if not self.api_key:
            raise ProviderError("No API key is set.")
        images = model_images(images)
        messages = strip_message_images(messages)
        payload_messages = _with_images(messages, images)
        body = {
            "model": model or DEFAULT_MODEL,
            "messages": payload_messages,
            "temperature": temperature,
            "max_tokens": int(max_tokens or 1024),
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if stream:
            return self._chat_stream(body, idle=float(timeout or 60), total=total_timeout, tap=tap)
        data = raise_for_status(self.session.post(
            self.base_url + "/chat/completions",
            json=body,
            headers=self._headers(),
            timeout=60 if timeout is None else (10, float(timeout)),
        ))
        return turn_from_openai(data)

    def _chat_stream(self, body: dict, *, idle: float, total: float | None, tap=None) -> Turn:
        """A streamed (SSE) chat: the read timeout is per chunk, the total deadline is checked as chunks arrive."""
        import json
        import time

        body = dict(body, stream=True)
        started = time.monotonic()
        response = self.session.post(
            self.base_url + "/chat/completions",
            json=body,
            headers=dict(self._headers(), Accept="text/event-stream"),
            timeout=(self.connect_timeout_s, float(idle)),
            stream=True,
        )
        status = getattr(response, "status_code", 200) or 200
        if status >= 400:
            text = getattr(response, "text", "") or ""
            raise ProviderError(f"HTTP {status}: {text[:400]}", status=status,
                                kind=classify_http(int(status), error_info(response)))
        content: list[str] = []
        thinking: list[str] = []
        calls: dict[int, dict] = {}
        finish_reason = ""
        try:
            for raw in iter_utf8_lines(response):
                if total is not None and time.monotonic() - started >= float(total):
                    raise StreamTimeout(f"the answer took longer than {int(total)} s in total")
                self._on_chunk()
                if not raw:
                    continue  # keep-alive
                line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
                if not line.startswith("data:"):
                    continue  # SSE comments / event names
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if isinstance(chunk, dict) and chunk.get("error"):
                    info = error_info(chunk)
                    try:
                        code = int((chunk["error"] or {}).get("code") or 0) if isinstance(chunk["error"], dict) else 0
                    except (TypeError, ValueError):
                        code = 0
                    raise ProviderError(f"stream error: {str(chunk.get('error'))[:300]}", status=code,
                                        kind=classify_http(code, info) if code else "")
                for choice in (chunk.get("choices") or []) if isinstance(chunk, dict) else []:
                    if choice.get("finish_reason"):
                        finish_reason = str(choice.get("finish_reason") or "")
                    delta = choice.get("delta") or {}
                    if isinstance(delta.get("content"), str):
                        content.append(delta["content"])
                        if delta["content"]:
                            from waerhouse.reply_stream import note_delta

                            note_delta(delta["content"], tap)
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(int(tc.get("index") or 0), {"id": "", "type": "function",
                                                                              "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        slot["function"]["name"] += str(fn.get("name") or "")
                        slot["function"]["arguments"] += str(fn.get("arguments") or "")
                    piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if piece:
                        # reasoning carries no visible text: it only shows the model is still working
                        if isinstance(piece, str) and sum(len(t) for t in thinking) < 60000:
                            thinking.append(piece)
                        self._on_reasoning()
        except ProviderError:
            raise
        except Exception as exc:
            # requests wraps a read timeout inside a stream as a ConnectionError: name it a timeout in plain words
            if "Timeout" in type(exc).__name__ or "timed out" in str(exc).lower():
                raise StreamTimeout(f"no output for {int(idle)} s") from exc
            raise
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        message = {"content": "".join(content), "tool_calls": [calls[i] for i in sorted(calls)] or None,
                   "reasoning_content": "".join(thinking)}
        return turn_from_openai({"choices": [{"message": message, "finish_reason": finish_reason}]})

    def _on_chunk(self) -> None:
        """Any streamed line arrived (a sign of life). Subclasses on the GPU queue restart its run limit here."""

    def _on_reasoning(self) -> None:
        """A streamed reasoning chunk arrived (never part of the reply). Subclasses show it as 'still working'."""

    # What the Model box offers when the list can't be read. Only xAI has a known default; other providers get nothing,
    # so a wrong guess is never shown as if it were a real model.
    fallback_models: tuple = (DEFAULT_MODEL,)
    key_check_path = ""  # a path that fails for a bad key even where /models is public (OpenRouter: /key)

    def list_models(self) -> list[str]:
        """The provider's model ids. A failure raises with the real reason (bad key, HTTP status, network); it is never
        swallowed into a made-up list. With no key set, xAI offers its default and the others offer nothing."""
        if not self.api_key:
            return list(self.fallback_models)
        data = raise_for_status(self.session.get(
            self.base_url + "/models",
            headers=self._headers(body=False),
            timeout=20,
        ))
        names = []
        items = data.get("data")
        if not isinstance(items, list):
            items = data.get("models")
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict):
                mid = str(item.get("id") or "").strip()
                if mid:
                    names.append(mid)
        return names or list(self.fallback_models)

    def check_key(self) -> None:
        """Raise ProviderError when the key is refused. OpenRouter's model list is public, so it has its own check."""
        if self.key_check_path:
            raise_for_status(self.session.get(
                self.base_url + self.key_check_path,
                headers=self._headers(body=False),
                timeout=20,
            ))

    def test_connection(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "not set"
        try:
            self.check_key()
            names = self.list_models()
            return True, f"connected ({len(names)} models)" if names else "connected"
        except Exception as exc:
            from waerhouse.providers.base import log_provider_failure

            log_provider_failure("test", exc, kind_of=self.kind)
            return False, describe_exception(exc)

    def generate_image(self, prompt: str, aspect: str = "") -> tuple[bytes, str]:
        body = {"model": IMAGE_MODEL, "prompt": prompt}
        if aspect:
            body["aspect_ratio"] = aspect
        data = raise_for_status(self.session.post(
            self.base_url + "/images/generations",
            json=body,
            headers=self._headers(),
            timeout=120,
        ))
        return _media_bytes(self.session, data, "image/png")

    def generate_video(self, prompt: str, seconds: int = 6, aspect: str = "") -> tuple[bytes, str]:
        body = {
            "model": VIDEO_MODEL,
            "prompt": prompt,
            "duration": int(seconds or 6),
            "resolution": "480p",
        }
        if aspect:
            body["aspect_ratio"] = aspect
        data = raise_for_status(self.session.post(
            self.base_url + "/videos/generations",
            json=body,
            headers=self._headers(),
            timeout=180,
        ))
        if _has_bytes(data):
            return _media_bytes(self.session, data, "video/mp4")
        request_id = str(data.get("request_id") or data.get("id") or "")
        if not request_id:
            nested = data.get("data") or {}
            if isinstance(nested, dict):
                request_id = str(nested.get("request_id") or "")
        if not request_id:
            raise ProviderError("Video generation did not return a request id.")
        polled = raise_for_status(self.session.get(
            f"{self.base_url}/videos/{request_id}",
            headers=self._headers(body=False),
            timeout=60,
        ))
        return _media_bytes(self.session, polled, "video/mp4")


def _with_images(messages, images) -> list:
    """Attach pictures to the latest user turn. An earlier turn must not receive them."""
    parts = image_parts(images)
    out = [dict(m) for m in messages or [] if isinstance(m, dict)]
    if not parts:
        return out
    for index in range(len(out) - 1, -1, -1):
        msg = out[index]
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            out[index] = {
                **msg,
                "content": [{"type": "text", "text": msg["content"]}, *parts],
            }
            return out
    out.append({"role": "user", "content": [{"type": "text", "text": ""}, *parts]})
    return out


def turn_from_openai(data: dict) -> Turn:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = visible_text(message.get("content"), str(message.get("reasoning") or message.get("thinking") or ""))
    reasoning = message.get("reasoning_content") or message.get("reasoning") or message.get("thinking") or ""
    return Turn(text=text, tool_calls=parse_tool_calls(message.get("tool_calls")),
                reasoning=reasoning if isinstance(reasoning, str) else "",
                finish_reason=str(choice.get("finish_reason") or ""))


def _has_bytes(payload: dict) -> bool:
    item = _first_item(payload)
    return bool(item.get("b64_json") or item.get("b64") or payload.get("b64_json"))


def _first_item(payload: dict) -> dict:
    data = payload.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data[0]
    if isinstance(data, dict):
        return data
    return payload if isinstance(payload, dict) else {}


def _media_bytes(session, payload: dict, fallback_mime: str) -> tuple[bytes, str]:
    item = _first_item(payload)
    encoded = item.get("b64_json") or item.get("b64") or payload.get("b64_json")
    mime = item.get("mime") or payload.get("mime") or fallback_mime
    if encoded:
        return base64.b64decode(encoded), mime
    url = item.get("url") or payload.get("url") or ""
    video = item.get("video") if isinstance(item.get("video"), dict) else None
    if video and video.get("url"):
        url = video["url"]
    if not url:
        raise ProviderError("The provider returned no media.")
    response = session.get(url, timeout=120, headers={"User-Agent": USER_AGENT})
    status = getattr(response, "status_code", 200) or 200
    if status >= 400:
        raise ProviderError(f"HTTP {status}")
    content_type = ""
    headers = getattr(response, "headers", {}) or {}
    if hasattr(headers, "get"):
        content_type = headers.get("Content-Type") or ""
    mime = (content_type.split(";")[0].strip() or mime)
    return bytes(response.content or b""), mime


def _register_output_checker() -> None:
    from waerhouse.safety.output_check import imagine_factory, register_checker

    register_checker("xai-imagine", imagine_factory)


_register_output_checker()
