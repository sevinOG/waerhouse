"""Ollama native /api/chat, /api/tags, and /api/show.

On HTTP 500 "System message must be at the beginning", retry once with a
single leading system message. Later system messages become user notes.
Images are omitted when /api/show reports capabilities that do not include vision.
"""

from __future__ import annotations

import json
import re

from waerhouse.providers.base import (
    iter_utf8_lines,
    USER_AGENT,
    ProviderError,
    Turn,
    parse_tool_calls,
    public_error,
    raise_for_status,
    visible_text,
)

DEFAULT_BASE = "http://localhost:11434"
CONNECT_TIMEOUT_S = 10
LOAD_TIMEOUT_S = 280   # cold load of a big model (a 27B takes ~45 s, more after a GPU handoff)
STREAM_IDLE_S = 120    # no bytes at all for this long = the model is dead; every token resets it
SYSTEM_NOTE_PREFIX = "[System instruction]\n"
_SYSTEM_FIRST_RE = re.compile(r"system message(?:s)? must be at the begin", re.I)
IMAGES_DROPPED_NOTE = (
    "[A picture was attached, but this model cannot see images, so it was not "
    "shown. Say you cannot see it. Do not guess.]"
)


def system_first_required(error: str) -> bool:
    return bool(_SYSTEM_FIRST_RE.search(str(error or "")))


def system_first_messages(messages: list) -> list:
    """One leading system message. Later system messages become user-role notes."""
    out: list = []
    lead: list[str] = []
    started = False
    for msg in messages or []:
        if not isinstance(msg, dict):
            out.append(msg)
            started = True
            continue
        role = str(msg.get("role") or "")
        if role == "system" and not started:
            lead.append(str(msg.get("content") or ""))
            continue
        started = True
        if role == "system":
            content = msg.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            out.append({**msg, "role": "user", "content": SYSTEM_NOTE_PREFIX + str(content or "")})
        else:
            out.append(msg)
    if lead:
        out.insert(0, {"role": "system", "content": "\n\n".join(item for item in lead if item)})
    return out


def lacks_vision(capabilities) -> bool:
    """True only when capabilities are known and vision is absent."""
    if capabilities is None:
        return False
    caps = {str(item).lower() for item in capabilities}
    if not caps:
        return False
    return "vision" not in caps


def native_message(msg: dict, images: list[str] | None = None) -> dict:
    role = str(msg.get("role") or "user")
    content = msg.get("content")
    extra_images: list[str] = []
    if isinstance(content, list):
        texts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                texts.append(str(part.get("text") or ""))
            elif part.get("type") == "image_url":
                image = part.get("image_url")
                raw = str(image.get("url") or "") if isinstance(image, dict) else ""
                if raw.lower().startswith("data:") and "," in raw:
                    extra_images.append(raw.split(",", 1)[1])
        out = {"role": role, "content": "\n".join(texts).strip()}
    else:
        out = {"role": role, "content": "" if content is None else str(content)}
    blobs = list(images or []) + extra_images
    if blobs and role == "user":
        out["images"] = blobs
    if msg.get("tool_calls"):
        out["tool_calls"] = native_tool_calls(msg["tool_calls"])
    return out


def native_tool_calls(calls) -> list:
    """Ollama wants function.arguments as an object. OpenAI-style history holds a JSON string.

    Sending the string makes some templates fail with
    "Value looks like object, but can't find closing '}' symbol" (HTTP 400).
    """
    import json

    out = []
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if not isinstance(fn, dict):
            out.append(call)
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        out.append({**call, "function": {**fn, "arguments": args}})
    return out


class OllamaProvider:
    kind = "ollama"
    media_source = "ollama"

    def __init__(self, session, base_url: str = DEFAULT_BASE):
        self.session = session
        self.base_url = (base_url or DEFAULT_BASE).rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]
        self._caps: dict[str, list | None] = {}
        self._system_first: set[str] = set()

    def _url(self, path: str) -> str:
        return self.base_url + path

    def capabilities(self, model: str) -> list | None:
        model = model or ""
        if model in self._caps:
            return self._caps[model]
        from waerhouse.gpu_scheduler import get_scheduler

        def work():
            return self._capabilities_impl(model)

        try:
            return get_scheduler().run(
                f"ollama:{model}",
                work,
                label="show",
                session=self.session,
                base_url=self.base_url,
            )
        except Exception:
            self._caps[model] = None
            return None

    def _capabilities_impl(self, model: str) -> list | None:
        try:
            data = raise_for_status(self.session.post(
                self._url("/api/show"),
                json={"model": model},
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
                timeout=20,
            ))
        except Exception:
            self._caps[model] = None
            return None
        caps = data.get("capabilities")
        if not isinstance(caps, list):
            caps = None
        self._caps[model] = caps
        return caps

    def lacks_vision(self, model: str) -> bool:
        return lacks_vision(self.capabilities(model))

    def lacks_tools(self, model: str) -> bool:
        """True only when capabilities are known and tools are absent."""
        caps = self.capabilities(model)
        if not caps:
            return False
        return "tools" not in {str(item).lower() for item in caps}

    def list_models(self) -> list[str]:
        data = raise_for_status(self.session.get(
            self._url("/api/tags"),
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        ))
        names = []
        for item in data.get("models") or []:
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                names.append(name)
        return names

    def test_connection(self) -> tuple[bool, str]:
        try:
            self.list_models()
            return True, "connected"
        except Exception as exc:
            return False, public_error(str(exc))

    def chat(self, messages, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model: str = "") -> Turn:
        from waerhouse.gpu_scheduler import get_scheduler
        from waerhouse.reply_stream import current_tap

        model = model or ""
        # Captured here: the scheduler runs the request on its own thread.
        tap = current_tap()

        def work():
            return self._chat_impl(
                messages,
                tools=tools,
                images=images,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
                tap=tap,
            )

        return get_scheduler().run(
            f"ollama:{model}",
            work,
            label="chat",
            session=self.session,
            base_url=self.base_url,
        )

    def _chat_impl(self, messages, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model: str = "",
                   tap=None) -> Turn:
        from waerhouse.media_policy import model_images, strip_message_images

        model = model or ""
        images = model_images(images)
        messages = strip_message_images(messages)
        use_images = list(images or [])
        outbound = [dict(m) for m in messages or [] if isinstance(m, dict)]
        if use_images and self.lacks_vision(model):
            use_images = []
            outbound.append({"role": "user", "content": IMAGES_DROPPED_NOTE})
        elif use_images:
            outbound = _attach(outbound, use_images)
        force_first = model in self._system_first
        if force_first:
            outbound = system_first_messages(outbound)
        try:
            return self._post(model, outbound, tools, temperature, max_tokens, tap)
        except ProviderError as exc:
            if force_first or exc.status != 500 or not system_first_required(str(exc)):
                raise
            self._system_first.add(model)
            return self._post(model, system_first_messages(outbound), tools, temperature, max_tokens, tap)

    def _post(self, model, messages, tools, temperature, max_tokens, tap=None) -> Turn:
        ctx = chat_num_ctx()
        self._preload(model, ctx)
        body = {
            "model": model,
            "messages": [native_message(msg) for msg in messages if isinstance(msg, dict)],
            "stream": True,
            "keep_alive": "5m",
            "options": {
                "temperature": temperature,
                "num_predict": int(max_tokens or 64),
            },
        }
        if ctx:
            body["options"]["num_ctx"] = ctx
        if tools:
            body["tools"] = tools
        response = self.session.post(
            self._url("/api/chat"),
            json=body,
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
            timeout=(CONNECT_TIMEOUT_S, STREAM_IDLE_S),
            stream=True,
        )
        content, thinking, raw_calls = _read_chat(response, tap)
        text = visible_text(content, thinking)
        calls = parse_tool_calls(raw_calls)
        from waerhouse.providers.text_tools import extract

        # A model that wrote its tool call as text: run it if the agent has that tool, and never
        # show the markup either way.
        text, text_calls = extract(text, tools)
        if not calls:
            calls = text_calls
        return Turn(text=text, tool_calls=calls)

    def _preload(self, model: str, ctx: int) -> None:
        """Load the model on its own, with a long timeout, so a cold start never eats the answer's.

        Skipped when /api/ps already lists it. Shown in the queue as "Loading <model>".
        """
        if not model:
            return
        from waerhouse.gpu_scheduler import friendly_model, get_scheduler

        sched = get_scheduler()
        try:
            if sched._ollama_resident(model):
                return
        except Exception:
            pass
        sched.set_phase(f"Loading {friendly_model('ollama:' + model)}")
        payload = {"model": model, "prompt": "", "stream": False, "keep_alive": "5m"}
        if ctx:
            payload["options"] = {"num_ctx": ctx}
        try:
            response = self.session.post(
                self._url("/api/generate"),
                json=payload,
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
                timeout=(CONNECT_TIMEOUT_S, LOAD_TIMEOUT_S),
            )
        except Exception as exc:
            name = type(exc).__name__.lower()
            if isinstance(exc, TimeoutError) or "timeout" in name:
                raise ProviderError("timed out loading the model") from exc
            return  # the chat call below reports a connection problem properly
        finally:
            sched.restore_phase()
        if (getattr(response, "status_code", 200) or 200) >= 500:
            text = str(getattr(response, "text", "") or "")[:300]
            raise ProviderError(f"HTTP {response.status_code}: {text}", status=response.status_code)


def _read_chat(response, tap=None) -> tuple[str, str, list]:
    """Content, thinking and tool calls from a streamed /api/chat (or a plain JSON reply).

    Every line that arrives restarts the scheduler's run limit, so a slow answer that is still
    producing tokens is never cut off; only silence is.
    """
    status = getattr(response, "status_code", 200) or 200
    if status >= 400:
        body = getattr(response, "text", "") or ""
        raise ProviderError(f"HTTP {status}: {body[:400]}", status=status)
    if not hasattr(response, "iter_lines"):
        data = raise_for_status(response)
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        text = str(message.get("content") or "")
        if text:
            from waerhouse.reply_stream import note_delta

            note_delta(text, tap)
        return text, str(message.get("thinking") or ""), list(message.get("tool_calls") or [])
    from waerhouse.gpu_scheduler import get_scheduler

    sched = get_scheduler()
    content: list[str] = []
    thinking: list[str] = []
    calls: list = []
    try:
        for raw in iter_utf8_lines(response):
            if not raw:
                continue
            sched.touch()
            try:
                obj = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("error"):
                raise ProviderError(f"HTTP 500: {str(obj['error'])[:400]}", status=500)
            message = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            piece = str(message.get("content") or "")
            content.append(piece)
            if piece:
                from waerhouse.reply_stream import note_delta

                note_delta(piece, tap)
            thinking.append(str(message.get("thinking") or ""))
            calls.extend(message.get("tool_calls") or [])
            if obj.get("done"):
                break
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()
    return "".join(content), "".join(thinking), calls


SAFE_CHAT_CTX = 16384
_AMD: list = []


def _amd_gpu() -> bool:
    """AMD GPU present? Probed once; the probe runs subprocesses."""
    if not _AMD:
        try:
            from waerhouse.localgen.hardware import detect_gpu

            _AMD.append(detect_gpu().get("vendor") == "amd")
        except Exception:
            _AMD.append(False)
    return _AMD[0]


def chat_num_ctx() -> int:
    """Context for agent chats. Setting `ollama_num_ctx` wins (0 = Ollama's own choice).
    In GPU safe mode the default is 16k, so a model whose default is 64k does not grab
    gigabytes of VRAM for its KV cache next to the display driver."""
    try:
        from waerhouse.store import Store

        settings = Store().settings()
        explicit = int(settings.get("ollama_num_ctx") or 0)
        if explicit > 0:
            return explicit
        raw = settings.get("local_gpu_safe_mode", None)
        if raw is None:
            raw = _amd_gpu()
        return SAFE_CHAT_CTX if raw else 0
    except Exception:
        return 0


def _attach(messages: list, images: list) -> list:
    """Keep images on the last user message as OpenAI parts; native_message encodes them."""
    import base64

    parts_images = []
    for item in images:
        if not isinstance(item, dict):
            continue
        if item.get("b64"):
            mime = item.get("mime") or "image/png"
            parts_images.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{item['b64']}"},
            })
        elif item.get("url"):
            parts_images.append({"type": "image_url", "image_url": {"url": item["url"]}})
    if not parts_images:
        return messages
    out = []
    attached = False
    for msg in reversed(messages):
        if not attached and isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
            out.append({
                **msg,
                "content": [{"type": "text", "text": msg["content"]}, *parts_images],
            })
            attached = True
        else:
            out.append(msg)
    out.reverse()
    if not attached:
        out.append({"role": "user", "content": [{"type": "text", "text": ""}, *parts_images]})
    del base64
    return out


def _register_output_checker() -> None:
    from waerhouse.safety.output_check import register_checker, small_vl_factory

    register_checker("ollama", small_vl_factory)


_register_output_checker()
