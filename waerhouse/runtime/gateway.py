"""One loopback endpoint for Waerhouse and for Eche. The GPU scheduler still owns the card."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

_MAX_BODY = 32 * 1024 * 1024
_STATE = {"line": "", "port": 0}


def gateway_state() -> dict:
    return dict(_STATE)


def _log(event: str, **fields) -> None:
    try:
        from waerhouse.worker_log import log

        log(event, **fields)
    except Exception:
        pass


def _scrub(text: str, key: str) -> str:
    if key and text:
        return text.replace(key, "")
    return text


def _chat_url(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], _CLIENT_GONE):
            return
        super().handle_error(request, client_address)


class Gateway:
    """OpenAI and a small Ollama-shaped API on 127.0.0.1 only."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8090, client=None):
        from waerhouse.runtime.api import RuntimeClient

        self.host = "127.0.0.1"
        self.port = int(port)
        self.client = client or RuntimeClient()
        self.httpd: _Server | None = None
        self._thread: threading.Thread | None = None
        self.status_line = ""

    def start(self) -> bool:
        """Bind the port. A port already in use is one status line; the app keeps running."""
        global _STATE
        if self.host not in {"127.0.0.1", "localhost"}:
            self.host = "127.0.0.1"
        try:
            self.httpd = _Server((self.host, self.port), _Handler)
            self.httpd.gateway = self  # type: ignore[attr-defined]
            if self.port == 0:
                self.port = int(self.httpd.server_address[1])
            self._thread = threading.Thread(
                target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05},
                name="waerhouse-runtime", daemon=True,
            )
            self._thread.start()
            self.status_line = ""
            _STATE = {"line": "", "port": self.port}
            return True
        except OSError:
            self.status_line = f"Runtime port {self.port} is already in use."
            _STATE = {"line": self.status_line, "port": self.port}
            _log("runtime-gateway", message=self.status_line)
            self.httpd = None
            return False

    def stop(self) -> None:
        server = self.httpd
        self.httpd = None
        if server is None:
            return
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def handle(self) -> None:
        try:
            super().handle()
        except _CLIENT_GONE:
            self.close_connection = True

    def do_GET(self):  # noqa: N802 - stdlib API
        if not self._allowed():
            return
        path = urlsplit(self.path).path
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": entry.alias, "object": "model"} for entry in self._entries()
            ]})
            return
        if path == "/api/tags":
            self._json(200, {"models": [
                {"name": entry.alias, "model": entry.alias, "size": int(entry.size or 0)}
                for entry in self._entries()
            ]})
            return
        if path == "/api/version":
            self._json(200, {"version": "waerhouse"})
            return
        if path == "/api/ps":
            self._json(200, self._ps())
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802 - stdlib API
        if not self._allowed():
            return
        body = self._body()
        if body is None:
            return
        path = urlsplit(self.path).path
        if path == "/v1/chat/completions":
            self._chat(body, style="openai", agent="gateway")
            return
        if path == "/api/chat":
            self._chat(body, style="ollama", agent="Eche")
            return
        if path == "/api/show":
            self._show(body)
            return
        self._json(404, {"error": "not found"})

    def _allowed(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        port = int(self.server.server_address[1])
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self._json(403, {"error": "This runtime only answers on 127.0.0.1."})
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin.strip().lower() != "null":
            self._json(403, {"error": "This runtime does not answer browser pages."})
            return False
        return True

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            length = 0
        if length > _MAX_BODY:
            self._json(413, {"error": "The request is too large."})
            return None
        if length <= 0:
            return {}
        try:
            raw = self.rfile.read(length)
        except Exception:
            self._json(400, {"error": "The request could not be read."})
            return None
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError):
            self._json(400, {"error": "The request was not JSON."})
            return None
        return data if isinstance(data, dict) else {}

    def _entries(self) -> list:
        try:
            return list(self.server.gateway.client.models() or [])
        except Exception:
            return []

    def _find(self, name: str):
        want = (name or "").strip()
        if not want:
            return None
        low = want.lower()
        entries = self._entries()
        for entry in entries:
            if str(entry.alias or "").lower() == low:
                return entry
        try:
            from waerhouse.providers.llamacpp_server import resolve_model

            launch = resolve_model(want)
        except Exception:
            launch = None
        if launch is None:
            return None
        alias = launch.alias.lower()
        path = str(launch.gguf or "")
        for entry in entries:
            if str(entry.alias or "").lower() == alias:
                return entry
            if path and str(getattr(entry, "path", "") or "") == path:
                return entry
        return None

    def _ps(self) -> dict:
        """Ollama's /api/ps: the loaded model and when it unloads (expires_at; far future while kept loaded)."""
        try:
            import datetime as _dt

            from waerhouse.providers.llamacpp_server import get_manager

            models = []
            for row in get_manager().status():
                if not row.get("model"):
                    continue
                left = row.get("unloads_in_s")
                if row.get("keep_alive_s", 0) < 0:
                    expires = "2318-08-12T00:00:00Z"  # what Ollama shows for keep_alive -1
                else:
                    seconds = float(left if left is not None else max(0, row.get("keep_alive_s") or 0))
                    expires = (_dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(seconds=seconds)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ")
                models.append({"name": row["model"], "model": row["model"], "expires_at": expires})
            return {"models": models}
        except Exception:
            return {"models": []}

    def _show(self, body: dict) -> None:
        name = str(body.get("model") or body.get("name") or "")
        entry = self._find(name)
        if entry is None:
            self._json(404, {"error": f"model '{name}' not found"})
            return
        caps = ["completion", "tools"]
        if getattr(entry, "mmproj", ""):
            caps.append("vision")
        self._json(200, {"model": entry.alias, "capabilities": caps})

    def _chat(self, body: dict, *, style: str, agent: str) -> None:
        if style == "ollama":
            name = str(body.get("model") or "")
            openai = _openai_from_ollama(body)
            stream = body.get("stream") is not False
        else:
            name = str(body.get("model") or "")
            openai = _openai_from_v1(body)
            stream = bool(body.get("stream"))
        entry = self._find(name)
        if entry is None:
            self._json(404, {"error": f"model '{name}' not found"})
            return
        alias = entry.alias
        openai["model"] = alias
        openai["stream"] = stream
        client = self.server.gateway.client
        handler = self

        def work():
            from contextlib import nullcontext

            server = client.ensure(alias)  # loads the model on the first request (like Ollama)
            key = str(getattr(server, "api_key", "") or "")
            if server is None or not key:
                raise RuntimeError("The local runtime is not running for this model.")
            use = getattr(server, "use", None)
            # the request and its whole stream count as activity: never unloaded mid-answer, and the
            # keep_alive timer starts when the last chunk has gone out
            with (use() if callable(use) else nullcontext()):
                return send(server, key)

        def send(server, key):
            http = client.http()
            response = http.post(
                _chat_url(getattr(server, "base_url", "")),
                json=openai,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                stream=stream,
                timeout=(10, 300),
            )
            try:
                status = int(getattr(response, "status_code", 200) or 200)
                if status >= 400:
                    return status, {"error": f"The model server returned HTTP {status}."}
                if stream:
                    handler._stream(response, style, alias, key)
                    return None
                payload = response.json() if hasattr(response, "json") else {}
                return 200, _scrub_payload(_done(payload, style, alias), key)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()

        try:
            from waerhouse.gpu_scheduler import get_scheduler

            result = get_scheduler().run(client.gpu_key(alias), work, label="chat", agent=agent)
        except Exception as exc:
            if not getattr(self, "_sent", False):
                self._json(500, {"error": _scrub(str(exc), "")[:300] or "The local runtime could not answer."})
            return
        if result is None or getattr(self, "_sent", False):
            return
        status, payload = result
        self._json(status, payload)

    def _stream(self, response, style: str, alias: str, key: str) -> None:
        from waerhouse.gpu_scheduler import get_scheduler

        if style == "ollama":
            content_type = "application/x-ndjson"
        else:
            content_type = "text/event-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self._sent = True
        calls: dict = {}  # streamed tool-call pieces, by index, until the stream ends
        try:
            for raw in response.iter_lines():
                if isinstance(raw, bytes):
                    line = raw.decode("utf-8", "replace")
                else:
                    line = str(raw or "")
                line = _scrub(line, key)
                if style == "openai":
                    self.wfile.write((line + "\n").encode("utf-8"))
                else:
                    piece = _ollama_line(line, alias, calls)
                    if piece:
                        self.wfile.write(piece)
                self.wfile.flush()
                get_scheduler().touch()
        except Exception:
            close = getattr(response, "close", None)
            if callable(close):
                close()
            return

    def _json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self._sent = True
        except _CLIENT_GONE:
            self.close_connection = True
            self._sent = True


def _openai_from_v1(body: dict) -> dict:
    out = {}
    for key in ("messages", "temperature", "top_p", "max_tokens", "tools", "tool_choice",
                "chat_template_kwargs", "stop"):
        if key in body:
            out[key] = body[key]
    if "messages" not in out:
        out["messages"] = []
    return out


def _arguments_text(value) -> str:
    """OpenAI wants function arguments as a JSON string. Ollama sends a dict."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value if value is not None else {})
    except (TypeError, ValueError):
        return "{}"


def _arguments_dict(value):
    """Ollama's /api/chat returns function arguments as an object. OpenAI returns a JSON string."""
    if isinstance(value, dict):
        return value
    text = str(value or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _openai_tool_calls(calls) -> list:
    out = []
    for index, call in enumerate(calls if isinstance(calls, list) else []):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(function.get("name") or "")
        if not name:
            continue
        out.append({
            "id": str(call.get("id") or f"call_{index}"),
            "type": "function",
            "function": {"name": name, "arguments": _arguments_text(function.get("arguments"))},
        })
    return out


def _ollama_tool_calls(calls) -> list:
    out = []
    for call in calls if isinstance(calls, list) else []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(function.get("name") or "")
        if not name:
            continue
        row = {"function": {"name": name, "arguments": _arguments_dict(function.get("arguments"))}}
        if call.get("id"):
            row["id"] = str(call["id"])
        out.append(row)
    return out


def _openai_from_ollama(body: dict) -> dict:
    messages = []
    last_ids: list[str] = []  # ids of the latest assistant tool calls, for tool replies that carry none
    for item in body.get("messages") or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        content = item.get("content") if item.get("content") is not None else ""
        images = item.get("images") or []
        if images:
            parts = []
            if isinstance(content, str) and content:
                parts.append({"type": "text", "text": content})
            elif isinstance(content, list):
                parts.extend(content)
            for image in images:
                if not image:
                    continue
                url = image if str(image).startswith("data:") else f"data:image/png;base64,{image}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            content = parts
        message: dict = {"role": role, "content": content}
        if role == "assistant" and item.get("tool_calls"):
            calls = _openai_tool_calls(item.get("tool_calls"))
            if calls:
                message["tool_calls"] = calls
                last_ids = [call["id"] for call in calls]
        elif role == "tool":
            call_id = str(item.get("tool_call_id") or "")
            if not call_id and last_ids:
                call_id = last_ids.pop(0)
            if call_id:
                message["tool_call_id"] = call_id
            name = str(item.get("tool_name") or item.get("name") or "")
            if name:
                message["name"] = name
            if not isinstance(content, (str, list)):
                message["content"] = _arguments_text(content)
        messages.append(message)
    out: dict = {"messages": messages}
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        out["tools"] = tools
    options = body.get("options") or {}
    if isinstance(options, dict):
        if "temperature" in options:
            out["temperature"] = options["temperature"]
        if "top_p" in options:
            out["top_p"] = options["top_p"]
        if "num_predict" in options:
            out["max_tokens"] = options["num_predict"]
    # No `think` means off, like a non-thinking Ollama model. Otherwise Qwen3 thinks by default and a small
    # num_predict (Eche uses 64) can be spent before any reply text.
    out["chat_template_kwargs"] = {"enable_thinking": bool(body.get("think", False))}
    return out


def _done(payload, style: str, alias: str):
    if style != "ollama":
        return payload if isinstance(payload, dict) else {"choices": []}
    content = ""
    calls: list = []
    if isinstance(payload, dict):
        choices = payload.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
            calls = _ollama_tool_calls(message.get("tool_calls"))
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"model": alias, "message": message, "done": True}


def _merge_tool_deltas(calls: dict, deltas) -> None:
    """Streamed OpenAI tool calls come in pieces keyed by index. Join them."""
    for position, delta in enumerate(deltas if isinstance(deltas, list) else []):
        if not isinstance(delta, dict):
            continue
        try:
            index = int(delta.get("index", position))
        except (TypeError, ValueError):
            index = position
        row = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
        if delta.get("id"):
            row["id"] = str(delta["id"])
        function = delta.get("function") if isinstance(delta.get("function"), dict) else {}
        if function.get("name") and not row["name"]:
            row["name"] = str(function["name"])
        piece = function.get("arguments")
        if isinstance(piece, dict):
            row["arguments"] = json.dumps(piece)
        elif piece:
            row["arguments"] += str(piece)


def _flush_tool_calls(calls: dict) -> list:
    rows = [
        {"id": row["id"], "function": {"name": row["name"], "arguments": row["arguments"]}}
        for _index, row in sorted(calls.items()) if row.get("name")
    ]
    calls.clear()
    return _ollama_tool_calls(rows)


def _ollama_line(line: str, alias: str, calls: dict | None = None) -> bytes:
    """One Ollama NDJSON line for one OpenAI SSE line. Tool calls are held in `calls` and sent whole, once."""
    text = line.strip()
    if not text.startswith("data:"):
        return b""
    data = text[5:].strip()
    out = b""
    if data == "[DONE]":
        if calls:
            ready = _flush_tool_calls(calls)
            if ready:
                payload = {"model": alias, "message": {"role": "assistant", "content": "", "tool_calls": ready},
                           "done": False}
                out += (json.dumps(payload) + "\n").encode("utf-8")
        payload = {"model": alias, "message": {"role": "assistant", "content": ""}, "done": True}
        return out + (json.dumps(payload) + "\n").encode("utf-8")
    try:
        parsed = json.loads(data)
    except ValueError:
        return b""
    if not isinstance(parsed, dict):
        return b""
    content = ""
    choices = parsed.get("choices") or []
    if choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta") or {}
        content = str(delta.get("content") or "")
        if delta.get("tool_calls"):
            if calls is None:
                ready = _ollama_tool_calls([
                    {"id": d.get("id"), "function": d.get("function") or {}}
                    for d in delta["tool_calls"] if isinstance(d, dict)
                ])
                if ready:
                    payload = {"model": alias, "message": {"role": "assistant", "content": content,
                                                           "tool_calls": ready}, "done": False}
                    return (json.dumps(payload) + "\n").encode("utf-8")
            else:
                _merge_tool_deltas(calls, delta["tool_calls"])
        finish = str(choices[0].get("finish_reason") or "")
        if finish and calls:
            ready = _flush_tool_calls(calls)
            if ready:
                payload = {"model": alias, "message": {"role": "assistant", "content": "", "tool_calls": ready},
                           "done": False}
                out += (json.dumps(payload) + "\n").encode("utf-8")
    if not content:
        return out
    payload = {"model": alias, "message": {"role": "assistant", "content": content}, "done": False}
    return (json.dumps(payload) + "\n").encode("utf-8") + out


def _scrub_payload(payload, key: str):
    if isinstance(payload, str):
        return _scrub(payload, key)
    if isinstance(payload, list):
        return [_scrub_payload(item, key) for item in payload]
    if isinstance(payload, dict):
        return {name: _scrub_payload(value, key) for name, value in payload.items()}
    return payload
