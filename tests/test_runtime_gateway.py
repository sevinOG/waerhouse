"""The loopback runtime gateway. No real llama-server, no network, no GPU."""

from __future__ import annotations

import json
import socket
import threading

import requests

from waerhouse.runtime.gateway import Gateway
from waerhouse.status_probe import summary

KEY = "runtime-private-key-0123456789abcdef"


class _Entry:
    def __init__(self, alias, mmproj="", size=10):
        self.alias = alias
        self.mmproj = mmproj
        self.size = size


class _Server:
    base_url = "http://127.0.0.1:9/v1"
    api_key = KEY


class _Upstream:
    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def post(self, url, json=None, headers=None, stream=False, timeout=None):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append({"url": url, "json": json, "headers": dict(headers or {}), "stream": stream})
        try:
            if self.delay:
                import time
                time.sleep(self.delay)

            class _Response:
                status_code = 200

                def iter_lines(self, decode_unicode=False):
                    yield b'data: {"choices":[{"delta":{"content":"hi"}}]}'
                    yield b"data: [DONE]"

                def json(self):
                    return {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}

                def close(self):
                    pass

            return _Response()
        finally:
            with self.lock:
                self.active -= 1


class _Client:
    def __init__(self, session):
        self.session = session
        self.ensured = []

    def models(self):
        return [_Entry("hero", "mmproj.gguf", 20), _Entry("plain", "", 5)]

    def gpu_key(self, alias):
        return f"llamacpp:{alias}"

    def ensure(self, alias):
        self.ensured.append(alias)
        return _Server()

    def http(self):
        return self.session


class _Spy:
    def __init__(self):
        self.jobs = []
        self.touches = 0
        self._run = threading.Lock()

    def run(self, key, fn, **kw):
        self.jobs.append((key, kw.get("label"), kw.get("agent")))
        with self._run:
            return fn()

    def touch(self):
        self.touches += 1


def _raw(port, headers, body=b""):
    sock = socket.create_connection(("127.0.0.1", port), timeout=3)
    try:
        sock.sendall(headers + body)
        data = b""
        while b"\r\n\r\n" not in data and len(data) < 8000:
            chunk = sock.recv(1024)
            if not chunk:
                break
            data += chunk
        head, _, rest = data.partition(b"\r\n\r\n")
        length = 0
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":", 1)[1].strip() or b"0")
        while len(rest) < length:
            chunk = sock.recv(1024)
            if not chunk:
                break
            rest += chunk
        return (head + b"\r\n\r\n" + rest[:length]).decode("utf-8", "replace")
    finally:
        sock.close()


def test_non_loopback_origin_and_oversize_are_refused():
    gateway = Gateway("127.0.0.1", 0, _Client(_Upstream()))
    assert gateway.start()
    try:
        port = gateway.port
        host = _raw(port, f"GET /v1/models HTTP/1.1\r\nHost: 8.8.8.8:{port}\r\nConnection: close\r\n\r\n".encode())
        assert "403" in host.split("\r\n", 1)[0]
        origin = _raw(
            port,
            f"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://evil.test\r\n"
            f"Connection: close\r\n\r\n".encode(),
        )
        assert "403" in origin.split("\r\n", 1)[0]
        allowed = _raw(
            port,
            f"GET /api/version HTTP/1.1\r\nHost: localhost:{port}\r\nOrigin: null\r\nConnection: close\r\n\r\n".encode(),
        )
        assert "200" in allowed.split("\r\n", 1)[0] and "waerhouse" in allowed
        huge = _raw(
            port,
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 34000000\r\n"
            f"Connection: close\r\n\r\n".encode(),
        )
        assert "413" in huge.split("\r\n", 1)[0]
    finally:
        gateway.stop()


def test_chat_goes_through_the_scheduler_and_hides_the_key(monkeypatch):
    upstream = _Upstream()
    client = _Client(upstream)
    spy = _Spy()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: spy)
    gateway = Gateway("127.0.0.1", 0, client)
    assert gateway.start()
    try:
        base = f"http://127.0.0.1:{gateway.port}"
        streamed = requests.post(
            base + "/v1/chat/completions",
            json={"model": "hero", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            timeout=5,
        )
        body = streamed.content.decode("utf-8")
        assert streamed.status_code == 200 and "hi" in body and KEY not in body
        assert spy.jobs[0][0] == "llamacpp:hero" and spy.jobs[0][1] == "chat" and spy.jobs[0][2] == "gateway"
        assert spy.touches >= 1
        assert upstream.calls[0]["headers"]["Authorization"] == f"Bearer {KEY}"
        assert upstream.calls[0]["url"].endswith("/chat/completions")
        quiet = requests.post(
            base + "/v1/chat/completions",
            json={"model": "plain", "messages": [{"role": "user", "content": "hi"}]},
            timeout=5,
        )
        payload = quiet.json()
        assert quiet.status_code == 200 and payload["choices"][0]["message"]["content"] == "hi"
        assert KEY not in quiet.text
        assert spy.jobs[1][0] == "llamacpp:plain"
    finally:
        gateway.stop()


def test_ollama_routes_and_unknown_model(monkeypatch):
    upstream = _Upstream()
    client = _Client(upstream)
    spy = _Spy()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: spy)
    gateway = Gateway("127.0.0.1", 0, client)
    assert gateway.start()
    try:
        base = f"http://127.0.0.1:{gateway.port}"
        tags = requests.get(base + "/api/tags", timeout=5).json()
        assert {row["name"] for row in tags["models"]} == {"hero", "plain"}
        show = requests.post(base + "/api/show", json={"model": "hero"}, timeout=5).json()
        assert show["capabilities"] == ["completion", "tools", "vision"]
        plain = requests.post(base + "/api/show", json={"name": "plain"}, timeout=5).json()
        assert "vision" not in plain["capabilities"]
        missing = requests.post(base + "/api/show", json={"model": "nope"}, timeout=5)
        assert missing.status_code == 404 and "model" in missing.text and "nope" in missing.text
        chat = requests.post(
            base + "/api/chat",
            json={
                "model": "hero",
                "messages": [{"role": "user", "content": "look", "images": ["abcd"]}],
                "stream": True,
                "think": False,
                "options": {"temperature": 0.2, "top_p": 0.8, "num_predict": 16},
            },
            timeout=5,
        )
        lines = [json.loads(line) for line in chat.text.splitlines() if line.strip()]
        assert lines[0]["message"]["content"] == "hi" and lines[0]["done"] is False
        assert lines[-1]["done"] is True
        assert KEY not in chat.text
        sent = upstream.calls[-1]["json"]
        assert sent["chat_template_kwargs"] == {"enable_thinking": False}
        assert sent["temperature"] == 0.2 and sent["max_tokens"] == 16
        parts = sent["messages"][0]["content"]
        assert any(part.get("type") == "image_url" and "abcd" in part["image_url"]["url"] for part in parts)
        assert spy.jobs[-1][2] == "Eche"
        whole = requests.post(
            base + "/api/chat",
            json={"model": "plain", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            timeout=5,
        )
        done = whole.json()
        assert done["done"] is True and done["message"]["content"] == "hi" and KEY not in whole.text
        assert requests.get(base + "/api/ps", timeout=5).json() == {"models": []}
    finally:
        gateway.stop()


def test_two_aliases_run_one_after_the_other(monkeypatch):
    upstream = _Upstream(delay=0.2)
    client = _Client(upstream)
    spy = _Spy()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: spy)
    gateway = Gateway("127.0.0.1", 0, client)
    assert gateway.start()
    try:
        base = f"http://127.0.0.1:{gateway.port}"
        results = []

        def ask(alias):
            response = requests.post(
                base + "/v1/chat/completions",
                json={"model": alias, "messages": [{"role": "user", "content": "hi"}]},
                timeout=5,
            )
            results.append((alias, response.status_code, KEY not in response.text))

        threads = [threading.Thread(target=ask, args=(name,)) for name in ("hero", "plain")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        assert results == [("hero", 200, True), ("plain", 200, True)] or sorted(results) == [
            ("hero", 200, True), ("plain", 200, True),
        ]
        assert upstream.max_active == 1
        assert [job[0] for job in spy.jobs] == ["llamacpp:hero", "llamacpp:plain"] or \
            [job[0] for job in spy.jobs] == ["llamacpp:plain", "llamacpp:hero"]
    finally:
        gateway.stop()


def test_status_line_names_the_runtime_port_and_alias():
    line, _tip = summary({"runtime": {"port": 8090, "model": "hero"}, "gpu_used_gb": 1})
    assert "runtime :8090 hero" in line
