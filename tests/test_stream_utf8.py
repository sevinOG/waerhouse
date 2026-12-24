"""Streamed replies are UTF-8 whatever the headers say: llama-server sends `text/event-stream` with no charset, which
requests decodes as ISO-8859-1 (the live 'thanksâ€”glad' / 'Whatâ€™s' mojibake). Characters split across network chunks
are joined before decoding. Real requests.Response objects over a fake socket; nothing is contacted."""

from __future__ import annotations

import json

import pytest
import requests

from waerhouse.providers.base import iter_utf8_lines

TEXT = "Hey! Doing well, thanks—glad everyone else sounds good too. What’s up? I’m here 😄 café"


class _Raw:
    """A socket that hands out the body in fixed pieces (so multibyte characters are cut in half)."""

    def __init__(self, data: bytes, size: int):
        self.parts = [data[i:i + size] for i in range(0, len(data), size)]

    def read(self, n=None, **kw):
        return self.parts.pop(0) if self.parts else b""

    def stream(self, n=None, decode_content=True):
        while self.parts:
            yield self.parts.pop(0)

    def close(self):
        pass


def _response(body: bytes, *, content_type="text/event-stream", size=3) -> requests.Response:
    r = requests.Response()
    r.status_code = 200
    r.headers["Content-Type"] = content_type
    r.encoding = requests.utils.get_encoding_from_headers(r.headers)
    r.raw = _Raw(body, size)
    return r


def _sse(text: str, *, crlf=False) -> bytes:
    nl = "\r\n" if crlf else "\n"
    out = ""
    for i in range(0, len(text), 7):
        out += "data: " + json.dumps({"choices": [{"delta": {"content": text[i:i + 7]}}]}, ensure_ascii=False) + nl + nl
    return (out + "data: [DONE]" + nl).encode("utf-8")


def _content(lines) -> str:
    out = []
    for line in lines:
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            out.append(json.loads(line[5:])["choices"][0]["delta"]["content"])
    return "".join(out)


def test_requests_alone_garbles_a_charset_less_event_stream():
    # the root cause: requests picks ISO-8859-1 for text/* without a charset
    assert _response(b"").encoding == "ISO-8859-1"
    garbled = _content(_response(_sse(TEXT), size=4096).iter_lines(decode_unicode=True))
    assert garbled != TEXT and "â" in garbled


@pytest.mark.parametrize("size", [1, 2, 3, 5, 4096])
@pytest.mark.parametrize("crlf", [False, True])
def test_split_multibyte_characters_and_no_charset_decode_cleanly(size, crlf):
    assert _content(iter_utf8_lines(_response(_sse(TEXT, crlf=crlf), size=size))) == TEXT


def test_a_charset_header_that_lies_is_ignored_too():
    assert _content(iter_utf8_lines(_response(_sse(TEXT), content_type="text/event-stream; charset=latin-1"))) == TEXT


def test_a_cut_off_tail_is_replaced_only_at_the_end():
    body = "data: x—y\n".encode() + "data: z’".encode()[:-1]
    lines = list(iter_utf8_lines(_response(body, size=2)))
    assert lines[0] == "data: x—y" and lines[-1].startswith("data: z") and lines[-1].endswith("\ufffd")


def test_fakes_with_only_iter_lines_still_work():
    class Old:
        def iter_lines(self, decode_unicode=False):
            yield "data: a"
            yield "€".encode()

    assert list(iter_utf8_lines(Old())) == ["data: a", "€"]


class _Session:
    def __init__(self, body: bytes, content_type="text/event-stream"):
        self.body, self.content_type = body, content_type

    def post(self, url, **kw):
        return _response(self.body, content_type=self.content_type, size=3)

    def get(self, url, **kw):
        r = requests.Response()
        r.status_code = 200
        r._content = json.dumps({"data": [{"id": "atomic-inkling-2-mini"}]}).encode()
        return r


def test_llamacpp_reply_keeps_dashes_and_apostrophes(monkeypatch):
    from waerhouse.providers.llamacpp import LlamaCppProvider

    class Sched:
        def run(self, key, fn, **kw):
            return fn()

        def __getattr__(self, name):
            return lambda *a, **k: None

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: Sched())
    p = LlamaCppProvider(_Session(_sse(TEXT)), auto_start=False)
    assert p.chat([{"role": "user", "content": "hi"}], model="atomic-inkling-2-mini").text == TEXT


def test_xai_stream_too():
    from waerhouse.providers.xai import XaiProvider

    p = XaiProvider(_Session(_sse(TEXT)), api_key="k")
    assert p.chat([{"role": "user", "content": "hi"}], model="grok-4", stream=True).text == TEXT


def test_ollama_stream_too(monkeypatch):
    from waerhouse.providers.ollama import _read_chat

    class Sched:
        def __getattr__(self, name):
            return lambda *a, **k: None

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: Sched())
    body = "".join(json.dumps({"message": {"content": TEXT[i:i + 5]}}, ensure_ascii=False) + "\n"
                   for i in range(0, len(TEXT), 5)).encode() + b'{"done": true}\n'
    content, _thinking, _calls = _read_chat(_response(body, content_type="application/x-ndjson", size=3))
    assert content == TEXT
