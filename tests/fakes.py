"""HTTP stand-ins. Tests never touch the network."""

from __future__ import annotations

import json


class FakeResponse:
    def __init__(self, status: int, payload=None, text: str | None = None):
        self.status_code = status
        self._payload = {} if payload is None else payload
        if text is None:
            text = json.dumps(self._payload) if not isinstance(self._payload, str) else self._payload
        self.text = text
        self.content = text.encode("utf-8")
        self.headers = {"Content-Type": "application/json"}

    def json(self):
        if isinstance(self._payload, (dict, list)):
            return self._payload
        return json.loads(self.text)


class FakeSession:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None, **kwargs):
        self.calls.append(("POST", url, json, headers))
        return self.handler("POST", url, json, headers)

    def get(self, url, headers=None, timeout=None, json=None, **kwargs):
        self.calls.append(("GET", url, json, headers))
        return self.handler("GET", url, json, headers)
