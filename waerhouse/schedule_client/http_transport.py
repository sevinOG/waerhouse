"""HTTP + SSE transport matching scheduler protocol v1.

Auth is ``Authorization: Bearer <token>``. The token is never put on the URL
and never logged. Long-running SSE reads are independent of the 600 s bridge
reply deadline.
"""

from __future__ import annotations

import asyncio
import json
import ssl
from typing import AsyncIterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlparse
from urllib.request import Request, urlopen

from waerhouse.schedule_client.errors import AuthError, ConnectionLost, ProtocolError
from waerhouse.schedule_client.logutil import emit
from waerhouse.schedule_client.protocol import PATHS


def _check_base(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("base URL must start with http:// or https://")
    if parsed.query or parsed.username or parsed.password:
        raise ValueError("base URL must not include credentials or a query string")
    return base_url.rstrip("/") + "/"


class HttpSseTransport:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        log=None,
        timeout_s: float = 30.0,
        ssl_context: ssl.SSLContext | None = None,
    ):
        self.base_url = _check_base(base_url)
        self._token = str(token or "")
        self._log = log
        self._timeout_s = float(timeout_s)
        self._ssl = ssl_context
        self._closed = False

    def __repr__(self) -> str:
        return f"HttpSseTransport(base_url={self.base_url!r}, token={'set' if self._token else 'missing'})"

    async def start(self) -> None:
        if not self._token:
            raise AuthError("missing pairing token")
        self._closed = False

    async def close(self) -> None:
        self._closed = True

    def _headers(self, extra: dict | None = None) -> dict:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
            "Content-Type": "application/json; charset=utf-8",
        }
        if extra:
            headers.update(extra)
        return headers

    def _url(self, path: str, query: dict | None = None) -> str:
        url = urljoin(self.base_url, path.lstrip("/"))
        if query:
            url += "?" + urlencode({k: v for k, v in query.items() if v is not None})
        return url

    def _request_sync(self, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = Request(self._url(path), data=data, method=method.upper(), headers=self._headers())
        try:
            with urlopen(req, timeout=self._timeout_s, context=self._ssl) as resp:
                raw = resp.read()
                status = getattr(resp, "status", 200)
        except HTTPError as exc:
            raw = exc.read() if exc.fp is not None else b""
            status = exc.code
        except URLError as exc:
            raise ConnectionLost(f"request failed ({type(exc).__name__})") from exc
        payload: dict = {}
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ProtocolError("response is not JSON") from exc
            if isinstance(parsed, dict):
                payload = parsed
            else:
                raise ProtocolError("response is not a JSON object")
        if status == 401:
            raise AuthError(str(payload.get("detail") or "unauthorized"))
        return int(status), payload

    async def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        if self._closed:
            raise ConnectionLost("transport closed")
        emit(self._log, "debug", "http", method=method, path=path)
        return await asyncio.to_thread(self._request_sync, method, path, body)

    def _open_sse(self, client_id: str, since: int):
        query = {"client_id": client_id, "topics": "jobs,commands"}
        if since:
            query["since"] = str(since)
        headers = self._headers({"Accept": "text/event-stream"})
        if since:
            headers["Last-Event-ID"] = str(since)
        req = Request(self._url(PATHS["events"], query), method="GET", headers=headers)
        try:
            # SSE stays open across long queue waits and the 600 s bridge deadline.
            return urlopen(req, timeout=None, context=self._ssl)
        except HTTPError as exc:
            if exc.code == 401:
                raise AuthError("unauthorized") from exc
            raise ConnectionLost(f"event stream failed ({exc.code})") from exc
        except URLError as exc:
            raise ConnectionLost(f"event stream failed ({type(exc).__name__})") from exc

    async def events(self, *, client_id: str, since: int = 0) -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def reader():
            resp = None
            try:
                resp = self._open_sse(client_id, since)
                event_id = None
                event_name = "message"
                data_lines: list[str] = []
                while not self._closed:
                    line = resp.readline()
                    if not line:
                        break
                    text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if text == "":
                        if data_lines:
                            blob = "\n".join(data_lines)
                            try:
                                payload = json.loads(blob)
                            except ValueError:
                                payload = {"event": event_name, "data": {"raw": blob}}
                            if isinstance(payload, dict):
                                if event_id is not None and "seq" not in payload:
                                    try:
                                        payload["seq"] = int(event_id)
                                    except ValueError:
                                        pass
                                if "event" not in payload:
                                    payload["event"] = event_name
                                loop.call_soon_threadsafe(queue.put_nowait, payload)
                        event_id = None
                        event_name = "message"
                        data_lines = []
                        continue
                    if text.startswith(":"):
                        continue
                    if text.startswith("id:"):
                        event_id = text[3:].strip()
                    elif text.startswith("event:"):
                        event_name = text[6:].strip()
                    elif text.startswith("data:"):
                        data_lines.append(text[5:].lstrip())
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, {"_error": exc})
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread_future = loop.run_in_executor(None, reader)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, dict) and "_error" in item:
                    err = item["_error"]
                    if isinstance(err, (AuthError, ConnectionLost)):
                        raise err
                    raise ConnectionLost(f"event stream closed ({type(err).__name__})") from err
                yield item
        finally:
            self._closed = self._closed  # keep flag
            try:
                await asyncio.wait_for(thread_future, timeout=1.0)
            except Exception:
                pass
