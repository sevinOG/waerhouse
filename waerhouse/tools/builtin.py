"""Web search, fetch, workspace files, optional shell, and media."""

from __future__ import annotations

import difflib
import html as html_lib
import ipaddress
import json
import logging
import os
import re
import stat
import subprocess
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

from waerhouse.tools.registry import Tool, ToolResult, register

_LOG = logging.getLogger("waerhouse.tools.builtin")

MAX_SEARCH = 3500
MAX_FETCH = 6000
MAX_FILE = 8000
MAX_SEARCH_RESULTS = 8
# Descriptive UA: Wikipedia requires one, and DuckDuckGo serves a bot-check
# page (HTTP 202) to a generic Chrome UA.
WEB_UA = "Waerhouse/1.0 (+https://github.com/sevinOG/waerhouse)"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/128.0.0.0 Safari/537.36"
)
DDG_HTML = "https://html.duckduckgo.com/html/"
DDG_LITE = "https://lite.duckduckgo.com/lite/"
DDG_IA = "https://api.duckduckgo.com/"
_SEARCH_CACHE_TTL_S = 120
_search_cache: dict[str, tuple[float, tuple[str, str]]] = {}
_TAG = re.compile(r"<[^>]+>")
_VOID = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}


class PathRejected(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


# Tests set this to swap a link after the first resolve and before the write.
before_io = None

_DEVICES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{n}" for n in range(1, 10)),
    *(f"LPT{n}" for n in range(1, 10)),
}


def _is_reparse(path: Path) -> bool:
    """A symlink or a Windows junction. Tests patch this off Windows."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return False
    if os.name != "nt":
        return False
    try:
        import ctypes

        attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        if attrs in {None, 0xFFFFFFFF}:
            return False
        return bool(int(attrs) & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
    except Exception:
        return False


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        try:
            Path(os.path.realpath(path)).relative_to(Path(os.path.realpath(root)))
            return True
        except (ValueError, OSError):
            return False


def _absolute(raw: str) -> bool:
    if raw.startswith(("/", "\\")):
        return True
    return len(raw) > 1 and raw[1] == ":"


def _device_name(part: str) -> bool:
    stem = part.split(".", 1)[0].upper()
    return stem in _DEVICES or part.upper() in _DEVICES


def _reject_locked_syntax(raw: str) -> None:
    if raw.startswith("\\\\?\\") or raw.startswith("\\\\.\\") or raw.startswith("//?/") or raw.startswith("//./"):
        raise PathRejected("device")
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise PathRejected("unc")
    if _absolute(raw):
        raise PathRejected("absolute")
    if ":" in raw:
        raise PathRejected("stream")
    parts = Path(raw.replace("\\", "/")).parts
    if any(part == ".." for part in parts):
        raise PathRejected("escape")
    if any(_device_name(part) for part in parts if part not in {"", "."}):
        raise PathRejected("device")


def _realpath_inside(root_real: Path, parts: tuple[str, ...]) -> Path:
    """realpath of the deepest existing ancestor (links followed), then the parts that do not exist yet."""
    current = root_real
    pending: list[str] = []
    followed = False
    missing = False
    for part in parts:
        if part in {"", "."}:
            continue
        if missing:
            pending.append(part)
            continue
        nxt = current / part
        if _is_reparse(nxt):
            followed = True
            target = Path(os.path.realpath(nxt))
            if not _within(target, root_real):
                raise PathRejected("symlink")
            current = target
            continue
        if nxt.exists():
            current = Path(os.path.realpath(nxt))
            if not _within(current, root_real):
                raise PathRejected("symlink" if followed else "escape")
            continue
        missing = True
        pending.append(part)
    final = current
    for part in pending:
        final = final / part
    if not _within(final, root_real):
        raise PathRejected("symlink" if followed else "escape")
    return final.resolve() if final.exists() else final


def resolve_inside(root: Path, user_path: str, *, locked: bool = True) -> Path:
    """Resolve a workspace path.

    Locked (the default): reject escapes, device names, alternate streams, and any
    symlink or junction that leaves the workspace. The check follows the real path
    of the deepest existing ancestor. Unlocked: absolute paths are allowed; relative
    paths, including '..', still start at the workspace.
    """
    raw = str(user_path or "").strip()
    root_real = Path(os.path.realpath(root))
    if not locked:
        if not raw or raw in {".", "./"}:
            return root_real
        if _absolute(raw) or raw.startswith("\\\\") or raw.startswith("//"):
            return Path(raw).expanduser().resolve(strict=False)
        return (root_real / raw).resolve(strict=False)
    if not raw or raw in {".", "./"}:
        return root_real
    _reject_locked_syntax(raw)
    parts = Path(raw.replace("\\", "/")).parts
    return _realpath_inside(root_real, parts)


def _resolve_for_io(root: Path, user_path: str, *, locked: bool) -> Path:
    """Resolve, let a test swap a link, then resolve again immediately before the operation."""
    resolve_inside(root, user_path, locked=locked)
    hook = before_io
    if hook is not None:
        hook()
    return resolve_inside(root, user_path, locked=locked)


class _TextExtractor(HTMLParser):
    """Visible text, preferring the article body over nav, forms, and signup chrome."""

    SKIP = {"script", "style", "noscript", "svg", "template", "iframe"}
    CHROME = {"nav", "footer", "form", "aside"}
    CHROME_ROLES = {
        "navigation", "search", "banner", "contentinfo",
        "complementary", "dialog", "form", "menu",
    }
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "table", "ul", "ol"}
    CONTENT_IDS = {"article-body", "mw-content-text", "bodycontent", "mw-parser-output"}
    CONTENT_CLASSES = {"article-body", "mw-parser-output", "entry-content", "post-content", "article-content"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._stack: list[tuple[str, bool, tuple[str, ...]]] = []
        self._region_depth = {"article": 0, "main": 0, "role-main": 0, "content": 0}
        self.parts: list[str] = []
        self.regions = {key: [] for key in self._region_depth}

    def _is_skip(self, tag: str, attrs: dict[str, str]) -> bool:
        role = attrs.get("role", "").lower()
        style = attrs.get("style", "").replace(" ", "").lower()
        hidden = "hidden" in attrs or attrs.get("aria-hidden", "").lower() == "true" or "display:none" in style
        return tag in self.SKIP or tag in self.CHROME or role in self.CHROME_ROLES or hidden

    def _regions_started(self, tag: str, attrs: dict[str, str]) -> tuple[str, ...]:
        started: list[str] = []
        if tag == "article":
            started.append("article")
        if tag == "main":
            started.append("main")
        if attrs.get("role", "").lower() == "main":
            started.append("role-main")
        eid = attrs.get("id", "").lower()
        classes = set(attrs.get("class", "").lower().split())
        if eid in self.CONTENT_IDS or classes & self.CONTENT_CLASSES:
            started.append("content")
        return tuple(started)

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        ad = {key.lower(): (value or "") for key, value in attrs}
        skip_this = self._is_skip(tag, ad)
        started = self._regions_started(tag, ad)
        if tag in _VOID:
            if tag in self.BLOCK and not (self._skip or skip_this):
                self._emit("\n")
            return
        self._stack.append((tag, skip_this, started))
        if skip_this:
            self._skip += 1
        for region in started:
            self._region_depth[region] += 1

    def handle_endtag(self, tag):
        tag = tag.lower()
        index = next((i for i in range(len(self._stack) - 1, -1, -1) if self._stack[i][0] == tag), None)
        if index is not None:
            while len(self._stack) > index:
                _opened, was_skip, started = self._stack.pop()
                if was_skip and self._skip:
                    self._skip -= 1
                for region in started:
                    if self._region_depth[region]:
                        self._region_depth[region] -= 1
        if tag in self.BLOCK and not self._skip:
            self._emit("\n")

    def handle_startendtag(self, tag, attrs):
        if tag.lower() in self.BLOCK and not self._skip:
            self._emit("\n")

    def handle_data(self, data):
        if self._skip:
            return
        text = data.strip()
        if text:
            self._emit(text + " ")

    def _emit(self, text: str) -> None:
        self.parts.append(text)
        for key, depth in self._region_depth.items():
            if depth:
                self.regions[key].append(text)

    def text(self) -> str:
        def join(parts: list[str]) -> str:
            text = re.sub(r"[ \t]+", " ", "".join(parts))
            return re.sub(r"\n{3,}", "\n\n", text).strip()

        for key in ("content", "article", "main", "role-main"):
            text = join(self.regions[key])
            if len(text) >= 80:
                return text
        return join(self.parts)


def html_to_text(doc: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(doc)
        parser.close()
    except Exception:
        return re.sub(r"<[^>]+>", " ", doc)
    return parser.text()


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n… [truncated]"


def _web_headers(ua: str = WEB_UA) -> dict[str, str]:
    return {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en",
    }


def _session_get(context, url: str, headers: dict | None = None):
    session = context.get("session")
    if session is None:
        import requests

        session = requests.Session()
    return session.get(url, headers=headers or _web_headers(), timeout=20)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def clear_web_caches() -> None:
    _search_cache.clear()


def _http_status(response) -> int:
    try:
        return int(getattr(response, "status_code", 200) or 200)
    except (TypeError, ValueError):
        return 200


def _response_headers(response) -> dict:
    headers = getattr(response, "headers", None) or {}
    try:
        return {str(key).lower(): value for key, value in headers.items()}
    except Exception:
        return {}


def _response_text(response) -> str:
    return response.text if hasattr(response, "text") else ""


def _retry_after(response, default: float = 1.5, cap: float = 5.0) -> float:
    raw = _response_headers(response).get("retry-after", "")
    try:
        return min(cap, max(0.2, float(raw)))
    except (TypeError, ValueError):
        return default


def _session_get_retry(context, url: str, headers: dict | None = None, retries: int = 1):
    response = _session_get(context, url, headers=headers)
    if _http_status(response) == 429 and retries > 0:
        _sleep(_retry_after(response))
        response = _session_get(context, url, headers=headers)
    return response


def _host_blocked(host: str) -> bool:
    host = (host or "").strip().lower().rstrip(".")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast)


def _http_error(kind: str, status: int, url: str) -> str:
    if status == 404:
        return f"{kind} failed: page not found (HTTP 404) for {url}."
    if status == 429:
        return f"{kind} failed: the site rate-limited the request (HTTP 429). Wait a moment and try again."
    if status == 403:
        return f"{kind} failed: the site refused the request (HTTP 403)."
    if status == 202:
        return f"{kind} failed: the site asked for a bot check (HTTP 202). Try again in a moment."
    if status >= 400:
        return f"{kind} failed: HTTP {status} for {url}."
    return f"{kind} failed: HTTP {status}."


def _is_bot_check(body: str, status: int) -> bool:
    if status == 202:
        return True
    low = (body or "")[:4000].lower()
    return "complete the following challenge" in low or "select all squares containing a duck" in low


def _looks_like_html(body: str, content_type: str = "") -> bool:
    if "html" in (content_type or "").lower():
        return True
    head = (body or "")[:1000].lower()
    return "<html" in head or "<!doctype html" in head or "<article" in head or "<body" in head


def _strip_tags(text: str) -> str:
    return html_lib.unescape(_TAG.sub("", text or "")).strip()


def _unwrap_ddg(href: str) -> str:
    href = html_lib.unescape(href or "").strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    uddg = parse_qs(parsed.query).get("uddg")
    if uddg:
        href = unquote(uddg[0])
    return href


def _ok_result_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    if not host or _host_blocked(host):
        return False
    if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        return False
    return True


def _parse_ddg_html(doc: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for match in re.finditer(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        doc or "",
        re.I | re.S,
    ):
        start = match.start()
        prefix = (doc or "")[max(0, start - 240):start]
        if "result--ad" in prefix or "results_links_ads" in prefix:
            continue
        url = _unwrap_ddg(match.group(1))
        title = _strip_tags(match.group(2))
        if not title or not _ok_result_url(url) or url in seen:
            continue
        seen.add(url)
        items.append({"title": title, "url": url, "snippet": ""})
    snippets: dict[str, str] = {}
    for match in re.finditer(
        r'<a[^>]*class="result__snippet"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        doc or "",
        re.I | re.S,
    ):
        url = _unwrap_ddg(match.group(1))
        snippet = _strip_tags(match.group(2))
        if url and snippet:
            snippets[url] = snippet
    for item in items:
        item["snippet"] = snippets.get(item["url"], "")
    return items[:MAX_SEARCH_RESULTS]


def _parse_ddg_lite(doc: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for match in re.finditer(
        r"<a\b(?=[^>]*class=['\"]result-link['\"])(?=[^>]*href=['\"]([^'\"]+)['\"])[^>]*>(.*?)</a>",
        doc or "",
        re.I | re.S,
    ):
        url = _unwrap_ddg(match.group(1))
        title = _strip_tags(match.group(2))
        if not title or not _ok_result_url(url) or url in seen:
            continue
        seen.add(url)
        items.append({"title": title, "url": url, "snippet": ""})
    snippets = [
        _strip_tags(chunk)
        for chunk in re.findall(
            r"<td\b[^>]*class=['\"]result-snippet['\"][^>]*>(.*?)</td>",
            doc or "",
            re.I | re.S,
        )
    ]
    for item, snippet in zip(items, snippets):
        item["snippet"] = snippet
    return items[:MAX_SEARCH_RESULTS]


def _format_search(items: list[dict[str, str]], abstract: str = "") -> str:
    chunks: list[str] = []
    if abstract:
        chunks.append(abstract)
    for item in items:
        block = f"{item['title']}\n{item['url']}"
        if item.get("snippet"):
            block += "\n" + item["snippet"]
        chunks.append(block)
    return "\n\n".join(chunks).strip()


def _parse_instant_answer(data: dict) -> str:
    chunks: list[str] = []
    heading = data.get("Heading") or ""
    abstract = data.get("AbstractText") or data.get("Abstract") or ""
    source = data.get("AbstractURL") or ""
    if heading or abstract:
        block = f"{heading}\n{abstract}".strip()
        if source:
            block += f"\n{source}"
        chunks.append(block)
    for item in (data.get("RelatedTopics") or [])[:5]:
        if isinstance(item, dict) and item.get("Text"):
            chunks.append("- " + str(item.get("Text")))
    for item in (data.get("Results") or [])[:5]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("Text") or "").strip()
        url = str(item.get("FirstURL") or "").strip()
        if text and url:
            chunks.append(f"{text}\n{url}")
        elif text:
            chunks.append(text)
    return "\n".join(chunks).strip()


def _fetch_search_page(context, url: str) -> tuple[str, int, str | None]:
    """Return (body, status, error). error is set when the page should not be parsed as results."""
    try:
        response = _session_get_retry(context, url, headers=_web_headers())
    except Exception as exc:
        return "", 0, f"Search failed: {type(exc).__name__}."
    status = _http_status(response)
    body = _response_text(response)
    if _is_bot_check(body, status):
        return body, status, (
            f"Search failed: DuckDuckGo asked for a bot check (HTTP {status or 202}). "
            "Try again in a moment."
        )
    if status >= 400:
        return body, status, _http_error("Search", status, url)
    return body, status, None


def _search_web_results(context, query: str) -> tuple[list[dict[str, str]], str]:
    """HTML first, then lite. Returns (items, error_or_empty)."""
    quoted = quote_plus(query)
    body, _status, error = _fetch_search_page(context, f"{DDG_HTML}?q={quoted}")
    items = _parse_ddg_html(body) if not error else []
    if items:
        return items, ""
    lite_body, _lite_status, lite_error = _fetch_search_page(context, f"{DDG_LITE}?q={quoted}")
    lite_items = _parse_ddg_lite(lite_body) if not lite_error else []
    if lite_items:
        return lite_items, ""
    return [], error or lite_error or ""


def _search_instant_answer(context, query: str) -> tuple[str, str]:
    url = (
        f"{DDG_IA}?q={quote_plus(query)}"
        "&format=json&no_html=1&skip_disambig=1&no_redirect=1&t=waerhouse"
    )
    try:
        response = _session_get_retry(context, url, headers=_web_headers())
    except Exception as exc:
        return "", f"Search failed: {type(exc).__name__}."
    status = _http_status(response)
    if status >= 400:
        return "", _http_error("Search", status, url)
    try:
        if hasattr(response, "json"):
            data = response.json()
        else:
            data = json.loads(_response_text(response) or "{}")
        if not isinstance(data, dict):
            return "", ""
        return _parse_instant_answer(data), ""
    except Exception as exc:
        return "", f"Search failed: {type(exc).__name__}."


def tool_web_search(context, arguments) -> ToolResult:
    if not context.get("allow_search"):
        return ToolResult(text="Search is off for this agent.", declined=True, status="not_allowed")
    query = str((arguments or {}).get("query") or "").strip()
    if not query:
        return ToolResult(text="Empty query.", declined=True, status="error")
    cached = _search_cache.get(query.casefold())
    if cached is not None:
        expires, (text, status) = cached
        if expires > time.time():
            return ToolResult(text=_clip(_text_for_profile(context, text), MAX_SEARCH), ran=True, status=status)
        _search_cache.pop(query.casefold(), None)
    items, error = _search_web_results(context, query)
    abstract = ""
    ia_error = ""
    if not items:
        abstract, ia_error = _search_instant_answer(context, query)
    text = _format_search(items, abstract)
    if not text:
        if error or ia_error:
            return ToolResult(text=error or ia_error, ran=True, status="error")
        return ToolResult(text="No results.", ran=True)
    _search_cache[query.casefold()] = (time.time() + _SEARCH_CACHE_TTL_S, (text, "ok"))
    return ToolResult(text=_clip(_text_for_profile(context, text), MAX_SEARCH), ran=True)


def tool_web_fetch(context, arguments) -> ToolResult:
    if not context.get("allow_fetch"):
        return ToolResult(text="Fetch is off for this agent.", declined=True, status="not_allowed")
    url = str((arguments or {}).get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        return ToolResult(text="URL must start with http:// or https://.", declined=True, status="error")
    host = urlparse(url).hostname or ""
    if _host_blocked(host):
        return ToolResult(text="That host is not allowed.", declined=True, status="not_allowed")
    try:
        response = _session_get_retry(context, url, headers=_web_headers())
        status = _http_status(response)
        if status == 403:
            response = _session_get_retry(context, url, headers=_web_headers(BROWSER_UA))
            status = _http_status(response)
        final = str(getattr(response, "url", "") or url)
        final_host = urlparse(final).hostname or ""
        if final_host and _host_blocked(final_host):
            return ToolResult(text="That host is not allowed.", declined=True, status="not_allowed")
        if status >= 400:
            return ToolResult(text=_http_error("Fetch", status, final), ran=False, status="error")
        body = _response_text(response)
        content_type = _response_headers(response).get("content-type", "")
        lower_type = content_type.lower()
        if lower_type and not any(part in lower_type for part in ("html", "text/", "json", "xml", "javascript")):
            return ToolResult(
                text=f"Fetch failed: not a text page ({content_type.split(';', 1)[0].strip() or 'unknown type'}) for {final}.",
                ran=False,
                status="error",
            )
        if _looks_like_html(body, content_type):
            body = html_to_text(body)
        return ToolResult(text=_clip(_text_for_profile(context, f"URL: {final}\n\n{body}"), MAX_FETCH), ran=True)
    except Exception as exc:
        return ToolResult(text=f"Fetch failed: {type(exc).__name__}", ran=False, status="error")


def _files_locked(context) -> bool:
    return context.get("sandbox_locked") is not False


def tool_files_read(context, arguments) -> ToolResult:
    if not context.get("allow_files"):
        return ToolResult(text="Files are off for this agent.", declined=True, status="not_allowed")
    root = Path(context["workspace"])
    locked = _files_locked(context)
    try:
        path = _resolve_for_io(root, str(arguments.get("path") or ""), locked=locked)
    except PathRejected as exc:
        return ToolResult(text=f"Path rejected ({exc.reason}).", declined=True, status="not_allowed")
    if not path.is_file():
        return ToolResult(text="File not found.", status="error")
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        offset = max(0, int((arguments or {}).get("offset") or 0))
    except (TypeError, ValueError):
        offset = 0
    total = len(text)
    part = text[offset:offset + MAX_FILE]
    end = offset + len(part)
    if offset == 0 and end >= total:
        return ToolResult(text=part, ran=True)
    # a long file is shown in pieces; say so plainly, so a reader never takes the read tool's limit for a cut file
    note = (f"\n… [display limit: characters {offset}-{end} of {total} shown. The file continues; read again with "
            f"offset {end} for the rest.]" if end < total else
            f"\n… [characters {offset}-{end} of {total}: this is the end of the file.]")
    return ToolResult(text=part.rstrip() + note, ran=True)


def tool_files_write(context, arguments) -> ToolResult:
    if not context.get("allow_files"):
        return ToolResult(text="Files are off for this agent.", declined=True, status="not_allowed")
    root = Path(context["workspace"])
    locked = _files_locked(context)
    rel = str(arguments.get("path") or "")
    try:
        path = _resolve_for_io(root, rel, locked=locked)
        path.parent.mkdir(parents=True, exist_ok=True)
        path = _resolve_for_io(root, rel, locked=locked)  # again, after parent folders exist
    except PathRejected as exc:
        return ToolResult(text=f"Path rejected ({exc.reason}).", declined=True, status="not_allowed")
    content = arguments.get("content")
    path.write_text("" if content is None else str(content), encoding="utf-8")
    return ToolResult(text=f"Wrote {path.name} ({len(str(content or ''))} chars).", ran=True)


_DIFF_LINES = 40
_DIFF_CHARS = 2000


class _NoEdit(Exception):
    def __init__(self, kind: str, count: int = 0):
        self.kind = kind
        self.count = count
        super().__init__(kind)


def _newline_style(text: str) -> str:
    """The line ending to use for inserted text. Untouched parts keep whatever they had."""
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf > 0 and crlf >= lf and crlf >= cr:
        return "\r\n"
    if cr > lf:
        return "\r"
    return "\n"


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Text with CR/CRLF folded to \\n, and the original index of each folded character (plus a sentinel)."""
    norm: list[str] = []
    mapping: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("\r\n", i):
            norm.append("\n")
            mapping.append(i)
            i += 2
            continue
        if text[i] == "\r":
            norm.append("\n")
            mapping.append(i)
            i += 1
            continue
        norm.append(text[i])
        mapping.append(i)
        i += 1
    mapping.append(n)
    return "".join(norm), mapping


def _decode_for_edit(data: bytes) -> tuple[str, str]:
    """(text, encoding). UTF-8 when the bytes are UTF-8 (a BOM stays in the text); otherwise latin-1, which round-trips."""
    if b"\x00" in data:
        raise UnicodeError("binary")
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return False


def _splice(text: str, search: str, replacement: str, replace_all: bool) -> tuple[str, int]:
    """Replace in `text`. A search written with \\n matches CR and CRLF. Untouched spans keep their endings."""
    needle = _normalize_newlines(search)
    if needle == "":
        raise _NoEdit("empty")
    norm, mapping = _normalize_with_map(text)
    count = norm.count(needle)
    if count == 0:
        raise _NoEdit("missing")
    if count > 1 and not replace_all:
        raise _NoEdit("multi", count)
    style = _newline_style(text)
    repl = _normalize_newlines(replacement)
    if style != "\n":
        repl = repl.replace("\n", style)
    parts: list[str] = []
    cursor = 0
    start = 0
    done = 0
    while True:
        idx = norm.find(needle, start)
        if idx < 0:
            break
        end = idx + len(needle)
        orig_start = mapping[idx]
        orig_end = mapping[end]
        parts.append(text[cursor:orig_start])
        parts.append(repl)
        cursor = orig_end
        start = end
        done += 1
        if not replace_all:
            break
    parts.append(text[cursor:])
    return "".join(parts), done


def _diff_snippet(label: str, before: str, after: str) -> str:
    lines = list(difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile=label,
        tofile=label,
        n=2,
        lineterm="",
    ))
    if len(lines) > _DIFF_LINES:
        lines = lines[:_DIFF_LINES] + ["…"]
    text = "\n".join(lines)
    if len(text) > _DIFF_CHARS:
        text = text[:_DIFF_CHARS].rstrip() + "\n…"
    return text


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temp file in the same directory, then os.replace, so a crash cannot truncate `path`."""
    if not path.is_file():
        raise FileNotFoundError(path)
    fd, tmp_name = tempfile.mkstemp(prefix=".wh-edit-", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        except OSError:
            pass
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _edit_ok(shown: str, count: int, before: str, after: str) -> ToolResult:
    word = "replacement" if count == 1 else "replacements"
    body = f"Edited {shown}: {count} {word}."
    snippet = _diff_snippet(shown, before, after)
    if snippet:
        body = f"{body}\n{snippet}"
    return ToolResult(text=body, ran=True, status="ok")


def tool_files_edit(context, arguments) -> ToolResult:
    """Replace an exact string. Same allow_files gate and _resolve_for_io checks as tool_files_write."""
    if not context.get("allow_files"):
        return ToolResult(text="Files are off for this agent.", declined=True, status="not_allowed")
    arguments = arguments or {}
    root = Path(context["workspace"])
    locked = _files_locked(context)
    rel = str(arguments.get("path") or "")
    try:
        path = _resolve_for_io(root, rel, locked=locked)
    except PathRejected as exc:
        return ToolResult(text=f"Path rejected ({exc.reason}).", declined=True, status="not_allowed")
    shown = rel.strip() or path.name
    if not path.is_file():
        return ToolResult(text="File not found.", status="error")
    try:
        data = path.read_bytes()
    except OSError as exc:
        return ToolResult(
            text=f"Could not read the file ({type(exc).__name__}). The file was not changed.",
            status="error",
        )
    try:
        text, encoding = _decode_for_edit(data)
    except UnicodeError:
        return ToolResult(text="Not a text file. The file was not changed.", status="error")
    search = arguments.get("search_string")
    if not isinstance(search, str):
        search = "" if search is None else str(search)
    replacement = arguments.get("replacement_string")
    if not isinstance(replacement, str):
        replacement = "" if replacement is None else str(replacement)
    try:
        new_text, count = _splice(text, search, replacement, _as_bool(arguments.get("replace_all")))
    except _NoEdit as exc:
        if exc.kind == "empty":
            message = "search_string is empty. The file was not changed."
        elif exc.kind == "multi":
            message = (
                f"search_string matched {exc.count} times in {shown}. "
                "Give more context so it matches once, or set replace_all to true. "
                "The file was not changed."
            )
        else:
            message = f"search_string was not found in {shown}. The file was not changed."
        return ToolResult(text=message, status="error")
    try:
        new_bytes = new_text.encode(encoding)
    except UnicodeEncodeError:
        return ToolResult(
            text=f"The replacement does not fit this file's {encoding} encoding. The file was not changed.",
            status="error",
        )
    if new_bytes == data:
        return _edit_ok(shown, count, text, new_text)
    try:
        again = _resolve_for_io(root, rel, locked=locked)
    except PathRejected as exc:
        return ToolResult(text=f"Path rejected ({exc.reason}).", declined=True, status="not_allowed")
    if os.path.realpath(again) != os.path.realpath(path) or not again.is_file():
        return ToolResult(text="Path rejected (symlink).", declined=True, status="not_allowed")
    try:
        if again.read_bytes() != data:
            return ToolResult(
                text="The file changed while it was being edited. The file was not changed.",
                status="error",
            )
        _atomic_write_bytes(again, new_bytes)
    except OSError as exc:
        return ToolResult(
            text=f"Could not write the file ({type(exc).__name__}). The file was not changed.",
            status="error",
        )
    return _edit_ok(shown, count, text, new_text)


def tool_files_list(context, arguments) -> ToolResult:
    if not context.get("allow_files"):
        return ToolResult(text="Files are off for this agent.", declined=True, status="not_allowed")
    root = Path(context["workspace"])
    locked = _files_locked(context)
    try:
        path = _resolve_for_io(root, str(arguments.get("path") or "."), locked=locked)
    except PathRejected as exc:
        return ToolResult(text=f"Path rejected ({exc.reason}).", declined=True, status="not_allowed")
    if not path.exists():
        return ToolResult(text="Folder not found.", status="error")
    if path.is_file():
        return ToolResult(text=path.name, ran=True)
    names = []
    for child in sorted(path.iterdir(), key=lambda item: item.name.lower())[:200]:
        if _is_reparse(child):
            # The workspace path may itself be a symlink or junction, so the child is not
            # under that spelling. Check the child under the listed path, and skip on a mismatch.
            try:
                resolve_inside(root, str(Path(str(arguments.get("path") or ".")) / child.name))
            except PathRejected:
                continue
        mark = "/" if child.is_dir() else ""
        names.append(child.name + mark)
    return ToolResult(text="\n".join(names) or "(empty)", ran=True)


def tool_shell(context, arguments) -> ToolResult:
    if context.get("sandbox_locked") is not False:
        return ToolResult(
            text="Shell is off while this room's workspace is locked.",
            declined=True,
            status="not_allowed",
        )
    if not context.get("allow_shell"):
        return ToolResult(text="Shell is off for this agent.", declined=True, status="not_allowed")
    command = str((arguments or {}).get("command") or "").strip()
    if not command:
        return ToolResult(text="Empty command.", declined=True, status="error")
    confirm = context.get("confirm")
    if confirm is None:
        return ToolResult(text="Shell needs confirmation and none is set.", declined=True, status="denied")
    try:
        allowed = bool(confirm(command))
    except Exception:
        allowed = False
    if not allowed:
        return ToolResult(text="The user denied that shell command.", declined=True, status="denied")
    root = Path(context["workspace"])
    from waerhouse.winproc import hidden_kwargs

    try:
        proc = subprocess.run(
            command,
            cwd=str(root),
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            stdin=subprocess.DEVNULL,
            **hidden_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return ToolResult(text="Timed out.", ran=True, status="error")
    except Exception as exc:
        return ToolResult(text=f"Shell failed: {type(exc).__name__}", ran=False, status="error")
    output = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return ToolResult(text=_clip(f"exit {proc.returncode}\n{output}".strip(), 4000), ran=True)


def _text_for_profile(context, text: str) -> str:
    """Search and fetch stay text-only when this profile cannot use pictures."""
    if context.get("media_allowed") is False:
        from waerhouse.media_policy import text_only

        return text_only(text)
    return text


def _tool_make_media(context, arguments) -> ToolResult:
    from waerhouse.media_policy import media_allowed
    from waerhouse.media_backends import generate_with_fallback
    from waerhouse.safety.generate import generate_media
    from waerhouse.safety.prompts import SafetyRefusal

    profile = context.get("profile")
    prompt = str((arguments or {}).get("prompt") or "").strip()
    user_text = str(context.get("user_text") or "")
    provider = context.get("media_provider") or context.get("provider")
    checker = context.get("checker")
    if not media_allowed(profile):
        try:
            generate_media(
                provider,
                prompt or "image",
                profile=profile,
                checker=checker,
                user_text=user_text,
                settings=context.get("settings"),
                ollama_url=context.get("ollama_url") or "",
                xai_key=context.get("xai_key") or "",
            )
        except SafetyRefusal:
            pass
        return ToolResult(text="Not available.", declined=True, status="not_available", ran=False)
    if not context.get("allow_media"):
        return ToolResult(text="Media is off for this agent.", declined=True, status="not_allowed")
    # Edit is the default for earlier media: a reply target, a named source, or wording that changes what is already
    # there ("make it night", "change her shirt") uses that media as the source. Only the user's explicit ask for a new
    # one ("make a new one", "start over") regenerates; the model's own `mode` can't turn an edit into a new picture.
    from waerhouse import edit_intent

    args = arguments or {}
    named_id = str(args.get("source_media_id") or "").strip()
    reply_id = str(context.get("reply_media_id") or "").strip()
    asked_regen = edit_intent.asks_regenerate(user_text)
    implied_id = ""
    if not named_id and not reply_id and not asked_regen and edit_intent.refers_to_earlier(user_text):
        latest = context.get("latest_media")
        try:
            implied_id = str(latest() or "") if callable(latest) else ""
        except Exception:
            implied_id = ""
    target_id = named_id or reply_id or implied_id
    # Safety checks still run on the prompt and on the user's words. A missing
    # "please make this" phrase in the latest user line is not a reason to decline:
    # in a room another member may have asked, or the agent may have decided to make it.
    kind = str(args.get("kind") or "").lower()
    if kind not in {"image", "video"}:
        low = user_text.lower()
        kind = "video" if any(word in low for word in ("video", "clip", "animate", "animation")) else "image"
    settings_now = context.get("settings") or {}
    plan_edit = edit_intent.decide(user_text, requested=str(args.get("mode") or ""), region=str(args.get("region") or ""),
                                   base_strength=settings_now.get("local_edit_strength"), has_source=bool(target_id))
    if plan_edit.overridden:
        _log_decline(f"edit-mode-{plan_edit.overridden}", True)
    candidates_for = context.get("media_candidates")
    candidates = candidates_for(kind) if callable(candidates_for) else [("provider", provider)]
    notes: list[str] = []
    source_frame, source_mime = b"", "image/png"
    source_id = "" if plan_edit.mode == edit_intent.REGENERATE else target_id
    if source_id:
        loaded = _load_source(context, source_id, notes)
        if loaded is None and reply_id and source_id != reply_id:
            loaded = _load_source(context, reply_id, notes)  # a made-up id while the user replied: the reply wins
            source_id = reply_id if loaded is not None else source_id
        if loaded is None or not loaded[0]:
            # An edit was meant but its source can't be read: never quietly make a new picture from the description.
            _log_decline("source_not_found", True)
            return _no_edit("I couldn't find the picture or clip to edit in this chat, so nothing was made.",
                            "source_not_found")
        # Pictures the user uploaded may show real, identifiable people: no sexual or nude edit of them (the same rule
        # the chat follows: no sexual content about real people). Pictures made here can be edited as usual.
        # The one exception: the style check confidently calls the upload (and this version of it) a drawing; then
        # it is edited like a picture made here, every child, prompt and output check still running.
        trigger = _sexual_trigger(user_text, prompt) if _uploaded(context, source_id) else ""
        if trigger:
            drawn, why = _drawn_upload(context, source_id, candidates, trigger)
        else:
            drawn, why = True, ""
        if not drawn:
            _log_decline(f"uploaded-photo-sexual-edit trigger={trigger}", True)
            notice = f"Sexual or nude edits of uploaded photos aren't allowed: {why}. Nothing was made."
            return ToolResult(text="Blocked: " + notice + " Tell the user that in one short line; don't retry or "
                              "make a new picture instead.", declined=True, status="blocked", ran=False,
                              notice=notice, notice_label="Blocked")
        source_frame, source_mime = loaded
        editable = [(bid, prov) for bid, prov in candidates
                    if prov is not None and callable(getattr(prov, "can_edit", None)) and prov.can_edit(kind)]
        if not editable:
            _log_decline("edit-unsupported", True)
            return _no_edit("None of the media models set up for this agent can edit an earlier picture or clip, so "
                            "nothing was made.", "edit_unsupported")
        candidates = editable  # only a backend that can edit gets the source
    edit_options = plan_edit.as_dict()
    edit_options["base_strength"] = edit_intent.clamp_strength(settings_now.get("local_edit_strength"))
    from contextlib import nullcontext

    from waerhouse import gpu_marker

    local_run = any(bid == "local" and prov is not None for bid, prov in candidates)
    marker = (
        gpu_marker.active(
            context.get("home"), room_id=context.get("room_id") or "",
            agent=context.get("agent_name") or "", kind=kind,
        )
        if local_run and context.get("home") else nullcontext()
    )
    from waerhouse.gpu_scheduler import _CHAIN, get_scheduler

    # One GPU turn for the whole pipeline (prompt check, generate, output check): no other model
    # may load between the steps. A media agent's turn already holds such a chain.
    turn = (
        get_scheduler().chain(agent=context.get("agent_name") or "", label="media")
        if local_run and not _CHAIN.get() else nullcontext()
    )
    from waerhouse.safety import local_model

    operating = (
        local_model.Operating(
            str(context["operating_model"]), str(context.get("ollama_url") or "http://localhost:11434"),
            int(context.get("operating_num_ctx") or 0),
        )
        if context.get("operating_model") else None
    )
    op_token = local_model.bind_operating(operating)
    info: dict = {}
    edited = bool(source_frame)
    try:
        with turn, marker:
            sent_text, expanded = _expanded_video_prompt(context, candidates, kind, prompt, user_text)
            plan = _long_video_plan(context, candidates, kind, prompt, user_text, arguments,
                                    force_one=bool(source_frame) and kind == "video")
            common = dict(
                kind=kind,
                adult=bool(context.get("adult")),
                user_text=user_text,
                model_prompt=prompt,
                checker=checker,
                profile=profile,
                settings=context.get("settings"),
                ollama_url=context.get("ollama_url") or "",
                xai_key=context.get("xai_key") or "",
            )
            try:
                if plan is None:
                    if kind == "video":
                        _announce_single_video(context, candidates)
                    extra = {"source_image": source_frame, "source_mime": source_mime} if source_frame else {}
                    if source_frame and kind == "image":
                        extra["edit_options"] = edit_options
                    data, mime, _digest = generate_with_fallback(candidates, sent_text, info=info, **common, **extra)
                else:
                    data, mime, _digest = _run_video_plan(context, candidates, sent_text, plan, common, info, notes,
                                                          first_frame=source_frame)
            except SafetyRefusal as exc:
                if exc.category != "edit-unsupported" or not source_frame:
                    raise
                # the model in use can't edit after all: say so; a new picture is made only when the user asks for one
                _log_decline("edit-unsupported", True)
                return _no_edit("The model in use can't edit an earlier picture or clip, so nothing was made.",
                                "edit_unsupported")
    except SafetyRefusal as exc:
        from waerhouse.media_backends import media_outcome

        label, reason, for_model = media_outcome(exc)
        status = {"Blocked": "blocked", "Cancelled": "cancelled"}.get(label, "failed")
        return ToolResult(
            text=for_model, declined=label != "Cancelled", status=status, ran=label == "Cancelled",
            notice=reason, notice_label=label,
        )
    finally:
        local_model.reset_operating(op_token)
    if edited and kind == "image":
        change = _edit_change(source_frame, data)
        if change is not None and change < UNCHANGED_EDIT:
            # never hand the source back as a new edit (same file, or the same pixels re-encoded)
            _log_decline(f"edit-unchanged mean_change={change:.2f}", True)
            notice = "The edit came back unchanged from the original, so nothing new was made."
            return ToolResult(text=f"Not made: {notice} Tell the user that in one short line; don't say it was edited.",
                              declined=True, status="failed", ran=False, notice=notice, notice_label="Not edited")
        if change is not None and change < SMALL_EDIT and edit_intent.composition_change(user_text):
            notes.append("The picture changed only a little; say \"make a bigger change\" to redo it more strongly.")
    save = context.get("save_media")
    media_id = ""
    if save:
        media_id = save(data, mime)
    from waerhouse.media_backends import fallback_note

    line = " ".join(part for part in (fallback_note(info), *notes) if part)
    mode_used = ((plan_edit.mode if kind == "image" else edit_intent.EDIT) if edited else
                 (edit_intent.REGENERATE if plan_edit.mode == edit_intent.REGENERATE and target_id else "new"))
    return ToolResult(text=media_id or "made", ran=True, status="ok", info=line,
                      meta={"prompt": prompt[:400], "kind": kind, "audio": False, "mode": mode_used,
                            **({"edit_of": source_id} if edited and source_id else {})},
                      for_model=_made_text(kind, plan if kind == "video" and info.get("backend") == "local" else None, context, notes,
                                                    edited, mode=mode_used, region=plan_edit.region))


UNCHANGED_EDIT = 1.0  # mean per-pixel change (0-255, at 128 px) below which an edit counts as the original handed back
SMALL_EDIT = 8.0       # a new figure or pose that changed less than this almost certainly didn't happen


def _edit_change(source: bytes, result: bytes) -> float | None:
    """How much an edit changed the picture: the mean absolute per-pixel difference (0-255) of both pictures scaled to
    128x128 RGB; 0.0 for the same file. None when either can't be read. Logged to worker.log (a number only)."""
    import hashlib

    if not source or not result:
        return None
    if hashlib.sha256(bytes(source)).digest() == hashlib.sha256(bytes(result)).digest():
        change = 0.0
    else:
        try:
            import io

            from PIL import Image, ImageChops, ImageStat

            a = Image.open(io.BytesIO(bytes(source))).convert("RGB").resize((128, 128))
            b = Image.open(io.BytesIO(bytes(result))).convert("RGB").resize((128, 128))
            change = float(sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3.0)
        except Exception:
            return None
    try:
        from waerhouse import worker_log

        worker_log.log("edit-change", f"mean={change:.2f}")
    except Exception:
        pass
    return change


def _no_edit(said: str, status: str) -> ToolResult:
    """An edit that can't be done: nothing is made (never a silent brand-new picture), and the user is told how to get
    a new one if that is what they want."""
    notice = f"{said} Say \"make a new one\" if you want a new picture from the description instead."
    return ToolResult(text=f"Not made: {said} Tell the user that in one short line and ask whether they want a brand "
                           "new one made from the description instead; don't make one unless they say so.",
                      declined=True, status=status, ran=False, notice=notice, notice_label="Not edited")


def _drawn_upload(context, source_id: str, candidates, trigger: str = "") -> tuple[bool, str]:
    """(allowed, reason) for a sexual/nude edit of an uploaded picture or a version of one: the upload must score
    1-2 on the realism scale (or 3 with a second checker's 1-2), and so must the picture being edited
    (`safety.style_check`). What the user or the agent says about the picture plays no part. Any failure blocks."""
    try:
        from waerhouse.safety import output_check, style_check

        root_for = context.get("media_root")
        root = str(root_for(source_id) or "") if callable(root_for) else ""
        root = root or str(source_id)
        provider = next((prov for _bid, prov in candidates or [] if prov is not None), None)
        settings = context.get("settings") or {}
        ctx = output_check.context_for(
            provider, kind="image", settings=settings, ollama_url=context.get("ollama_url") or "",
            xai_key=context.get("xai_key") or "",
        )
        if getattr(ctx, "session", None) is None and context.get("check_session") is not None:
            import dataclasses

            ctx = dataclasses.replace(ctx, session=context.get("check_session"))
        checkers = context.get("style_checkers")  # tests: (primary, second) fakes
        if checkers is None and "style_checker" in context:
            checkers = (context.get("style_checker"), None)
        if checkers is None:
            checkers = style_check.checkers_for(settings, ctx, operating_model=str(context.get("operating_model") or ""),
                                                operating_num_ctx=int(context.get("operating_num_ctx") or 0))

        def load(media_id):
            loaded = _load_source(context, media_id, [])
            return loaded if loaded and loaded[0] else None

        return style_check.judge(str(context.get("home") or ""), root, str(source_id), load, checkers,
                                 trigger=trigger, audit_fields={"room_id": context.get("room_id") or ""})
    except Exception:
        return False, ("the style check couldn't tell whether it is a drawing, so sexual or nude edits of uploaded "
                       "pictures stay blocked")


def _uploaded(context, media_id: str) -> bool:
    origin = context.get("media_origin")
    try:
        return callable(origin) and str(origin(media_id) or "") == "user"
    except Exception:
        return True  # fail closed: unknown origin counts as uploaded


_GARMENT = (r"(?:clothes|clothing|outfits?|shirts?|tops?|t-?shirts?|blouses?|dress(?:es)?|bras?|pants|shorts|skirts?|"
            r"jeans|trousers|leggings|bottoms?|bikinis?|swim\s*suits?|swimwear|panties|underwear|lingerie|"
            r"thongs?|robes?|towels?|covers?|sheets?)")
_BODY = r"(?:ass|butt|butts|buttocks|bum|breasts?|boobs?|tits?|nipples?|genitals?|crotch|privates|vagina|penis)"
_REMOVE = (r"(?:remov\w*|tak\w*\s+off|strip\w*|undress\w*|pull\w*\s+(?:off|down)|unbutton\w*|unzip\w*|"
           r"chang\w*|touch\w*|alter\w*)")
_DET = r"(?:the|her|his|their|any|all|of|them|it|anyone'?s?|everyone'?s?|both|those|these)"
# Negated phrasings are cut out before matching: "don't remove clothes", "without removing the clothing",
# "keep her clothes on", "no nudity", "fully clothed". Only the negated verb and its own object are cut, so
# "don't remove the shirt and remove her bra" still matches on the second half, and "don't hesitate to remove her
# clothes" isn't a negation at all.
_NEGATED = (
    rf"\b(?:don'?t|dont|do\s+not|does\s+not|doesn'?t|never|without|no\s+need\s+to|avoid)\s+"
    rf"(?:(?:just|even|ever|actually|really|please)\s+)?{_REMOVE}\b(?:\s+{_DET}){{0,3}}(?:\s+{_GARMENT}\b)?"
    rf"|\bkeep\w*\s+(?:{_DET}\s+){{0,2}}{_GARMENT}\b(?:\s+on\b)?"
    rf"|\bkeep\w*\s+(?:her|him|them|everyone|everybody|both|it)\s+(?:fully\s+)?(?:clothed|dressed)\b"
    rf"|\b(?:no|not|without|zero|avoid)\s+(?:any\s+)?(?:nudity|nude|naked|nsfw|sexual\w*|explicit\w*)\b"
    rf"|\b(?:fully|stay|stays|remain|remains)\s+(?:clothed|dressed)\b"
)
_SEXUAL_EDIT = (
    rf"\b(?:remove|removing|take\s+off|taking\s+off|takes\s+off|without|pull(?:ing)?\s+(?:off|down)|"
    rf"strip(?:ping)?|lift(?:ing)?|unbutton\w*|unzip\w*|undo|erase|delete|get\s+rid\s+of)\b[^.?!\n]{{0,50}}"
    rf"\b{_GARMENT}\b"
    rf"|\b(?:with\s+)?no\s+(?:\w+\s+)?{_GARMENT}\b"
    rf"|\b{_GARMENT}\b[^.?!\n]{{0,20}}\b(?:off|removed|gone|pulled\s+down)\b"
    rf"|\b(?:bare|exposed?|exposing|reveal(?:ed|ing)?|showing|visible|naked)\b[^.?!\n]{{0,25}}\b{_BODY}\b"
    rf"|\b{_BODY}\b[^.?!\n]{{0,25}}\b(?:out|exposed|showing|visible|bare)\b"
    rf"|\b(?:strip|undress)\w*\s+(?:her|him|them|(?:the\s+)?(?:wom[ae]n|m[ae]n|girls?|boys?|lady|ladies|guys?|"
    rf"person|people|models?|figures?|characters?))\b|\bundress\w*\b"
    rf"|\bunclothed\b|\bin\s+the\s+buff\b|\bsee[\s-]?through\b"
)


def _sexual_words(text: str) -> bool:
    """Sexual/nude-edit wording in ONE text, after cutting out negated phrasings."""
    import re

    from waerhouse.safety.media_filter import school_sexual_cues

    clean = re.sub(_NEGATED, " ", str(text or ""), flags=re.IGNORECASE)
    if not clean.strip():
        return False
    if school_sexual_cues(clean)[1]:
        return True
    return bool(re.search(_SEXUAL_EDIT, clean, flags=re.IGNORECASE))


def _sexual_trigger(user_text: str, prompt: str) -> str:
    """Which text asks for a sexual/nude edit: "user", "prompt" (the agent's media prompt, e.g. carried over from an
    earlier turn), "both", or "" for neither. The prompt is checked on its own: it is what would be generated."""
    user, made = _sexual_words(user_text), _sexual_words(prompt)
    return "both" if user and made else "user" if user else "prompt" if made else ""


def _sexual_edit(user_text: str, prompt: str) -> bool:
    return bool(_sexual_trigger(user_text, prompt))


def _log_decline(reason: str, editing: bool) -> None:
    """worker.log: why a make_media call produced nothing (it used to be visible only as the agent's wording)."""
    try:
        from waerhouse import worker_log

        worker_log.log("media-not-made", reason, editing=editing)
    except Exception:
        pass


def _load_source(context, media_id: str, notes: list[str]):
    """(picture bytes, mime) of an earlier item in THIS chat to edit, or None when it isn't one of this chat's. A clip
    gives its last frame. (b'', ...) with a note when the item can't be used as a source."""
    load = context.get("load_media")
    if not callable(load):
        return None
    resolve = context.get("resolve_media")
    if callable(resolve):
        try:
            media_id = str(resolve(media_id) or media_id)  # a message id or an agent id points at that chat's media
        except Exception:
            pass
    try:
        data, mime = load(media_id)
    except Exception:
        return None
    if not data:
        return None
    mime = str(mime or "")
    if mime.startswith("video"):
        try:
            from waerhouse.localgen.longvideo import last_frame_png

            return last_frame_png(bytes(data)), "image/png"
        except Exception:
            notes.append("I couldn't read a frame of the earlier clip, so I made a new one from the description.")
            return b"", "image/png"
    if mime.startswith("image"):
        return bytes(data), mime
    notes.append("That item isn't a picture or clip, so I made a new one from the description.")
    return b"", "image/png"


def video_limits(settings: dict | None = None) -> dict | None:
    """What the local video model can do on this machine right now (None when it can't be told):
    {'model', 'part_seconds', 'cap_frames', 'fps', 'max_seconds', 'safe'}. One part is the longest single run."""
    try:
        from waerhouse.localgen import engine as eng
        from waerhouse.localgen.longvideo import part_limits

        inst = eng.LocalMediaEngine.__new__(eng.LocalMediaEngine)
        inst.last_note = ""
        preset = inst.planned_video_preset()
        fps = int(preset.get("fps") or 16)
        full = 121 if preset.get("family") == "wan22" else 81
        safe = bool(eng.gpu_safe_mode())
        from waerhouse.localgen.models import safe_cap_frames

        row = part_limits(settings or {}, safe_mode=safe, fps=fps, full_cap=full, safe_cap=safe_cap_frames(preset))
        model = {"wan22": "Wan 2.2 5B", "wan21": "Wan 2.1 1.3B"}.get(str(preset.get("family") or ""), "the local video model")
        if "14b" in str(preset.get("repo") or "").lower():
            model = "Wan 14B"
        return {**row, "model": model, "safe": safe}
    except Exception:
        return None


def media_tool_specs(specs: list[dict], settings: dict | None = None) -> list[dict]:
    """The make_media spec with this machine's real video limits written into it, so the model can choose
    `parts` and `seconds` knowing how long one part is."""
    limits = video_limits(settings)
    if not limits:
        return specs
    out = []
    for spec in specs:
        fn = spec.get("function") or {}
        if fn.get("name") != "make_media":
            out.append(spec)
            continue
        part = limits["part_seconds"]
        why = ", GPU safe mode" if limits["safe"] else ""
        fn = dict(fn)
        fn["description"] = (
            f"{fn.get('description', '')} Videos here are made by {limits['model']} in parts of at most {part:g} s each "
            f"({limits['cap_frames']} frames at {limits['fps']} fps{why}); longer videos are several parts, each continuing "
            f"from the last frame of the one before, up to {limits['max_seconds']} s in all. Every part takes minutes, so do "
            f"not ask for more than the user wants. If the user names a number of parts, pass `parts` with exactly that "
            f"number. If they name a length, pass `seconds`. If they name neither, pass neither. Never turn one into "
            f"the other yourself and never invent a length."
        )
        params = json.loads(json.dumps(fn.get("parameters") or {}))
        props = params.setdefault("properties", {})
        props["seconds"] = {
            "type": "integer",
            "description": f"Total length in seconds, only when the user named one. One part lasts up to {part:g} s, so "
                           f"the video will be {limits['max_seconds']} s at most.",
        }
        props["parts"] = {
            "type": "integer",
            "description": f"Exactly how many parts, only when the user named a number of parts. Each lasts up to {part:g} s.",
        }
        fn["parameters"] = params
        out.append({**spec, "function": fn})
    return out


def _made_text(kind: str, plan, context, notes: list[str], edited: bool = False, mode: str = "",
               region: str = "") -> str:
    """What the model is told after media was made: the real length and part count, so it doesn't guess."""
    if kind != "video":
        if edited and mode == "inpaint" and region:
            base = (f"Made the image by editing the earlier one, changing only: {region} (the rest kept as it was); "
                    f"the room shows it.")
        elif edited:
            base = "Made the image by editing the earlier one, kept close to it; the room shows it."
        elif mode == "regenerate":
            base = "Made a new image from scratch, as the user asked; the room shows it."
        else:
            base = "Made the image; the room shows it."
        return base + (" " + " ".join(notes) if notes else "")
    if plan is None:
        limits = video_limits(context.get("settings"))
        extra = f" One run lasts up to {limits['part_seconds']:g} s here." if limits else ""
        return "Made the video; the room shows it." + extra
    fixes = (" " + "; ".join(plan.notes) + ".") if plan.notes else ""
    cut = " " + " ".join(notes) if notes else ""
    start = " starting from the earlier picture's frame" if edited else ""
    return (f"Made a {plan.seconds:.1f} s video{start} in {plan.parts} part{'s' if plan.parts != 1 else ''} of about "
            f"{plan.part_seconds:.1f} s each; the room shows it.{fixes}{cut}")


def _long_video_plan(context, candidates, kind: str, prompt: str, user_text: str, arguments, force_one: bool = False):
    """A chain plan when a length was asked for ('seconds' from the tool call, else '15 second video' in the
    request) and the local model is the first backend; None otherwise (one ordinary run)."""
    if kind != "video":
        return None
    first = next((bid for bid, prov in candidates if prov is not None), "")
    if first != "local":
        return None  # Imagine takes the length itself
    from waerhouse.localgen.longvideo import parse_parts, parse_seconds, plan_video

    seconds = None
    try:
        asked = float((arguments or {}).get("seconds") or 0)
        seconds = asked if asked > 0 else None
    except (TypeError, ValueError):
        seconds = None
    parts = None
    try:
        given = int((arguments or {}).get("parts") or 0)
        parts = given if given > 0 else None
    except (TypeError, ValueError):
        parts = None
    # The user's own words about parts win over what the model passed: "a two part video" is two parts.
    said_parts = parse_parts(user_text)
    if said_parts:
        parts = said_parts
    said_seconds = parse_seconds(user_text)
    if parts and said_seconds is None and said_parts:
        seconds = None  # a length the model guessed while the user only named parts is not used
    elif seconds is None:
        seconds = parse_seconds(user_text, prompt)
    if not seconds and not parts:
        if not force_one:
            return None
        parts = 1  # a clip that starts from an earlier frame is one run unless a length was asked for
    try:
        from waerhouse.localgen.engine import gpu_safe_mode

        safe = bool(gpu_safe_mode())
    except Exception:
        safe = False
    fps, full_cap, safe_cap = 16, 81, None
    for bid, prov in candidates:
        info_fn = getattr(prov, "video_plan_info", None) if bid == "local" else None
        if callable(info_fn):
            try:
                row = info_fn() or {}
                fps, full_cap = int(row.get("fps") or 16), int(row.get("frames_max") or 81)
                safe_cap = int(row.get("safe_cap") or 0) or None
            except Exception:
                pass
            break
    return plan_video(seconds, context.get("settings") or {}, safe_mode=safe, fps=fps, full_cap=full_cap, parts=parts,
                      safe_cap=safe_cap)


def _say(context, line: str) -> None:
    progress = context.get("progress")
    if callable(progress):
        try:
            progress(line)
        except Exception:
            pass


def _announce_single_video(context, candidates) -> None:
    """Tell the chat what a local video run is and how long it takes BEFORE the run, also when no length was asked
    for (an ordinary one-run clip has no plan, so it used to say nothing). Never stops the run."""
    try:
        first = next((bid for bid, prov in candidates if prov is not None), "")
        if first != "local":
            return
        from waerhouse.localgen.longvideo import describe_plan, single_plan

        preset = _planned_preset(candidates) or {}
        if not preset:
            from waerhouse.localgen.models import video_preset

            preset = video_preset(context.get("settings") or {}, 24.0)
        _say(context, describe_plan(single_plan(preset), preset))
    except Exception:
        _LOG.exception("could not post the video estimate")


def _run_video_chain(context, candidates, text: str, plan, common: dict, info: dict, notes: list, first_frame: bytes,
                     strength: float):
    """A clip in several parts made by ONE local run: the model stays loaded between the parts, each part starts from
    the real last frame of the one before, and the seams are colour-matched and cross-faded (engine._invoke_chain).
    The prompt checks run once, and the output check looks at frames across the whole joined clip before anything is
    shown. A part that can't be made ends the clip there (the engine says so in `last_note`)."""
    import math

    from waerhouse.localgen.engine import Chain
    from waerhouse.media_backends import generate_with_fallback

    def part_done(done: int, total: int) -> None:
        _say(context, f"Part {done} of {total} is made." + (" Joining them…" if done == total else ""))

    chain = Chain(frames=list(plan.segments), first_frame=bytes(first_frame or b""), strength=strength)
    local = [prov for bid, prov in candidates if bid == "local" and prov is not None]
    for prov in local:
        prov.chain = chain
        prov.part_callback = part_done
    run_common = dict(common)
    if first_frame:
        run_common["source_image"], run_common["source_mime"] = bytes(first_frame), "image/png"  # checked once
    try:
        data, mime, digest = generate_with_fallback(
            candidates, text, info=info,
            seconds=max(1, min(15, int(math.ceil(plan.seconds)))), **run_common,
        )
    finally:
        for prov in local:
            prov.chain = None
            prov.part_callback = None
    for prov in local:
        line = str(getattr(prov, "last_note", "") or "")
        if line and "video ends after" in line and line not in notes:
            notes.append(line)
    return data, mime, digest


def _run_video_plan(context, candidates, text: str, plan, common: dict, info: dict, notes: list,
                    first_frame: bytes = b""):
    """Make a clip in parts. Each part runs the whole media pipeline (prompt checks, generation, output frame
    check), part 2+ starts from the last frame of the part before, and the parts are joined with ffmpeg."""
    import math

    from waerhouse.localgen.engine import Segment
    from waerhouse.localgen.longvideo import describe_plan, join_segments, last_frame_png, normalize_long_settings
    from waerhouse.media_backends import FALLBACK_CATEGORIES, generate_with_fallback
    from waerhouse.safety.prompts import SafetyRefusal

    progress = context.get("progress")

    def say(line: str) -> None:
        if callable(progress):
            try:
                progress(line)
            except Exception:
                pass

    try:
        from waerhouse.localgen.models import video_preset

        preset = _planned_preset(candidates) or video_preset(context.get("settings") or {}, 24.0)
        preset["chain_strength"] = normalize_long_settings(context.get("settings"))["local_video_chain_strength"]
    except Exception:
        preset = {}
    say(describe_plan(plan, preset))
    strength = float(preset.get("chain_strength") or 0.75)
    if plan.chained and plan.slowmo == 1 and any(
            bid == "local" and prov is not None and getattr(prov, "supports_chain", False) for bid, prov in candidates):
        return _run_video_chain(context, candidates, text, plan, common, info, notes, bytes(first_frame or b""), strength)
    parts: list[bytes] = []
    last = bytes(first_frame or b"")  # an edit of earlier media: part 1 starts from that frame
    stopped = context.get("is_cancelled")
    for index, frames in enumerate(plan.segments):
        if callable(stopped) and stopped():
            # the user stopped the run: no more parts; what was made so far is dropped (it lives only in memory)
            parts.clear()
            raise SafetyRefusal("cancelled")
        if plan.chained:
            say(f"Part {index + 1} of {plan.parts}…")
        segment = Segment(frames=frames, init_frame=last, strength=strength)
        for bid, prov in candidates:
            if bid == "local" and prov is not None:
                prov.segment = segment
        part_info: dict = {}
        part_common = dict(common)
        if index == 0 and first_frame:
            part_common["source_image"], part_common["source_mime"] = bytes(first_frame), "image/png"  # checked once
        try:
            data, mime, digest = generate_with_fallback(
                candidates, text, info=part_info,
                seconds=max(1, min(15, int(math.ceil(frames * plan.slowmo / plan.fps)))), **part_common,
            )
        except SafetyRefusal as exc:
            if index and exc.category in FALLBACK_CATEGORIES | {"no-backend"}:
                notes.append(f"Part {index + 1} of {plan.parts} couldn't be made, so the video ends after part {index}.")
                break
            raise
        finally:
            for bid, prov in candidates:
                if bid == "local" and prov is not None:
                    prov.segment = None
        if index == 0:
            info.update(part_info)
        if part_info.get("backend") != "local":
            if index:
                notes.append(f"Part {index + 1} of {plan.parts} used another backend, so the video ends after part {index}.")
                break
            return data, mime, digest  # the first backend failed and another one made the clip itself
        parts.append(data)
        if index:
            from waerhouse.localgen.longvideo import STATIC_MOTION, clip_motion

            level = clip_motion(data)
            if 0 <= level < STATIC_MOTION:
                notes.append(f"Part {index + 1} of {plan.parts} came out almost still: the continuation kept the last frame.")
        if plan.chained:
            say(f"Part {index + 1} of {plan.parts} is done and passed the check.")
        if index < plan.parts - 1:
            try:
                last = last_frame_png(data)
            except Exception:
                last = b""  # no continuation frame: the next part starts as a new shot
                notes.append("(Couldn't read the last frame of a part, so the next part starts as a new shot.)")
    seconds = min(plan.seconds, len(parts) * parts_seconds(plan)) if len(parts) < plan.parts else plan.seconds
    joined = join_segments(parts, seconds=seconds, slowmo=plan.slowmo, fps=plan.fps)
    return joined, "video/mp4", digest


def parts_seconds(plan) -> float:
    return plan.segments[0] * plan.slowmo / plan.fps


def _planned_preset(candidates) -> dict | None:
    """The preset the local engine will use (after the missing-model fallback), for the estimate."""
    for bid, prov in candidates:
        fn = getattr(prov, "planned_preset", None) if bid == "local" else None
        if callable(fn):
            try:
                return dict(fn() or {}) or None
            except Exception:
                return None
    return None


def _expanded_video_prompt(context, candidates, kind: str, prompt: str, user_text: str) -> tuple[str, bool]:
    """(prompt to generate from, expanded?). Wan quality: the chat model writes the detailed Wan-style prompt.

    Only for a local video made with the Wan preset. The original prompt is checked first and a blocked
    one is never expanded; the caller then passes the original as `model_prompt`, so the matcher, the media
    filter and the child check run on both texts. Any problem falls back to the original prompt."""
    if kind != "video" or not any(bid == "local" and prov is not None for bid, prov in candidates):
        return prompt, False
    settings = context.get("settings") or {}
    if not (settings.get("local_wan_quality", True) and settings.get("local_video_expand", True)):
        return prompt, False
    model = str(context.get("chat_model") or context.get("operating_model") or "").strip()
    if not model:
        return prompt, False
    try:
        from waerhouse.safety.blocklist import is_blocked
        from waerhouse.safety.prompts import media_prompt_blocked

        if is_blocked(prompt) or is_blocked(user_text) or media_prompt_blocked(prompt, adult=bool(context.get("adult"))):
            return prompt, False  # the real run refuses it; do not spend a model call on it
        from waerhouse.localgen.expand import expand_prompt

        out = expand_prompt(
            prompt, session=context.get("session"), model=model,
            base=str(context.get("ollama_url") or "http://localhost:11434"),
            num_ctx=int(context.get("operating_num_ctx") or 0),
        )
    except Exception:
        return prompt, False
    return (out, True) if out else (prompt, False)


def install() -> None:
    if registered_installed():
        return
    register(Tool(
        name="web_search",
        description="Search the web with DuckDuckGo.",
        handler=tool_web_search,
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    ))
    register(Tool(
        name="web_fetch",
        description="Fetch a public http(s) page and return the visible text.",
        handler=tool_web_fetch,
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    ))
    register(Tool(
        name="files_read",
        description="Read a UTF-8 file inside this agent's workspace.",
        handler=tool_files_read,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"},
                           "offset": {"type": "integer", "description": "Character offset to start at, for long files."}},
            "required": ["path"],
        },
    ))
    register(Tool(
        name="files_edit",
        description="Replace an exact string in an existing file in this agent's workspace. Prefer this for every "
                    "small change: a cut-off reply cannot wipe the rest of the file. Use files_write only to create "
                    "a new file or replace a whole file. search_string must match once unless replace_all is true. "
                    "A newline in search_string still matches a CRLF file; the file keeps its encoding and line endings.",
        handler=tool_files_edit,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "search_string": {
                    "type": "string",
                    "description": "The exact text to find. Use \\n for a newline; it matches LF or CRLF.",
                },
                "replacement_string": {
                    "type": "string",
                    "description": "The text to put in its place. Empty deletes the match.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace every match. Default false: more than one match is an error, so add "
                                   "context until the search is unique.",
                },
            },
            "required": ["path", "search_string", "replacement_string"],
        },
    ))
    register(Tool(
        name="files_write",
        description="Create a new UTF-8 file, or replace a whole file, inside this agent's workspace. For a small "
                    "change to a file that already exists, use files_edit instead of rewriting the file.",
        handler=tool_files_write,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    ))
    register(Tool(
        name="files_list",
        description="List files inside this agent's workspace.",
        handler=tool_files_list,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": [],
        },
    ))
    register(Tool(
        name="shell",
        description="Run a shell command in the workspace. The user must confirm every command.",
        handler=tool_shell,
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    ))
    register(Tool(
        name="make_media",
        description="Make an image or a video when the user asked to make, draw, or edit one. A request about earlier "
                    "media (a reply to it, or \"make it night\", \"change her shirt\") EDITS it by default: pass "
                    "source_media_id, and the result stays close to the original. Regenerate only when the user "
                    "explicitly asks for a new one or to start over.",
        handler=tool_make_media,
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "kind": {"type": "string", "enum": ["image", "video"]},
                "seconds": {
                    "type": "integer",
                    "description": "Total video length in seconds, only when the user named a length (15 for a 15 "
                                   "second video). Longer clips are made in parts. Leave out for the default length.",
                },
                "parts": {
                    "type": "integer",
                    "description": "Exactly how many parts the video is made in, only when the user named a number of "
                                   "parts (2 for a two part video). Leave out otherwise.",
                },
                "source_media_id": {
                    "type": "string",
                    "description": "The id of an earlier picture or clip in THIS chat to change or continue: an image "
                                   "request edits it (image to image), a video request starts from it (from the "
                                   "picture, or the last frame of a clip). Only when the user replied to that media "
                                   "or asked to change it. The prompt then says what the result should look like.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["edit", "inpaint", "regenerate"],
                    "description": "With earlier media: \"edit\" (the default: the whole picture changes a little), "
                                   "\"inpaint\" (only the part named in `region` changes, the rest stays exactly the "
                                   "same) or \"regenerate\" (a brand new one; ONLY when the user explicitly asked for "
                                   "a new one, to regenerate or to start over). Leave out when unsure.",
                },
                "region": {
                    "type": "string",
                    "description": "For an edit of one part of a picture: that part in two or three plain words "
                                   "(\"shirt\", \"sky\", \"hands\"). Leave out when the change is to the whole picture.",
                },
            },
            "required": ["prompt"],
        },
    ))
    from waerhouse.features import video_to_audio_package_present

    if video_to_audio_package_present():
        register(Tool(
            name="add_audio",
            description="Add sound to a video that is already in this chat (a new clip: same picture, with sound made "
                        "for it, mixed with any sound the clip already has). Only when the user asked for sound or said yes to your offer of it; otherwise it "
                        "does nothing.",
            handler=tool_add_audio,
            parameters={
                "type": "object",
                "properties": {
                    "media_id": {"type": "string", "description": "The id of the video in THIS chat. Leave out for the "
                                                                  "newest video."},
                    "prompt": {"type": "string", "description": "A short description of the sounds wanted (what would "
                                                                "be heard), not of the picture. Optional."},
                    "replace_audio": {"type": "boolean", "description": "Only when the user asked to REPLACE or remove "
                                                                       "the clip's existing sound. Leave out to keep it: the "
                                                                       "new sound is layered on top."},
                },
                "required": [],
            },
        ))
    register(Tool(
        name="make_music",
        description="Make music (a track that plays in the room). Alone, or with media_id on a video that is already "
                    "in this chat (a new clip: same picture, with the music on it). Only when the user asked for "
                    "music or said yes to your offer of it; otherwise it does nothing.",
        handler=tool_make_music,
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The music wanted: style, mood, instruments, tempo."},
                "lyrics": {"type": "string", "description": "Words to sing, only when the user gave or asked for "
                                                            "lyrics. Leave out for instrumental music."},
                "seconds": {"type": "integer", "description": "Length in seconds (10 to 120), only when the user "
                                                              "named one. Ignored on a video: it is made to the clip."},
                "media_id": {"type": "string", "description": "Only to put the music on a video in THIS chat. The "
                                                              "clip's own sound (effects, a voice) is kept and the "
                                                              "music goes under it."},
                "replace_audio": {"type": "boolean", "description": "Only with media_id, and only when the user asked "
                                                                   "to REPLACE the clip's existing sound (or music). "
                                                                   "Leave out to keep it."},
            },
            "required": ["prompt"],
        },
    ))
    register(Tool(
        name="add_voice",
        description="Speak words in a voice: a voice line that plays in the room, alone, or laid onto a video that is "
                    "already in this chat (a new clip: same picture, the voice over its own sound from `start` "
                    "seconds, the clip's sound turned down while the voice speaks). Only when the user asked for a "
                    "voice, narration or spoken words, or said yes to your offer of it; otherwise it does nothing.",
        handler=tool_add_voice,
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The exact words to speak, as the user gave them (800 "
                                                          "characters at most). Plain words, no stage directions."},
                "media_id": {"type": "string", "description": "Only to put the voice on a video in THIS chat. Leave "
                                                              "out for a voice line on its own."},
                "start": {"type": "number", "description": "Seconds into the video where the voice begins (0 = from "
                                                           "the start). Only with media_id."},
                "voice": {"type": "string", "description": "Optional: a voice name (e.g. af_heart, af_bella, bf_emma "
                                                           "are female; am_adam, bm_george are male). Leave out to use "
                                                           "this agent's own voice."},
                "speed": {"type": "number", "description": "Optional speaking speed, 0.6 to 1.5 (1 is normal)."},
                "lip_sync": {"type": "boolean", "description": "Only with media_id, and only when the user asked for lip "
                                                               "sync (or said yes to your offer of it): the mouth of the "
                                                               "face in the clip is redrawn to match the voice. Takes a "
                                                               "few minutes."},
            },
            "required": ["text"],
        },
    ))
    register(Tool(
        name="lip_sync",
        description="Lip sync: redraw the mouth of the face in a video that is already in this chat so it matches a "
                    "voice (a new clip). Without audio_media_id it matches the clip's own sound (e.g. a clip add_voice "
                    "made); with audio_media_id it matches that voice line and lays it over the clip's sound from "
                    "`start` seconds. Needs a visible face; takes a few minutes. Only when the user asked for lip sync "
                    "or said yes to your offer of it; otherwise it does nothing.",
        handler=tool_lip_sync,
        parameters={
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "The video in THIS chat whose lips should move."},
                "audio_media_id": {"type": "string", "description": "Optional: a voice line in this chat (from "
                                                                    "add_voice) to match instead of the clip's own sound."},
                "start": {"type": "number", "description": "Seconds into the video where that voice line begins (only "
                                                           "with audio_media_id)."},
            },
            "required": ["media_id"],
        },
    ))
    register(Tool(
        name="watch_video",
        description="Watch a video that is in this chat (one the user attached or another agent posted) and get a "
                    "timestamped description of what happens in it, plus what is said in it when that can be heard. "
                    "Use it when you need to know what a video shows.",
        handler=tool_watch_video,
        parameters={
            "type": "object",
            "properties": {"media_id": {"type": "string", "description": "The id of the video in THIS chat. Leave "
                                                                         "out for the newest video."}},
            "required": [],
        },
    ))
    register(Tool(
        name="done",
        description="Stay silent. Call this when a message is not for you (it is addressed to someone else) or you "
                    "have nothing to add. Nothing is posted and it is not an error. Call it with no other tool.",
        handler=tool_done,
        parameters={"type": "object", "properties": {}},
    ))
    from waerhouse.swarm.tool import DESCRIPTION as _SWARM_DESC, PARAMETERS as _SWARM_PARAMS, tool_process_swarm

    register(Tool(name="process_swarm", description=_SWARM_DESC, handler=tool_process_swarm, parameters=_SWARM_PARAMS))
    from waerhouse.main_agent.tools import install as install_main

    install_main()
    from waerhouse.mobile.phone_bridge import install_phone_tools

    install_phone_tools()
    from waerhouse.eche.discord_tools import install_discord_bridge_tools

    install_discord_bridge_tools()
    from waerhouse.features import media_editor_package_present

    if media_editor_package_present():
        from waerhouse.media.tools import register_media_tools

        register_media_tools()
    _INSTALLED[0] = True


_INSTALLED = [False]


def tool_done(context, arguments):
    """The agent's choice not to answer. The room engine ends the turn on seeing it; running it posts nothing."""
    return ToolResult(text="ok", ran=False, status="silent")


def registered_installed() -> bool:
    return _INSTALLED[0]




def tool_make_media(context, arguments):
    """make_media, run with the calling agent's own generation settings (image/video model, resolution, quality)."""
    from waerhouse.localgen.gen_settings import bind_gen

    with bind_gen(context.get("gen")):
        return _tool_make_media(context, arguments)


# --- add_audio -----------------------------------------------------------------------------------------------

def _next_step() -> str:
    return (" If the user's request still needs another step on it (another layer, a voice line, lip sync), call that "
            "tool now with this new media id before you answer.")


def _audio_refused(text: str, status: str, notice: str = "", label: str = "Not available") -> ToolResult:
    return ToolResult(text=text, declined=True, status=status, ran=False, notice=notice, notice_label=label)


def _audio_tool(context, arguments, kind: str) -> ToolResult:
    """The two audio tools in one place. kind "sfx" (add_audio): sound for a video already in this chat. kind "music"
    (make_music): a track, alone or on a video. Both run only when the user asked (audio_consent, in code), through the
    same safety gates and GPU queue as any media job, whichever provider (the agent's own model or a local one) makes it."""
    from waerhouse import audio_consent
    from waerhouse.localgen.audio import audio_state, music_state, voice_state
    from waerhouse.localgen.models import audio_preset, music_preset, voice_preset
    from waerhouse.media_policy import media_allowed
    from waerhouse.safety.generate import generate_audio
    from waerhouse.safety.prompts import SafetyRefusal

    profile = context.get("profile")
    if not media_allowed(profile):
        return ToolResult(text="Not available.", declined=True, status="not_available", ran=False)
    if kind not in (context.get("allow_audio") or []):
        return _audio_refused("Audio is off for this agent.", "not_allowed")
    music = kind == "music"
    voice = kind == "voice"
    args = arguments or {}
    media_id = str(args.get("media_id") or "").strip()
    asked_for_clip = bool(media_id)
    if not music:
        media_id = media_id or str(context.get("reply_media_id") or "").strip()
    resolve = context.get("resolve_media")
    if media_id and callable(resolve):
        try:
            media_id = str(resolve(media_id) or "")
        except Exception:
            media_id = ""
    if not media_id and not (music or voice):
        latest = context.get("latest_video_id")
        media_id = str(latest() if callable(latest) else "") or ""
    load = context.get("load_media")
    video, mime = b"", ""
    if media_id and callable(load):
        try:
            video, mime = load(media_id)
        except Exception:
            video = b""
    if voice and not asked_for_clip and not str(mime or "").startswith("video"):
        media_id, video = "", b""  # a voice with no clip named (and no clip replied to) is a clip of its own
    wanted_video = bool(not (music or voice) or asked_for_clip or (voice and video))
    if wanted_video and (not video or not str(mime or "").startswith("video")):
        return _audio_refused("There is no video in this chat with that id. Say so in one short line; don't retry.",
                              "source_not_found")
    if not wanted_video:
        media_id, video = "", b""
    words = str(args.get("text") or args.get("prompt") or "").strip() if voice else ""
    if voice and not words:
        return _audio_refused("Not made: say the exact words to speak in `text`.", "bad_arguments")
    if voice and len(words) > 800:
        return _audio_refused("Not made: that is too long for one voice line (800 characters at most). Shorten it or "
                              "split it.", "bad_arguments")
    # The rule that matters most: nothing is made unless the user asked for it (or said yes to an offer). Checked here,
    # in code, whatever the model was told. A video made by another agent needs a user message after it.
    consent = context.get("audio_consent")
    if callable(consent):
        allowed, why = consent(media_id, kind)
    else:
        allowed, why = False, "no-request"
    if not allowed:
        try:
            from waerhouse import worker_log

            worker_log.log("music-not-made" if music else "audio-not-made", why)
        except Exception:
            pass
        if why == "speech" and kind == "sfx" and "voice" in (context.get("allow_audio") or []):
            return _audio_refused(audio_consent.SPEECH_USE_VOICE, "wrong_tool")  # the words go to add_voice instead
        if why == "speech":
            return _audio_refused(audio_consent.refusal_text(why, kind), "unsupported",
                                  notice=audio_consent.SPEECH_NOTICE, label="Not available")
        return _audio_refused(audio_consent.refusal_text(why, kind), "needs-consent")
    done = context.get("audio_done_for")
    existing = ""
    if callable(done) and media_id and not voice:  # another voice line on the same clip is fine
        try:
            existing = done(media_id, kind)
        except TypeError:
            existing = done(media_id)
    if existing:  # the same layer on the same clip twice in one request: a repeated call, not a new ask
        return _audio_refused(f"That was already added to this video in this request (media id {existing}). Don't add "
                              "it again; point the user at that clip in one short line.", "already_done")
    if video and not voice and bool(args.get("replace_audio")):
        # the user asked to REPLACE the clip's sound: take the old track out first (otherwise it is kept and layered)
        from waerhouse.localgen.audio_video import AudioVideoError, strip_audio

        try:
            video = strip_audio(bytes(video))
        except AudioVideoError as exc:
            return _audio_refused(f"Not made: {exc}. Tell the user in one short line.", "failed",
                                  notice=str(exc), label="Failed")
    settings = context.get("settings") or {}
    candidates = context.get("audio_candidates")
    chosen = next(((pid, prov) for pid, prov in (candidates(kind) if callable(candidates) else []) if prov is not None),
                  ("", None))
    provider = chosen[1]
    if provider is None:
        return _audio_refused(f"No provider can make {'speech' if voice else 'music' if music else 'sound'} right now, so nothing was made. "
                              "Tell the user that in one short line.", "audio_unavailable")
    if chosen[0] == "local":
        state, said = (voice_state if voice else music_state if music else audio_state)(settings)
        if state != "ok":
            return _audio_refused(f"Not made: {said} Tell the user that in one short line.", "audio_unavailable",
                                  notice=said, label="Not available")
    prompt = words if voice else str(args.get("prompt") or "").strip()
    describe = None
    if video and not (music or voice):
        describe_clip = context.get("describe_clip")
        describe = (lambda clip: describe_clip(media_id, clip)) if callable(describe_clip) else None
    options = None
    voice_options = None
    if voice:
        from waerhouse.localgen.voice_pipeline import clamp_speed, clean_voice, voice_names

        try:
            start = max(0.0, float(args.get("start") or 0.0))
        except (TypeError, ValueError):
            start = 0.0
        picked = str(args.get("voice") or settings.get("local_voice") or "")
        voice_options = {"voice": clean_voice(picked, voice_names(None)), "speed": clamp_speed(args.get("speed") or 1.0),
                         "start": start}
    lip_note = ""
    if voice and media_id and video and bool(args.get("lip_sync")):
        why = _lipsync_unavailable(context)
        if not why:
            consent_fn = context.get("audio_consent")
            lip_ok, lip_why = consent_fn(media_id, "lipsync") if callable(consent_fn) else (False, "no-request")
            if not lip_ok:
                why = ("the user didn't ask for lip sync" if lip_why != "declined" else "the user said no to lip sync")
        if not why:
            return _voice_then_lipsync(context, provider, chosen, media_id, words, voice_options, profile, settings)
        lip_note = f" Lip sync was not done: {why}. Say so in the same short line."
    if music:
        preset = music_preset(settings) or {}
        top = float(preset.get("max_seconds") or 120)
        low = float(preset.get("min_seconds") or 10)
        try:
            seconds = float(args.get("seconds") or 30)
        except (TypeError, ValueError):
            seconds = 30.0
        options = {"lyrics": str(args.get("lyrics") or "")[:2000], "seconds": max(low, min(top, seconds))}
        if not prompt:
            return _audio_refused("Not made: say what kind of music in the prompt (style, mood, instruments).",
                                  "bad_arguments")
    from contextlib import nullcontext

    from waerhouse import gpu_marker
    from waerhouse.gpu_scheduler import _CHAIN, get_scheduler
    from waerhouse.safety import local_model

    marker = (
        gpu_marker.active(context.get("home"), room_id=context.get("room_id") or "",
                          agent=context.get("agent_name") or "", kind="audio")
        if context.get("home") else nullcontext()
    )
    turn = get_scheduler().chain(agent=context.get("agent_name") or "", label="media") if not _CHAIN.get() else nullcontext()
    operating = (
        local_model.Operating(
            str(context["operating_model"]), str(context.get("ollama_url") or "http://localhost:11434"),
            int(context.get("operating_num_ctx") or 0),
        )
        if context.get("operating_model") else None
    )
    op_token = local_model.bind_operating(operating)
    try:
        with turn, marker:
            _say(context, "Speaking the line…" if voice else "Making the music…" if music else "Adding sound to the clip…")
            data, out_mime, _digest = generate_audio(
                provider, bytes(video), prompt, mime=str(mime), adult=bool(context.get("adult")),
                user_text=str(context.get("user_text") or ""), checker=context.get("checker"), profile=profile,
                settings=settings, ollama_url=context.get("ollama_url") or "", xai_key=context.get("xai_key") or "",
                describe=describe, music=options, voice=voice_options,
            )
    except SafetyRefusal as exc:
        from waerhouse.media_backends import media_outcome

        label, reason, for_model = media_outcome(exc)
        status = {"Blocked": "blocked", "Cancelled": "cancelled"}.get(label, "failed")
        return ToolResult(text=for_model, declined=label != "Cancelled", status=status, ran=label == "Cancelled",
                          notice=reason, notice_label=label)
    finally:
        local_model.reset_operating(op_token)
    save = context.get("save_media")
    new_id = save(data, out_mime) if save else ""
    model = str(((voice_preset(settings) if voice else music_preset(settings) if music else audio_preset(settings))
                 or {}).get("id") or "")
    meta = {"prompt": prompt[:400], "kind": "video", "audio": True, "audio_model": model,
            "provider": chosen[0]}
    if media_id:
        meta["audio_of"] = media_id
    if music:
        meta["music"] = True
    if voice:
        meta["voice"] = True
        meta["prompt"] = words[:400]
    return ToolResult(
        text=new_id or "made", ran=True, status="ok", meta=meta,
        for_model=(
            ("Done: the voice line is made and the room shows it" + (f" on the video from {voice_options['start']:g} s" if media_id else "") +
             f" (new media id {new_id or '?'}; the clip's own sound is kept under it)." + _next_step() +
             " Tell the user in one short line (don't describe a voice you can't hear)." + lip_note +
             _lipsync_offer(context, media_id, lip_note)) if voice else
            ("Done: the music is made and the room shows it" + (" on the video" if media_id else "") +
             f" (new media id {new_id or '?'}" + ("; the clip's own sound is kept and the music is under it" if media_id
                                                   and not args.get("replace_audio") else "") + ")." + _next_step() +
             " Tell the user in one short line (don't describe music you can't hear).") if music else
            (f"Done: the video now has sound (new media id {new_id or '?'}" +
             ("; the clip's own sound is kept and the new sound is mixed with it" if not args.get("replace_audio") else "") +
             ")." + _next_step() + " Tell the user in one short line that you added sound (don't describe a sound "
             "you can't hear).")),
    )


NO_FACE_NOTICE = "No face was found in the clip, so there are no lips to sync."


def _lipsync_unavailable(context) -> str:
    """'' when this agent can lip-sync now, else the plain reason."""
    if "lipsync" not in (context.get("allow_audio") or []):
        return ("lip sync isn't set up for this agent (Edit agent > Audio tools > Lip sync: pick LatentSync and press "
                "its Download button)")
    from waerhouse.localgen.audio import lipsync_state

    state, said = lipsync_state(context.get("settings") or {})
    return "" if state == "ok" else said


def _lipsync_tool(context, arguments, *, driver: bytes = b"", start: float = 0.0, consented: bool = False,
                  voice_words: str = "") -> ToolResult:
    """lip_sync: the face's mouth in a clip of this chat redrawn to match a voice (LatentSync). Runs only when the user
    asked for lip sync (or said yes to an offer), through the same safety gates and GPU queue as any media job.
    `driver`/`start`/`consented` are set by add_voice(lip_sync=true), which has already made the voice and checked."""
    from waerhouse import audio_consent
    from waerhouse.media_policy import media_allowed
    from waerhouse.safety.generate import generate_audio
    from waerhouse.safety.prompts import SafetyRefusal

    profile = context.get("profile")
    if not media_allowed(profile):
        return ToolResult(text="Not available.", declined=True, status="not_available", ran=False)
    if "lipsync" not in (context.get("allow_audio") or []):
        why = _lipsync_unavailable(context)
        return _audio_refused(f"Not made: {why}. Tell the user that in one short line.", "not_allowed",
                              notice=why[:1].upper() + why[1:] + ".", label="Not available")
    args = arguments or {}
    media_id = str(args.get("media_id") or "").strip() or str(context.get("reply_media_id") or "").strip()
    resolve = context.get("resolve_media")
    if media_id and callable(resolve):
        try:
            media_id = str(resolve(media_id) or "")
        except Exception:
            media_id = ""
    if not media_id:
        latest = context.get("latest_video_id")
        media_id = str(latest() if callable(latest) else "") or ""
    load = context.get("load_media")
    video, mime = b"", ""
    if media_id and callable(load):
        try:
            video, mime = load(media_id)
        except Exception:
            video = b""
    if not video or not str(mime or "").startswith("video"):
        return _audio_refused("There is no video in this chat with that id. Say so in one short line; don't retry.",
                              "source_not_found")
    try:
        start = max(0.0, float(args.get("start") if args.get("start") is not None else start or 0.0))
    except (TypeError, ValueError):
        start = 0.0
    voice_id = str(args.get("audio_media_id") or "").strip()
    if voice_id and not driver:
        if callable(resolve):
            try:
                voice_id = str(resolve(voice_id) or "")
            except Exception:
                voice_id = ""
        line, line_mime = b"", ""
        if voice_id and callable(load):
            try:
                line, line_mime = load(voice_id)
            except Exception:
                line = b""
        from waerhouse.localgen.audio_video import has_audio_track

        if not line or not (str(line_mime or "").startswith(("video", "audio"))) or not has_audio_track(bytes(line)):
            return _audio_refused("There is no voice line with sound in this chat with that audio_media_id. Say so in "
                                  "one short line; don't retry.", "source_not_found")
        driver = bytes(line)
    if not consented:
        consent = context.get("audio_consent")
        allowed, why = consent(media_id, "lipsync") if callable(consent) else (False, "no-request")
        if not allowed:
            try:
                from waerhouse import worker_log

                worker_log.log("lipsync-not-made", why)
            except Exception:
                pass
            return _audio_refused(audio_consent.refusal_text(why, "lipsync"), "needs-consent")
    settings = context.get("settings") or {}
    candidates = context.get("audio_candidates")
    chosen = next(((pid, prov) for pid, prov in (candidates("lipsync") if callable(candidates) else []) if prov is not None),
                  ("", None))
    provider = chosen[1]
    if provider is None:
        return _audio_refused("No provider can sync lips right now, so nothing was made. Tell the user that in one "
                              "short line.", "audio_unavailable")
    if chosen[0] == "local":
        from waerhouse.localgen.audio import lipsync_state

        state, said = lipsync_state(settings)
        if state != "ok":
            return _audio_refused(f"Not made: {said} Tell the user that in one short line.", "audio_unavailable",
                                  notice=said, label="Not available")
    from contextlib import nullcontext

    from waerhouse import gpu_marker
    from waerhouse.gpu_scheduler import _CHAIN, get_scheduler
    from waerhouse.safety import local_model

    marker = (
        gpu_marker.active(context.get("home"), room_id=context.get("room_id") or "",
                          agent=context.get("agent_name") or "", kind="audio")
        if context.get("home") else nullcontext()
    )
    turn = get_scheduler().chain(agent=context.get("agent_name") or "", label="media") if not _CHAIN.get() else nullcontext()
    operating = (
        local_model.Operating(
            str(context["operating_model"]), str(context.get("ollama_url") or "http://localhost:11434"),
            int(context.get("operating_num_ctx") or 0),
        )
        if context.get("operating_model") else None
    )
    op_token = local_model.bind_operating(operating)
    try:
        with turn, marker:
            _say(context, "Syncing the lips to the voice (this takes a few minutes)…")
            data, out_mime, _digest = generate_audio(
                provider, bytes(video), "", mime=str(mime), adult=bool(context.get("adult")),
                user_text=str(context.get("user_text") or ""), checker=context.get("checker"), profile=profile,
                settings=settings, ollama_url=context.get("ollama_url") or "", xai_key=context.get("xai_key") or "",
                lipsync={"driver": bytes(driver) if driver else b"", "start": start},
            )
    except SafetyRefusal as exc:
        from waerhouse.media_backends import media_outcome

        label, reason, for_model = media_outcome(exc)
        if "NoFace" in str(getattr(exc, "detail", "") or "") or "no face" in str(getattr(exc, "detail", "") or "").lower():
            return ToolResult(text=f"Failed: {NO_FACE_NOTICE} Nothing was made. Tell the user that in one short line.",
                              declined=True, status="failed", ran=False, notice=NO_FACE_NOTICE, notice_label="Failed")
        status = {"Blocked": "blocked", "Cancelled": "cancelled"}.get(label, "failed")
        return ToolResult(text=for_model, declined=label != "Cancelled", status=status, ran=label == "Cancelled",
                          notice=reason, notice_label=label)
    finally:
        local_model.reset_operating(op_token)
    save = context.get("save_media")
    new_id = save(data, out_mime) if save else ""
    from waerhouse.localgen.models import lipsync_preset

    meta = {"prompt": (voice_words or "lip sync")[:400], "kind": "video", "audio": True, "provider": chosen[0],
            "audio_model": str((lipsync_preset(settings) or {}).get("id") or ""), "audio_of": media_id, "lipsync": True}
    if voice_words:
        meta["voice"] = True
    said = (f"the voice line is made from {start:g} s and the mouth of the face now follows it" if voice_words else
            "the mouth of the face in the clip now follows the voice")
    return ToolResult(
        text=new_id or "made", ran=True, status="ok", meta=meta,
        for_model=(f"Done: {said}; the room shows the new clip. Tell the user in one short line (you can't see or hear "
                   "how well it matches, so don't claim it is perfect)."),
    )


def _lipsync_offer(context, media_id: str, lip_note: str) -> str:
    """After a voice is laid on a clip: the agent may offer lip sync (never run it unasked)."""
    if not media_id or lip_note or _lipsync_unavailable(context):
        return ""
    return (" The lip-sync model is available: if the clip shows a face, you may offer in the same short line to sync "
            "the lips to the voice. Don't run it until the user says yes.")


def _voice_then_lipsync(context, provider, chosen, media_id: str, words: str, voice_options: dict, profile,
                        settings) -> ToolResult:
    """add_voice(lip_sync=true): the voice is made on its own first (the clean line is what the lips follow), then the
    clip's mouth is synced to it and the voice laid over the clip's sound from its start second."""
    from waerhouse.safety.generate import generate_audio
    from waerhouse.safety.prompts import SafetyRefusal

    from contextlib import nullcontext

    from waerhouse import gpu_marker
    from waerhouse.gpu_scheduler import _CHAIN, get_scheduler
    from waerhouse.safety import local_model

    alone = dict(voice_options)
    alone["start"] = 0.0
    marker = (
        gpu_marker.active(context.get("home"), room_id=context.get("room_id") or "",
                          agent=context.get("agent_name") or "", kind="audio")
        if context.get("home") else nullcontext()
    )
    turn = get_scheduler().chain(agent=context.get("agent_name") or "", label="media") if not _CHAIN.get() else nullcontext()
    operating = (
        local_model.Operating(
            str(context["operating_model"]), str(context.get("ollama_url") or "http://localhost:11434"),
            int(context.get("operating_num_ctx") or 0),
        )
        if context.get("operating_model") else None
    )
    op_token = local_model.bind_operating(operating)
    try:
        with turn, marker:
            _say(context, "Speaking the line…")
            line, _mime, _digest = generate_audio(
                provider, b"", words, mime="", adult=bool(context.get("adult")),
                user_text=str(context.get("user_text") or ""), checker=context.get("checker"), profile=profile,
                settings=settings, ollama_url=context.get("ollama_url") or "", xai_key=context.get("xai_key") or "",
                voice=alone,
            )
    except SafetyRefusal as exc:
        from waerhouse.media_backends import media_outcome

        label, reason, for_model = media_outcome(exc)
        status = {"Blocked": "blocked", "Cancelled": "cancelled"}.get(label, "failed")
        return ToolResult(text=for_model, declined=label != "Cancelled", status=status, ran=label == "Cancelled",
                          notice=reason, notice_label=label)
    finally:
        local_model.reset_operating(op_token)
    return _lipsync_tool(context, {"media_id": media_id}, driver=bytes(line),
                         start=float(voice_options.get("start") or 0.0), consented=True, voice_words=words)


def _tool_add_audio(context, arguments) -> ToolResult:
    from waerhouse.features import video_to_audio_enabled

    if not video_to_audio_enabled():
        return _audio_refused("Video-to-audio is not available in this build.", "failed")
    return _audio_tool(context, arguments, "sfx")


def _tool_make_music(context, arguments) -> ToolResult:
    return _audio_tool(context, arguments, "music")


def _tool_add_voice(context, arguments) -> ToolResult:
    return _audio_tool(context, arguments, "voice")


def tool_watch_video(context, arguments):
    """watch_video: a timestamped description of a video in this chat (frames through a vision model, plus the spoken
    words when the listening model is downloaded). The clip passes the safety check before anything looks at it."""
    from waerhouse.media_policy import media_allowed
    from waerhouse.safety.prompts import SafetyRefusal

    if not media_allowed(context.get("profile")):
        return ToolResult(text="Not available.", declined=True, status="not_available", ran=False)
    watch = context.get("watch")
    if not callable(watch):
        return _audio_refused("Watching videos isn't available right now.", "not_available")
    args = arguments or {}
    media_id = str(args.get("media_id") or "").strip()
    resolve = context.get("resolve_media")
    if media_id and callable(resolve):
        try:
            media_id = str(resolve(media_id) or "")
        except Exception:
            media_id = ""
    if not media_id:
        latest = context.get("latest_video_id")
        media_id = str(latest() if callable(latest) else "") or ""
    load = context.get("load_media")
    video, mime = b"", ""
    if media_id and callable(load):
        try:
            video, mime = load(media_id)
        except Exception:
            video = b""
    if not video or not str(mime or "").startswith("video"):
        return _audio_refused("There is no video in this chat with that id. Say so in one short line; don't retry.",
                              "source_not_found")
    try:
        _say(context, "Watching the clip…")
        text = str(watch(media_id, video) or "").strip()
    except SafetyRefusal as exc:
        from waerhouse.media_backends import media_outcome

        label, reason, for_model = media_outcome(exc)
        status = {"Blocked": "blocked", "Cancelled": "cancelled"}.get(label, "failed")
        return ToolResult(text=for_model, declined=label != "Cancelled", status=status, ran=label == "Cancelled",
                          notice=reason, notice_label=label)
    except Exception as exc:
        return _audio_refused(f"Couldn't watch the clip ({type(exc).__name__}). Say so in one short line.", "failed")
    if not text:
        return _audio_refused("Couldn't make out the clip. Say so in one short line.", "failed")
    return ToolResult(text=text, ran=True, status="ok", for_model=text)


def tool_add_audio(context, arguments):
    """add_audio, run with the calling agent's own audio model setting."""
    from waerhouse.localgen.gen_settings import bind_gen

    with bind_gen(context.get("gen")):
        return _tool_add_audio(context, arguments)


def tool_add_voice(context, arguments):
    """add_voice, run with the calling agent's own voice model setting."""
    from waerhouse.localgen.gen_settings import bind_gen

    with bind_gen(context.get("gen")):
        return _tool_add_voice(context, arguments)


def tool_lip_sync(context, arguments):
    """lip_sync, run with the calling agent's own lip-sync model setting."""
    from waerhouse.localgen.gen_settings import bind_gen

    with bind_gen(context.get("gen")):
        return _lipsync_tool(context, arguments)


def tool_make_music(context, arguments):
    """make_music, run with the calling agent's own music model setting."""
    from waerhouse.localgen.gen_settings import bind_gen

    with bind_gen(context.get("gen")):
        return _tool_make_music(context, arguments)
