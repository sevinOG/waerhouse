"""Mocked web_search and web_fetch. No live network in this file."""

from __future__ import annotations

import pytest

from waerhouse.tools.builtin import (
    BROWSER_UA,
    WEB_UA,
    clear_web_caches,
    html_to_text,
    tool_web_fetch,
    tool_web_search,
)


@pytest.fixture(autouse=True)
def _clear_web_caches():
    clear_web_caches()
    yield
    clear_web_caches()


class Resp:
    def __init__(self, status=200, text="", payload=None, headers=None, url=""):
        self.status_code = status
        self.text = text
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.url = url

    def json(self):
        return self._payload


class Session:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get(self, url, headers=None, timeout=None, **kwargs):
        self.calls.append({"url": url, "headers": dict(headers or {}), "timeout": timeout})
        return self.handler(url, headers or {})


DDG_HTML = """
<div class="result results_links results_links_deep web-result ">
  <h2 class="result__title">
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FGiant-impact_hypothesis&amp;rut=abc">Giant-impact hypothesis - Wikipedia</a>
  </h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FGiant-impact_hypothesis&amp;rut=abc">The giant-impact hypothesis, sometimes called the Theia Impact, is a theory of Moon formation.</a>
</div>
<div class="result results_links results_links_deep web-result ">
  <h2 class="result__title">
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fscience.nasa.gov%2Fmoon%2Fformation%2F&amp;rut=def">Moon Formation - NASA Science</a>
  </h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fscience.nasa.gov%2Fmoon%2Fformation%2F&amp;rut=def">Earth's Moon is thought to have formed in a tremendous collision.</a>
</div>
"""

DDG_LITE = """
<table>
  <tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FGiant-impact_hypothesis" class='result-link'>Giant-impact hypothesis - Wikipedia</a></td></tr>
  <tr><td class='result-snippet'>The giant-impact hypothesis explains how the Moon formed.</td></tr>
</table>
"""

BOT_CHECK = """
<html><body>Unfortunately, bots use DuckDuckGo too.
Please complete the following challenge to confirm this search was made by a human.
Select all squares containing a duck:</body></html>
"""

IA_EMPTY = {"Heading": "", "AbstractText": "", "RelatedTopics": [], "Results": []}
IA_ARCHITECTURE = {
    "Heading": "Sustainable architecture",
    "AbstractText": "Sustainable architecture is a branch of architecture that focuses on the design of buildings.",
    "AbstractURL": "https://en.wikipedia.org/wiki/Sustainable_architecture",
    "RelatedTopics": [{"Text": "Green building is related."}],
    "Results": [],
}


def _search_ctx(session, **extra):
    ctx = {"allow_search": True, "session": session}
    ctx.update(extra)
    return ctx


def _fetch_ctx(session, **extra):
    ctx = {"allow_fetch": True, "session": session}
    ctx.update(extra)
    return ctx


def test_search_uses_html_results_when_instant_answer_is_empty():
    def handler(url, headers):
        if "html.duckduckgo.com/html" in url:
            return Resp(200, DDG_HTML)
        if "api.duckduckgo.com" in url:
            return Resp(200, payload=IA_EMPTY)
        raise AssertionError(f"unexpected url {url}")

    session = Session(handler)
    result = tool_web_search(_search_ctx(session), {"query": "moon formation giant impact"})
    assert result.ran and result.status != "error"
    assert "No results." not in result.text
    assert "Giant-impact hypothesis - Wikipedia" in result.text
    assert "https://en.wikipedia.org/wiki/Giant-impact_hypothesis" in result.text
    assert "Theia Impact" in result.text
    assert "Moon Formation - NASA Science" in result.text
    assert "api.duckduckgo.com" not in [row["url"] for row in session.calls]


def test_search_falls_back_to_lite_after_html_bot_check():
    def handler(url, headers):
        if "html.duckduckgo.com/html" in url:
            return Resp(202, BOT_CHECK)
        if "lite.duckduckgo.com/lite" in url:
            return Resp(200, DDG_LITE)
        raise AssertionError(f"unexpected url {url}")

    result = tool_web_search(_search_ctx(Session(handler)), {"query": "AI trends 2024"})
    assert "Giant-impact hypothesis - Wikipedia" in result.text
    assert "https://en.wikipedia.org/wiki/Giant-impact_hypothesis" in result.text
    assert "bot check" not in result.text.lower()


def test_search_reports_bot_check_instead_of_no_results():
    def handler(url, headers):
        if "duckduckgo.com" in url:
            return Resp(202, BOT_CHECK)
        raise AssertionError(url)

    result = tool_web_search(_search_ctx(Session(handler)), {"query": "2024 trends"})
    assert result.status == "error"
    assert "No results." not in result.text
    assert "Search failed" in result.text
    assert "bot check" in result.text.lower()
    assert "202" in result.text


def test_search_reports_http_error_instead_of_no_results():
    def handler(url, headers):
        return Resp(500, "internal error")

    result = tool_web_search(_search_ctx(Session(handler)), {"query": "AI trends 2024"})
    assert result.status == "error"
    assert "No results." not in result.text
    assert "Search failed" in result.text
    assert "500" in result.text


def test_search_falls_back_to_instant_answer_when_pages_are_empty():
    def handler(url, headers):
        if "api.duckduckgo.com" in url:
            return Resp(200, payload=IA_ARCHITECTURE)
        return Resp(200, "<html><body>no hits</body></html>")

    result = tool_web_search(_search_ctx(Session(handler)), {"query": "Sustainable architecture"})
    assert "Sustainable architecture" in result.text
    assert "design of buildings" in result.text
    assert "https://en.wikipedia.org/wiki/Sustainable_architecture" in result.text


def test_search_sends_descriptive_user_agent():
    seen = []

    def handler(url, headers):
        seen.append(headers.get("User-Agent"))
        if "html.duckduckgo.com" in url:
            return Resp(200, DDG_HTML)
        return Resp(200, payload=IA_EMPTY)

    tool_web_search(_search_ctx(Session(handler)), {"query": "moon"})
    assert seen
    assert all(ua == WEB_UA for ua in seen)
    assert "Chrome/" not in WEB_UA


def test_search_skips_ad_results_and_private_urls():
    html = """
    <div class="result result--ad results_links_ads">
      <a class="result__a" href="https://ads.example/click">Buy this</a>
    </div>
    <div class="result results_links web-result">
      <a class="result__a" href="https://127.0.0.1/secret">Local</a>
    </div>
    <div class="result results_links web-result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fok">Ok page</a>
    </div>
    """

    def handler(url, headers):
        if "html.duckduckgo.com" in url:
            return Resp(200, html)
        raise AssertionError(url)

    result = tool_web_search(_search_ctx(Session(handler)), {"query": "ads"})
    assert "Ok page" in result.text
    assert "https://example.com/ok" in result.text
    assert "Buy this" not in result.text
    assert "127.0.0.1" not in result.text


def test_html_to_text_prefers_article_over_signup_chrome():
    doc = """
    <html><body>
      <header>Space</header>
      <form>Join our community JOIN NOW Get Space+ Access Quick Sign Up</form>
      <nav>Main menu</nav>
      <article>
        <h1>How Was the Moon Formed?</h1>
        <div id="article-body" class="article-body">
          <p>The prevailing theory is the giant impact hypothesis. A Mars-sized object named Theia smashed into early Earth.</p>
        </div>
      </article>
      <footer>Subscribe to our newsletter</footer>
    </body></html>
    """
    text = html_to_text(doc)
    assert "Theia" in text
    assert "giant impact hypothesis" in text
    assert "Join our community" not in text
    assert "Sign Up" not in text
    assert "Subscribe to our newsletter" not in text


def test_fetch_returns_article_text_not_signup_boilerplate():
    page = """
    <html><body>
      <form>Join our community JOIN NOW enter your email Sign Up</form>
      <article>
        <div id="article-body">
          <p>The prevailing theory supported by the scientific community, the giant impact hypothesis, involves Theia.</p>
        </div>
      </article>
    </body></html>
    """

    def handler(url, headers):
        return Resp(200, page, headers={"Content-Type": "text/html"}, url=url)

    result = tool_web_fetch(_fetch_ctx(Session(handler)), {"url": "https://www.space.com/19275-moon-formation.html"})
    assert result.ran
    assert "Theia" in result.text
    assert "giant impact hypothesis" in result.text
    assert "Join our community" not in result.text


def test_fetch_reports_404_instead_of_error_page_body():
    def handler(url, headers):
        return Resp(404, "<html><body>pretty 404 page</body></html>", url=url)

    result = tool_web_fetch(_fetch_ctx(Session(handler)), {"url": "https://www.nasa.gov/specials/missing-artemis/"})
    assert not result.ran
    assert result.status == "error"
    assert "404" in result.text
    assert "page not found" in result.text.lower()
    assert "pretty 404 page" not in result.text


def test_fetch_retries_once_on_429_then_reports_rate_limit(monkeypatch):
    sleeps = []
    monkeypatch.setattr("waerhouse.tools.builtin._sleep", lambda seconds: sleeps.append(seconds))
    hits = {"n": 0}

    def handler(url, headers):
        hits["n"] += 1
        return Resp(429, "slow down", headers={"Retry-After": "2"}, url=url)

    result = tool_web_fetch(_fetch_ctx(Session(handler)), {"url": "https://en.wikipedia.org/wiki/Moon"})
    assert hits["n"] == 2
    assert sleeps == [2.0]
    assert result.status == "error"
    assert "429" in result.text
    assert "rate-limited" in result.text.lower()


def test_fetch_sends_descriptive_user_agent():
    seen = []

    def handler(url, headers):
        seen.append(headers.get("User-Agent"))
        return Resp(200, "<html><body>Hello from the page about Theia and the Moon formation in detail here.</body></html>", url=url)

    tool_web_fetch(_fetch_ctx(Session(handler)), {"url": "https://en.wikipedia.org/wiki/Moon"})
    assert seen == [WEB_UA]


def test_fetch_retries_forbidden_with_browser_ua():
    seen = []

    def handler(url, headers):
        ua = headers.get("User-Agent")
        seen.append(ua)
        if ua == WEB_UA:
            return Resp(403, "nope", url=url)
        return Resp(
            200,
            "<html><body>Allowed body about the Moon formation and Theia collision in enough detail.</body></html>",
            url=url,
        )

    result = tool_web_fetch(_fetch_ctx(Session(handler)), {"url": "https://example.com/article"})
    assert seen[0] == WEB_UA
    assert BROWSER_UA in seen
    assert result.ran
    assert "Theia" in result.text


def test_fetch_still_blocks_localhost_and_private_hosts():
    session = Session(lambda url, headers: Resp(200, "secret", url=url))
    for url in (
        "http://127.0.0.1/secret",
        "http://localhost/secret",
        "http://[::1]/secret",
        "http://192.168.1.10/secret",
        "http://10.0.0.5/secret",
        "http://169.254.169.254/latest",
        "http://printer.local/status",
    ):
        result = tool_web_fetch(_fetch_ctx(session), {"url": url})
        assert result.declined and result.status == "not_allowed"
        assert "not allowed" in result.text.lower()
    assert session.calls == []


def test_fetch_blocks_redirect_to_a_private_host():
    def handler(url, headers):
        return Resp(200, "secret", url="http://127.0.0.1/internal")

    result = tool_web_fetch(_fetch_ctx(Session(handler)), {"url": "https://example.com/redirect"})
    assert result.declined and result.status == "not_allowed"
    assert "not allowed" in result.text.lower()
    assert "secret" not in result.text


def test_search_off_and_empty_query_still_refuse():
    session = Session(lambda url, headers: Resp(200, DDG_HTML))
    off = tool_web_search({"allow_search": False, "session": session}, {"query": "moon"})
    assert off.declined and session.calls == []
    empty = tool_web_search(_search_ctx(session), {"query": "  "})
    assert empty.declined and "Empty query" in empty.text
