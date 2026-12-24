"""How every cloud provider's failed request is classified, shown and logged. All mocked: no network, no real keys.

Official behavior (checked against each provider's API docs):
  xAI        wrong key -> HTTP 400 "Incorrect API key provided"; no key -> 401; no permission -> 403
  OpenAI     401 invalid_api_key; 429 insufficient_quota is out of credit (not a rate limit); GET /models -> data[]
  Groq       401 invalid_api_key, {"error": {"message", "type"}}; GET /models -> data[]
  Meta       401 authentication_error / invalid_api_key (OpenAI shape); GET /models -> data[]
  OpenRouter 401 / 402 (credits) / 403 / 429 {"error": {"code", "message"}}; GET /models is public (needs /key)
  Anthropic  401 authentication_error, 403 permission_error, 402 billing_error  (not a Waerhouse provider)
  Google     400 API_KEY_INVALID or 403 PERMISSION_DENIED, models[] list         (not a Waerhouse provider)
"""

from __future__ import annotations

import json
import logging

import pytest

from waerhouse import worker_log
from waerhouse.providers import cloud_slots
from waerhouse.providers.base import (
    ProviderError,
    build_provider,
    classify_http,
    describe_exception,
    error_info,
    raise_for_status,
)
from waerhouse.providers.xai import XaiProvider
from waerhouse.rooms import short_reason

KEY = "sk-PROVIDER-ERRORS-SECRET-0123456789"


class Resp:
    def __init__(self, status=200, payload=None, text=None):
        self.status_code = status
        self._payload = payload
        self.text = text if text is not None else (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class Session:
    """Answers GET/POST from a queue of Resp (or exceptions); remembers every URL and the Authorization header."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def _next(self, url, headers):
        self.calls.append((url, dict(headers or {})))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def get(self, url, headers=None, timeout=None, **_kw):
        return self._next(url, headers)

    def post(self, url, headers=None, timeout=None, json=None, **_kw):
        return self._next(url, headers)


def _err(status, payload):
    return Resp(status, payload)


# (provider kind, status, body, expected kind) per documented failure
CASES = [
    ("xai", 400, {"code": "Client specified an invalid argument", "error": "Incorrect API key provided: sk-abc***. You can obtain an API key from https://console.x.ai"}, "key"),
    ("xai", 401, {"code": "Client specified an invalid argument", "error": "No credentials were supplied"}, "key"),
    ("xai", 403, {"code": "The caller does not have permission", "error": "forbidden"}, "key"),
    ("xai", 429, {"code": "Too many requests", "error": "slow down"}, "rate"),
    ("xai", 400, {"error": "Prompt too long"}, "other"),
    ("openai", 401, {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error", "code": "invalid_api_key"}}, "key"),
    ("openai", 429, {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota", "code": "insufficient_quota"}}, "quota"),
    ("openai", 429, {"error": {"message": "Rate limit reached", "type": "requests", "code": "rate_limit_exceeded"}}, "rate"),
    ("groq", 401, {"error": {"message": "Invalid API Key", "type": "invalid_request_error", "code": "invalid_api_key"}}, "key"),
    ("groq", 429, {"error": {"message": "Rate limit reached", "type": "tokens", "code": "rate_limit_exceeded"}}, "rate"),
    ("meta", 401, {"error": {"message": "Invalid API key", "type": "authentication_error", "code": "invalid_api_key"}}, "key"),
    ("meta", 503, {}, "server"),
    ("openrouter", 401, {"error": {"code": 401, "message": "No auth credentials found"}}, "key"),
    ("openrouter", 402, {"error": {"code": 402, "message": "Insufficient credits"}}, "quota"),
    ("openrouter", 403, {"error": {"code": 403, "message": "Your chosen model requires moderation"}}, "key"),
    ("openrouter", 429, {"error": {"code": 429, "message": "Rate limited"}}, "rate"),
    ("anthropic", 401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}, "key"),
    ("anthropic", 403, {"type": "error", "error": {"type": "permission_error", "message": "not allowed"}}, "key"),
    ("anthropic", 402, {"type": "error", "error": {"type": "billing_error", "message": "billing issue"}}, "quota"),
    ("google", 400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT", "details": [{"@type": "x", "reason": "API_KEY_INVALID"}]}}, "key"),
    ("google", 403, {"error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}}, "key"),
    ("google", 429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}, "rate"),
    ("google", 400, {"error": {"code": 400, "message": "Unable to process input", "status": "INVALID_ARGUMENT"}}, "other"),
]


@pytest.mark.parametrize("provider,status,body,expected", CASES)
def test_classifier_knows_each_providers_failure_shape(provider, status, body, expected):
    response = Resp(status, body)
    assert classify_http(status, error_info(response)) == expected
    with pytest.raises(ProviderError) as caught:
        raise_for_status(response)
    assert caught.value.kind == expected
    assert caught.value.status == status


def test_a_message_that_could_hold_a_key_is_never_shown():
    info = error_info(Resp(401, {"error": {"message": f"bad key {KEY} sent as Bearer {KEY}"}}))
    assert info["message"] == ""
    # ...but xAI's real wrong-key text (it quotes a masked key) still classifies as a key problem
    xai = Resp(400, {"error": "Incorrect API key provided: xai-1a***Bc. You can obtain an API key from https://console.x.ai"})
    assert error_info(xai)["message"] == "" and classify_http(400, error_info(xai)) == "key"


def test_an_error_inside_a_200_body_is_an_error():
    # OpenRouter (and some gateways) answer 200 with {"error": {...}} when the upstream failed
    with pytest.raises(ProviderError):
        raise_for_status(Resp(200, {"error": {"code": 402, "message": "Insufficient credits"}}))


@pytest.mark.parametrize("kind", ["xai", "openai", "groq", "meta", "openrouter"])
def test_list_models_raises_the_real_reason_never_a_made_up_list(kind):
    provider = build_provider({"kind": kind}, KEY, Session(_err(400 if kind == "xai" else 401, {"error": "Incorrect API key provided"})))
    with pytest.raises(ProviderError) as caught:
        provider.list_models()
    assert caught.value.kind == "key"
    assert KEY not in str(caught.value)


@pytest.mark.parametrize("kind", ["xai", "openai", "groq", "meta", "openrouter"])
def test_test_button_says_connected_only_for_a_good_key(kind):
    bad = build_provider({"kind": kind}, KEY, Session(_err(400 if kind == "xai" else 401, {"error": "Incorrect API key provided"})))
    ok, detail = bad.test_connection()
    assert ok is False
    assert "key was refused" in detail and KEY not in detail
    good = build_provider({"kind": kind}, KEY, Session(Resp(200, {"data": [{"id": "m1"}, {"id": "m2"}]})))
    ok, detail = good.test_connection()
    assert ok is True and "2 models" in detail


def test_the_test_button_without_a_key_still_says_not_set():
    assert build_provider({"kind": "groq"}, "", Session(Resp(200, {}))).test_connection() == (False, "not set")


def test_openrouter_test_also_asks_key_because_its_model_list_is_public():
    session = Session(_err(401, {"error": {"code": 401, "message": "No auth credentials found"}}), Resp(200, {"data": [{"id": "a"}]}))
    ok, detail = build_provider({"kind": "openrouter"}, KEY, session).test_connection()
    assert ok is False and "key was refused" in detail
    assert session.calls[0][0].endswith("/key")  # the key check ran first and stopped it
    good = Session(Resp(200, {"data": {"label": "k"}}), Resp(200, {"data": [{"id": "a"}]}))
    assert build_provider({"kind": "openrouter"}, KEY, good).test_connection()[0] is True
    assert [url.rsplit("/", 1)[-1] for url, _h in good.calls] == ["key", "models"]


def test_model_list_shapes_xai_data_and_the_models_array():
    both = [Resp(200, {"data": [{"id": "grok-4"}, {"id": "grok-3"}]}), Resp(200, {"models": [{"id": "g-2.5"}, {"id": "g-2.0"}]})]
    assert XaiProvider(Session(both[0]), api_key=KEY).list_models() == ["grok-4", "grok-3"]
    assert XaiProvider(Session(both[1]), api_key=KEY).list_models() == ["g-2.5", "g-2.0"]


def test_only_xai_falls_back_to_a_default_model_when_there_is_no_key_or_an_empty_list():
    assert XaiProvider(Session(Resp(200, {})), api_key="").list_models() == ["grok-4"]
    assert build_provider({"kind": "groq"}, "", Session(Resp(200, {}))).list_models() == []
    assert build_provider({"kind": "openai"}, KEY, Session(Resp(200, {"data": []}))).list_models() == []


@pytest.mark.parametrize("exc,words", [
    (ConnectionError("Max retries exceeded"), "network error"),
    (TimeoutError("read timed out"), "in time"),
    (type("SSLError", (Exception,), {})("CERTIFICATE_VERIFY_FAILED"), "TLS"),
])
def test_network_failures_are_named_in_plain_words(exc, words):
    provider = build_provider({"kind": "groq"}, KEY, Session(exc))
    ok, detail = provider.test_connection()
    assert ok is False and words in detail
    assert words in describe_exception(exc)


@pytest.mark.parametrize("exc,expected", [
    (ProviderError("HTTP 400: x", status=400, kind="key"), "the provider rejected the API key"),
    (ProviderError("HTTP 401: x", status=401, kind="key"), "the provider rejected the API key"),
    (ProviderError("HTTP 401: x", status=401), "the provider rejected the API key"),
    (ProviderError("HTTP 429: x", status=429, kind="quota"), "the provider account is out of credit or over its limit"),
    (ConnectionError("boom"), "can't reach the model provider"),
    (type("SSLError", (Exception,), {})("x"), "can't reach the model provider (TLS or certificate error)"),
])
def test_short_reason_maps_the_failures_a_chat_reply_can_hit(exc, expected):
    assert short_reason(exc) == expected


def test_short_reason_for_a_rate_limit_is_not_a_key_problem():
    assert "key" not in short_reason(ProviderError("HTTP 429: x", status=429, kind="rate"))


# --- the cloud slots (Settings model refresh) ---------------------------------------------------------------------

@pytest.mark.parametrize("slot,status", [("xai", 400), ("xai", 401), ("meta", 401), ("groq", 401), ("openrouter", 401), ("openrouter", 403)])
def test_slot_refresh_reports_a_refused_key_for_the_statuses_each_provider_uses(slot, status):
    session = Session(_err(status, {"error": {"message": "Incorrect API key provided", "code": "invalid_api_key"}}))
    result = cloud_slots.models_for_key(slot, KEY, session)
    assert result["models"] == [] and "key was refused" in result["error"] and KEY not in result["error"]


def test_slot_refresh_names_quota_rate_server_and_network():
    cases = [(_err(402, {"error": {"message": "Insufficient credits"}}), "out of credit"),
             (_err(429, {"error": {"message": "slow"}}), "rate limiting"),
             (_err(500, {}), "had an error"),
             (ConnectionError("down"), "network error")]
    for answer, words in cases:
        result = cloud_slots.models_for_key("groq", KEY, Session(answer))
        assert words in result["error"], (words, result)


def test_slot_refresh_reads_the_openai_shape():
    result = cloud_slots.models_for_key("groq", KEY, Session(Resp(200, {"data": [{"id": "llama-3.3-70b"}, {"id": "whisper-large-v3"}]})))
    assert result["models"] == ["llama-3.3-70b"] and result["error"] == ""


# --- the real reason is logged, with no secret --------------------------------------------------------------------

@pytest.fixture
def worker_lines(monkeypatch):
    lines: list[str] = []

    class Grab(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler = Grab()
    monkeypatch.setattr(worker_log, "_READY", True)  # no file handler in a test
    monkeypatch.setattr(worker_log._LOG, "handlers", [handler])
    monkeypatch.setattr(worker_log._LOG, "level", logging.INFO)
    return lines


def test_a_failed_test_is_logged_with_status_and_reason_but_no_key(worker_lines):
    from waerhouse.secrets import Secrets

    Secrets().set_key("groq", KEY)  # registers the key as a live secret, as the app does when it loads one
    provider = build_provider({"kind": "groq"}, KEY, Session(_err(401, {"error": {"message": f"bad {KEY}"}})))
    assert provider.test_connection()[0] is False
    text = "\n".join(worker_lines)
    assert "provider-error" in text and "status=401" in text and "kind=key" in text
    assert KEY not in text and "Bearer" not in text


def test_a_refused_slot_refresh_is_logged_without_the_key(worker_lines):
    cloud_slots.models_for_key("openrouter", KEY, Session(_err(401, {"error": {"message": "No auth credentials found"}})))
    text = "\n".join(worker_lines)
    assert "model-list" in text and "key was refused" in text and KEY not in text
