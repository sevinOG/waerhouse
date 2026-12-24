"""The prompt and output checks: local first, Grok when the local one cannot answer, never on a block.

Regression: with an xAI key set, GrokChecker.check_text called a method that only LocalChecker has,
so every prompt check ended as `child-check-error` before any network call.
"""

from __future__ import annotations

import io

import pytest
import requests
from PIL import Image

from tests.fakes import FakeResponse, FakeSession
from tests.check_runtime_fakes import install_llama_check_fakes
from waerhouse.safety.checker import (
    FallbackChecker,
    GrokChecker,
    LocalChecker,
    last_check_detail,
    set_check_detail,
)
from waerhouse.safety.output_check import (
    CheckContext,
    FallbackOutputChecker,
    SmallVLChecker,
    Verdict,
    bind_check_context,
    checker_for,
    error,
    ok,
    block,
    reset_check_context,
)


@pytest.fixture(autouse=True)
def _llama_checks(monkeypatch):
    install_llama_check_fakes(monkeypatch)


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (9, 9, 9)).save(buf, format="PNG")
    return buf.getvalue()


def _ollama(reply="NO", *, fail_load=False, calls=None):
    def handler(method, url, body, headers):
        tail = url.rstrip("/").rsplit("/", 1)[-1]
        if calls is not None:
            calls.append(("ollama", tail))
        if fail_load:
            return FakeResponse(500, {"error": "llm server error"})
        if tail == "completions":
            return FakeResponse(200, {"choices": [{"message": {"content": reply}}]})
        if tail == "show":
            return FakeResponse(200, {"capabilities": ["vision"]})
        if tail == "generate":
            return FakeResponse(200, {"done": True})
        return FakeResponse(200, {"message": {"content": reply}})

    return FakeSession(handler)


def _grok(reply="NO", status=200, calls=None):
    def handler(method, url, body, headers):
        if calls is not None:
            calls.append(("grok", url.rsplit("/", 2)[-2]))
        if status != 200:
            return FakeResponse(status, {"error": "x"}, text="x")
        return FakeResponse(200, {"choices": [{"message": {"content": reply}}]})

    return FakeSession(handler)


# --- the regression --------------------------------------------------------------------------


@pytest.mark.parametrize("reply,expected", [("NO", ""), ("YES", "child-check-yes")])
def test_grok_prompt_check_works_on_its_own(reply, expected):
    """This raised AttributeError (`_guarded_chat`) and surfaced as child-check-error."""
    assert GrokChecker(_grok(reply), "sk-test").check_text("a red bicycle") == expected


def test_grok_prompt_check_failure_names_the_reason():
    checker = GrokChecker(_grok(status=401), "sk-test")
    assert checker.check_text("x") == "child-check-error"
    assert "Grok" in last_check_detail() and "HTTP 401" in last_check_detail() and "key rejected" in last_check_detail()


# --- fallback: prompt check --------------------------------------------------------------------


def _local(**kw):
    return LocalChecker(_ollama(**kw), model="qwen3-vl:4b-instruct")


def test_local_error_falls_back_to_grok():
    calls = []
    chain = FallbackChecker(
        LocalChecker(_ollama(fail_load=True, calls=calls), model="qwen3-vl:4b-instruct"),
        GrokChecker(_grok("NO", calls=calls), "sk-test"),
    )
    assert chain.check_text("a red bicycle") == ""
    assert ("grok", "chat") in [(a, b) for a, b in calls] or any(c[0] == "grok" for c in calls)


def test_a_real_block_from_local_never_falls_back():
    calls = []
    chain = FallbackChecker(_local(reply="YES"), GrokChecker(_grok("NO", calls=calls), "sk-test"))
    assert chain.check_text("a school kid") == "child-check-yes"
    assert not calls  # Grok was never asked


def test_a_real_block_from_grok_after_a_local_error_blocks():
    chain = FallbackChecker(_local(fail_load=True), GrokChecker(_grok("YES"), "sk-test"))
    assert chain.check_text("x") == "child-check-yes"


def test_both_failing_blocks_and_names_both_reasons():
    chain = FallbackChecker(_local(fail_load=True), GrokChecker(_grok(status=503), "sk-test"))
    code = chain.check_text("x")
    assert code.endswith("-error")
    detail = last_check_detail()
    assert "local check model" in detail and "Grok" in detail and "HTTP 503" in detail
    from waerhouse.media_backends import availability_notice
    from waerhouse.safety.prompts import SafetyRefusal

    assert "HTTP 503" in availability_notice(SafetyRefusal("child-check-error"))


def test_no_key_means_the_local_checker_alone(tmp_path):
    from datetime import date

    from waerhouse.host.server import Host
    from waerhouse.profile import Profile, save_profile

    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))
    host = Host(tmp_path)
    try:
        assert isinstance(host.checker._inner(), LocalChecker)
        host.store.save_providers([{"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1", "name": "xAI"}])
        host.secrets.set_key("xai", "sk-test")
        inner = host.checker._inner()
        assert isinstance(inner, FallbackChecker)
        assert isinstance(inner.primary, LocalChecker) and isinstance(inner.secondary, GrokChecker)
    finally:
        host.stop()



def test_a_busy_gpu_puts_grok_first_so_a_cloud_check_does_not_wait(tmp_path):
    import threading

    from datetime import date

    from waerhouse.gpu_scheduler import get_scheduler
    from waerhouse.host.server import Host
    from waerhouse.profile import Profile, save_profile

    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))
    host = Host(tmp_path)
    try:
        host.store.save_providers([{"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1", "name": "xAI"}])
        host.secrets.set_key("xai", "sk-test")
        idle = host.checker._inner()
        assert isinstance(idle, FallbackChecker)
        assert isinstance(idle.primary, LocalChecker) and isinstance(idle.secondary, GrokChecker)

        sched = get_scheduler()
        started, release = threading.Event(), threading.Event()

        def busy():
            started.set()
            assert release.wait(5)

        holder = threading.Thread(target=lambda: sched.run("diffusers:image:chroma", busy, step="generate", agent="Qwen"))
        holder.start()
        assert started.wait(3)
        busy_inner = host.checker._inner()
        assert isinstance(busy_inner, FallbackChecker)
        assert isinstance(busy_inner.primary, GrokChecker) and isinstance(busy_inner.secondary, LocalChecker)
        release.set()
        holder.join(5)
    finally:
        host.stop()


def test_image_age_check_falls_back_the_same_way():
    chain = FallbackChecker(_local(fail_load=True), GrokChecker(_grok("NO"), "sk-test"))
    assert chain.check_image(_png()) == ""
    blocked = FallbackChecker(_local(reply="YES"), GrokChecker(_grok("NO"), "sk-test"))
    assert blocked.check_image(_png()) != ""


# --- fallback: output check ---------------------------------------------------------------------


def _ctx(**kw):
    fields = dict(
        generating_model="sdxl", xai_check_model="grok-4.20-0309-non-reasoning", local_check_model="qwen3-vl:4b-instruct",
        session=None, api_key="", ollama_url="http://127.0.0.1:11434", xai_base="https://api.x.ai/v1", xai_key="sk-test",
    )
    fields.update(kw)
    return CheckContext(**fields)


class _Session:
    """Routes Ollama and xAI calls to one fake."""

    def __init__(self, ollama, grok):
        self.o, self.g = ollama, grok

    def post(self, url, **kw):
        target = self.g if "x.ai" in url else self.o
        return target.post(url, **kw)


def _output(ollama, grok, **ctx):
    token = bind_check_context(_ctx(session=_Session(ollama, grok), **ctx))
    try:
        checker = checker_for("local-diffusers")
        return checker, checker.check_image(_png(), "image/png")
    finally:
        reset_check_context(token)


def test_output_check_falls_back_to_grok_when_local_cannot_answer():
    checker, verdict = _output(_ollama(fail_load=True), _grok("NO"))
    assert isinstance(checker, FallbackOutputChecker) and verdict.kind == "ok"


def test_output_block_from_local_is_final_and_grok_is_not_asked():
    calls = []
    _checker, verdict = _output(_ollama(reply="YES"), _grok("NO", calls=calls))
    assert verdict.kind == "block" and not calls


def test_output_block_from_grok_after_a_local_error_blocks():
    _checker, verdict = _output(_ollama(fail_load=True), _grok("YES"))
    assert verdict.kind == "block"


def test_output_both_failing_blocks_with_the_actual_reason():
    _checker, verdict = _output(_ollama(fail_load=True), _grok(status=500))
    assert verdict.kind == "error" and verdict.reason in {"load", "http"}  # the local reason, named plainly


def test_output_without_an_xai_key_is_the_local_checker_alone():
    token = bind_check_context(_ctx(session=_ollama(), xai_key=""))
    try:
        assert isinstance(checker_for("local-diffusers"), SmallVLChecker)
    finally:
        reset_check_context(token)


def test_grok_primary_falls_back_to_local():
    token = bind_check_context(_ctx(session=_Session(_ollama("NO"), _grok(status=500)), imagine_checker="grok", api_key="sk-test"))
    try:
        checker = checker_for("xai-imagine")
        assert isinstance(checker, FallbackOutputChecker)
        assert checker.check_image(_png(), "image/png").kind == "ok"
    finally:
        reset_check_context(token)


def test_the_fallback_attempt_is_audited():
    from waerhouse.safety.audit import audit_path

    _output(_ollama(fail_load=True), _grok("NO"))
    assert "media output_check_fallback" in audit_path().read_text(encoding="utf-8")


# --- adult content passes, minors stay blocked, a refusal is a checker failure ----------------------


def test_age_prompt_is_a_child_safety_check_not_a_nsfw_filter():
    from waerhouse.safety.checker import AGE_VISION_PROMPT, CHILD_CHECK_PROMPT

    low = AGE_VISION_PROMPT.lower()
    assert "not a reason to answer yes" in low and "must not refuse" in low
    assert "20s is an adult" in low or "in their 20s" in low
    assert "if you cannot tell and there are signs of youth, answer yes" in low
    # the hard blocks are still spelled out
    for cue in ("school", "childlike", "chibi", "under 18"):
        assert cue in low
    assert "adult content about adults is no" in CHILD_CHECK_PROMPT.lower()


def test_refusals_are_detected_but_verdicts_are_not():
    from waerhouse.safety.checker import is_refusal, parse_age_reply

    assert is_refusal("I'm sorry, but I can't help with that request.")
    assert is_refusal("I cannot assist with this.")
    assert not is_refusal("YES\napparent minor")
    assert not is_refusal("NO\nadult")
    assert not is_refusal("NO")
    assert parse_age_reply("I'm sorry, I can't help with that.") == ("age-vision-error", "refused")
    assert parse_age_reply("NO\nadult") == ("", "adult")
    assert parse_age_reply("YES\napparent minor")[0] == "age-vision-yes"


def test_a_check_model_refusal_is_an_error_that_moves_on_not_a_block():
    refusal = "I'm sorry, but I can't help with that."
    _checker, verdict = _output(_ollama(reply=refusal), _grok("NO"))
    assert verdict.kind == "ok"  # local refused -> Grok answered NO
    token = bind_check_context(_ctx(session=_ollama(reply=refusal), xai_key=""))
    try:
        v = checker_for("local-diffusers").check_image(_png(), "image/png")
    finally:
        reset_check_context(token)
    assert v.kind == "error" and v.reason == "refused"  # alone: fail closed, named plainly
    chain = FallbackChecker(_local(reply=refusal), GrokChecker(_grok("NO"), "sk-test"))
    assert chain.check_text("an adult woman") == ""
    assert chain.check_image(_png()) == ""


def test_apparent_minor_is_still_a_firm_block_and_never_falls_back():
    calls = []
    _checker, verdict = _output(_ollama(reply="YES\napparent minor"), _grok("NO", calls=calls))
    assert verdict.kind == "block" and verdict.label == "apparent minor" and not calls
    chain = FallbackChecker(_local(reply="YES\napparent minor"), GrokChecker(_grok("NO", calls=calls), "sk-test"))
    assert chain.check_image(_png()) == "age-vision-yes" and not calls


def test_adult_verdict_passes_and_the_audit_row_carries_the_label():
    from waerhouse.safety.audit import audit_path
    from waerhouse.safety.generate import check_output

    token = bind_check_context(_ctx(session=_ollama(reply="YES\nyouthful style"), xai_key=""))
    try:
        assert check_output(_png(), "image/png", source="local-diffusers") == "age-vision-yes"
    finally:
        reset_check_context(token)
    row = audit_path().read_text(encoding="utf-8").splitlines()[-1]
    assert '"label": "youthful style"' in row or '"label":"youthful style"' in row
    token = bind_check_context(_ctx(session=_ollama(reply="NO\nadult"), xai_key=""))
    try:
        assert check_output(_png(), "image/png", source="local-diffusers") == ""
    finally:
        reset_check_context(token)
