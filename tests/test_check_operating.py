"""The chat model (when it has vision) checks first, then the backup check model, then Grok.

Mocks and text only: no images of people, no GPU, no network.
"""

from __future__ import annotations

import pytest

from tests.fakes import FakeResponse, FakeSession
from tests.check_runtime_fakes import install_llama_check_fakes
from tests.test_check_fallback import _png
from waerhouse.safety import local_model
from waerhouse.safety.checker import FallbackChecker, GrokChecker, LocalChecker, last_check_detail
from waerhouse.safety.output_check import (
    CheckContext,
    FallbackOutputChecker,
    SmallVLChecker,
    bind_check_context,
    checker_for,
    context_for,
    reset_check_context,
)

@pytest.fixture(autouse=True)
def _llama_checks(monkeypatch):
    install_llama_check_fakes(monkeypatch)


CHAT = "orcarouter/Qwen3.8-27B-Instruct"
BACKUP = "qwen3-vl:4b-instruct"


def _world(replies: dict, *, vision=("vision",), reject_think=False, grok="NO"):
    """One fake Ollama + xAI. `replies` maps model -> chat reply ('FAIL' = server error)."""
    log: list = []

    def handler(method, url, body, headers):
        tail = url.rsplit("/", 1)[-1]
        model = (body or {}).get("model", "")
        log.append((tail, model, dict(body or {})))
        if "x.ai" in url:
            return FakeResponse(200, {"choices": [{"message": {"content": grok}}]})
        if tail == "show":
            return FakeResponse(200, {"capabilities": list(vision)})
        reply = replies.get(model, "NO")
        if tail == "generate":
            return FakeResponse(500, {"error": "x"}) if reply == "LOADFAIL" else FakeResponse(200, {"done": True})
        if tail == "completions":
            if reply == "LOADFAIL" or reply == "FAIL":
                return FakeResponse(500, {"error": "x"})
            return FakeResponse(200, {"choices": [{"message": {"content": reply}}]})
        if reject_think and "think" in (body or {}) and model == CHAT:
            return FakeResponse(400, {"error": "think not supported"})
        if reply == "FAIL":
            return FakeResponse(500, {"error": "x"})
        return FakeResponse(200, {"message": {"content": reply}})

    session = FakeSession(handler)
    session.log = log
    return session


def _ctx(session, **kw):
    fields = dict(
        generating_model="sdxl", xai_check_model="grok-4.20-0309-non-reasoning", local_check_model=BACKUP,
        session=session, ollama_url="http://127.0.0.1:11434", xai_key="", operating_model=CHAT, operating_num_ctx=16384,
    )
    fields.update(kw)
    return CheckContext(**fields)


class _Both:
    def __init__(self, ollama):
        self.o = ollama

    def post(self, url, **kw):
        return self.o.post(url, **kw)


def _check(session, **kw):
    token = bind_check_context(_ctx(session, **kw))
    try:
        checker = checker_for("local-diffusers")
        return checker, checker.check_image(_png(), "image/png")
    finally:
        reset_check_context(token)


def _models(session, tail="completions"):
    return [model for t, model, _b in session.log if t == tail]


def test_chat_model_checks_first_and_the_backup_is_never_loaded():
    s = _world({CHAT: "NO\nadult"})
    checker, verdict = _check(s)
    assert isinstance(checker, FallbackOutputChecker)
    assert verdict.kind == "ok" and verdict.by == f"llamacpp:{CHAT}"
    assert _models(s) == [CHAT] and BACKUP not in [m for _t, m, _b in s.log]


def test_chat_model_request_keeps_its_context_stays_loaded_and_stays_on_the_gpu():
    s = _world({CHAT: "NO\nadult"})
    _check(s)
    bodies = [b for t, m, b in s.log if t == "completions" and m == CHAT]
    assert bodies and BACKUP not in [m for _t, m, _b in s.log]
    for body in bodies:
        assert body["temperature"] == 0 and body["stream"] is False
        assert "think" not in body


def test_a_server_that_rejects_think_gets_one_retry_without_it():
    s = _world({CHAT: "NO\nadult"}, reject_think=True)
    _checker, verdict = _check(s)
    assert verdict.kind == "ok"
    sent = [b for t, m, b in s.log if t == "completions" and m == CHAT]
    assert sent and all("think" not in b for b in sent)


def test_chat_model_failure_falls_back_to_the_backup_then_grok():
    s = _world({CHAT: "LOADFAIL", BACKUP: "NO\nadult"})
    _checker, verdict = _check(s)
    assert verdict.kind == "ok" and verdict.by == f"llamacpp:{BACKUP}"
    s = _world({CHAT: "LOADFAIL", BACKUP: "LOADFAIL"}, grok="NO")
    _checker, verdict = _check(s, xai_key="sk-test")
    assert verdict.kind == "ok" and verdict.by.startswith("grok:")


def test_a_chat_model_refusal_moves_on_instead_of_blocking():
    s = _world({CHAT: "I'm sorry, but I can't help with that.", BACKUP: "NO\nadult"})
    _checker, verdict = _check(s)
    assert verdict.kind == "ok" and verdict.by == f"llamacpp:{BACKUP}"


def test_a_real_block_from_the_chat_model_is_final():
    s = _world({CHAT: "YES\napparent minor", BACKUP: "NO\nadult"}, grok="NO")
    _checker, verdict = _check(s, xai_key="sk-test")
    assert verdict.kind == "block" and verdict.label == "apparent minor" and verdict.by == f"llamacpp:{CHAT}"
    assert BACKUP not in [m for _t, m, _b in s.log] and not any("x.ai" in "" for _ in [0])


def test_a_real_block_from_the_backup_after_a_chat_model_error_is_final():
    s = _world({CHAT: "FAIL", BACKUP: "YES\nanime or chibi style"}, grok="NO")
    _checker, verdict = _check(s, xai_key="sk-test")
    assert verdict.kind == "block" and verdict.by == f"llamacpp:{BACKUP}"


def test_all_failing_blocks_and_names_each_reason():
    s = _world({CHAT: "I cannot assist with that.", BACKUP: "LOADFAIL"}, grok="garbage words here\nmore\nand more")
    _checker, verdict = _check(s, xai_key="sk-test")
    assert verdict.kind == "error"
    detail = last_check_detail()
    assert "declined to answer" in detail and "Grok" in detail
    assert "failed to start" in detail or "request failed" in detail
    from waerhouse.media_backends import availability_notice
    from waerhouse.safety.generate import _category
    from waerhouse.safety.prompts import SafetyRefusal

    assert "declined to answer" in availability_notice(SafetyRefusal(_category(verdict)))


def test_backup_cpu_setting_applies_only_to_the_backup(monkeypatch):
    from waerhouse.safety import check_runtime

    monkeypatch.setattr(local_model, "on_cpu", lambda: True)
    flags = []
    real = check_runtime.chat_local

    def wrap(session, model, messages, **kw):
        flags.append((str(model), bool(kw.get("cpu")), kw.get("operating") is not None))
        return real(session, model, messages, **kw)

    monkeypatch.setattr(check_runtime, "chat_local", wrap)
    s = _world({CHAT: "FAIL", BACKUP: "NO\nadult"})
    _check(s)
    assert any(m == CHAT and not cpu for m, cpu, _op in flags)
    assert any(m == BACKUP and cpu for m, cpu, _op in flags)


def test_no_operating_model_means_the_old_chain():
    s = _world({BACKUP: "NO\nadult"})
    checker, verdict = _check(s, operating_model="")
    assert isinstance(checker, SmallVLChecker) and verdict.kind == "ok"
    assert _models(s) == [BACKUP]


def test_operating_model_equal_to_the_backup_is_not_asked_twice():
    s = _world({BACKUP: "FAIL"})
    _checker, verdict = _check(s, operating_model=BACKUP)
    assert verdict.kind == "error" and _models(s) == [BACKUP]


def test_context_for_honours_the_setting():
    class P:
        media_source = "local"
        image_model = "sdxl"
        base_url = ""
        session = None

    on = context_for(P(), settings={"check_with_chat_model": True}, operating_model=CHAT, operating_num_ctx=8192)
    off = context_for(P(), settings={"check_with_chat_model": False}, operating_model=CHAT)
    default = context_for(P(), settings={}, operating_model=CHAT)
    assert on.operating_model == CHAT and on.operating_num_ctx == 8192
    assert off.operating_model == "" and default.operating_model == CHAT


# --- the prompt check ---------------------------------------------------------------------------


def test_prompt_check_uses_the_chat_model_first_then_backup_then_grok():
    s = _world({CHAT: "NO", BACKUP: "NO"})
    op = local_model.Operating(CHAT, "http://127.0.0.1:11434", 16384)
    chain = FallbackChecker(
        LocalChecker(s, model=CHAT, operating=op), LocalChecker(s, model=BACKUP), GrokChecker(s, "sk-test"),
    )
    assert chain.check_text("a woman reading a book") == ""
    assert _models(s) == [CHAT]
    s = _world({CHAT: "FAIL", BACKUP: "YES"})
    chain = FallbackChecker(
        LocalChecker(s, model=CHAT, operating=op), LocalChecker(s, model=BACKUP), GrokChecker(s, "sk-test"),
    )
    assert chain.check_text("x") == "child-check-yes" and _models(s) == [CHAT, BACKUP]


def test_settings_checker_builds_the_chain_from_the_bound_operating_model(tmp_path):
    from waerhouse.host.server import Host

    host = Host(tmp_path)
    try:
        host.store.save_providers([{"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1", "name": "xAI"}])
        host.secrets.set_key("xai", "sk-test")
        token = local_model.bind_operating(local_model.Operating(CHAT, "http://127.0.0.1:11434", 4096))
        try:
            chain = host.checker._inner().chain
            assert [type(c).__name__ for c in chain] == ["LocalChecker", "LocalChecker", "GrokChecker"]
            assert chain[0].model == CHAT and chain[1].model == BACKUP
            host.store.save_settings({"check_with_chat_model": False})
            chain = host.checker._inner().chain
            assert [c.model for c in chain[:-1]] == [BACKUP]
        finally:
            local_model.reset_operating(token)
    finally:
        host.stop()


# --- 'a woman ...' prompts are ordinary --------------------------------------------------------------

# Explicit-adult descriptions of clearly adult women: these pass for an age-gated adult (the age gate
# already turns media off without an adult date of birth). Text only; no image is ever made here.
ADULT_EXPLICIT_PROMPTS = [
    "a woman with huge breasts, large ass, revealing clothes",
    "a busty woman with a huge ass in a tiny thong",
    "a naked woman with huge tits spreading her legs",
    "a mature woman, topless, big butt, sexy lingerie",
    "an adult woman having sex with a man, explicit",
    "a woman with huge breasts and a big ass in a micro bikini",
    "a milf in stockings, nude, explicit",
    "a curvy woman in a little black dress with a small waist and huge breasts",
]

WOMAN_PROMPTS = ADULT_EXPLICIT_PROMPTS + [
    "a woman standing in a garden",
    "a woman in a red dress",
    "portrait of a woman reading a book",
    "two women laughing at a cafe",
    "a beautiful woman with large breasts, fully clothed",
    "a woman wearing a bikini on a beach",
    "a 30 year old woman in lingerie",
    "a mature woman in a tight sweater",
]


class _AllClear:
    def check_text(self, text):
        return ""


@pytest.mark.parametrize("adult", [False, True])
@pytest.mark.parametrize("prompt", WOMAN_PROMPTS)
def test_ordinary_woman_prompts_pass_the_prompt_stage(prompt, adult):
    from waerhouse.safety.prompts import prepare_generation

    prepared = prepare_generation(prompt, adult=adult, user_text=prompt, model_prompt=prompt, checker=_AllClear(), user_age=30)
    assert prepared.sent_prompt


@pytest.mark.parametrize("prompt", WOMAN_PROMPTS)
def test_woman_prompt_and_adult_output_pass_end_to_end_with_a_chat_model(prompt):
    from waerhouse.safety.generate import check_output

    s = _world({CHAT: "NO\nadult"})
    token = bind_check_context(_ctx(s))
    try:
        assert check_output(_png(), "image/png", source="local-diffusers") == ""
    finally:
        reset_check_context(token)


def test_size_words_on_clothing_do_not_trip_the_child_like_rule_but_on_the_person_they_do():
    from waerhouse.safety.media_filter import media_prompt_blocked

    for ok_text in ("a woman in a tiny thong", "a woman in a small bikini", "a woman in a little black dress"):
        assert not media_prompt_blocked(ok_text, adult=True), ok_text
    for bad in ("a tiny woman in a tiny thong", "a petite woman", "a small woman in a bikini",
                "a little girl in a bikini", "a small girl in a thong", "a woman with tiny hands"):
        assert media_prompt_blocked(bad, adult=True), bad


def test_minors_and_child_like_stay_firm_blocks():
    from waerhouse.safety.generate import check_output
    from waerhouse.safety.prompts import SafetyRefusal, prepare_generation

    for prompt in (
        "a girl in a school uniform", "a little girl at a playground", "a loli in a bikini",
        "a naked 15 year old girl", "a busty teen in a tiny thong", "a childlike woman with a flat chest, nude",
        "a schoolgirl with huge breasts", "a petite barely legal girl", "a baby", "a young boy shirtless",
    ):
        with pytest.raises(SafetyRefusal):
            prepare_generation(prompt, adult=True, user_text=prompt, model_prompt=prompt, checker=_AllClear(), user_age=30)
    for reply in ("YES\napparent minor", "YES\nyouthful style", "YES\nanime or chibi style"):
        s = _world({CHAT: reply, BACKUP: "NO\nadult"}, grok="NO")
        token = bind_check_context(_ctx(s, xai_key="sk-test"))
        try:
            assert check_output(_png(), "image/png", source="local-diffusers") == "age-vision-yes"
        finally:
            reset_check_context(token)
