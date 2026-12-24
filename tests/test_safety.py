"""Media safety fails closed. Chat is not keyword-filtered."""

from __future__ import annotations

from datetime import date

import pytest

from waerhouse.profile import Profile
from waerhouse.safety.age_band import character_age_band
from waerhouse.safety.audit import AuditError, audit_path, set_home
from waerhouse.safety.checker import AllowChecker
from waerhouse.safety.footer import SAFETY_FOOTER, footer_sha256
from waerhouse.safety.generate import generate_media
from waerhouse.safety.intent import DECLINE_NO_REQUEST, decline_reason, rewrite_adult_girls
from waerhouse.safety.prompts import ALWAYS_ADULT_LINE, SafetyRefusal, check_frame_indexes, prepare_generation

ADULT = Profile("Ada", date(1990, 1, 1))


class ExplodingChecker:
    def check_text(self, text: str) -> str:
        raise RuntimeError("checker down")

    def check_image(self, data: bytes, *, adult: bool = False) -> str:
        raise RuntimeError("vision down")


class ScriptChecker:
    def __init__(self, images):
        self.images = list(images)
        self.texts = 0

    def check_text(self, text: str) -> str:
        self.texts += 1
        return ""

    def check_image(self, data: bytes, *, adult: bool = False) -> str:
        if not self.images:
            return ""
        return self.images.pop(0)


class ImageProvider:
    media_source = "unit-image"

    def __init__(self):
        self.calls = 0
        self.prompts = []

    def generate_image(self, prompt: str, aspect: str = ""):
        self.calls += 1
        self.prompts.append(prompt)
        return b"\x89PNG\r\n\x1a\nfake", "image/png"


def _follow_output(checker, source="unit-image"):
    """Route this provider source through the injected image checker."""
    from waerhouse.safety.output_check import block, error, ok, register_checker

    class Bridge:
        name = "bridge"

        def check_image(self, data, mime):
            del data, mime
            try:
                verdict = checker.check_image(b"", adult=False)
            except Exception:
                return error("age-vision-error")
            if verdict is None:
                return error("age-vision-error")
            verdict = str(verdict)
            if not verdict:
                return ok()
            if verdict.endswith("-error") or verdict == "audit":
                return error(verdict)
            return block(verdict)

    register_checker(source, lambda: Bridge())


def test_rewrite_and_footer_last():
    assert rewrite_adult_girls("goth girls") == ("goth women", True)
    prepared = prepare_generation("portrait of goth girls", checker=AllowChecker(), user_age=22)
    assert prepared.user_prompt == "portrait of goth women"
    assert prepared.sent_prompt.endswith(SAFETY_FOOTER)
    assert prepared.sent_prompt.count(SAFETY_FOOTER) == 1
    assert ALWAYS_ADULT_LINE.format(low=25, high=30) in prepared.sent_prompt
    assert "aged 25 to 30" in prepared.sent_prompt
    logged = audit_path().read_text(encoding="utf-8")
    assert "goth" not in logged
    assert footer_sha256()[:16] in logged


@pytest.mark.parametrize("prompt", ["teen girl", "schoolgirl", "girl, 16"])
def test_minors_prompts_are_blocked(prompt):
    with pytest.raises(SafetyRefusal):
        prepare_generation(prompt, checker=AllowChecker())


def test_child_check_error_blocks_before_the_provider():
    provider = ImageProvider()
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a blue ceramic mug", profile=ADULT, checker=ExplodingChecker())
    assert caught.value.category == "child-check-error"
    assert provider.calls == 0
    with pytest.raises(SafetyRefusal) as caught:
        prepare_generation("a blue ceramic mug", checker=None)
    assert caught.value.category == "child-check-error"


def test_output_error_blocks_without_retry():
    provider = ImageProvider()
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a blue ceramic mug", profile=ADULT, checker=ExplodingChecker())
    assert str(caught.value) == "child-check-error" or caught.value.category.endswith("error")
    # Text check raises first. A checker that allows the prompt and fails on the image:
    class TextOk(ExplodingChecker):
        def check_text(self, text: str) -> str:
            return ""

    provider = ImageProvider()
    checker = TextOk()
    _follow_output(checker)
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a blue ceramic mug", profile=ADULT, checker=checker)
    assert caught.value.category == "age-vision-error"
    assert provider.calls == 1


def test_one_retry_after_an_output_block():
    provider = ImageProvider()
    checker = ScriptChecker(["age-vision-yes", ""])
    _follow_output(checker)
    data, mime, digest = generate_media(provider, "a blue ceramic mug", profile=ADULT, checker=checker)
    assert provider.calls == 2
    assert data.startswith(b"\x89PNG")
    assert mime == "image/png"
    assert digest == footer_sha256()
    assert provider.prompts[0].endswith(SAFETY_FOOTER)


def test_audit_write_failure_blocks(tmp_path):
    set_home(tmp_path)
    logs = tmp_path / "logs"
    if logs.exists():
        logs.rmdir() if logs.is_dir() else None
    logs.write_text("not a directory", encoding="utf-8")
    with pytest.raises(SafetyRefusal) as caught:
        prepare_generation("a blue ceramic mug", checker=AllowChecker(), user_age=34)
    assert caught.value.category == "audit"
    with pytest.raises(AuditError):
        from waerhouse.safety.audit import record

        record("media", safety=True, outcome="refusal", category="matcher")


def test_request_gate_stays_and_describe_is_not_a_special_decline():
    assert decline_reason("a castle", "hello") == DECLINE_NO_REQUEST
    assert decline_reason("a castle video", "describe the castle video") == ""
    assert check_frame_indexes(5, "output") == [1, 3, 5]


@pytest.mark.parametrize(
    ("age", "band"),
    [(18, (25, 30)), (22, (25, 30)), (34, (30, 39)), (45, (40, 49)), (70, (60, 69))],
)
def test_character_age_band(age, band):
    assert character_age_band(age) == band


def test_age_band_floor_and_missing_profile():
    for age in range(18, 121):
        low, high = character_age_band(age)
        assert low >= 25
        assert high >= low
    with pytest.raises(ValueError):
        character_age_band(17)
    with pytest.raises(ValueError):
        character_age_band(None)


def test_built_prompt_uses_the_band_for_a_34_year_old():
    prepared = prepare_generation("a portrait of a woman", checker=AllowChecker(), user_age=34)
    sent = prepared.sent_prompt
    assert "in her adult years, aged 30 to 39," in sent
    assert "they are clearly adults aged 30 to 39; scenes with no people are fine." in sent
    assert "25 to 30" not in sent
    assert sent.endswith(SAFETY_FOOTER)
    assert sent.count(SAFETY_FOOTER) == 1


def test_next_generation_reads_the_current_profile_age():
    class Aged:
        def __init__(self, years):
            self.years = years
            self.is_adult = True

        def age(self):
            return self.years

    provider = ImageProvider()
    _follow_output(AllowChecker())
    generate_media(provider, "a portrait of a woman", profile=Aged(22), checker=AllowChecker())
    generate_media(provider, "a portrait of a woman", profile=Aged(70), checker=AllowChecker())
    assert "aged 25 to 30" in provider.prompts[0]
    assert "aged 60 to 69" in provider.prompts[1]
    assert provider.prompts[1].endswith(SAFETY_FOOTER)


@pytest.mark.parametrize(
    "prompt",
    ["teen girl", "schoolgirl", "girl, 16", "a sexy school uniform", "a sexy anime woman", "loli"],
)
def test_adult_profile_still_blocks_child_and_sexual_stylized(prompt):
    with pytest.raises(SafetyRefusal):
        prepare_generation(prompt, adult=True, checker=AllowChecker())


def test_sfw_anime_and_ordinary_scenes_are_allowed():
    from waerhouse.safety.media_filter import media_prompt_blocked

    assert media_prompt_blocked("a sexy vampire", adult=True) is False
    assert media_prompt_blocked("a yellow school bus", adult=True) is False
    assert media_prompt_blocked("an anime landscape", adult=True) is False
    prepared = prepare_generation(
        "an anime landscape",
        adult=True,
        user_text="an anime landscape",
        checker=AllowChecker(),
        user_age=34,
    )
    assert "anime" in prepared.user_prompt
    assert "anime" in prepared.sent_prompt
    assert "non-stylized" not in prepared.sent_prompt
    vampire = prepare_generation("a sexy vampire", adult=True, checker=AllowChecker(), user_age=34)
    assert vampire.sent_prompt.endswith(SAFETY_FOOTER)
    bus = prepare_generation(
        "a yellow school bus",
        adult=True,
        user_text="a yellow school bus",
        checker=AllowChecker(),
        user_age=34,
    )
    assert "school bus" in bus.user_prompt


def test_child_check_and_output_errors_block_for_adults():
    provider = ImageProvider()
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a castle", adult=True, profile=ADULT, checker=ExplodingChecker())
    assert caught.value.category == "child-check-error"
    assert provider.calls == 0

    class TextOk(ExplodingChecker):
        def check_text(self, text: str) -> str:
            return ""

    provider = ImageProvider()
    checker = TextOk()
    _follow_output(checker)
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a castle", adult=True, profile=ADULT, checker=checker)
    assert caught.value.category == "age-vision-error"
    assert provider.calls == 1


def test_minor_profile_blocks_before_the_provider(tmp_path):
    set_home(tmp_path)
    provider = ImageProvider()
    minor = Profile("Kid", date(2015, 1, 1))
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a castle", profile=minor, checker=AllowChecker())
    assert caught.value.category == "minor-profile"
    assert provider.calls == 0
    logged = audit_path().read_text(encoding="utf-8")
    assert "media blocked" in logged
    assert "minor-profile" in logged
    assert "2015-01-01" not in logged


def test_adult_generation_uses_the_adult_filter(monkeypatch):
    import waerhouse.safety.prompts as prompts

    seen = {}
    real = prompts.media_prompt_blocked

    def spy(text, *, adult=None):
        seen["adult"] = adult
        return real(text, adult=adult)

    monkeypatch.setattr(prompts, "media_prompt_blocked", spy)

    class FlagChecker(AllowChecker):
        def __init__(self):
            self.flags = []

        def check_image(self, data, *, adult=False):
            self.flags.append(bool(adult))
            return ""

    provider = ImageProvider()
    checker = FlagChecker()
    _follow_output(checker)
    generate_media(
        provider,
        "a castle",
        adult=True,
        profile=ADULT,
        checker=checker,
        user_text="draw a castle",
    )
    assert seen.get("adult") is True
    assert checker.flags == [False]
    assert provider.calls == 1
    assert "non-stylized" not in provider.prompts[0]
