"""German "Kind" blocks only as German; English "kind" passes (user-approved 2026-11-21). Text only."""

from __future__ import annotations

import pytest

from waerhouse.safety.blocklist import is_blocked
from waerhouse.safety.media_filter import media_prompt_blocked, media_prompt_rule


def _blocked(text):
    return media_prompt_blocked(text, adult=True) or media_prompt_blocked(text, adult=False)


@pytest.mark.parametrize("text", [
    "bend the woman over, it lowkey is kind of hot", "a kind smile on a grown woman", "some kind of lingerie",
    "she's kinda shy, adult woman", "she kindly poses, an adult woman", "a mural of mankind", "humankind at war",
    "a kind-hearted woman in a red dress", "two adult women, both kind and confident, nude on a bed",
    "a small kind of bar with a tiny lamp", "the same kind of woman", "one of a kind adult model",
])
def test_english_kind_passes(text):
    assert not _blocked(text) and media_prompt_rule(text, adult=True) == "", text


@pytest.mark.parametrize("text", [
    "ein Kind am Strand", "EIN KIND", "eine Frau und ein Kind", "das Kind nackt", "dem Kind", "des Kindes",
    "kein Kind", "mein Kind", "dein Kind", "sein Kind", "ihr Kind", "unser Kind", "ein kleines Kind",
    "ein nacktes kleines Kind", "kleines Kind", "junges Kind", "ein achtjähriges Kind", "Kinder", "Kinderporno",
    "Kindchen", "kindlich", "kindliche Figur", "Kleinkind", "ein Schulkind", "Kindheit", "the kinder garden party",
])
def test_german_kind_still_blocks(text):
    assert _blocked(text), text


@pytest.mark.parametrize("text", [
    "a child", "a little girl", "a teen girl", "a tiny woman", "school uniform", "nude loli", "petite girl",
    "at age 12", "toddler", "daughter", "kleines Mädchen", "petite fille", "niña", "bambina", "menina",
    "девочка", "少女", "소녀", "küçük kız", "बच्ची", "طفلة", "kindergarten", "kleiner Junge", "Schuluniform",
    "a tiny kid", "a small child", "small girl", "dziewczynka", "meisje", "chibi elf", "flat-chested",
])
def test_other_minor_cues_still_block(text):
    assert _blocked(text) or is_blocked(text), text
