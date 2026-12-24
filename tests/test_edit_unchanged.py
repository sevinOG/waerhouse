"""An edit that hands back the original is a failure, and a request for a new figure or pose gets a strong edit.

On 2026-11-21 (08:31 and 08:35 ET) "add a second woman … kissing …" ran 20 real steps at strength 0.50 and came back
nearly identical (mean change about 6/255): the plain edit strength keeps Chroma's composition. Mocks only: flat-colour
PNGs and fake backends; no people, no GPU.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from tests.test_long_video_and_wan22 import tool_env  # noqa: F401
from tests.test_reply_edit import _ctx, _png
from waerhouse import edit_intent as ei
from waerhouse.tools import builtin


class _Echo:
    """A fake image backend that returns whatever `answer(source)` gives."""
    media_source = "local-diffusers"
    diffusion = True

    def __init__(self, answer):
        self.answer, self.calls, self.segment = answer, [], None

    def can_edit(self, kind):
        return True

    def generate_image(self, prompt, aspect="", source=None):
        self.calls.append((prompt, source))
        return self.answer(source), "image/png"


def _reencode(data: bytes) -> bytes:
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _shifted(data: bytes, amount: int) -> bytes:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image = Image.eval(image, lambda v: min(255, v + amount))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _run(answer, user_text="make it night", saved=None):
    prov = _Echo(answer)
    ctx = _ctx(prov, {"m1": (_png("gray"), "image/png")}, user_text=user_text, reply_media_id="m1")
    if saved is not None:
        ctx["save_media"] = lambda data, mime: saved.append(data) or "new1"
    return builtin.tool_make_media(ctx, {"prompt": "the same picture at night", "kind": "image"}), prov


# --- never the original as a new edit ------------------------------------------------------------------------------

def test_the_source_file_handed_back_is_a_failure(tool_env):
    saved = []
    result, prov = _run(lambda source: bytes(source), saved=saved)
    assert prov.calls and not result.ran and result.status == "failed" and result.notice_label == "Not edited"
    assert "unchanged" in result.notice and not saved  # nothing is saved or shown as an edit


def test_the_same_pixels_re_encoded_are_a_failure_too(tool_env):
    saved = []
    result, _prov = _run(lambda source: _reencode(source), saved=saved)
    assert _reencode(_png("gray")) != _png("gray")  # different bytes
    assert not result.ran and result.status == "failed" and not saved


def test_a_real_change_is_kept(tool_env):
    saved = []
    result, _prov = _run(lambda source: _png("blue"), saved=saved)
    assert result.ran and result.status == "ok" and saved == [_png("blue")]


def test_a_new_figure_that_barely_changed_gets_a_note(tool_env):
    result, _prov = _run(lambda source: _shifted(source, 4), user_text="add a second woman standing next to her")
    assert result.ran and "changed only a little" in (result.info or "")
    plain, _p = _run(lambda source: _shifted(source, 4), user_text="make it a touch warmer")
    assert plain.ran and "changed only a little" not in (plain.info or "")  # a subtle edit is allowed to be subtle


def test_edit_change_numbers():
    gray = _png("gray")
    assert builtin._edit_change(gray, gray) == 0.0
    assert builtin._edit_change(gray, _reencode(gray)) < builtin.UNCHANGED_EDIT
    assert builtin._edit_change(gray, _shifted(gray, 20)) == pytest.approx(20.0, abs=0.5)
    assert builtin._edit_change(gray, b"not a picture") is None


# --- a new figure or pose gets a strong whole-picture edit ---------------------------------------------------------

@pytest.mark.parametrize("text", [
    "hey thats pretty good, add a second woman kissing the first one from the side, arms wrapped around her legs",
    "add the second woman please, she's not there", "put another person on the left", "add a dog next to him",
    "make them hug", "have her kneeling", "change her pose", "make her turn around",
])
def test_a_new_figure_or_pose_is_a_strong_edit_never_an_inpaint(text):
    plan = ei.decide(text, requested="inpaint", region="second woman", base_strength=0.5)
    assert plan.mode == ei.EDIT and plan.strength == 0.8, text
    assert plan.overridden in ("inpaint-for-new-figure", "")


@pytest.mark.parametrize("text,mode,strength", [
    ("make it night", ei.EDIT, 0.5), ("add a hat to her", ei.EDIT, 0.5), ("change her shirt to red", ei.INPAINT, 0.9),
    ("make it a bigger change", ei.EDIT, 0.7),
])
def test_other_edits_are_unchanged(text, mode, strength):
    plan = ei.decide(text, base_strength=0.5)
    assert (plan.mode, plan.strength) == (mode, strength)


def test_the_strength_follows_the_base_up_to_the_cap():
    assert ei.decide("add another woman", base_strength=0.7).strength == 0.85
    assert ei.decide("add another woman", base_strength=0.2).strength == 0.8
