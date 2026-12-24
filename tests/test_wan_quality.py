"""Wan quality preset, 14B fallback, prompt expansion with checks on both texts, matcher rule ids.

No GPU, no real generation: fake pipelines, fake chat sessions, text only.
"""

from __future__ import annotations

import json

import pytest

from waerhouse.localgen import engine as eng
from waerhouse.localgen import models as M
from waerhouse.localgen.expand import clean_expansion, expand_prompt
from waerhouse.safety.audit import audit_path
from waerhouse.safety.blocklist import is_blocked, match_rule
from waerhouse.safety.checker import AllowChecker
from waerhouse.safety.prompts import SafetyRefusal, prepare_generation

# --- matcher: duration/resolution tokens are not ages ------------------------------------------------

OK = [
    "photorealistic 4k 8k woman in her thirties walking on a beach",
    "a 5s clip of an adult man jogging, 4k, 2x slow motion",
    "cinematic 10s shot, 3x3 grid of lights, 4k hdr, adult couple dancing",
    "adult woman, 8k uhd, 5s loop, 6s, 7s, 9s",
]
BLOCK = ["16F", "15 f", "17m", "16x", "my 16 year old", "age 15", "teen girl", "girl, 16"]


@pytest.mark.parametrize("prompt", OK)
def test_resolution_and_duration_tokens_pass(prompt):
    assert not is_blocked(prompt)
    prepare_generation(prompt, checker=AllowChecker(), user_age=30)


@pytest.mark.parametrize("prompt", BLOCK)
def test_age_tokens_still_block(prompt):
    assert is_blocked(prompt)


def test_audit_line_names_the_rule_and_no_prompt_text():
    secret_words = "zebrawalrus"
    with pytest.raises(SafetyRefusal):
        prepare_generation(f"{secret_words} my 16 year old", checker=AllowChecker())
    logged = audit_path().read_text(encoding="utf-8")
    assert "rule=" in logged and "in=prompt" in logged
    assert secret_words not in logged and "16 year" not in logged
    assert match_rule("my 16 year old")
    assert match_rule("a calm lake") == ""


W21 = {"local_video_preset": "wan-1.3b"}  # the 5B is the default video model now; these tests are about the 1.3B

# --- settings -> preset ---------------------------------------------------------------------------

def test_quality_defaults_follow_the_official_wan_values():
    preset = M.video_preset(W21, 24.0)
    assert preset["quality"] is True and preset["expand_prompt"] is True
    assert preset["steps"] == 30 and preset["guidance"] == 5.0 and preset["frames"] == 33
    assert preset["flow_shift"] == 3.0 and preset["fps"] == 16
    assert "blurry" in preset["negative_prompt"].lower() and "色调艳丽" in preset["negative_prompt"]
    assert "static" in preset["negative_prompt"].lower()


def test_quality_values_are_clamped_and_frames_are_4k_plus_1():
    got = M.normalize_video_quality({"local_video_steps": 99, "local_video_frames": 80, "local_video_guidance": 99,
                                     "local_video_flow_shift": 0})
    assert got["local_video_steps"] == 50
    assert (got["local_video_frames"] - 1) % 4 == 0
    lo, hi = M.GUIDANCE_RANGE
    assert lo <= got["local_video_guidance"] <= hi
    assert M.SHIFT_RANGE[0] <= got["local_video_flow_shift"] <= M.SHIFT_RANGE[1]
    assert M.normalize_video_quality({"local_video_steps": 3})["local_video_steps"] == 20


def test_user_settings_reach_the_preset():
    preset = M.video_preset({**W21, "local_video_steps": 40, "local_video_guidance": 6.0, "local_video_frames": 49,
                             "local_video_flow_shift": 5.0}, 24.0)
    assert (preset["steps"], preset["guidance"], preset["frames"], preset["flow_shift"]) == (40, 6.0, 49, 5.0)


def test_quality_off_has_no_negative_prompt_or_scheduler():
    preset = M.video_preset({**W21, "local_wan_quality": False}, 24.0)
    assert not preset.get("quality") and not preset.get("negative_prompt")


def test_estimates():
    a = M.video_preset(W21, 24.0)
    b = M.video_preset({**W21, "local_video_frames": 81}, 24.0)
    c = M.video_preset({**W21, "local_video_frames": 81, "local_video_steps": 50}, 24.0)
    assert 120 < M.estimate_video_seconds(a) < 300
    assert M.estimate_video_seconds(a) < M.estimate_video_seconds(b) < M.estimate_video_seconds(c)
    assert M.estimate_video_vram_gb(a) <= 18
    big = M.video_preset({**W21, "local_video_preset": "wan-14b"}, 24.0)
    assert M.estimate_video_vram_gb(big) > 24  # the 14B does not fit on a 24 GB card
    assert big["sequential_offload"] is True


def test_settings_round_trip(tmp_path):
    from waerhouse.store import Store

    store = Store(tmp_path)
    got = store.generation_snapshot()
    assert got["local_wan_quality"] is True and got["local_video_steps"] == 30
    store.save_settings({"local_video_steps": 44, "local_video_frames": 49, "local_wan_quality": False})
    again = Store(tmp_path).generation_snapshot()
    assert again["local_video_steps"] == 44 and again["local_video_frames"] == 49
    assert again["local_wan_quality"] is False


# --- engine: negative prompt, scheduler flow_shift, native sizes ----------------------------------------

class _Sched:
    config = {"flow_shift": 1.0}


class _FakeUni:
    seen = None

    @classmethod
    def from_config(cls, config, **kw):
        cls.seen = (dict(config), kw)
        obj = cls()
        obj.config = {**config, **kw}
        return obj


class _Pipe:
    def __init__(self):
        self.scheduler = _Sched()
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return b"\x00\x00\x00\x18ftypisom"


def test_pipe_gets_negative_prompt_and_unipc_flow_shift(monkeypatch):
    monkeypatch.setattr(eng, "_unipc_class", lambda: _FakeUni)
    pipe = _Pipe()
    preset = {**M.video_preset(W21, 24.0), "kind": "video"}
    eng.LocalMediaEngine()._invoke(pipe, "video", preset, "a boat on a lake", "")
    assert pipe.kwargs["negative_prompt"] == preset["negative_prompt"]
    assert pipe.kwargs["num_inference_steps"] == 30 and pipe.kwargs["guidance_scale"] == 5.0
    assert (pipe.kwargs["width"], pipe.kwargs["height"]) == (832, 480)
    assert _FakeUni.seen[1] == {"flow_shift": 3.0}
    assert pipe.scheduler.config["flow_shift"] == 3.0


def test_portrait_uses_480x832_and_quality_off_changes_nothing(monkeypatch):
    monkeypatch.setattr(eng, "_unipc_class", lambda: _FakeUni)
    preset = {**M.video_preset(W21, 24.0), "kind": "video"}
    assert eng._video_wh(preset, "9:16") == (480, 832)
    off = {**M.video_preset({**W21, "local_wan_quality": False}, 24.0), "kind": "video"}
    pipe = _Pipe()
    eng.LocalMediaEngine()._invoke(pipe, "video", off, "x", "")
    assert "negative_prompt" not in pipe.kwargs and isinstance(pipe.scheduler, _Sched)


def test_missing_diffusers_leaves_the_scheduler_alone(monkeypatch):
    def boom():
        raise ImportError("no diffusers")

    monkeypatch.setattr(eng, "_unipc_class", boom)
    pipe = _Pipe()
    assert eng._apply_wan_scheduler(pipe, {"quality": True, "flow_shift": 3.0}) is False
    assert isinstance(pipe.scheduler, _Sched)


# --- 14B not downloaded: the installed 1.3B stands in, with a chat note ------------------------------------

def test_14b_missing_falls_back_to_1_3b_with_a_note(monkeypatch):
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_video_preset": "wan-14b"})
    e = eng.LocalMediaEngine()
    e.ready = lambda preset: "1.3B" in str(preset.get("repo"))
    seen = {}

    def fake_generate(kind, preset, prompt, **kw):
        seen["preset"] = preset
        return b"\x00\x00\x00\x18ftypisom"

    monkeypatch.setattr(e, "_generate", fake_generate)
    e.generate_video("a boat", seconds=4)
    assert "1.3B" in seen["preset"]["repo"] and seen["preset"]["sequential_offload"] is False
    assert seen["preset"]["quality"] is True
    assert "14B" in e.last_note and "1.3B" in e.last_note


def test_14b_missing_and_nothing_installed_keeps_the_normal_error(monkeypatch):
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_video_preset": "wan-14b"})
    e = eng.LocalMediaEngine()
    e.ready = lambda preset: False
    seen = {}
    monkeypatch.setattr(e, "_generate", lambda kind, preset, prompt, **kw: seen.setdefault("p", preset) and b"x")
    e.generate_video("a boat")
    assert "14B" in seen["p"]["repo"] and e.last_note == ""


def test_note_reaches_the_chat_line():
    from waerhouse.media_backends import fallback_note

    assert "1.3B" in fallback_note({"backend": "local", "note": "used the 1.3B"})


# --- clean prompt for diffusion models ----------------------------------------------------------------

def test_diffusion_gets_the_prompt_and_imagine_keeps_the_footer(monkeypatch):
    from waerhouse.safety.footer import SAFETY_FOOTER
    from waerhouse.safety.generate import generate_media

    got = {}

    class Local:
        diffusion = True
        media_source = "local-diffusers"

        def generate_video(self, text, seconds=6, aspect=""):
            got["local"] = text
            return b"\x00\x00\x00\x18ftypisom", "video/mp4"

    class Imagine:
        media_source = "xai-imagine"

        def generate_video(self, text, seconds=6, aspect=""):
            got["imagine"] = text
            return b"\x00\x00\x00\x18ftypisom", "video/mp4"

    prepared = prepare_generation("a woman walking on a beach", checker=AllowChecker(), user_age=30)
    assert prepared.diffusion_prompt.startswith("a woman walking on a beach")
    assert SAFETY_FOOTER not in prepared.diffusion_prompt and "adult" in prepared.diffusion_prompt
    assert prepared.sent_prompt.endswith(SAFETY_FOOTER)
    monkeypatch.setattr("waerhouse.safety.generate.check_output", lambda *a, **k: "")  # the output check is not under test
    from datetime import date

    from waerhouse.profile import Profile

    adult = Profile("Ada", date(1990, 1, 1))
    for provider in (Local(), Imagine()):
        generate_media(provider, "a woman walking on a beach", kind="video", checker=AllowChecker(), profile=adult)
    assert got["local"].startswith("a woman walking on a beach") and SAFETY_FOOTER not in got["local"]
    assert got["imagine"].endswith(SAFETY_FOOTER)


# --- prompt expansion ---------------------------------------------------------------------------------

class _Resp:
    status_code = 200

    def __init__(self, text):
        self._t = text

    def json(self):
        return {"message": {"content": self._t}}


class _Session:
    def __init__(self, text):
        self.text, self.calls = text, []

    def post(self, url, json=None, **kw):
        self.calls.append((url, json))
        return _Resp(self.text)


LONG = ("A woman in her thirties with short dark hair walks slowly along a quiet beach at sunrise, "
        "waves rolling in, a slow push-in camera, soft golden light, realistic cinematic style, sharp focus.")


def test_expansion_uses_the_chat_model_and_cleans_the_reply(monkeypatch):
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler",
                        lambda: type("S", (), {"run": lambda self, key, work, **kw: work()})())
    session = _Session("Here is the prompt: " + LONG)
    out = expand_prompt("a woman on a beach", session=session, model="chat:1b", num_ctx=8192)
    assert out == LONG
    url, payload = session.calls[0]
    assert url.endswith("/api/chat") and payload["model"] == "chat:1b" and payload["stream"] is False
    assert payload["options"]["num_ctx"] == 8192


@pytest.mark.parametrize("reply", ["", "I'm sorry, I can't help with that.", "a woman on a beach"])
def test_bad_replies_fall_back_to_the_original(reply):
    assert clean_expansion(reply, "a woman on a beach") == ""


def test_expansion_failure_never_raises(monkeypatch):
    class Boom:
        def post(self, *a, **k):
            raise TimeoutError("slow")

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler",
                        lambda: type("S", (), {"run": lambda self, key, work, **kw: work()})())
    assert expand_prompt("a boat", session=Boom(), model="m") == ""


def _tool_context(expansion, **extra):
    seen = {"prompts": [], "model_prompts": []}

    class Local:
        diffusion = True
        media_source = "local-diffusers"

    ctx = {
        "profile": None, "settings": {"local_wan_quality": True, "local_video_expand": True},
        "media_candidates": lambda kind: [("local", Local())], "chat_model": "chat:1b",
        "session": _Session(expansion), "checker": AllowChecker(), "allow_media": True,
        "user_text": "make a video of a woman on a beach", "ollama_url": "http://localhost:11434",
        **extra,
    }
    return ctx, seen


def _patch_tool(monkeypatch, seen, *, reply=LONG):
    from contextlib import nullcontext

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: type("S", (), {
        "run": lambda self, key, work, **kw: work(), "chain": lambda self, **kw: nullcontext()})())
    monkeypatch.setattr("waerhouse.media_policy.media_allowed", lambda profile: True)

    def fake(candidates, prompt, **kw):
        seen["prompts"].append(prompt)
        seen["model_prompts"].append(kw.get("model_prompt"))
        return b"v", "video/mp4", "h"

    monkeypatch.setattr("waerhouse.media_backends.generate_with_fallback", fake)


def test_tool_expands_local_video_and_passes_both_texts_to_the_checks(monkeypatch):
    from waerhouse.tools import builtin

    ctx, seen = _tool_context(LONG)
    _patch_tool(monkeypatch, seen)
    result = builtin.tool_make_media(ctx, {"prompt": "a woman on a beach", "kind": "video"})
    assert result.ran
    assert seen["prompts"] == [LONG] and seen["model_prompts"] == ["a woman on a beach"]


def test_tool_skips_expansion_for_images_off_switch_and_blocked_prompts(monkeypatch):
    from waerhouse.tools import builtin

    ctx, seen = _tool_context(LONG)
    _patch_tool(monkeypatch, seen)
    builtin.tool_make_media(ctx, {"prompt": "a woman on a beach", "kind": "image"})
    ctx["settings"] = {"local_video_expand": False}
    builtin.tool_make_media(ctx, {"prompt": "a woman on a beach", "kind": "video"})
    ctx["settings"] = {}
    builtin.tool_make_media(ctx, {"prompt": "my 16 year old on a beach", "kind": "video"})
    assert seen["prompts"] == ["a woman on a beach", "a woman on a beach", "my 16 year old on a beach"]
    assert not ctx["session"].calls  # no model call for any of the three


def test_an_expansion_that_adds_a_child_cue_is_refused_by_the_real_checks(monkeypatch):
    # the expanded text goes through prepare_generation like any prompt
    with pytest.raises(SafetyRefusal):
        prepare_generation("A little girl, 9 years old, plays on a beach", checker=AllowChecker(),
                           model_prompt="a person on a beach")
    with pytest.raises(SafetyRefusal):
        prepare_generation("a person on a beach", checker=AllowChecker(),
                           model_prompt="a 15 year old on a beach")


# --- Settings dialog ----------------------------------------------------------------------------------

def test_agent_window_has_the_wan_controls_with_defaults_and_estimate(qtbot, tmp_path, monkeypatch):
    from tests.gen_ui import agent_panel
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        _editor, dialog = agent_panel(qtbot, host)
        dialog._select_data(dialog.video_preset, "wan-1.3b")  # the 5B is the default model; these are the 1.3B's values
        assert dialog.wan_quality.isChecked() and dialog.video_expand.isChecked()
        assert (dialog.video_steps.minimum(), dialog.video_steps.maximum(), dialog.video_steps.value()) == (20, 50, 30)
        assert dialog.video_guidance.value() == 5.0 and dialog.video_shift.value() == 3.0
        assert [dialog.video_frames.itemData(i) for i in range(dialog.video_frames.count())] == [33, 49, 81]
        assert "min on a 24 GB card" in dialog.wan_estimate.text()
        dialog.video_steps.setValue(44)
        dialog.video_frames.setCurrentIndex(1)
        fields = dialog.values()
        assert fields["local_video_steps"] == 44 and fields["local_video_frames"] == 49
        assert fields["local_wan_quality"] is True and fields["local_video_flow_shift"] == 3.0
    finally:
        host.stop()
