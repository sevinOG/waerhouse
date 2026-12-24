"""Edit by default, inpaint a named region, regenerate only on an explicit ask. Mocks only: flat-colour pictures, fake
pipelines and a fake mask model; nothing runs on a GPU and no real picture is ever generated."""

from __future__ import annotations

import io
import sys
import types

import numpy as np
import pytest

from tests.test_long_video_and_wan22 import _tool_ctx, tool_env  # noqa: F401
from waerhouse import edit_intent as EI
from waerhouse.localgen import engine as eng
from waerhouse.localgen import masking
from waerhouse.tools import builtin


def _png(color="red", size=(64, 64)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _img(data: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(data)).convert("RGB")


# --- what the words mean -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,mode,region", [
    ("make it night", "edit", ""),
    ("make it brighter", "edit", ""),
    ("give her a hat", "edit", ""),
    ("make her taller", "edit", ""),
    ("change her shirt to red", "inpaint", "shirt"),
    ("fix the hands", "inpaint", "hands"),
    ("make the sky purple", "inpaint", "sky"),
    ("make her hair blonde", "inpaint", "hair"),
    ("change his jacket color to blue please", "inpaint", "jacket"),
    ("Make her shirt red and her hair longer", "inpaint", "shirt, hair"),
    ("only the hair, make it blonde", "inpaint", "hair"),
    ("make a new one", "regenerate", ""),
    ("regenerate from scratch", "regenerate", ""),
    ("start over, a beach this time", "regenerate", ""),
    ("can you make another one", "regenerate", ""),
])
def test_the_users_words_decide_the_mode(text, mode, region):
    plan = EI.decide(text)
    assert (plan.mode, plan.region) == (mode, region)


def test_strengths_default_bump_and_setting():
    assert EI.DEFAULT_EDIT_STRENGTH == 0.5 and eng.EDIT_STRENGTH == 0.5
    assert EI.decide("make it night").strength == 0.5
    assert EI.decide("turn it into an anime painting").strength == 0.7  # big change: a little more freedom
    assert EI.decide("make it night", base_strength=0.3).strength == 0.3
    assert EI.decide("change her shirt to red").strength == 0.9  # inside the mask only
    assert EI.clamp_strength(5) == 0.9 and EI.clamp_strength("x") == 0.5 and EI.clamp_strength(0.05) == 0.2


def test_the_model_cannot_regenerate_what_the_user_asked_to_edit():
    plan = EI.decide("make it night", requested="regenerate")
    assert plan.mode == "edit" and plan.overridden == "regenerate-not-asked"
    assert EI.decide("tweak it", requested="inpaint", region="her shirt").region == "shirt"
    assert EI.decide("tweak it", requested="inpaint").mode == "edit"  # no region: a plain edit
    assert EI.decide("make it night", has_source=False).mode == "regenerate"  # nothing to edit: a new one


# --- the make_media tool -------------------------------------------------------------------------------------------


class _Img:
    """A fake local image backend that records the source and the edit options it was given."""
    media_source = "local-diffusers"
    diffusion = True

    def __init__(self):
        self.calls = []

    def can_edit(self, kind):
        return True

    def generate_image(self, prompt, aspect="", source=None, edit=None):
        self.calls.append({"source": source, "edit": edit})
        return _png("blue"), "image/png"


def _ctx(prov, media=None, user_text="make it night", **extra):
    ctx = _tool_ctx(prov, user_text=user_text)
    ctx["media_candidates"] = lambda kind: [("local", prov)]
    ctx["load_media"] = lambda mid: media[mid] if mid in (media or {}) else (_ for _ in ()).throw(KeyError(mid))
    ctx.update(extra)
    return ctx


def test_a_reply_is_an_edit_with_the_agents_strength(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png(), "image/png")}, reply_media_id="m1")
    ctx["settings"] = {"local_edit_strength": 0.35}
    result = builtin.tool_make_media(ctx, {"prompt": "the scene at night", "kind": "image"})
    call = prov.calls[0]
    assert call["source"] == _png() and call["edit"]["mode"] == "edit" and call["edit"]["strength"] == 0.35
    assert call["edit"]["base_strength"] == 0.35
    assert result.meta["mode"] == "edit" and "kept close" in result.for_model


def test_regenerate_from_the_model_alone_still_edits(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png(), "image/png")}, reply_media_id="m1")
    builtin.tool_make_media(ctx, {"prompt": "night", "kind": "image", "mode": "regenerate"})
    assert prov.calls[0]["source"] == _png() and prov.calls[0]["edit"]["mode"] == "edit"


def test_an_explicit_new_one_drops_the_source(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png(), "image/png")}, user_text="make a new one, a beach at night", reply_media_id="m1")
    result = builtin.tool_make_media(ctx, {"prompt": "a beach at night", "kind": "image", "source_media_id": "m1"})
    assert prov.calls[0]["source"] is None and result.meta["mode"] == "regenerate"
    assert "from scratch" in result.for_model


def test_a_named_part_is_an_inpaint(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png(), "image/png")}, user_text="change her shirt to red", reply_media_id="m1")
    result = builtin.tool_make_media(ctx, {"prompt": "her shirt red", "kind": "image"})
    edit = prov.calls[0]["edit"]
    assert (edit["mode"], edit["region"], edit["strength"]) == ("inpaint", "shirt", 0.9)
    assert edit["base_strength"] == 0.5
    assert "changing only: shirt" in result.for_model


def test_change_wording_without_a_reply_edits_the_newest_media(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m7": (_png("green"), "image/png")}, latest_media=lambda: "m7")
    builtin.tool_make_media(ctx, {"prompt": "the same scene at night", "kind": "image"})
    assert prov.calls[0]["source"] == _png("green")


def test_a_fresh_request_without_a_reply_does_not_pick_up_old_media(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m7": (_png("green"), "image/png")}, user_text="draw a castle", latest_media=lambda: "m7")
    builtin.tool_make_media(ctx, {"prompt": "a castle", "kind": "image"})
    assert prov.calls[0]["source"] is None


def test_a_made_up_id_falls_back_to_the_reply_target(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png(), "image/png")}, reply_media_id="m1")
    result = builtin.tool_make_media(ctx, {"prompt": "night", "kind": "image", "source_media_id": "msg-123"})
    assert prov.calls[0]["source"] == _png() and "couldn't find" not in result.for_model


def test_a_backend_without_edit_options_still_gets_the_source(tool_env):
    class Old(_Img):
        def generate_image(self, prompt, aspect="", source=None):
            self.calls.append({"source": source})
            return _png("blue"), "image/png"

    prov = Old()
    builtin.tool_make_media(_ctx(prov, {"m1": (_png(), "image/png")}, reply_media_id="m1"),
                            {"prompt": "night", "kind": "image"})
    assert prov.calls[0]["source"] == _png()


def test_tool_schema_and_prompts_say_edit_is_the_default():
    from waerhouse.capabilities import media_text
    from waerhouse.tools import registry

    builtin.install()
    tool = registry.get("make_media")
    props = tool.parameters["properties"]
    assert props["mode"]["enum"] == ["edit", "inpaint", "regenerate"] and "region" in props
    assert "EDITS it by default" in tool.description
    text = media_text({"image": {"provider": "local", "model": "Chroma"}})
    assert "regenerate" in text and "source_media_id" in text


# --- the engine: edit, inpaint, fallbacks ----------------------------------------------------------------------------


class _Pipe:
    """A fake image-to-image / inpainting pipeline: returns a flat blue picture and records its arguments."""
    _callback_tensor_inputs = ["latents"]

    def __init__(self):
        self.seen = {}

    def __call__(self, prompt=None, image=None, mask_image=None, strength=None, num_inference_steps=None,
                  guidance_scale=None, width=None, height=None, **kw):
        from PIL import Image

        self.seen = {"image": image, "mask": mask_image, "strength": strength}
        return types.SimpleNamespace(images=[Image.new("RGB", (width, height), "blue")])


def _left_half(image, phrases):
    """A fake mask model: every phrase is found in the left half of the picture."""
    out = []
    for _phrase in phrases:
        arr = np.zeros((32, 32), dtype=np.float32)
        arr[:, :16] = 0.9
        out.append(arr)
    return out


@pytest.fixture
def seg(monkeypatch):
    monkeypatch.setattr(masking, "SEGMENTER_FACTORY", lambda: _left_half)
    return _left_half


def _edit(e, preset, steps=20):
    pipe, call = e._edit_call(object(), preset, {"prompt": "p", "num_inference_steps": steps, "guidance_scale": 3})
    return pipe, call


def _run(e, preset, steps=20):
    pipe, call = _edit(e, preset, steps)
    return pipe, call, e._run_pipe(pipe, "image", preset, "p", dict(call))


def test_inpaint_changes_only_the_masked_part(monkeypatch, seg):
    inpaint = _Pipe()
    monkeypatch.setattr(eng, "_make_inpaint", lambda pipe: inpaint)
    monkeypatch.setattr(eng, "_make_i2i", lambda pipe: pytest.fail("the inpainting pipeline should be used"))
    e = eng.LocalMediaEngine()
    preset = {"source": _png("red", (256, 256)), "size": 256, "multiple": 16,
              **eng.edit_options({"mode": "inpaint", "region": "shirt", "strength": 0.9, "base_strength": 0.5})}
    pipe, call, data = _run(e, preset)
    assert pipe is inpaint and call["strength"] == 0.9 and call["mask_image"] is not None
    out = np.asarray(_img(data))
    assert tuple(out[128, 10]) == (0, 0, 255)       # inside the region: the new picture
    assert tuple(out[128, 250]) == (255, 0, 0)      # outside: exactly the original
    assert "_composite" not in preset


def test_without_an_inpaint_pipeline_a_masked_image_to_image_is_composited(monkeypatch, seg):
    i2i = _Pipe()
    monkeypatch.setattr(eng, "_make_inpaint", lambda pipe: None)
    monkeypatch.setattr(eng, "_make_i2i", lambda pipe: i2i)
    e = eng.LocalMediaEngine()
    preset = {"source": _png("red", (256, 256)), "size": 256, "multiple": 16,
              **eng.edit_options({"mode": "inpaint", "region": "sky", "strength": 0.9, "base_strength": 0.5})}
    pipe, call, data = _run(e, preset)
    assert pipe is i2i and "mask_image" not in call and call["strength"] == 0.9
    out = np.asarray(_img(data))
    assert tuple(out[128, 10]) == (0, 0, 255) and tuple(out[128, 250]) == (255, 0, 0)


def test_no_mask_model_means_a_light_whole_picture_edit_with_a_note(monkeypatch):
    monkeypatch.setattr(masking, "SEGMENTER_FACTORY", None)
    monkeypatch.setattr("waerhouse.localgen.models.preset_ready", lambda preset, root=None: False)
    i2i = _Pipe()
    monkeypatch.setattr(eng, "_make_i2i", lambda pipe: i2i)
    monkeypatch.setattr(eng, "_make_inpaint", lambda pipe: pytest.fail("no mask: no inpainting"))
    e = eng.LocalMediaEngine()
    preset = {"source": _png(), "size": 256, "multiple": 16,
              **eng.edit_options({"mode": "inpaint", "region": "shirt", "strength": 0.9, "base_strength": 0.45})}
    _pipe, call = _edit(e, preset)
    assert call["strength"] == 0.45 and "mask_image" not in call and "_composite" not in preset
    assert "mask model isn't downloaded" in e.last_note


def test_a_region_the_mask_model_cannot_find_is_a_plain_edit(monkeypatch):
    monkeypatch.setattr(masking, "SEGMENTER_FACTORY", lambda: (lambda image, phrases: [np.zeros((8, 8), np.float32)]))
    monkeypatch.setattr(eng, "_make_i2i", lambda pipe: _Pipe())
    e = eng.LocalMediaEngine()
    preset = {"source": _png(), "size": 256, "multiple": 16,
              **eng.edit_options({"mode": "inpaint", "region": "dragon", "strength": 0.9, "base_strength": 0.5})}
    _pipe, call = _edit(e, preset)
    assert call["strength"] == 0.5 and "couldn't find dragon" in e.last_note


def test_a_mask_over_nearly_everything_is_not_used(monkeypatch):
    from PIL import Image

    monkeypatch.setattr(masking, "SEGMENTER_FACTORY", lambda: (lambda image, phrases: [np.ones((8, 8), np.float32)]))
    assert masking.region_mask(Image.new("RGB", (64, 64), "red"), "everything there") is None


def test_the_mask_is_feathered_and_unions_several_regions(monkeypatch):
    from PIL import Image

    def two(image, phrases):
        out = []
        for i, _p in enumerate(phrases):
            arr = np.zeros((32, 32), np.float32)
            arr[:8, :8] = 0.8 if i == 0 else 0.0
            arr[-8:, -8:] = 0.8 if i == 1 else 0.0
            out.append(arr)
        return out

    monkeypatch.setattr(masking, "SEGMENTER_FACTORY", lambda: two)
    mask = masking.region_mask(Image.new("RGB", (128, 128), "red"), "shirt, hair")
    arr = np.asarray(mask)
    assert arr[5, 5] > 200 and arr[122, 122] > 200 and arr[64, 64] == 0
    assert 0 < arr[40, 5] < 255 or 0 < arr[34, 5] < 255  # a soft edge, not a hard cut


def test_plain_edit_uses_the_edit_strength(monkeypatch):
    i2i = _Pipe()
    monkeypatch.setattr(eng, "_make_i2i", lambda pipe: i2i)
    e = eng.LocalMediaEngine()
    preset = {"source": _png(), "size": 256, "multiple": 16, **eng.edit_options({"mode": "edit", "strength": 0.4})}
    _pipe, call = _edit(e, preset)
    assert call["strength"] == 0.4 and preset["edit_mode"] == "edit"
    _pipe, turbo = _edit(e, dict(preset), steps=1)
    assert turbo["strength"] == 0.95  # a one-step model still needs nearly full strength to run


def test_edit_options_take_the_agent_setting_when_none_given(monkeypatch):
    monkeypatch.setattr(eng, "_settings", lambda: {"local_edit_strength": 0.3})
    row = eng.edit_options({})
    assert row["edit_mode"] == "edit" and row["edit_strength"] == 0.3 and row["edit_region"] == ""
    assert eng.edit_options({"mode": "inpaint"})["edit_mode"] == "edit"  # inpaint needs a region


class _FakeDiffusers(types.ModuleType):
    pass


def test_chroma_gets_its_own_img2img_and_inpaint_classes(monkeypatch):
    fake = _FakeDiffusers("diffusers")

    class _Auto:
        @staticmethod
        def from_pipe(pipe):
            raise ValueError("not in the auto mapping")

    made = []

    def variant(name):
        return type(name, (), {"from_pipe": staticmethod(lambda pipe: made.append(name) or name)})

    fake.AutoPipelineForImage2Image = _Auto
    fake.AutoPipelineForInpainting = _Auto
    fake.ChromaImg2ImgPipeline = variant("ChromaImg2ImgPipeline")
    fake.ChromaInpaintPipeline = variant("ChromaInpaintPipeline")
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    ChromaPipeline = type("ChromaPipeline", (), {})
    assert eng._make_i2i(ChromaPipeline()) == "ChromaImg2ImgPipeline"
    assert eng._make_inpaint(ChromaPipeline()) == "ChromaInpaintPipeline"
    assert eng._make_i2i(type("OddPipeline", (), {})()) is None


def test_generate_image_carries_the_edit_to_the_preset_and_the_worker_request(monkeypatch):
    seen = {}
    e = eng.LocalMediaEngine()
    monkeypatch.setattr(e, "_fallback_image", lambda preset: preset)
    monkeypatch.setattr(e, "_generate", lambda kind, preset, prompt, **kw: seen.update(preset) or b"png")
    e.generate_image("p", source=_png(), edit={"mode": "inpaint", "region": "sky", "strength": 0.9, "base_strength": 0.5})
    assert (seen["edit_mode"], seen["edit_region"], seen["edit_strength"], seen["edit_base_strength"]) == \
        ("inpaint", "sky", 0.9, 0.5)


def test_worker_passes_the_edit_to_the_engine(monkeypatch, tmp_path):
    from waerhouse.localgen import worker

    got = {}

    class FakeEngine:
        last_mode = last_mode_label = mode_reason = last_note = ""

        def generate_image(self, prompt, aspect="", allow_download=False, **kw):
            got.update(kw)
            return b"png"

        def unload(self):
            pass

        @classmethod
        def reset(cls):
            pass

    for name in ("IN_WORKER", "REAL_FREE_HINT", "WORKDIR"):
        if hasattr(eng, name):
            monkeypatch.setattr(eng, name, getattr(eng, name))  # the worker sets these: restored afterwards
    monkeypatch.setattr(eng, "LocalMediaEngine", FakeEngine)
    src = tmp_path / "source.bin"
    src.write_bytes(_png())
    out = tmp_path / "out.bin"
    result = worker.run({"kind": "image", "prompt": "p", "out": str(out), "source": str(src),
                         "edit": {"mode": "inpaint", "region": "sky", "strength": 0.9}})
    assert result["ok"] and got["source"] == _png() and got["edit"]["region"] == "sky"


# --- settings ------------------------------------------------------------------------------------------------------


def test_edit_strength_is_an_agent_setting():
    from waerhouse.localgen.gen_settings import GEN_DEFAULTS, GEN_KEYS, normalize_gen

    assert "local_edit_strength" in GEN_KEYS and GEN_DEFAULTS["local_edit_strength"] == 0.5
    assert normalize_gen({"local_edit_strength": 3})["local_edit_strength"] == 0.9
    assert normalize_gen({})["local_edit_strength"] == 0.5


def test_gen_panel_round_trips_edit_strength(qtbot):
    from waerhouse.ui.gen_panel import GenerationPanel

    panel = GenerationPanel()
    qtbot.addWidget(panel)
    panel.load({"local_edit_strength": 0.35})
    assert abs(panel.edit_strength.value() - 0.35) < 1e-6
    panel.edit_strength.setValue(0.6)
    assert panel.values()["local_edit_strength"] == 0.6


def test_mask_model_preset_and_download_kind():
    from waerhouse.host.server import Host
    from waerhouse.localgen.models import MASK_PRESETS

    row = MASK_PRESETS["clipseg"]
    assert row["repo"] == "CIDAS/clipseg-rd64-refined" and row["size_gb"] == 0.6 and row["licence"] == "Apache-2.0"
    assert "model.safetensors" in row["patterns"][row["repo"]] and "pytorch_model.bin" not in row["patterns"][row["repo"]]
    assert Host._preset_for("mask", {}, 24.0, "")["id"] == "clipseg"
    assert Host._download_settings({"a": 1}, "mask", "clipseg", None) == {"a": 1}


def test_mask_state_points_at_the_download_button(monkeypatch):
    monkeypatch.setattr(masking, "SEGMENTER_FACTORY", None)
    monkeypatch.setattr("waerhouse.localgen.models.preset_ready", lambda preset, root=None: False)
    state, words = masking.mask_state()
    assert state == "download" and "Download" in words and "0.6 GB" in words
