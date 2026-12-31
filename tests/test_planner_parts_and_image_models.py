"""Part planning (explicit `parts`, per-part length told to the agent) and the Chroma / Z-Image Turbo presets,
the 5B default and the installed-model fallbacks. Mock tests only: no model is loaded or downloaded."""
import types

import pytest

from waerhouse.localgen import engine as eng
from waerhouse.localgen import longvideo as LV
from waerhouse.localgen import models as M
from waerhouse.tools import builtin as B


# --- the planner -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("make a two part video of a cat", 2), ("a 3 part clip", 3), ("4 parts please", 4), ("a four-segment video", 4),
    ("make a 6s video", None), ("10 seconds in 5 parts", 5), ("", None),
])
def test_parse_parts(text, expected):
    assert LV.parse_parts(text) == expected


def test_explicit_parts_are_honoured_exactly():
    plan = LV.plan_video(None, {}, safe_mode=True, fps=24, full_cap=121, parts=2)
    assert plan.parts == 2 and plan.parts_asked == 2
    assert plan.seconds == pytest.approx(2 * 49 / 24, abs=0.1)  # the 49-frame cap in safe mode: ~2 s each
    assert 1.9 < plan.part_seconds < 2.2


def test_parts_with_a_length_split_that_length_over_exactly_those_parts():
    plan = LV.plan_video(10, {}, safe_mode=False, fps=24, full_cap=121, parts=5)
    assert plan.parts == 5 and abs(plan.seconds - 10) < 0.6 and 1.8 < plan.part_seconds < 2.3


def test_seconds_alone_uses_the_fewest_parts_the_real_part_length_allows():
    # 6 s on the 5B in safe mode (49 frames at 24 fps = 2.04 s a run): 3 parts, not 10
    assert LV.plan_video(6, {}, safe_mode=True, fps=24, full_cap=121).parts == 3
    assert LV.plan_video(6, {}, safe_mode=False, fps=24, full_cap=121).parts == 2  # 121 frames = 5 s a run
    assert LV.plan_video(4, {}, safe_mode=False, fps=24, full_cap=121).parts == 1
    assert LV.plan_video(15, {}, safe_mode=False, fps=16, full_cap=81).parts == 3


def test_parts_that_cannot_reach_the_length_say_so_and_too_many_parts_are_clamped():
    short = LV.plan_video(20, {}, safe_mode=True, fps=24, full_cap=121, parts=2)
    assert short.parts == 2 and short.notes and "at most" in " ".join(short.notes)
    many = LV.plan_video(None, {}, safe_mode=True, fps=24, full_cap=121, parts=99)
    assert many.parts == 9 and any("more than" in n for n in many.notes)  # 12 clamped, then 20 s allowed
    assert any("longest video allowed" in n for n in many.notes)
    assert "Note:" in LV.describe_plan(many, {"fps": 24})


def test_describe_plan_states_the_per_part_length():
    text = LV.describe_plan(LV.plan_video(6, {}, safe_mode=True, fps=24, full_cap=121), {"fps": 24})
    assert "3 parts of about 2.0 s each" in text


# --- which words win -------------------------------------------------------------------------------------------

class _Local:
    def video_plan_info(self):
        return {"fps": 24, "frames_max": 121}


def _plan(user_text, arguments, prompt=""):
    return B._long_video_plan({"settings": {}}, [("local", _Local())], "video", prompt, user_text, arguments)


def test_two_part_request_is_two_parts_even_if_the_agent_guessed_a_length():
    plan = _plan("make me a two part video of a boat", {"seconds": 10})
    assert plan.parts == 2


def test_a_named_length_without_parts_uses_seconds_and_the_fewest_parts():
    plan = _plan("make a 6s video of a boat", {})
    assert abs(plan.seconds - 6) < 1.5 and plan.parts <= 3


def test_agent_parts_argument_is_used_when_the_user_did_not_say_parts():
    assert _plan("make a video of a boat", {"parts": 3}).parts == 3
    assert _plan("make a video of a boat", {}) is None  # no length, no parts: one ordinary run


# --- the tool description and the result tell the agent the real numbers -------------------------------------

def test_tool_spec_carries_the_real_part_length(monkeypatch):
    monkeypatch.setattr(B, "video_limits", lambda settings=None: {
        "model": "Wan 2.2 5B", "part_seconds": 2.0, "cap_frames": 49, "fps": 24, "max_seconds": 20, "slowmo": 1, "safe": True})
    spec = [{"function": {"name": "make_media", "description": "Make media.",
                          "parameters": {"type": "object", "properties": {"kind": {"type": "string"}}}}}]
    out = B.media_tool_specs(spec, {})[0]["function"]
    text = out["description"]
    assert "Wan 2.2 5B" in text and "2 s each" in text and "49 frames at 24 fps" in text and "GPU safe mode" in text
    assert "pass `parts` with exactly that number" in text
    assert set(out["parameters"]["properties"]) >= {"kind", "seconds", "parts"}
    assert "2 s" in out["parameters"]["properties"]["parts"]["description"]


def test_made_text_tells_the_model_the_real_length_and_part_count():
    plan = LV.plan_video(6, {}, safe_mode=True, fps=24, full_cap=121)
    text = B._made_text("video", plan, {"settings": {}}, [])
    assert "3 parts" in text and "2.0 s each" in text
    assert B._made_text("image", None, {}, []) == "Made the image; the room shows it."


# --- Chroma and Z-Image Turbo presets ------------------------------------------------------------------------

def test_the_new_image_models_have_their_own_quality_presets_and_downloads():
    chroma = M.image_preset({"local_image_preset": "chroma1-hd"})
    assert chroma["repo"] == "lodestones/Chroma1-HD" and chroma["family"] == "chroma"
    assert (chroma["steps"], chroma["guidance"], chroma["size"]) == (40, 3.0, 1024)
    assert chroma["negative_prompt"] and "child" in chroma["negative_prompt"]
    zimage = M.image_preset({"local_image_preset": "z-image-turbo"})
    assert zimage["repo"] == "Tongyi-MAI/Z-Image-Turbo" and zimage["family"] == "zimage"
    assert (zimage["steps"], zimage["guidance"], zimage["size"]) == (9, 0.0, 1024)
    assert chroma["size_gb"] == 27.5 and zimage["size_gb"] == 32.9
    # SDXL stays as it was
    assert M.image_preset({})["id"] == "sdxl-base" and "family" not in M.image_preset({})


def test_image_quality_settings_are_clamped_per_model():
    got = M.normalize_image_quality({"local_chroma_steps": 500, "local_chroma_guidance": 99, "local_chroma_size": 1100,
                                     "local_zimage_guidance": 5.0, "local_zimage_steps": 1})
    assert got["local_chroma_steps"] == 50 and got["local_chroma_guidance"] == 7.0 and got["local_chroma_size"] == 1024
    assert got["local_zimage_guidance"] == 0.0 and got["local_zimage_steps"] == 4  # Z-Image Turbo never uses CFG
    preset = M.image_preset({"local_image_preset": "chroma1-hd", "local_chroma_steps": 30, "local_chroma_size": 768})
    assert preset["steps"] == 30 and preset["size"] == 768


def test_chroma_download_skips_the_single_file_copy_and_zimage_takes_everything_it_needs():
    patterns = M.patterns_for("lodestones/Chroma1-HD")
    assert "transformer/*.safetensors" in patterns and "*.safetensors" not in patterns
    from fnmatch import fnmatch

    assert not any(fnmatch("Chroma1-HD.safetensors", p) for p in patterns)
    assert any(fnmatch("transformer/diffusion_pytorch_model-00001-of-00002.safetensors", p) for p in patterns)
    assert any(fnmatch("text_encoder/model-00001-of-00002.safetensors", p) for p in patterns)
    assert any(fnmatch("tokenizer/spiece.model", p) for p in patterns)
    assert any(fnmatch("model_index.json", p) for p in patterns)
    z = M.patterns_for("Tongyi-MAI/Z-Image-Turbo")
    assert any(fnmatch("transformer/diffusion_pytorch_model-00001-of-00003.safetensors", p) for p in z)


def test_estimates_for_the_new_models():
    chroma = M.image_preset({"local_image_preset": "chroma1-hd"})
    zimage = M.image_preset({"local_image_preset": "z-image-turbo"})
    assert M.estimate_image_vram_gb(chroma) <= 22 and M.estimate_image_vram_gb(zimage) <= 16
    assert M.estimate_image_vram_gb(chroma, card_gb=48) == chroma["vram_gb"]  # a big card keeps it all on the GPU
    assert M.estimate_image_seconds(zimage) < M.estimate_image_seconds(chroma)
    small = M.image_preset({"local_image_preset": "chroma1-hd", "local_chroma_size": 768})
    assert M.estimate_image_seconds(small) < M.estimate_image_seconds(chroma)


def test_the_engine_gives_the_new_pipes_their_own_settings(monkeypatch):
    class Pipe:
        _callback_tensor_inputs = ["latents"]
        kwargs = None

        def __call__(self, **kwargs):
            Pipe.kwargs = kwargs
            return types.SimpleNamespace(images=[types.SimpleNamespace(save=lambda buf, format=None: buf.write(b"png"))])

    for key, steps, cfg, neg in (("chroma1-hd", 40, 3.0, True), ("z-image-turbo", 9, 0.0, False)):
        preset = {**M.image_preset({"local_image_preset": key}), "kind": "image"}
        eng.LocalMediaEngine()._invoke(Pipe(), "image", preset, "a red barn", "16:9")
        kw = Pipe.kwargs
        assert kw["num_inference_steps"] == steps and kw["guidance_scale"] == cfg
        assert (kw["width"] % 16, kw["height"] % 16) == (0, 0) and kw["width"] > kw["height"]
        assert ("negative_prompt" in kw) is neg


# --- default video model and the installed-model fallbacks --------------------------------------------------------

def test_the_5b_is_the_default_video_model_and_small_cards_get_the_1_3b():
    assert M.DEFAULT_VIDEO == "wan-2.2-ti2v-5b"
    assert M.video_preset({}, 24)["id"] == "wan-2.2-ti2v-5b"
    assert M.video_preset({}, 12)["id"] == "wan-1.3b"
    from waerhouse.store import Store

    assert Store.__init__ is not None  # the store default is checked below with a real store


def test_store_defaults_to_the_5b_and_the_new_quality_keys(tmp_path):
    from waerhouse.store import Store

    s = Store(tmp_path / "data").generation_snapshot()
    assert s["local_video_preset"] == "wan-2.2-ti2v-5b"
    assert (s["local_chroma_steps"], s["local_chroma_guidance"], s["local_zimage_steps"], s["local_zimage_guidance"]) == (40, 3.0, 9, 0.0)


def _engine(monkeypatch, installed, selected, vram=24):
    monkeypatch.setattr(eng, "_vram_gb", lambda: vram)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_video_preset": selected, "local_image_preset": selected})
    e = eng.LocalMediaEngine()
    e.ready = lambda preset: str(preset.get("id")) in installed
    return e


def test_missing_video_model_falls_back_to_whichever_is_installed(monkeypatch):
    e = _engine(monkeypatch, {"wan-1.3b"}, "wan-2.2-ti2v-5b")
    preset = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b"}, 24)
    got = e._fallback_video(preset)
    assert got["id"] == "wan-1.3b" and "Wan 2.2 5B isn't downloaded" in e.last_note and "Wan 1.3B" in e.last_note
    e = _engine(monkeypatch, {"wan-2.2-ti2v-5b"}, "wan-1.3b")  # the 1.3B was removed: the 5B stands in
    got = e._fallback_video(M.video_preset({"local_video_preset": "wan-1.3b"}, 24))
    assert got["id"] == "wan-2.2-ti2v-5b" and got["family"] == "wan22" and "Wan 1.3B isn't downloaded" in e.last_note
    e = _engine(monkeypatch, {"wan-2.2-ti2v-5b"}, "wan-2.2-ti2v-5b")
    assert e._fallback_video(M.video_preset({}, 24))["id"] == "wan-2.2-ti2v-5b" and e.last_note == ""


def test_nothing_installed_keeps_the_download_it_error(monkeypatch):
    e = _engine(monkeypatch, set(), "wan-2.2-ti2v-5b")
    preset = M.video_preset({}, 24)
    assert e._fallback_video(preset)["id"] == "wan-2.2-ti2v-5b"
    with pytest.raises(eng.ModelMissing):
        e._ensure_weights(preset, allow_download=False, progress_cb=None)


def test_a_card_too_small_for_the_5b_does_not_fall_back_to_it(monkeypatch):
    e = _engine(monkeypatch, {"wan-2.2-ti2v-5b"}, "wan-1.3b", vram=12)
    got = e._fallback_video(M.video_preset({"local_video_preset": "wan-1.3b"}, 12))
    assert got["id"] == "wan-1.3b" and e.last_note == ""


def test_missing_image_model_falls_back_to_an_installed_one_with_a_note(monkeypatch):
    e = _engine(monkeypatch, {"sdxl-base"}, "chroma1-hd")
    got = e._fallback_image(M.image_preset({"local_image_preset": "chroma1-hd"}))
    assert got["id"] == "sdxl-base" and "Chroma isn't downloaded" in e.last_note
    e = _engine(monkeypatch, {"chroma1-hd"}, "sdxl-base")  # SDXL removed later: Chroma stands in
    got = e._fallback_image(M.image_preset({}))
    assert got["id"] == "chroma1-hd" and "SDXL isn't downloaded" in e.last_note


# --- the dialog keeps every model with a working Download button -------------------------------------------------

def test_agent_window_lists_every_model_with_download_buttons_and_image_quality_rows(qtbot, tmp_path, monkeypatch):
    from tests.gen_ui import agent_panel
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        editor, d = agent_panel(qtbot, host, {
            "installed": True, "gpu": {"name": "Radeon", "vram_gb": 24}, "free_disk_gb": 200,
            "models_drive": "C:", "gpu_safe_mode": False,
            "present": {"image": {"sdxl-base": True, "chroma1-hd": False, "z-image-turbo": False},
                        "video": {"wan-1.3b": False, "wan-2.2-ti2v-5b": True}}})
        editor.show()
        d._select_data(d.image_preset, "sdxl-base")
        images = [d.image_preset.itemData(i) for i in range(d.image_preset.count())]
        assert {"sdxl-base", "sdxl-turbo", "sdxl-lightning", "chroma1-hd", "z-image-turbo"} <= set(images)
        videos = [d.video_preset.itemData(i) for i in range(d.video_preset.count())]
        assert videos[:2] == ["wan-2.2-ti2v-5b", "wan-1.3b"]
        # 1.3B was removed: still selectable, and its Download button works
        d.video_preset.setCurrentIndex(videos.index("wan-1.3b"))
        assert d.download_video.isEnabled() and "Download video model" in d.download_video.text()
        d.video_preset.setCurrentIndex(videos.index("wan-2.2-ti2v-5b"))
        assert not d.download_video.isEnabled()
        # image model rows
        assert not d.image_steps.isVisibleTo(editor)
        d.image_preset.setCurrentIndex(images.index("chroma1-hd"))
        assert d.image_steps.isVisibleTo(editor) and (d.image_steps.value(), d.image_guidance.value()) == (40, 3.0)
        assert d.image_guidance.isEnabled() and "27.5" in d.download_image.text() and d.download_image.isEnabled()
        assert "GB of video memory" in d.image_estimate.text()
        d.image_steps.setValue(30)
        d.image_preset.setCurrentIndex(images.index("z-image-turbo"))
        assert (d.image_steps.value(), d.image_guidance.value()) == (9, 0.0) and not d.image_guidance.isEnabled()
        assert "32.9" in d.download_image.text()
        fields = d.values()
        assert fields["local_chroma_steps"] == 30 and fields["local_zimage_steps"] == 9
        assert fields["local_image_preset"] == "z-image-turbo"
        d.image_preset.setCurrentIndex(images.index("sdxl-base"))
        assert not d.image_steps.isVisibleTo(editor) and not d.download_image.isEnabled()
    finally:
        host.stop()


# --- 5B resolution, safe-mode frame cap by size, sliced attention, step log -------------------------------------

def test_safe_mode_cap_for_the_5b_follows_the_picture_size():
    low = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b"}, 24)
    high = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p"}, 24)
    assert (low["width"], low["height"]) == (480, 832) and low["resolution"] == "480p"  # 832x480 landscape
    assert (high["width"], high["height"]) == (704, 1280)
    assert M.safe_cap_frames(high) == 49  # the size that never got through one part keeps its 49 frames
    assert M.safe_cap_frames(low) == 121  # 5 s in one run at 480p
    assert M.safe_cap_frames(M.video_preset({"local_video_preset": "wan-1.3b"}, 24)) == 49
    assert M.normalize_video_quality({"local_wan22_resolution": "4k"})["local_wan22_resolution"] == "480p"


def test_a_short_request_is_exactly_one_part_at_480p_and_the_planner_uses_the_size_cap():
    preset = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b"}, 24)
    cap = M.safe_cap_frames(preset)
    for seconds in (2, 3, 4, 5):
        plan = LV.plan_video(seconds, {}, safe_mode=True, fps=24, full_cap=121, safe_cap=cap)
        assert plan.parts == 1 and not plan.chained, seconds
    assert LV.plan_video(6, {}, safe_mode=True, fps=24, full_cap=121, safe_cap=cap).parts == 2
    # at 720p, the 49-frame cap: 2 s is one part, 3 s is two
    assert LV.plan_video(2, {}, safe_mode=True, fps=24, full_cap=121, safe_cap=49).parts == 1
    assert LV.plan_video(3, {}, safe_mode=True, fps=24, full_cap=121, safe_cap=49).parts == 2


def test_engine_frames_follow_the_size_cap(monkeypatch):
    monkeypatch.setattr(eng, "gpu_safe_mode", lambda: True)
    low = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b"}, 24)
    assert eng._frames(low) == 121
    assert eng._frames(M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p"}, 24)) == 49


def test_sliced_attention_gives_the_same_numbers_and_only_slices_big_matrices():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    original = F.scaled_dot_product_attention
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[0].shape[-2])
        return original(*args, **kwargs)

    try:
        F.scaled_dot_product_attention = spy
        assert eng.install_sliced_attention(threshold=1000, chunk_bytes=4096)
        assert not eng.install_sliced_attention()  # once
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 2, 300, 16) for _ in range(3))
        mask = torch.rand(1, 1, 300, 300) > 0.2
        for m in (None, mask):
            got = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
            want = original(q, k, v, attn_mask=m)
            assert torch.allclose(got, want, atol=1e-5)
        assert len(calls) > 2 and max(calls) < 300  # the big one was cut into slices
        calls.clear()
        small = torch.randn(1, 2, 4, 16)
        F.scaled_dot_product_attention(small, small, small)
        assert calls == [4]
        causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert torch.allclose(causal, original(q, k, v, is_causal=True), atol=1e-5)
    finally:
        F.scaled_dot_product_attention = original


def test_step_log_lines_carry_time_per_step(monkeypatch):
    lines = []
    monkeypatch.setattr(eng, "log_vram", lambda label, **kw: lines.append((label, kw)))
    pipe = types.SimpleNamespace(_num_timesteps=50)
    import time as _time

    clock = [1000.0]

    def fake_time():  # a clock that moves 2 s per reading, so "time per step" is never 0 on a coarse clock
        clock[0] += 2.0
        return clock[0]

    monkeypatch.setattr(_time, "time", fake_time)
    for step in range(0, 11):
        eng._log_step(pipe, step)
    labels = [l for l, _ in lines]
    assert labels[0] == "step 1/50" and any(l.startswith("step 5/50") and "per step" in l for l in labels)
    assert any(l.startswith("step 10/50") for l in labels)


# --- load-state log, explicit dtypes, the weights-fit guard, and the sliced attention in the worker's 5B path ---------

def _torch_modules():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class Transformer(nn.Module):
        _keep_in_fp32_modules = ["norm"]

        def __init__(self, dtype):
            super().__init__()
            self.proj = nn.Linear(8, 8).to(dtype)
            self.norm = nn.LayerNorm(8).to(torch.float32)

    class Plain(nn.Module):
        def __init__(self, dtype):
            super().__init__()
            self.w = nn.Linear(4, 4).to(dtype)

    return torch, Transformer, Plain


def test_enforce_dtypes_fixes_a_float32_transformer_and_leaves_the_rest():
    torch, Transformer, Plain = _torch_modules()
    pipe = types.SimpleNamespace(transformer=Transformer(torch.float32), text_encoder=Plain(torch.bfloat16),
                                 vae=Plain(torch.bfloat16))
    preset = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b"}, 24)
    before = eng.component_report(pipe)
    assert before["transformer"]["dtype"] == "float32" and before["vae"]["dtype"] == "bfloat16"
    changed = eng.enforce_dtypes(pipe, torch.bfloat16, preset)
    assert any(c.startswith("transformer") for c in changed) and any(c.startswith("vae") for c in changed)
    assert pipe.transformer.proj.weight.dtype == torch.bfloat16
    assert pipe.transformer.norm.weight.dtype == torch.float32  # kept in float32 on purpose
    assert pipe.text_encoder.w.weight.dtype == torch.bfloat16 and pipe.vae.w.weight.dtype == torch.float32  # Wan VAE is fp32
    assert eng.enforce_dtypes(pipe, torch.bfloat16, preset) == []  # nothing left to fix
    row = eng.component_report(pipe)["transformer"]
    assert row["dtype"] == "bfloat16" and row["device"] == "cpu"


def test_guard_stops_a_run_whose_weights_are_over_the_card_with_a_plain_message(monkeypatch):
    lines = []
    monkeypatch.setattr(eng, "log_vram", lambda label, **kw: lines.append((label, kw)))
    monkeypatch.setattr(eng, "gpu_memory_gb", lambda: (28.4, 24.0))
    with pytest.raises(eng.WeightsDontFit) as err:
        eng.check_weights_fit("staged", "video model")
    text = str(err.value)
    assert "28.4 GB" in text and "24.0 GB" in text and "spill into system memory" in text and len(text) < 180
    assert not eng.is_oom(err.value)  # not retried as an out-of-memory
    assert lines[0][0] == "staged memory" and lines[0][1]["allocated"] == "28.4GB"
    monkeypatch.setattr(eng, "gpu_memory_gb", lambda: (12.8, 24.0))
    assert eng.check_weights_fit("staged") == (12.8, 24.0)
    monkeypatch.setattr(eng, "gpu_memory_gb", lambda: None)  # no GPU: nothing to check
    assert eng.check_weights_fit("staged") is None


def test_staged_run_aborts_before_denoising_when_the_weights_do_not_fit(monkeypatch):
    pytest.importorskip("torch", reason="torch is only installed with local media (INSTALL_LOCAL_MEDIA)")
    monkeypatch.setattr(eng, "gpu_memory_gb", lambda: (30.0, 24.0))
    e = eng.LocalMediaEngine()
    e.last_mode = "staged"
    pipe = _Wan22Pipe()
    with pytest.raises(eng.WeightsDontFit):
        e._invoke(pipe, "video", _wan22_preset(), "a boat", "")
    assert pipe.kwargs is None  # the pipeline never ran
    assert pipe.log[-2:] == [("transformer", "cpu"), ("vae", "cpu")]  # and the weights went back off the card


def test_worker_error_type_for_the_guard_comes_back_as_the_same_error():
    with pytest.raises(eng.WeightsDontFit, match="takes 30.0 GB"):
        eng._raise_worker_error({"error_type": "WeightsDontFit", "error": "The video model takes 30.0 GB"})


from tests.test_long_video_and_wan22 import _Wan22Pipe, _wan22_preset  # noqa: E402


def test_the_worker_path_for_the_5b_installs_the_sliced_attention_and_uses_it(monkeypatch, tmp_path):
    torch, Transformer, Plain = _torch_modules()
    import torch.nn.functional as F

    from waerhouse.localgen import worker

    real_sdpa = F.scaled_dot_product_attention
    spy_calls = []
    monkeypatch.setattr(F, "scaled_dot_product_attention",
                        lambda *a, **kw: (spy_calls.append(int(a[0].shape[-2])) or real_sdpa(*a, **kw)))  # restored afterwards
    monkeypatch.setattr(eng, "SLICE_THRESHOLD_BYTES", 1000)
    monkeypatch.setattr(eng, "SLICE_CHUNK_BYTES", 8192)
    monkeypatch.setattr(eng, "IN_WORKER", False)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_video_preset": "wan-2.2-ti2v-5b", "local_gpu_safe_mode": False})
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    monkeypatch.setattr(eng, "wait_for_vram", lambda need: 24.0)
    monkeypatch.setattr(eng, "_unipc_class", lambda: types.SimpleNamespace(
        from_config=lambda cfg, **kw: types.SimpleNamespace(config={**cfg, **kw})))
    monkeypatch.setattr(eng, "_stage_text_encoder", lambda pipe, kwargs: (lambda: None))
    monkeypatch.setattr(eng, "_mp4_bytes", lambda frames, fps: b"mp4")
    monkeypatch.setattr(eng.LocalMediaEngine, "_ready", lambda self, preset: True)
    lines = []
    monkeypatch.setattr(eng, "log_vram", lambda label, **kw: lines.append((label, kw)))
    seen = {}

    class AttnPipe(_Wan22Pipe):
        def __init__(self):
            super().__init__()
            self.transformer = Transformer(torch.float32)  # as if the loader left it in float32
            self.text_encoder = Plain(torch.bfloat16)
            self.vae = Plain(torch.float32)

        def to(self, *_a, **_k):
            return self

        def __call__(self, **kwargs):
            seen["sliced"] = F.scaled_dot_product_attention._waerhouse_sliced
            q, k, v = (torch.randn(1, 2, 200, 16) for _ in range(3))
            spy_calls.clear()
            out = F.scaled_dot_product_attention(q, k, v)
            seen["slices"] = list(spy_calls)
            seen["same"] = torch.allclose(out, real_sdpa(q, k, v), atol=1e-5)
            seen["dtype"] = self.transformer.proj.weight.dtype
            return super().__call__(**kwargs)

    pipe = AttnPipe()
    monkeypatch.setattr(eng, "_default_video_factory", lambda preset, device, dtype: pipe)
    monkeypatch.setattr(eng, "_torch_dtype", lambda kind: ("cpu", torch.bfloat16))
    out_file = tmp_path / "out.mp4"
    result = worker.run({"kind": "video", "prompt": "a boat on a lake", "aspect": "", "out": str(out_file)})
    assert result["ok"], result
    assert seen["sliced"] is True  # installed by the worker's own load path, before the first step
    assert len(seen["slices"]) > 1 and max(seen["slices"]) < 200  # the big attention ran in pieces
    assert seen["same"] is True    # and it gives the numbers the plain function does
    assert seen["dtype"] == torch.bfloat16  # the float32 transformer was cast before it ran
    load = [kw for label, kw in lines if label == "pipeline loaded"]
    assert load and load[0]["sliced_attention"] is True and "transformer" in load[0]["fixed_dtypes"]
    assert load[0]["transformer"].startswith("bfloat16@cpu") and load[0]["vae"].startswith("float32@")
    assert load[0]["mode"] in {"staged", "gpu"}
    assert out_file.read_bytes() == b"mp4"


def test_diffusers_attention_looks_the_torch_function_up_when_it_is_called():
    pytest.importorskip("diffusers")
    import inspect

    from diffusers.models import attention_dispatch as ad

    source = inspect.getsource(ad)
    assert "torch.nn.functional.scaled_dot_product_attention(" in source  # a call-time lookup, so the patch applies
    assert "from torch.nn.functional import scaled_dot_product_attention" not in source


# --- the same load-state and step logging for the image pipelines --------------------------------------------------

@pytest.mark.parametrize("key", ["chroma1-hd", "z-image-turbo", "sdxl-base"])
def test_image_pipelines_log_their_load_state_and_steps(monkeypatch, key):
    torch, Transformer, Plain = _torch_modules()
    lines = []
    monkeypatch.setattr(eng, "log_vram", lambda label, **kw: lines.append((label, kw)))
    monkeypatch.setattr(eng, "wait_for_vram", lambda need: 24.0)
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_gpu_safe_mode": False})
    seen_modes = []

    class Img:
        _callback_tensor_inputs = ["latents"]
        _num_timesteps = 12

        def __init__(self):
            self.transformer = Transformer(torch.bfloat16)
            self.text_encoder = Plain(torch.bfloat16)
            self.vae = Plain(torch.float32)
            self.calls = 0

        def to(self, *_a, **_k):
            return self

        def enable_model_cpu_offload(self):
            seen_modes.append("offload")

        def __call__(self, **kw):
            for step in range(12):
                kw["callback_on_step_end"](self, step, None, {})
            return types.SimpleNamespace(images=[types.SimpleNamespace(save=lambda b, format=None: b.write(b"png"))])

    e = eng.LocalMediaEngine()
    e.image_factory = lambda preset, device, dtype: Img()
    e.ready = True
    preset = {**M.image_preset({"local_image_preset": key}), "kind": "image"}
    pipe = e._ensure_pipe("image", preset)
    loaded = [kw for label, kw in lines if label == "pipeline loaded"][0]
    assert loaded["kind"] == "image" and loaded["model"] == key and loaded["mode"] in {"gpu", "offload", "staged", "cpu"}
    assert loaded["transformer"].startswith("bfloat16@cpu") and loaded["vae"].startswith("float32@")
    e.last_mode = "offload"  # the memory mode is left exactly as chosen: no new guard or cast on the image path
    monkeypatch.setattr(eng, "_png_bytes", lambda img: b"png")
    e._invoke(pipe, "image", preset, "a red barn", "")
    steps = [label for label, _ in lines if label.startswith("step ")]
    assert steps[0] == "step 1/12" and any(l.startswith("step 5/12") and "per step" in l for l in steps)
    assert steps[-1].startswith("step 12/12")
    assert all(kw.get("run") == f"image:{key}" for label, kw in lines if label.startswith("step "))
