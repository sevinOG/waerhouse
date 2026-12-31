"""Longer videos (planned, chained, joined) and the Wan 2.2 TI2V-5B preset.

Mock pipelines, fake providers, tiny ffmpeg test clips. No GPU, no real generation, no downloads.
"""

from __future__ import annotations

import json
import re
import subprocess
import types

import pytest

from tests.test_worker_lifecycle import RESULT, Spy, _engine
from waerhouse.localgen import engine as eng
from waerhouse.localgen import longvideo as LV
from waerhouse.localgen import models as M


@pytest.fixture(autouse=True)
def _pin_hardware(monkeypatch):
    """Whatever GPU the test machine has: safe mode is off unless a test turns it on."""
    monkeypatch.setattr(eng, "gpu_safe_mode", lambda: False)
    monkeypatch.setattr(eng, "is_rocm", lambda: False)
from waerhouse.safety.frames import find_ffmpeg

pytest_plugins = ["tests.test_worker_lifecycle"]

needs_ffmpeg = pytest.mark.skipif(not find_ffmpeg(), reason="no ffmpeg")


# --- the numbers: why clips stopped at ~3 s, and how long ones are planned ------------------------------------

@pytest.mark.parametrize("text,seconds", [
    ("make a 15 second video of a cat", 15), ("10s clip please", 10), ("a 15-second video", 15),
    ("five second clip", 5), ("half a minute of waves", 30), ("2 minutes", 120),
    ("a 4k video, 24fps", None), ("render 8k, 2x slow motion", None), ("make a video", None),
])
def test_requested_length_is_read_from_the_request(text, seconds):
    assert LV.parse_seconds(text) == seconds


def test_plan_matches_the_model_limits():
    safe = LV.plan_video(15, {}, safe_mode=True)  # AMD safe mode: 49 frames per run
    assert safe.segments == [49] * 5 and safe.chained and safe.fps == 16
    full = LV.plan_video(15, {}, safe_mode=False)
    assert full.segments == [81] * 3
    assert LV.plan_video(5, {}, safe_mode=False).segments == [81]
    assert LV.plan_video(3, {}, safe_mode=True).segments == [49]
    for plan in (safe, full):
        assert all((f - 1) % 4 == 0 for f in plan.segments)
        assert plan.parts * plan.segments[0] >= 15 * 16
    big = LV.plan_video(15, {}, safe_mode=False, fps=24, full_cap=121)
    assert big.segments == [121, 121, 121] and big.fps == 24
    assert LV.plan_video(15, {}, safe_mode=True, fps=24, full_cap=121).segments == [45] * 8


def test_plan_is_capped_by_the_setting_and_slow_motion_halves_the_runs():
    capped = LV.plan_video(90, {"local_video_max_seconds": 20}, safe_mode=False)
    assert capped.capped and capped.seconds == 20 and capped.requested == 90
    slow = LV.plan_video(15, {"local_video_interpolate": True}, safe_mode=True)
    assert slow.slowmo == 2 and slow.parts == 3  # 49 frames now stand for 6 s
    assert LV.normalize_long_settings({"local_video_max_seconds": 999})["local_video_max_seconds"] == 60
    assert LV.normalize_long_settings({"local_video_chain_strength": 5})["local_video_chain_strength"] == 0.97


def test_estimates_for_chains():
    one = LV.plan_video(5, {}, safe_mode=False)
    three = LV.plan_video(15, {}, safe_mode=False)
    preset = M.video_preset({}, 24)
    assert LV.estimate_plan_seconds(three, preset) > 2.5 * LV.estimate_plan_seconds(one, preset)
    assert "3 parts" in LV.describe_plan(three, preset) and "15" in LV.describe_plan(three, preset)
    assert "parts" not in LV.describe_plan(one, preset)


# --- ffmpeg: last frame and joining ---------------------------------------------------------------------------


def _clip(seconds: float, fps: int = 16, color: str = "red") -> bytes:
    import os
    import tempfile

    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "c.mp4")
    subprocess.run([find_ffmpeg(), "-y", "-f", "lavfi", "-i", f"color=c={color}:s=64x48:r={fps}:d={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", path], capture_output=True, check=True)
    with open(path, "rb") as handle:
        return handle.read()


def _duration(data: bytes) -> float:
    import os
    import tempfile

    path = os.path.join(tempfile.mkdtemp(), "d.mp4")
    with open(path, "wb") as handle:
        handle.write(data)
    out = subprocess.run([find_ffmpeg(), "-i", path], capture_output=True, text=True).stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", out)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


@needs_ffmpeg
def test_last_frame_and_join_trim_to_the_asked_length():
    a, b = _clip(2, color="red"), _clip(2, color="blue")
    png = LV.last_frame_png(a)
    assert png.startswith(b"\x89PNG")
    joined = LV.join_segments([a, b], seconds=3.0)
    assert 2.7 < _duration(joined) < 3.3
    assert LV.join_segments([a], seconds=2.0) == a


@needs_ffmpeg
def test_slow_motion_stretches_then_interpolates_back_to_the_frame_rate():
    a = _clip(1)
    slow = LV.join_segments([a], seconds=2.0, slowmo=2, fps=16)
    assert 1.7 < _duration(slow) < 2.3


# --- the make_media tool chains parts and checks every one --------------------------------------------------------


class _Local:
    media_source = "local-diffusers"
    diffusion = True

    def __init__(self, fps=16, frames_max=81, fail_at=None):
        self.segment = None
        self.runs = []
        self.fps, self.frames_max, self.fail_at = fps, frames_max, fail_at
        self.last_note = ""

    def video_plan_info(self):
        return {"fps": self.fps, "frames_max": self.frames_max}

    def planned_preset(self):
        return M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b" if self.fps == 24 else "wan-1.3b"}, 24)

    def generate_video(self, prompt, seconds=6, aspect=""):
        seg = self.segment or types.SimpleNamespace(frames=None, init_frame=b"")
        self.runs.append((seg.frames, bool(seg.init_frame), prompt))
        if self.fail_at is not None and len(self.runs) == self.fail_at:
            from waerhouse.providers.base import ProviderError

            raise ProviderError("gpu-reset")
        return _clip((seg.frames or 33) / self.fps, self.fps, "red" if len(self.runs) % 2 else "blue"), "video/mp4"


def _tool_ctx(local, settings=None, user_text="make a 15 second video of a wave"):
    from contextlib import nullcontext

    from waerhouse.profile import Profile
    from waerhouse.safety.checker import AllowChecker
    from datetime import date

    progress, saved = [], []
    return {
        "profile": Profile("Ada", date(1990, 1, 1)), "settings": settings or {"local_video_expand": False},
        "media_candidates": lambda kind: [("local", local)], "checker": AllowChecker(), "allow_media": True,
        "user_text": user_text, "progress": progress.append,
        "save_media": lambda data, mime: (saved.append((data, mime)), "mid1")[1],
        "_progress": progress, "_saved": saved,
    }


@pytest.fixture
def tool_env(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: type("S", (), {
        "run": lambda self, key, work, **kw: work(), "chain": lambda self, **kw: nullcontext()})())
    monkeypatch.setattr("waerhouse.media_policy.media_allowed", lambda profile: True)
    checks = []
    monkeypatch.setattr("waerhouse.safety.generate.check_output",
                        lambda data, mime, source="": checks.append(len(data)) or "")
    monkeypatch.setattr("waerhouse.localgen.engine.gpu_safe_mode", lambda: True)
    return checks


@needs_ffmpeg
def test_a_15_second_request_is_made_in_five_checked_parts(tool_env):
    from waerhouse.tools import builtin

    local = _Local()
    ctx = _tool_ctx(local)
    result = builtin.tool_make_media(ctx, {"prompt": "a wave breaking on a beach", "kind": "video"})
    assert result.ran and result.status == "ok"
    assert [r[0] for r in local.runs] == [49] * 5
    assert [r[1] for r in local.runs] == [False, True, True, True, True]  # part 2+ continue from the last frame
    assert len(tool_env) == 5  # the output frame check ran on every part
    said = " | ".join(ctx["_progress"])
    assert "5 parts" in said and "Part 1 of 5" in said and "Part 5 of 5 is done" in said
    data, mime = ctx["_saved"][0]
    assert mime == "video/mp4" and 14.5 < _duration(data) < 15.5
    assert local.segment is None  # the provider is left clean


@needs_ffmpeg
def test_the_tool_parameter_wins_and_a_plain_request_is_one_ordinary_run(tool_env):
    from waerhouse.tools import builtin

    local = _Local()
    builtin.tool_make_media(_tool_ctx(local, user_text="make a video of a wave"), {"prompt": "a wave", "kind": "video", "seconds": 8})
    assert [r[0] for r in local.runs] == [45, 45, 45] and local.runs[1][1]  # 8 s in safe mode: three parts of 45 frames
    plain = _Local()
    builtin.tool_make_media(_tool_ctx(plain, user_text="make a video of a wave"), {"prompt": "a wave", "kind": "video"})
    assert [r[0] for r in plain.runs] == [None]  # no length asked: one ordinary run, the engine uses the Settings frames


def test_a_blocked_part_discards_everything_and_a_blocked_prompt_runs_nothing(tool_env, monkeypatch):
    from waerhouse.tools import builtin

    local = _Local()
    verdicts = iter(["", "", "age-block"])
    monkeypatch.setattr("waerhouse.safety.generate.check_output", lambda *a, **k: next(verdicts, ""))
    monkeypatch.setattr("waerhouse.safety.generate.output_retry_allowed", lambda *a, **k: False, raising=False)
    ctx = _tool_ctx(local)
    result = builtin.tool_make_media(ctx, {"prompt": "a wave on a beach", "kind": "video"})
    assert result.status == "blocked" and not ctx["_saved"] and len(local.runs) == 3
    blocked = _Local()
    ctx2 = _tool_ctx(blocked, user_text="make a 15 second video of my 16 year old on a beach")
    result = builtin.tool_make_media(ctx2, {"prompt": "my 16 year old on a beach", "kind": "video"})
    assert result.status == "blocked" and blocked.runs == []


@needs_ffmpeg
def test_a_part_that_fails_ends_the_video_early_with_a_note(tool_env):
    from waerhouse.tools import builtin

    local = _Local(fail_at=3)
    ctx = _tool_ctx(local)
    result = builtin.tool_make_media(ctx, {"prompt": "a wave on a beach", "kind": "video"})
    assert result.ran and "ends after part 2" in result.info
    data, _mime = ctx["_saved"][0]
    assert 5.5 < _duration(data) < 6.7  # two 49-frame parts


@needs_ffmpeg
def test_wan22_plans_with_24_fps_and_121_frame_parts(tool_env, monkeypatch):
    from waerhouse.tools import builtin

    monkeypatch.setattr("waerhouse.localgen.engine.gpu_safe_mode", lambda: False)
    local = _Local(fps=24, frames_max=121)
    ctx = _tool_ctx(local, user_text="make a 10 second video of a wave")
    builtin.tool_make_media(ctx, {"prompt": "a wave on a beach", "kind": "video"})
    assert [r[0] for r in local.runs] == [121, 121]
    data, _ = ctx["_saved"][0]
    assert 9.5 < _duration(data) < 10.5


# --- Wan 2.2 TI2V-5B: the preset -----------------------------------------------------------------------------


def test_wan22_preset_values():
    p = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p"}, 24)
    assert p["repo"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers" and p["size_gb"] == 34.2
    assert (p["width"], p["height"], p["fps"], p["frames"], p["steps"], p["guidance"]) == (704, 1280, 24, 121, 50, 5.0)
    assert p["flow_shift"] == 5.0 and p["quality"] and p["i2v"] and p["stage_text_encoder"]
    assert "blurry" in p["negative_prompt"].lower() and "色调艳丽" in p["negative_prompt"]
    assert eng._video_wh(p, "") == (1280, 704) and eng._video_wh(p, "9:16") == (704, 1280)
    assert p["id"] in M.VIDEO_PRESETS and M.preset_repos(p) == ["Wan-AI/Wan2.2-TI2V-5B-Diffusers"]


def test_wan22_has_its_own_quality_settings_and_ranges():
    s = {"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_steps": 99, "local_wan22_frames": 200,
         "local_wan22_guidance": 6.0, "local_wan22_flow_shift": 4.0, "local_video_steps": 25}
    p = M.video_preset(s, 24)
    assert (p["steps"], p["frames"], p["guidance"], p["flow_shift"]) == (50, 121, 6.0, 4.0)
    assert M.video_preset({**s, "local_video_preset": "wan-1.3b"}, 24)["steps"] == 25  # the 1.3B keeps its own
    assert M.normalize_video_quality({"local_wan22_steps": 3})["local_wan22_steps"] == 20
    assert M.snap_frames(90, "wan22") == 89 and M.snap_frames(500, "wan22") == 121 and M.snap_frames(500) == 81


def test_wan22_needs_20_gb_like_the_14b():
    assert M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b"}, 12)["id"] == "wan-1.3b"


def test_wan22_estimates_for_time_and_vram():
    p = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p"}, 24)
    assert 20 * 60 < M.estimate_video_seconds(p) < 45 * 60  # 121 frames, 50 steps, 1280x704
    short = dict(p, frames=49)
    assert M.estimate_video_seconds(short) < M.estimate_video_seconds(p) / 2
    assert M.estimate_video_seconds(dict(p, steps=20)) < M.estimate_video_seconds(p) * 0.6  # fixed load/decode time is a bigger share now that denoising is the measured rate
    assert 14 <= M.estimate_video_vram_gb(p) <= 20  # fits 24 GB because the text encoder leaves first


def test_staged_mode_is_chosen_when_it_fits_and_offload_when_it_does_not(monkeypatch):
    monkeypatch.setattr(eng, "_settings", lambda: {})
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24)
    p = M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p"}, 24)
    assert eng.choose_mode(p, 23.0)[0] == "staged"
    assert eng.choose_mode(p, 12.0)[0] == "offload"
    assert eng.choose_mode(p, 23.0, force_offload=True)[0] == "offload"
    assert "text encoder" in eng.mode_label("staged")


def test_missing_wan22_falls_back_to_the_installed_1_3b_with_a_note(monkeypatch):
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p"})
    e = eng.LocalMediaEngine()
    e.ready = lambda preset: "1.3B" in str(preset.get("repo"))
    seen = {}
    monkeypatch.setattr(e, "_generate", lambda kind, preset, prompt, **kw: seen.setdefault("p", preset) and b"x")
    e.generate_video("a boat", segment=eng.Segment(frames=121, init_frame=b"png", strength=0.7))
    p = seen["p"]
    assert "1.3B" in p["repo"] and p["frames"] == 81 and p["init_frame"] == b"png" and p["chain_strength"] == 0.7
    assert "Wan 2.2 5B isn't downloaded" in e.last_note and "1.3B" in e.last_note
    assert e.planned_video_preset()["fps"] == 16


# --- Wan 2.2 TI2V-5B: the pipeline ---------------------------------------------------------------------------


class _Mod:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def to(self, device):
        self.log.append((self.name, device))
        return self


class _Wan22Pipe:
    """A stand-in for WanPipeline with the text encoder, transformer and VAE as separate modules."""

    _callback_tensor_inputs = ["latents"]

    def __init__(self):
        self.log = []
        self.text_encoder = _Mod("text_encoder", self.log)
        self.transformer = _Mod("transformer", self.log)
        self.vae = _Mod("vae", self.log)
        self.scheduler = types.SimpleNamespace(config={"flow_shift": 1.0})
        self.kwargs = None
        self.encoder_during_call = "unset"
        self.components = {"text_encoder": self.text_encoder, "transformer": self.transformer, "vae": self.vae,
                           "scheduler": self.scheduler}

    def encode_prompt(self, prompt, negative_prompt=None, do_classifier_free_guidance=True, max_sequence_length=226, device=None, **kw):
        self.log.append(("encode", device, prompt, negative_prompt, do_classifier_free_guidance, max_sequence_length))
        return "POS", ("NEG" if do_classifier_free_guidance else None)

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        self.encoder_during_call = self.text_encoder
        return types.SimpleNamespace(frames=[[_png_frame()] * 5])


def _png_frame():
    from PIL import Image

    return Image.new("RGB", (32, 16), (10, 120, 200))


def _wan22_preset():
    return {**M.video_preset({"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p"}, 24), "kind": "video"}


def test_staged_run_encodes_first_then_only_the_transformer_and_vae_work(monkeypatch):
    pytest.importorskip("torch", reason="torch is only installed with local media (INSTALL_LOCAL_MEDIA)")
    monkeypatch.setattr(eng, "_unipc_class", lambda: types.SimpleNamespace(
        from_config=lambda cfg, **kw: types.SimpleNamespace(config={**cfg, **kw})))
    e = eng.LocalMediaEngine()
    e.last_mode = "staged"
    pipe = _Wan22Pipe()
    monkeypatch.setattr(eng, "_mp4_bytes", lambda frames, fps: b"mp4:%d" % fps)
    out = e._invoke(pipe, "video", _wan22_preset(), "a boat on a lake", "")
    assert out == b"mp4:24"  # 24 fps
    log = pipe.log
    assert log[0] == ("text_encoder", "cuda") and log[1][0] == "encode" and log[2] == ("text_encoder", "cpu")
    assert ("transformer", "cuda") in log and ("vae", "cuda") in log
    assert log.index(("text_encoder", "cpu")) < log.index(("transformer", "cuda"))
    assert log[1][2] == "a boat on a lake" and log[1][5] == 512 and log[1][4] is True
    k = pipe.kwargs
    assert k["prompt_embeds"] == "POS" and k["negative_prompt_embeds"] == "NEG" and "prompt" not in k and "negative_prompt" not in k
    assert (k["width"], k["height"], k["num_frames"], k["num_inference_steps"], k["guidance_scale"]) == (1280, 704, 121, 50, 5.0)
    assert pipe.encoder_during_call is None  # the encoder was detached while the transformer worked
    assert pipe.text_encoder is not None  # and is put back afterwards
    assert log[-2:] == [("transformer", "cpu"), ("vae", "cpu")]  # and the weights leave the GPU for the next encode
    assert pipe.scheduler.config["flow_shift"] == 5.0 and isinstance(pipe.scheduler, types.SimpleNamespace)


def test_safe_mode_caps_wan22_frames_like_every_model(monkeypatch):
    monkeypatch.setattr(eng, "gpu_safe_mode", lambda: True)
    assert eng._frames(_wan22_preset()) == 49


def test_wan22_continuation_uses_image_to_video_from_the_last_frame(monkeypatch):
    pytest.importorskip("torch", reason="torch is only installed with local media (INSTALL_LOCAL_MEDIA)")
    import io

    from PIL import Image

    seen = {}

    class I2V:
        def __call__(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(frames=[[_png_frame()] * 5])

    monkeypatch.setattr(eng, "_make_i2v", lambda pipe, preset: I2V())
    monkeypatch.setattr(eng, "_make_v2v", lambda pipe: pytest.fail("5B continues with image-to-video"))
    monkeypatch.setattr(eng, "_mp4_bytes", lambda frames, fps: b"mp4")
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (250, 0, 0)).save(buf, format="PNG")
    preset = {**_wan22_preset(), "init_frame": buf.getvalue(), "frames": 49}
    e = eng.LocalMediaEngine()
    e.last_mode = "staged"
    pipe = _Wan22Pipe()
    assert e._invoke(pipe, "video", preset, "a boat", "") == b"mp4"
    assert pipe.kwargs is None  # the text-to-video call never ran
    assert seen["image"].size == (1280, 704) and seen["num_frames"] == 49 and seen["prompt_embeds"] == "POS"
    assert "strength" not in seen and "video" not in seen


def _moving(n=9, step=30):
    import numpy as np

    return [np.full((24, 32, 3), min(255, i * step), dtype=np.uint8) for i in range(n)]


def test_seed_video_starts_on_the_last_frame_and_moves():
    import io

    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    img = Image.new("RGB", (64, 48), (10, 10, 10))
    for x in range(0, 64, 8):
        for y in range(0, 48, 8):
            img.putpixel((x, y), (250, 250, 250))
    img.save(buf, format="PNG")
    seed = eng._seed_video(buf.getvalue(), 64, 48, 17)
    assert len(seed) == 17 and np.array_equal(np.asarray(seed[0]), np.asarray(img))
    assert eng.motion_level(seed) > 0  # not a frozen picture
    assert eng.motion_level([seed[0]] * 17) == 0


def test_motion_level_tells_frozen_from_moving():
    assert eng.motion_level(_moving()) > 5
    assert eng.motion_level(_moving(9, 0)) == 0
    assert eng.motion_level([]) == -1


def test_a_frozen_continuation_is_made_again_once_with_more_freedom(monkeypatch):
    import io

    from PIL import Image

    calls = []

    class V2V:
        def __call__(self, **kw):
            calls.append((kw["strength"], len(kw["video"])))
            frames = _moving() if len(calls) > 1 else _moving(9, 0)  # the first try comes back frozen
            return types.SimpleNamespace(frames=[frames])

    monkeypatch.setattr(eng, "_make_v2v", lambda pipe: V2V())
    monkeypatch.setattr(eng, "_mp4_bytes", lambda frames, fps: b"mp4")
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (0, 250, 0)).save(buf, format="PNG")
    preset = {**M.video_preset({"local_video_preset": "wan-1.3b"}, 24), "kind": "video", "init_frame": buf.getvalue(), "chain_strength": 0.7, "frames": 49}

    class Pipe:
        scheduler = types.SimpleNamespace(config={})
        _callback_tensor_inputs = ["latents"]

        def __call__(self, **kw):
            pytest.fail("continuation should have used video-to-video")

    assert eng.LocalMediaEngine()._invoke(Pipe(), "video", preset, "a boat", "") == b"mp4"
    assert [round(c[0], 2) for c in calls] == [0.7, 0.8]
    # a part that moves is not made twice
    calls.clear()
    monkeypatch.setattr(V2V, "__call__", lambda self, **kw: (calls.append(kw["strength"]), types.SimpleNamespace(frames=[_moving()]))[1])
    eng.LocalMediaEngine()._invoke(Pipe(), "video", preset, "a boat", "")
    assert calls == [0.7]


def test_the_old_default_strength_is_replaced_and_the_default_is_higher():
    assert LV.DEFAULT_STRENGTH == 0.88
    assert LV.normalize_long_settings({"local_video_chain_strength": 0.75})["local_video_chain_strength"] == 0.88
    assert LV.normalize_long_settings({"local_video_chain_strength": 0.9})["local_video_chain_strength"] == 0.9


def test_wan21_continuation_is_video_to_video_with_the_strength(monkeypatch):
    import io

    from PIL import Image

    seen = {}

    class V2V:
        def __call__(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(frames=[_moving()])

    monkeypatch.setattr(eng, "_make_v2v", lambda pipe: V2V())
    monkeypatch.setattr(eng, "_mp4_bytes", lambda frames, fps: b"mp4")
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (0, 250, 0)).save(buf, format="PNG")
    preset = {**M.video_preset({"local_video_preset": "wan-1.3b"}, 24), "kind": "video", "init_frame": buf.getvalue(), "chain_strength": 0.6, "frames": 49}

    class Pipe:
        scheduler = types.SimpleNamespace(config={})
        _callback_tensor_inputs = ["latents"]

        def __call__(self, **kw):
            pytest.fail("continuation should have used video-to-video")

    assert eng.LocalMediaEngine()._invoke(Pipe(), "video", preset, "a boat", "") == b"mp4"
    assert len(seen["video"]) == 49 and seen["strength"] == 0.6 and seen["prompt"] == "a boat"
    assert seen["video"][0].size == (832, 480)


@pytest.mark.parametrize("i2v", [True, False])
def test_a_failed_continuation_becomes_a_new_shot(monkeypatch, i2v):
    class Broken:
        def __call__(self, **kw):
            raise ValueError("bad frame")

    monkeypatch.setattr(eng, "_make_i2v", lambda pipe, preset: Broken())
    monkeypatch.setattr(eng, "_make_v2v", lambda pipe: Broken())
    monkeypatch.setattr(eng, "_mp4_bytes", lambda frames, fps: b"mp4")
    base = _wan22_preset() if i2v else {**M.video_preset({"local_video_preset": "wan-1.3b"}, 24), "kind": "video"}
    preset = {**base, "init_frame": b"\x89PNG", "frames": 49}
    ran = []

    class Pipe:
        scheduler = types.SimpleNamespace(config={})
        _callback_tensor_inputs = ["latents"]

        def __call__(self, **kw):
            ran.append(kw)
            return types.SimpleNamespace(frames=[[_png_frame()] * 5])

    e = eng.LocalMediaEngine()
    assert e._invoke(Pipe(), "video", preset, "a boat", "") == b"mp4" and len(ran) == 1


def test_missing_diffusers_pipelines_mean_no_continuation_not_a_crash():
    assert eng._make_v2v(types.SimpleNamespace(components={})) is None
    assert eng._make_i2v(types.SimpleNamespace(components={}), {}) is None


# --- the worker process gets the part's frames and its first frame ------------------------------------------------


def test_the_worker_request_carries_the_frames_and_the_previous_last_frame(monkeypatch, tmp_path):
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24)
    dump = tmp_path / "req.json"
    code = (
        "import sys, json\nreq = json.loads(sys.stdin.read())\nopen(req['out'], 'wb').write(b'MP4')\n"
        f"open({str(dump)!r}, 'w').write(json.dumps({{'frames': req.get('frames'), 'strength': req.get('chain_strength'), "
        "'init': open(req['init_frame'], 'rb').read().hex() if req.get('init_frame') else ''}))\n" + RESULT
    )
    Spy(monkeypatch, code)
    out = _engine().generate_video("a boat", segment=eng.Segment(frames=49, init_frame=b"\x89PNGdata", strength=0.7))
    assert out == b"MP4"
    got = json.loads(dump.read_text())
    assert got["frames"] == 49 and bytes.fromhex(got["init"]) == b"\x89PNGdata" and got["strength"] == 0.7


def test_the_worker_builds_the_segment_from_its_request(monkeypatch, tmp_path):
    from waerhouse.localgen import worker

    init = tmp_path / "init.png"
    init.write_bytes(b"\x89PNGx")
    out = tmp_path / "out.bin"
    seen = {}

    class FakeEngine(eng.LocalMediaEngine):
        last_mode, last_mode_label, mode_reason = "staged", "x", "y"

        def __init__(self):
            pass

        def generate_video(self, prompt, seconds=6, aspect="", allow_download=False, segment=None):
            seen["segment"] = segment
            return b"MP4"

    monkeypatch.setattr(eng, "LocalMediaEngine", FakeEngine)
    res = worker.run({"kind": "video", "prompt": "p", "out": str(out), "frames": 81, "init_frame": str(init),
                      "chain_strength": 0.8})
    assert res["ok"] and seen["segment"].frames == 81 and seen["segment"].init_frame == b"\x89PNGx"
    assert seen["segment"].strength == 0.8


# --- settings and the dialog ---------------------------------------------------------------------------------------


def test_new_settings_round_trip(tmp_path):
    from waerhouse.store import Store

    store = Store(tmp_path)
    got = store.generation_snapshot()
    assert got["local_wan22_steps"] == 50 and got["local_wan22_frames"] == 121 and got["local_video_max_seconds"] == 20
    store.save_settings({"local_wan22_steps": 35, "local_wan22_frames": 81, "local_video_max_seconds": 30,
                         "local_video_interpolate": True, "local_video_preset": "wan-2.2-ti2v-5b"})
    again = Store(tmp_path).generation_snapshot()
    assert (again["local_wan22_steps"], again["local_wan22_frames"], again["local_video_max_seconds"]) == (35, 81, 30)
    assert again["local_video_interpolate"] is True and again["local_video_preset"] == "wan-2.2-ti2v-5b"


def test_agent_window_offers_wan22_with_its_own_controls_and_estimate(qtbot, tmp_path, monkeypatch):
    from tests.gen_ui import agent_panel
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        _editor, d = agent_panel(qtbot, host, {"installed": True, "gpu": {"name": "Radeon", "vram_gb": 24},
                                               "free_disk_gb": 200, "models_drive": "C:", "gpu_safe_mode": False})
        names = [d.video_preset.itemData(i) for i in range(d.video_preset.count())]
        assert names[:2] == ["wan-2.2-ti2v-5b", "wan-1.3b"]  # the 5B is the default and comes first
        d.video_preset.setCurrentIndex(names.index("wan-1.3b"))
        d.video_steps.setValue(40)  # the 1.3B's own value
        d.video_preset.setCurrentIndex(names.index("wan-2.2-ti2v-5b"))
        d.video_resolution.setCurrentIndex(d.video_resolution.findData("720p"))
        assert (d.video_steps.value(), d.video_shift.value()) == (50, 5.0)
        assert [d.video_frames.itemData(i) for i in range(d.video_frames.count())] == [49, 81, 121]
        assert d.video_frames.currentData() == 121
        assert "34.2" in d.download_video.text()
        text = d.wan_estimate.text()
        assert "Wan 2.2 5B" in text and "1280x704" in text and "24 fps" in text and "GB of video memory" in text
        d.video_steps.setValue(30)
        fields = d.values()
        assert fields["local_video_preset"] == "wan-2.2-ti2v-5b"
        assert fields["local_wan22_steps"] == 30 and fields["local_video_steps"] == 40
        assert fields["local_wan22_frames"] == 121 and fields["local_video_frames"] == 33
        d.video_preset.setCurrentIndex(names.index("wan-1.3b"))
        assert d.video_steps.value() == 40 and d.video_frames.currentData() == 33
        d._safe_mode = True
        d._refresh_wan_estimate()
        assert "49 frames" in d.wan_estimate.text()
    finally:
        host.stop()


@needs_ffmpeg
def test_a_continued_part_that_comes_out_still_is_reported(tool_env):
    from waerhouse.tools import builtin

    local = _Local()
    ctx = _tool_ctx(local, user_text="make a 5 second video of a wave")
    result = builtin.tool_make_media(ctx, {"prompt": "a wave on a beach", "kind": "video", "seconds": 5})
    assert result.ran and "came out almost still" in result.info  # the fake clips are flat colour: no motion
    assert LV.clip_motion(_clip(1)) == 0.0
