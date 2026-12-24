"""The 5B tuning pass: parts of one clip in one run (model kept loaded), a real full-size last frame handed on, the
same prompt and noise seed, colour-matched and cross-faded seams, flow shift 3.0 at 480p, decode timing, VAE tile
overlap, and the estimate posted before every local video run. Mocks only: no GPU, no real generation."""

from __future__ import annotations

import types

import numpy as np
import pytest

from tests.test_long_video_and_wan22 import _Local, _clip, _tool_ctx, needs_ffmpeg, tool_env  # noqa: F401
from tests.test_worker_lifecycle import RESULT, Spy, _engine
from waerhouse.localgen import engine as eng
from waerhouse.localgen import longvideo as LV
from waerhouse.localgen import models as M
from waerhouse.safety import frames as SF


@pytest.fixture(autouse=True)
def _pin_hardware(monkeypatch):
    monkeypatch.setattr(eng, "gpu_safe_mode", lambda: False)
    monkeypatch.setattr(eng, "is_rocm", lambda: False)


def _solid(value, n, shape=(8, 12, 3)):
    return [np.full(shape, value, np.uint8) for _ in range(n)]


# --- seams: duplicate dropped, cross-fade, colour match ----------------------------------------------------------

def test_the_seam_drops_the_duplicate_frame_and_cross_fades_the_overlap():
    a, b = _solid(100, 20), _solid(200, 20)
    out = LV.blend_parts([a, b], overlap=4)
    assert len(out) == 20 + 20 - 1 - 4  # part 2's first frame is part 1's last: dropped; 4 frames are shared


def test_overlap_frames_mix_from_the_old_part_to_the_new_one(monkeypatch):
    monkeypatch.setattr(LV, "match_color", lambda frames, reference, head: frames)  # the fade alone
    a = _solid(100, 20)
    b = [np.full((8, 12, 3), v, np.uint8) for v in [100] * 3 + [100, 120, 140, 160, 180, 200] + [200] * 11]
    out = LV.blend_parts([a, b], overlap=4)
    seam = [float(f.mean()) for f in out[16:20]]
    assert seam == sorted(seam) and seam[0] < seam[-1]  # a fade, not a step
    assert len(out) == 20 + 20 - 1 - 4


def test_part_two_is_colour_matched_to_the_tail_of_part_one():
    a = [np.full((8, 12, 3), (90, 100, 110), np.uint8) for _ in range(20)]
    b = [np.full((8, 12, 3), (140, 150, 160), np.uint8) for _ in range(20)]  # the same scene came out brighter
    out = LV.blend_parts([a, b], overlap=4)
    after = np.mean([f.mean(axis=(0, 1)) for f in out[-5:]], axis=0)
    assert np.allclose(after, (90, 100, 110), atol=1.5)  # brightness no longer jumps at the seam


def test_a_single_part_and_tiny_parts_pass_through():
    a = _solid(10, 5)
    assert len(LV.blend_parts([a])) == 5
    assert len(LV.blend_parts([a, _solid(10, 1)])) == 5  # a one-frame part adds nothing
    assert LV.blend_parts([]) == []


def test_the_next_part_is_asked_to_continue_the_same_shot_with_the_same_prompt():
    text = LV.continuing_prompt("A woman in a dark swimsuit walks along a golden beach at sunset.")
    assert text.startswith("Continuing the same shot") and "same subject, outfit" in text
    assert text.endswith("golden beach at sunset.")  # the whole expanded prompt is repeated, not shortened


# --- the engine makes the whole clip in one run -------------------------------------------------------------------

def _fake_invoke(calls, fail_on=None, exc=None):
    def invoke(self, pipe, kind, preset, prompt, aspect):
        index = len(calls)
        calls.append({"frames": preset["frames"], "init": preset.get("init_frame"), "prompt": prompt,
                      "seed": preset.get("seed"), "strength": preset.get("chain_strength")})
        if fail_on is not None and index == fail_on:
            raise (exc or RuntimeError("part failed"))
        n = preset["frames"]
        preset["_collect"].extend(np.full((6, 8, 3), 10 + 40 * index, np.uint8) for _ in range(n))
        return b""
    return invoke


def _chain_engine(monkeypatch, calls, **kw):
    e = _engine()
    monkeypatch.setattr(eng.LocalMediaEngine, "_invoke", _fake_invoke(calls, **kw))
    monkeypatch.setattr(eng, "_mp4_bytes", lambda frames, fps: b"MP4:%d:%d" % (len(frames), fps))
    return e


def test_all_parts_run_on_the_loaded_model_with_one_seed_and_the_real_last_frame(monkeypatch):
    calls = []
    e = _chain_engine(monkeypatch, calls)
    done = []
    e.part_cb = lambda d, t: done.append((d, t))
    preset = {"fps": 24, "chain": eng.Chain(frames=[13, 13, 13], strength=0.9), "id": "wan-2.2-ti2v-5b"}
    data = e._invoke_chain(object(), preset, "a wave on a beach", "")
    assert [c["frames"] for c in calls] == [13, 13, 13]
    assert len({c["seed"] for c in calls}) == 1 and calls[0]["seed"]  # one noise seed for the whole clip
    assert calls[0]["init"] is None and calls[1]["init"] and calls[2]["init"]
    assert calls[1]["init"][:4] == b"\x89PNG" and calls[2]["init"][:4] == b"\x89PNG"  # a picture of the last frame
    assert calls[0]["prompt"] == "a wave on a beach"
    assert all(c["prompt"].startswith("Continuing the same shot") and c["prompt"].endswith("a wave on a beach")
               for c in calls[1:])
    assert done == [(1, 3), (2, 3), (3, 3)]
    assert data == b"MP4:%d:24" % (13 + 2 * (13 - 1 - LV.OVERLAP_FRAMES))


def test_the_edited_picture_starts_part_one(monkeypatch):
    calls = []
    e = _chain_engine(monkeypatch, calls)
    e._invoke_chain(object(), {"fps": 24, "chain": eng.Chain(frames=[9, 9], first_frame=b"\x89PNGfirst")}, "p", "")
    assert calls[0]["init"] == b"\x89PNGfirst" and calls[1]["init"][:4] == b"\x89PNG"


def test_a_later_part_that_fails_ends_the_clip_there_with_a_note(monkeypatch):
    calls = []
    e = _chain_engine(monkeypatch, calls, fail_on=1)
    data = e._invoke_chain(object(), {"fps": 24, "chain": eng.Chain(frames=[9, 9, 9])}, "p", "")
    assert len(calls) == 2 and data == b"MP4:9:24"  # what part 1 made
    assert "Part 2 of 3" in e.last_note and "video ends after part 1" in e.last_note


def test_a_first_part_failure_and_a_gpu_failure_are_raised(monkeypatch):
    calls = []
    e = _chain_engine(monkeypatch, calls, fail_on=0)
    with pytest.raises(RuntimeError):
        e._invoke_chain(object(), {"chain": eng.Chain(frames=[9, 9])}, "p", "")
    from waerhouse.gpu_errors import GpuFailure

    calls2 = []
    e2 = _chain_engine(monkeypatch, calls2, fail_on=1, exc=GpuFailure("device lost"))
    with pytest.raises(GpuFailure):
        e2._invoke_chain(object(), {"chain": eng.Chain(frames=[9, 9])}, "p", "")


def test_generate_video_carries_the_chain_into_the_preset(monkeypatch):
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    monkeypatch.setattr(eng, "_settings", lambda: {})
    monkeypatch.setattr(eng.LocalMediaEngine, "_fallback_video", lambda self, preset: preset)
    e = _engine()
    seen = {}
    monkeypatch.setattr(e, "_generate", lambda kind, preset, prompt, **kw: seen.update(preset=preset) or b"x")
    e.generate_video("p", chain=eng.Chain(frames=[121, 200], first_frame=b"f", strength=0.7))
    chain = seen["preset"]["chain"]
    assert chain.frames[0] == 121 and max(chain.frames) <= 121 and chain.first_frame == b"f"
    assert seen["preset"]["frames"] == 121


def test_the_pipeline_call_gets_a_fresh_generator_of_the_clips_seed_and_keeps_its_frames(monkeypatch):
    torch = pytest.importorskip("torch")
    got = []

    class Pipe:
        _callback_tensor_inputs = ["latents"]

        def __call__(self, **kw):
            got.append(kw["generator"].initial_seed())
            return types.SimpleNamespace(frames=np.zeros((1, 5, 6, 8, 3), np.float32))

    e = _engine()
    collected = []
    preset = {"seed": 4242, "_collect": collected, "fps": 24}
    assert e._run_pipe(Pipe(), "video", preset, "p", {"prompt": "p"}) == b""
    e._run_pipe(Pipe(), "video", preset, "p", {"prompt": "p"})
    assert got == [4242, 4242] and len(collected) == 10  # the same noise for every part
    assert torch is not None


# --- the worker reports parts; the parent passes them on ------------------------------------------------------------

def test_the_worker_builds_the_chain_and_tells_the_parent_after_each_part(monkeypatch, tmp_path, capsys):
    from waerhouse.localgen import worker

    first = tmp_path / "first.png"
    first.write_bytes(b"\x89PNGf")
    out = tmp_path / "out.bin"
    seen = {}

    class Fake(eng.LocalMediaEngine):
        last_mode, last_mode_label, mode_reason = "staged", "x", "y"

        def __init__(self):
            pass

        def generate_video(self, prompt, seconds=6, aspect="", allow_download=False, segment=None, chain=None):
            seen["chain"] = chain
            eng.PART_HOOK(1, 2)
            eng.PART_HOOK(2, 2)
            return b"MP4"

    monkeypatch.setattr(eng, "LocalMediaEngine", Fake)
    monkeypatch.setattr(eng, "PART_HOOK", None)
    res = worker.run({"kind": "video", "prompt": "p", "out": str(out), "frames": 121,
                      "chain": {"frames": [121, 121], "strength": 0.8, "first_frame": str(first)}})
    assert res["ok"] and seen["chain"].frames == [121, 121] and seen["chain"].first_frame == b"\x89PNGf"
    assert capsys.readouterr().out.splitlines() == [f"{eng.PART_PREFIX}1/2", f"{eng.PART_PREFIX}2/2"]


def test_the_parent_reads_part_lines_from_the_worker(monkeypatch):
    code = ("print('WAERHOUSE-PART 1/2', flush=True)\nprint('WAERHOUSE-PART 2/2', flush=True)\n" + RESULT)
    e = _engine()
    Spy(monkeypatch, "import sys, json\nreq = json.loads(sys.stdin.read())\nopen(req['out'], 'wb').write(b'MP4')\n" + code)
    done = []
    e.part_cb = lambda d, t: done.append((d, t))
    monkeypatch.setattr(e, "_confirm_gpu_free", lambda baseline: None)
    monkeypatch.setattr(e, "_wait_real_free_vram", lambda preset: None)
    data = e._generate_isolated("video", {"seconds": 6, "chain": eng.Chain(frames=[121, 121])}, "p", aspect="")
    assert data == b"MP4" and done == [(1, 2), (2, 2)]


# --- flicker settings -------------------------------------------------------------------------------------------------

def test_flow_shift_is_3_at_480p_and_5_at_720p_and_a_custom_value_is_kept():
    assert M.video_preset({}, 24)["flow_shift"] == 3.0
    assert M.video_preset({"local_wan22_resolution": "720p"}, 24)["flow_shift"] == 5.0
    assert M.video_preset({"local_wan22_flow_shift": 5.0}, 24)["flow_shift"] == 3.0  # the old default, not a choice
    assert M.video_preset({"local_wan22_flow_shift": 4.0}, 24)["flow_shift"] == 4.0
    assert M.video_preset({"local_wan22_flow_shift": 5.0, "local_wan22_resolution": "720p"}, 24)["flow_shift"] == 5.0
    assert M.normalize_video_quality({"local_wan22_flow_shift": 5.0})["local_wan22_flow_shift"] == 3.0
    from waerhouse.localgen.gen_settings import GEN_DEFAULTS, normalize_gen

    assert GEN_DEFAULTS["local_wan22_flow_shift"] == 3.0 and normalize_gen({})["local_wan22_flow_shift"] == 3.0
    assert normalize_gen({"local_wan22_flow_shift": 5.0})["local_wan22_flow_shift"] == 3.0  # migrated agents too
    p = M.video_preset({}, 24)
    assert p["steps"] == 50 and p["guidance"] == 5.0  # unchanged for now


def test_the_negative_prompt_names_flicker_warping_morphing_jitter_and_deformed_shapes():
    neg = M.video_preset({}, 24)["negative_prompt"].lower()
    for word in ("flicker", "warping", "morphing", "jitter", "deformed"):
        assert word in neg
    assert "child" in neg  # the safety terms stay


def test_vae_tiles_overlap_more_and_the_decode_is_timed(monkeypatch):
    lines = []
    monkeypatch.setattr(eng, "log_vram", lambda label, **kw: lines.append((label, kw)))

    class Vae:
        tile_sample_stride_height = 192
        use_tiling = False

        def enable_tiling(self, **kw):
            self.kw, self.use_tiling = kw, True

        def decode(self, z):
            return z

    vae = Vae()
    eng._enable_wan_tiling(vae)
    assert vae.kw["tile_sample_min_height"] == 256 and vae.kw["tile_sample_stride_width"] == 160  # 96 px overlap
    eng._time_vae_decode(vae)
    eng._time_vae_decode(vae)  # once only
    assert vae.decode(7) == 7
    labels = [label for label, _ in lines]
    assert labels == ["vae decode start", "vae decode end"] and "seconds" in lines[1][1]
    assert lines[0][1]["tiling"] is True


def test_long_clips_are_checked_part_by_part():
    assert SF.review_frame_indexes(121) == [1, 61, 121]  # one run: unchanged
    assert SF.review_frame_indexes(240) == [1, 61, 121, 122, 181, 240]  # two parts: three frames of each stretch
    assert len(SF.review_frame_indexes(600)) == 15 and SF.review_frame_indexes(2) == [1, 2]


# --- the estimate ------------------------------------------------------------------------------------------------------

def test_the_estimate_matches_the_measured_5b_run():
    p = M.video_preset({}, 24)  # 832x480, 121 frames, 50 steps
    assert 570 <= M.estimate_video_seconds(p) <= 640  # measured: about 10 min
    one = LV.single_plan(p)
    assert one.segments == [121] and abs(one.seconds - 5.04) < 0.01 and not one.chained
    assert LV.describe_plan(one, p) == "Making a 5.0 s video. About 10 min."
    two = LV.plan_video(10, {}, safe_mode=False, fps=24, full_cap=121)
    both = LV.estimate_plan_seconds(two, p)
    assert both < 2 * M.estimate_video_seconds(p) and both > M.estimate_video_seconds(p) + 300  # the load is saved once
    assert LV.estimate_plan_seconds(two, p, kept_loaded=False) > both
    assert "About" in LV.describe_plan(two, p) and "2 parts" in LV.describe_plan(two, p)
    assert LV.estimate_text(30) == "About 1 min" and LV.estimate_text(6000) == "About 1 h 40 min"


class _ChainLocal(_Local):
    """A provider whose engine can make the parts in one run (the real provider does)."""

    supports_chain = True

    def __init__(self, **kw):
        super().__init__(fps=24, frames_max=121, **kw)
        self.chain = None
        self.part_callback = None
        self.calls = []

    def generate_video(self, prompt, seconds=6, aspect=""):
        self.calls.append((prompt, seconds, self.chain, self.part_callback))
        for i in range(len(self.chain.frames) if self.chain else 1):
            if self.part_callback:
                self.part_callback(i + 1, len(self.chain.frames))
        return _clip(2, 24, "red"), "video/mp4"


@needs_ffmpeg
def test_the_tool_makes_a_chained_clip_in_one_run_and_reports_each_part(tool_env, monkeypatch):
    from waerhouse.tools import builtin

    monkeypatch.setattr("waerhouse.localgen.engine.gpu_safe_mode", lambda: False)

    local = _ChainLocal()
    ctx = _tool_ctx(local, user_text="make a 10 second video of a wave")
    result = builtin.tool_make_media(ctx, {"prompt": "a wave breaking on a beach", "kind": "video"})
    assert result.ran and result.status == "ok"
    assert len(local.calls) == 1  # one run, not one per part
    prompt, seconds, chain, _cb = local.calls[0]
    assert chain.frames == [121, 121] and seconds == 10
    said = " | ".join(ctx["_progress"])
    assert "2 parts" in said and "About" in said and "Part 1 of 2 is made" in said and "Part 2 of 2 is made" in said
    assert len(tool_env) == 1  # the output check ran once, on the joined clip (it looks at frames of every part)
    assert local.chain is None and local.part_callback is None  # the provider is left clean


@needs_ffmpeg
def test_a_plain_video_request_posts_the_estimate_before_the_run(tool_env):
    from waerhouse.tools import builtin

    local = _Local(fps=24, frames_max=121)
    order = []
    ctx = _tool_ctx(local, user_text="make a video of a wave")
    ctx["progress"] = lambda line: order.append(("say", line))
    orig = local.generate_video
    local.generate_video = lambda *a, **k: (order.append(("run", "")), orig(*a, **k))[1]
    result = builtin.tool_make_media(ctx, {"prompt": "a wave", "kind": "video"})
    assert result.ran
    assert order[0] == ("say", "Making a 5.0 s video. About 10 min.") and order[1][0] == "run"


@needs_ffmpeg
def test_the_estimate_is_posted_even_when_the_preset_is_unavailable(tool_env):
    from waerhouse.tools import builtin

    local = _Local(fps=24, frames_max=121)
    local.planned_preset = lambda: {}  # nothing from the provider: fall back to the settings
    ctx = _tool_ctx(local, user_text="make a video of a wave")
    builtin.tool_make_media(ctx, {"prompt": "a wave", "kind": "video"})
    assert any(line.startswith("Making a ") and "min." in line for line in ctx["_progress"])
    broken = _Local(fps=24, frames_max=121)

    def boom():
        raise RuntimeError("no preset")

    broken.planned_preset = boom
    ctx2 = _tool_ctx(broken, user_text="make a video of a wave")
    assert builtin.tool_make_media(ctx2, {"prompt": "a wave", "kind": "video"}).ran  # a failed estimate never stops the run
    assert any(line.startswith("Making a ") for line in ctx2["_progress"])  # and the fallback still says something


@needs_ffmpeg
def test_no_estimate_for_images_or_other_backends(tool_env):
    from waerhouse.tools import builtin

    local = _Local()
    ctx = _tool_ctx(local, user_text="draw a wave")
    ctx["media_candidates"] = lambda kind: [("imagine", local)]
    builtin.tool_make_media(ctx, {"prompt": "a wave", "kind": "video"})
    assert not any(line.startswith("Making a ") for line in ctx["_progress"])


def test_the_scheduler_gives_a_chained_clip_a_run_limit_per_part():
    from waerhouse.gpu_scheduler import GpuScheduler
    import inspect

    assert "run_limit_scale" in inspect.signature(GpuScheduler.run).parameters


@needs_ffmpeg
def test_a_three_part_clip_through_the_whole_engine_with_a_mock_pipeline(monkeypatch):
    """generate_video(chain=...) -> _generate -> _invoke per part (mock pipeline) -> blend -> an mp4 file."""
    import os
    import subprocess
    import tempfile

    from waerhouse.safety.frames import find_ffmpeg

    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    # the memory mode follows the real GPU's free VRAM (a card with room picks "staged", which needs a real encoder)
    monkeypatch.setattr(eng, "choose_mode", lambda preset, free, **kw: ("gpu", "test"))
    calls = []

    class Pipe:
        def __call__(self, **kw):
            calls.append(kw)
            n = int(kw["num_frames"])
            shade = 60 + 50 * (len(calls) - 1)  # every part comes out a different brightness
            return types.SimpleNamespace(frames=np.full((1, n, 48, 64, 3), shade / 255.0, np.float32))

    e = _engine()
    e.video_factory = lambda *a, **k: Pipe()
    monkeypatch.setattr(e, "_ensure_weights", lambda *a, **k: None)
    data = e.generate_video("a lighthouse", chain=eng.Chain(frames=[13, 13, 13]))
    assert len(calls) == 3
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "c.mp4")
    with open(path, "wb") as handle:
        handle.write(data)
    out = subprocess.run([find_ffmpeg(), "-i", path, "-f", "null", "-"], capture_output=True, text=True).stderr
    import re

    frames = int(re.findall(r"frame=\s*(\d+)", out)[-1])
    assert frames == 13 + 2 * (13 - 1 - LV.OVERLAP_FRAMES)  # parts joined, duplicates dropped, 6 frames faded per seam


# --- faces: prompt expansion, negative terms, 960x544, waiting for the card -------------------------------------------

def test_the_expansion_instructions_stay_faithful_and_keep_one_large_consistent_face():
    from waerhouse.localgen.expand import SYSTEM

    low = SYSTEM.lower()
    for phrase in ("stay faithful", "same number of people", "add nothing that changes the scene", "one consistent face",
                   "waist up or closer", "background people stay small", "never a child or teenager"):
        assert phrase in low


def test_the_negative_prompt_has_the_face_terms():
    neg = M.video_preset({}, 24)["negative_prompt"].lower()
    for term in ("distorted face", "deformed face", "morphing face", "extra limbs", "extra faces", "warped face"):
        assert term in neg


def test_960x544_is_an_option_with_its_own_shift_size_and_safe_mode_length():
    p = M.video_preset({"local_wan22_resolution": "544p"}, 24)
    assert (p["height"], p["width"]) == (960, 544) and p["resolution"] == "544p"  # stored portrait like the others
    assert p["flow_shift"] == 4.0
    assert M.video_preset({"local_wan22_resolution": "544p", "local_wan22_flow_shift": 5.0}, 24)["flow_shift"] == 4.0
    assert M.video_preset({"local_wan22_resolution": "544p", "local_wan22_flow_shift": 3.5}, 24)["flow_shift"] == 3.5
    base = M.video_preset({}, 24)
    assert M.estimate_video_seconds(base) < M.estimate_video_seconds(p) < M.estimate_video_seconds(
        M.video_preset({"local_wan22_resolution": "720p"}, 24))
    assert M.wan22_tokens(p) > M.wan22_tokens(base)
    assert M.safe_cap_frames(p) == 89 and M.safe_cap_frames(base) == 121  # GPU safe mode keeps the run's size in check
    from waerhouse.localgen.gen_settings import normalize_gen

    assert normalize_gen({"local_wan22_resolution": "544p"})["local_wan22_resolution"] == "544p"


def test_the_agent_window_offers_960x544_and_moves_the_shift_with_it(qtbot, tmp_path, monkeypatch):
    from tests.gen_ui import agent_panel
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        _editor, d = agent_panel(qtbot, host, {"installed": True, "gpu": {"name": "Radeon", "vram_gb": 24},
                                               "free_disk_gb": 200, "models_drive": "C:", "gpu_safe_mode": False})
        names = [d.video_preset.itemData(i) for i in range(d.video_preset.count())]
        d.video_preset.setCurrentIndex(names.index("wan-2.2-ti2v-5b"))
        assert [d.video_resolution.itemData(i) for i in range(d.video_resolution.count())] == ["480p", "544p", "720p"]
        d.video_resolution.setCurrentIndex(d.video_resolution.findData("544p"))
        assert d.video_shift.value() == 4.0 and d.values()["local_wan22_resolution"] == "544p"
        d.video_resolution.setCurrentIndex(d.video_resolution.findData("480p"))
        assert d.video_shift.value() == 3.0
    finally:
        host.stop()


def test_a_chat_model_still_draining_makes_the_5b_wait_instead_of_choosing_cpu_offload(monkeypatch):
    """The 5B run that loaded with CPU offload: the card still showed 5.4 GB used when the worker started."""
    monkeypatch.delenv("WAERHOUSE_NO_VRAM_WAIT", raising=False)
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24.0)
    monkeypatch.setattr(eng, "_phase", lambda text: None)
    monkeypatch.setattr(eng, "reserve_gb", lambda: 3.0)
    monkeypatch.setattr(eng, "VRAM_WAIT_S", 30.0)
    monkeypatch.setattr(eng.time, "sleep", lambda s: None)
    readings = iter([5.4, 5.4, 2.0])  # GB in use: the chat model leaves
    monkeypatch.setattr(eng, "_dedicated_gb", lambda: next(readings))
    preset = {"vram_gb": 17.0}
    free = _engine()._wait_real_free_vram(preset)
    assert free == 22.0  # waited past 18.6 GB free (enough for the 17 GB estimate, not for estimate + 3 GB reserve)
    mode, _why = eng.choose_mode({"stage_text_encoder": True, "vram_gb": 17.0}, free)
    assert mode == "staged"
    mode2, _why2 = eng.choose_mode({"stage_text_encoder": True, "vram_gb": 17.0}, 18.6)
    assert mode2 == "offload"  # what the old wait let through
