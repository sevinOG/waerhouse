"""Unit & integration tests for Waerhouse Media Studio (private-build feature)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

import pytest

from waerhouse.agents import Agent
from waerhouse.features import (
    PUBLIC_EXPORT_DROP_FILES,
    features_dict,
    media_editor_enabled,
    media_editor_package_present,
)
from waerhouse.media.edl import normalize_edl, validate_edl
from waerhouse.media.ffmpeg import find_ffmpeg, video_encode_args
from waerhouse.media.jobs import MediaJobRunner
from waerhouse.media.library import MediaLibrary
from waerhouse.media.ops import (
    SEGUE_STYLES,
    build_audio_finish_cmd,
    build_captions_cmd,
    build_concat_cmd,
    build_layout_9x16_cmd,
    build_proxy_cmd,
    build_speed_cmd,
    build_trim_cmd,
    build_xfade_cmd,
    contact_sheet,
    cut_clips,
    describe,
    detect_events,
    pick_segues,
    probe_media,
    qa_check,
)
from waerhouse.media.planner import STYLE_PRESETS, plan_edit
from waerhouse.media.tools import MEDIA_EDITOR_TOOLS, register_media_tools
from waerhouse.rooms import allowed_tool_names
from waerhouse.tools import registry
from waerhouse.winproc import hidden_kwargs

HAS_FFMPEG = find_ffmpeg() is not None


def _make_synthetic_clip(out_path: Path, *, dur: float = 3.0, color: str = "blue", freq: int = 440) -> Path:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=24:duration={dur}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={dur}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, **hidden_kwargs())
    return out_path


# ---- 1. Feature gating & public export ----

def test_public_private_feature_gating(monkeypatch):
    assert media_editor_package_present() is True
    for expected in (
        "waerhouse/media/",
        "waerhouse/ui/media_page.py",
        "mobile_web/js/media.js",
        "tests/test_media_editor.py",
    ):
        assert expected in PUBLIC_EXPORT_DROP_FILES

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    assert media_editor_enabled({"media_editor_enabled": True}) is False
    assert features_dict({"media_editor_enabled": True})["media_editor"] is False

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
    assert media_editor_enabled({}) is True
    assert features_dict({})["media_editor"] is True

    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    monkeypatch.delenv("WAERHOUSE_ENABLE_MEDIA_EDITOR", raising=False)
    assert media_editor_enabled({}) is False
    assert media_editor_enabled({"media_editor_enabled": True}) is True


# ---- 2. Command builders ----

def test_ffmpeg_command_builders():
    proxy = build_proxy_cmd("in.mp4", "proxy.mp4", height=1080, fps=60, encoder="h264_amf")
    assert "h264_amf" in proxy
    assert any("scale=-2:1080" in a for a in proxy)

    trim = build_trim_cmd("in.mp4", "out.mp4", start=2.5, end=7.5, encoder="libx264")
    assert "-ss" in trim and "2.500" in trim and "5.000" in trim

    cc = build_concat_cmd("list.txt", "cat.mp4", fadeout_s=0.5, total_dur=10.0)
    assert "-f" in cc and "concat" in cc and any("fade=t=out" in a for a in cc)

    xf = build_xfade_cmd(["a.mp4", "b.mp4"], [3.0, 3.0], ["wipeleft"], "x.mp4", xfade_s=0.35)
    assert any("xfade=transition=wipeleft" in a for a in xf)
    assert any("acrossfade=" in a for a in xf)

    sp = build_speed_cmd("in.mp4", "fast.mp4", factor=2.5, has_audio=True)
    assert any("setpts=" in a for a in sp)
    assert any("atempo=2.0,atempo=1.2500" in a for a in sp)

    for mode in ("crop", "blur", "hud"):
        ly = build_layout_9x16_cmd("in.mp4", f"{mode}.mp4", mode=mode, zoom=1.2)
        assert "-filter_complex" in ly
    hud_cmd = build_layout_9x16_cmd("in.mp4", "hud.mp4", mode="hud")
    assert any("vstack=inputs=3" in a for a in hud_cmd)

    af_plain = build_audio_finish_cmd("in.mp4", "out.mp4", loudnorm=-14.0)
    assert any("loudnorm=I=-14.0" in a for a in af_plain)

    af_duck = build_audio_finish_cmd("in.mp4", "out.mp4", loudnorm=-14.0, music="bg.mp3", music_gain=0.35, duck=True)
    assert any("sidechaincompress" in a and "amix=inputs=2" in a for a in af_duck)

    cap = build_captions_cmd("in.mp4", "cap.mp4", [{"t": 0.5, "dur": 2.0, "text": "Clutch: 1v3!"}], style="bold")
    assert any("drawtext=" in a and "fontsize=48" in a for a in cap)

    assert "-c:v" in video_encode_args("h264_amf")


# ---- 3. EDL & Planner ----

def test_segues_and_planner_rules():
    seq = pick_segues(6, "auto")
    assert len(seq) == 6
    for i in range(1, len(seq)):
        assert seq[i] != seq[i - 1]
    assert set(seq).issubset(set(SEGUE_STYLES))

    events = [
        {"t": 15.0, "type": "audio_peak", "score": 2.0},
        {"t": 45.0, "type": "audio_peak", "score": 5.0, "medal_end": 47.5},
        {"t": 90.0, "type": "scene_flash", "score": 3.0},
    ]
    edl = plan_edit(
        "match.mp4",
        events,
        duration_s=120.0,
        style="halo",
        target_len=60.0,
        result_onset=112.0,
        result="Victory",
        deaths=[[10.0, 12.0]],
        title="Halo Test",
    )
    assert validate_edl(edl) == []
    clips = edl["clips"]
    # First clip should be cold-open hook from strongest engagement (t=45)
    assert clips[0]["role"] == "hook"
    # Body clips must be chronological and respect death boundary (12.0) and medal_end (47.5)
    body = [c for c in clips if c["role"] == "body"]
    assert body[0]["start"] >= 12.0
    assert all(body[i]["start"] >= body[i - 1]["start"] for i in range(1, len(body)))
    medal_clip = next(c for c in body if c.get("medal_end"))
    assert medal_clip["end"] >= medal_clip["medal_end"]
    # Outro at the end
    assert clips[-1]["role"] == "outro"
    assert edl["result"] == "Victory"


def test_edl_validation_catches_errors():
    assert validate_edl({"source": "a.mp4", "clips": []})
    bad = normalize_edl({"source": "", "clips": [{"clip": "c1", "start": 5, "end": 5}]})
    errs = validate_edl(bad)
    assert any("end" in e for e in errs)
    assert any("source" in e for e in errs)


# ---- 4. Tool registration & permissions ----

def test_tool_registration_and_permissions(monkeypatch, tmp_path):
    register_media_tools()
    for name in MEDIA_EDITOR_TOOLS:
        assert registry.get(name) is not None

    agent_no = Agent(id="a1", name="Plain", tool_video_edit=False)
    agent_yes = Agent(id="a2", name="Editor", tool_video_edit=True)

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    assert "video_edit" not in allowed_tool_names(agent_yes)
    res_pub = registry.execute("media_list", {}, {"allow_video_edit": True, "data_dir": str(tmp_path)})
    assert res_pub.declined is True

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
    assert "video_edit" not in allowed_tool_names(agent_no)
    assert "video_edit" in allowed_tool_names(agent_yes)
    assert "video_auto_edit" in allowed_tool_names(agent_yes)

    res_denied = registry.execute("media_list", {}, {"allow_video_edit": False, "data_dir": str(tmp_path)})
    assert res_denied.declined is True

    res_ok = registry.execute("media_list", {}, {"allow_video_edit": True, "data_dir": str(tmp_path)})
    assert res_ok.ran is True and res_ok.status == "ok"
    data = json.loads(res_ok.text)
    assert "library" in data


# ---- 5. End-to-end ffmpeg ops & background job runner ----

@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_job_runner_and_approval_flow_with_synthetic_clips(tmp_path, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
    clip1 = _make_synthetic_clip(tmp_path / "c1.mp4", dur=2.5, freq=440)
    clip2 = _make_synthetic_clip(tmp_path / "c2.mp4", dur=2.5, freq=880)

    meta = probe_media(clip1)
    assert meta["w"] == 320 and meta["h"] == 180 and meta["audio"] is True
    assert meta["duration"] >= 2.0

    sheet = contact_sheet(clip1, tmp_path / "sheet.jpg", n_frames=4, cols=2)
    assert sheet.is_file() and sheet.stat().st_size > 1000

    lib = MediaLibrary(tmp_path / "lib")
    r1 = lib.import_file(clip1, name="clip_a.mp4")
    r2 = lib.import_file(clip2, name="clip_b.mp4")
    assert Path(r1["thumb_path"]).is_file()
    assert len(lib.list_items()) == 2

    posted: list[str] = []
    runner = MediaJobRunner(lib, max_workers=2, on_complete=lambda j: posted.append(j.job_id))
    try:
        # 5a. video_auto_edit with require_approval=True
        job = runner.submit_auto_edit(
            [r1["path"], r2["path"]],
            title="synth_auto",
            style="generic",
            target_len=10.0,
            transition="xfade",
            require_approval=True,
            gpu=False,
        )
        deadline = time.time() + 30.0
        while time.time() < deadline:
            cur = runner.get_job(job.job_id)
            if cur and cur["status"] in ("awaiting_approval", "failed"):
                break
            time.sleep(0.1)
        cur = runner.get_job(job.job_id)
        assert cur is not None and cur["status"] == "awaiting_approval", cur
        assert cur["edl_id"]
        assert cur["contact_sheet_id"]

        # Approve EDL -> resumes & completes
        runner.approve_and_render_edl(cur["edl_id"], gpu=False)
        deadline = time.time() + 45.0
        while time.time() < deadline:
            cur = runner.get_job(job.job_id)
            if cur and cur["status"] in ("completed", "failed"):
                break
            time.sleep(0.15)
        cur = runner.get_job(job.job_id)
        assert cur is not None and cur["status"] == "completed", cur
        assert cur["output_media_id"]
        assert Path(cur["output_path"]).is_file()
        assert Path(cur["description_path"]).is_file()
        assert job.job_id in posted

        # 5b. video_edit explicit ops (trim + speed + captions)
        edit_job = runner.submit_video_edit(
            [r1["path"]],
            ops=[
                {"op": "trim", "start": 0.2, "end": 1.8},
                {"op": "captions", "items": [{"t": 0.1, "dur": 1.0, "text": "Synth Test"}]},
            ],
            output_name="trimmed_cap.mp4",
            gpu=False,
        )
        deadline = time.time() + 30.0
        while time.time() < deadline:
            ec = runner.get_job(edit_job.job_id)
            if ec and ec["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)
        ec = runner.get_job(edit_job.job_id)
        assert ec is not None and ec["status"] == "completed", ec
        assert Path(ec["output_path"]).is_file()
    finally:
        runner.shutdown()


# ---- 6. Desktop UI tab presence & offscreen render ----

def test_media_page_and_main_window_gating(tmp_path):
    mw_src = (Path(__file__).resolve().parents[1] / "waerhouse" / "ui" / "main_window.py").read_text(encoding="utf-8")
    assert 'addTab(self.media_page, "Media")' in mw_src
    assert "media_editor_enabled" in mw_src

    from PySide6.QtWidgets import QApplication
    from waerhouse.ui.media_page import MediaPage

    app = QApplication.instance() or QApplication([])
    lib = MediaLibrary(tmp_path / "ui_lib")
    runner = MediaJobRunner(lib, max_workers=1)
    try:
        page = MediaPage(None, library=lib, runner=runner)
        assert page.tabs.count() == 3
        assert page.tabs.tabText(0) == "Library"
        assert page.tabs.tabText(1) == "Jobs"
        assert page.tabs.tabText(2) == "EDL Review"
        page.close()
    finally:
        runner.shutdown()
