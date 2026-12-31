"""A generation the user cancels: the agent is told (it did use the tool), the chat says 'Cancelled by you'.

Mock providers only; no GPU, no real generation."""

from __future__ import annotations

from datetime import date

import pytest

from tests.test_resilience import Scripted, _engine, _rows
from tests.test_rooms import _profile, _room
from tests.test_toolsets_and_media_honesty import _call, _media_agent
from waerhouse.gpu_scheduler import SchedulerTimeout, is_user_cancel
from waerhouse.media_backends import CANCELLED_FOR_MODEL, CANCELLED_NOTICE, generate_with_fallback, media_outcome
from waerhouse.profile import Profile
from waerhouse.providers.base import ProviderError, Turn
from waerhouse.rooms import Run
from waerhouse.safety.checker import AllowChecker
from waerhouse.safety.prompts import SafetyRefusal


def test_recognises_the_user_cancelling_and_nothing_else():
    assert is_user_cancel(SchedulerTimeout("cancelled"))
    assert is_user_cancel(ProviderError("cancelled"))
    wrapped = RuntimeError("x")
    wrapped.__cause__ = SchedulerTimeout("cancelled")
    assert is_user_cancel(wrapped)
    for other in (SchedulerTimeout("queue-timeout"), SchedulerTimeout("run-timeout"), ProviderError("busy"), ValueError("cancelled by peer")):
        assert not is_user_cancel(other)


def test_neutral_text_tells_the_model_the_tool_ran():
    label, notice, for_model = media_outcome(SafetyRefusal("cancelled"))
    assert (label, notice) == ("Cancelled", "Cancelled by you")
    assert for_model.startswith("The user cancelled this generation; the tool did run.")
    assert "Do not apologize" in for_model and for_model == CANCELLED_FOR_MODEL


class _Cancelled:
    media_source = "local-diffusers"
    diffusion = False

    def __init__(self):
        self.calls = 0

    def generate_image(self, prompt, aspect=""):
        self.calls += 1
        raise SchedulerTimeout("cancelled")

    generate_video = generate_image


class _Other:
    media_source = "xai-imagine"
    diffusion = False
    calls = 0

    def generate_image(self, prompt, aspect=""):
        type(self).calls += 1
        return b"\x89PNG\r\n\x1a\nxx", "image/png"


def test_a_cancel_does_not_fall_back_to_another_backend(monkeypatch, tmp_path):
    monkeypatch.setattr("waerhouse.media_policy.media_allowed", lambda profile: True)
    first, second = _Cancelled(), _Other()
    with pytest.raises(SafetyRefusal) as err:
        generate_with_fallback(
            [("local", first), ("imagine", second)], "a red bicycle", kind="image", adult=True,
            user_text="draw a red bicycle", model_prompt="a red bicycle", checker=AllowChecker(), profile=Profile("Ada", date(1990, 1, 1)),
        )
    assert err.value.category == "cancelled" and first.calls == 1 and second.calls == 0


def test_the_local_provider_turns_a_scheduler_cancel_into_a_cancel_not_busy(monkeypatch):
    from waerhouse.providers import localgen

    sched = type("S", (), {"run": lambda self, *a, **k: (_ for _ in ()).throw(SchedulerTimeout("cancelled"))})()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: sched)
    provider = localgen.LocalMediaProvider.__new__(localgen.LocalMediaProvider)
    provider.base_url, provider.session = "http://x", None
    with pytest.raises(ProviderError) as err:
        provider._run("diffusers:image:x", "image", lambda: b"")
    assert str(err.value) == "cancelled" and is_user_cancel(err.value)
    sched2 = type("S", (), {"run": lambda self, *a, **k: (_ for _ in ()).throw(SchedulerTimeout("run-timeout"))})()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: sched2)
    with pytest.raises(ProviderError) as err:
        provider._run("diffusers:image:x", "image", lambda: b"")
    assert str(err.value) == "run-timeout"


def _cancelling_engine(tmp_path, monkeypatch, turns):
    _profile(tmp_path)
    seen = []
    provider = Scripted(turns)
    orig = provider.chat
    provider.chat = lambda messages=None, **k: (seen.append(messages), orig(messages, **k))[1]

    def cancelled(*a, **k):
        raise SafetyRefusal("cancelled")

    monkeypatch.setattr("waerhouse.media_backends.generate_with_fallback", cancelled)
    store, engine, events = _engine(tmp_path, {"xai": provider})
    return store, engine, events, seen


def test_the_agent_is_told_and_the_chat_says_cancelled_by_you(tmp_path, monkeypatch):
    store, engine, _events, seen = _cancelling_engine(tmp_path, monkeypatch, [
        Turn(text="", tool_calls=[_call("a red bicycle")]),
        Turn(text="Stopped, as you asked."),
    ])
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    tool = [m for m in seen[-1] if m.get("role") == "tool"]
    assert len(tool) == 1 and tool[0]["content"].startswith("The user cancelled this generation; the tool did run.")
    assert [r["text"] for r in _rows(store, "error")] == ["Cancelled by you"]
    lines = [r["text"] for r in store.list_messages("lab", limit=50) if r["kind"] == "tool"]
    assert len(lines) == 1 and "used" in lines[0], lines  # the chat shows the tool ran
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent"]
    assert said == ["Stopped, as you asked."]


def test_a_later_turn_still_knows_the_tool_ran_and_was_cancelled(tmp_path, monkeypatch):
    store, engine, _events, seen = _cancelling_engine(tmp_path, monkeypatch, [
        Turn(text="", tool_calls=[_call("a red bicycle")]),
        Turn(text="Cancelled."),
        Turn(text="Sure, what next?"),
    ])
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    engine.run(room, Run(id="r2", room_id="lab"), "why did you stop?")
    transcript = next(m["content"] for m in seen[-1] if m["role"] == "user" and "Room transcript" in m["content"])
    assert "cancelled it before it finished" in transcript and "not a mistake" in transcript
    assert "Cancelled by you" not in transcript.split("System:")[0]


def test_stop_during_the_run_posts_the_notice_and_makes_no_follow_up(tmp_path, monkeypatch):
    run = Run(id="r", room_id="lab")

    def cancelled(*a, **k):
        run.cancel.set()  # the user pressed Stop while the tool ran
        raise SafetyRefusal("cancelled")

    store, engine, _events, seen = _cancelling_engine(tmp_path, monkeypatch, [
        Turn(text="", tool_calls=[_call("a red bicycle")]), Turn(text="should not be asked"),
    ])
    monkeypatch.setattr("waerhouse.media_backends.generate_with_fallback", cancelled)
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, run, "draw a red bicycle")
    assert [r["text"] for r in _rows(store, "error")] == ["Cancelled by you"]
    assert not [r for r in store.list_messages("lab", limit=50) if r["role"] == "agent"]
    assert len(seen) == 1  # no follow-up call after a Stop


def test_the_stop_button_also_cancels_the_rooms_generation_job(tmp_path, monkeypatch):
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        cancelled = []

        class Sched:
            def snapshot(self):
                return {"running": {"id": "j1", "agent": "Ada", "step": "generate"},
                        "waiting": [{"id": "j2", "agent": "Other", "step": "generate"},
                                    {"id": "j3", "agent": "Ada", "step": "chat"}]}

            def cancel(self, job_id):
                cancelled.append(job_id)
                return True

        monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: Sched())
        host.store.save_agents([{"id": "ada", "name": "Ada"}])
        room = host.store.upsert_room({"id": "lab", "name": "Lab", "member_ids": ["ada"]})
        host.runs["x"] = Run(id="x", room_id=room["id"])
        assert host.cancel(room["id"]) == 1
        assert cancelled == ["j1"]
    finally:
        host.stop()


# --- chained long videos ------------------------------------------------------------------------------------

from tests.test_long_video_and_wan22 import _Local, _tool_ctx, needs_ffmpeg, tool_env  # noqa: E402,F401


class _CancelAt(_Local):
    def __init__(self, at, **kw):
        super().__init__(**kw)
        self.at = at

    def generate_video(self, prompt, seconds=6, aspect=""):
        out = super().generate_video(prompt, seconds=seconds, aspect=aspect)
        if len(self.runs) == self.at + 1:
            raise ProviderError("cancelled")
        return out


@needs_ffmpeg
def test_cancelling_part_three_of_five_drops_the_partial_video_and_tells_the_agent(tool_env):
    from waerhouse.tools import builtin

    local = _CancelAt(2)
    ctx = _tool_ctx(local)
    result = builtin.tool_make_media(ctx, {"prompt": "a wave on a beach", "kind": "video"})
    assert result.status == "cancelled" and result.ran and not result.declined
    assert result.notice == "Cancelled by you" and result.text == CANCELLED_FOR_MODEL
    assert len(local.runs) == 3 and not ctx["_saved"]  # nothing kept, nothing further generated
    assert local.segment is None


@needs_ffmpeg
def test_a_stop_between_parts_ends_the_chain_without_starting_another(tool_env):
    from waerhouse.tools import builtin

    local = _Local()
    ctx = _tool_ctx(local)
    flag = {"n": 0}

    def stopped():
        flag["n"] += 1
        return flag["n"] > 2  # parts 1 and 2 start, then Stop

    ctx["is_cancelled"] = stopped
    result = builtin.tool_make_media(ctx, {"prompt": "a wave on a beach", "kind": "video"})
    assert result.status == "cancelled" and len(local.runs) == 2 and not ctx["_saved"]


# --- Download buttons: grayed when the selected model is present; they download the selected one -----------------


def test_download_targets_the_model_selected_in_the_dialog_not_the_saved_one(tmp_path, monkeypatch):
    import time

    from tests.test_downloads import _host
    from waerhouse.client import HostClient
    from waerhouse.localgen import models as m

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    seen = []

    def fake_download(preset, cb=None, **kw):
        seen.append(preset["repo"])
        return ""

    monkeypatch.setattr(m, "download_preset", fake_download)
    try:
        client = HostClient(host.base_url(), host.token)
        # saved setting: the 1.3B; the dialog has the 5B selected
        job = client.local_media_download("video", "wan-2.2-ti2v-5b", "")
        for _ in range(60):
            row = client.local_media_job(job["id"])
            if row["status"] != "running":
                break
            time.sleep(0.05)
        assert seen == ["Wan-AI/Wan2.2-TI2V-5B-Diffusers"]
        job = client.local_media_download("video", "wan-1.3b", "")
        for _ in range(60):
            if client.local_media_job(job["id"])["status"] != "running":
                break
            time.sleep(0.05)
        assert seen[-1] == "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        job = client.local_media_download("video", "wan-1.3b", "someone/custom-wan")
        for _ in range(60):
            if client.local_media_job(job["id"])["status"] != "running":
                break
            time.sleep(0.05)
        assert seen[-1] == "someone/custom-wan"
    finally:
        host.stop()


def test_download_button_is_grayed_when_present_and_follows_the_selection(qtbot, tmp_path, monkeypatch):
    from tests.gen_ui import agent_panel
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        sent = []
        editor, d = agent_panel(qtbot, host)
        monkeypatch.setattr(d.client, "local_media_download",
                            lambda kind, preset="", repo=None: sent.append((kind, preset, repo)) or {})
        d.apply_status({
            "installed": True, "gpu": {"name": "Radeon", "vram_gb": 24}, "free_disk_gb": 200, "models_drive": "C:",
            "present": {"image": {"sdxl-base": True}, "video": {"wan-1.3b": True, "wan-2.2-ti2v-5b": False}},
        })
        d._select_data(d.image_preset, "sdxl-base")
        d._select_data(d.video_preset, "wan-1.3b")
        assert not d.download_video.isEnabled() and "downloaded" in d.download_video.text()
        assert not d.download_image.isEnabled()
        d._select_data(d.video_preset, "wan-2.2-ti2v-5b")
        assert d.download_video.isEnabled() and "34.2" in d.download_video.text()
        d.download_video.click()
        for thread in list(d._threads):
            thread.wait(3000)
        assert sent == [("video", "wan-2.2-ti2v-5b", "")]
        d.video_repo.setText("someone/custom")  # a custom repo can't be known to be present: enabled
        d._select_data(d.video_preset, "wan-1.3b")
        assert d.download_video.isEnabled()
    finally:
        host.stop()


def test_settings_model_manager_has_a_download_button_per_model(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from tests.test_downloads import _host
    from waerhouse.client import HostClient
    from waerhouse.ui.dialogs import SettingsDialog

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        client = HostClient(host.base_url(), host.token)
        sent = []
        monkeypatch.setattr(client, "local_media_download", lambda kind, preset="", repo=None: sent.append((kind, preset, repo)) or {})
        d = SettingsDialog(client)
        qtbot.addWidget(d)
        for thread in list(d._threads):
            thread.wait(3000)
        d._apply_local_status({
            "installed": True, "gpu": {"name": "Radeon", "vram_gb": 24}, "free_disk_gb": 200, "models_drive": "C:",
            "present": {"image": {"sdxl-base": True}, "video": {"wan-1.3b": True, "wan-2.2-ti2v-5b": False}},
        })
        assert set(d.model_buttons) >= {"sdxl-base", "sdxl-turbo", "sdxl-lightning", "chroma1-hd", "z-image-turbo",
                                        "wan-2.2-ti2v-5b", "wan-1.3b"}
        # downloaded: grayed out; missing: enabled and it downloads that model
        assert not d.model_buttons["sdxl-base"].isEnabled() and d.model_buttons["sdxl-base"].text() == "Downloaded"
        assert not d.model_buttons["wan-1.3b"].isEnabled()
        assert d.model_buttons["chroma1-hd"].isEnabled() and "27.5" in d.model_buttons["chroma1-hd"].text()
        assert d.model_buttons["wan-2.2-ti2v-5b"].isEnabled() and "34.2" in d.model_buttons["wan-2.2-ti2v-5b"].text()
        d.model_buttons["chroma1-hd"].click()
        for thread in list(d._threads):
            thread.wait(3000)
        assert sent == [("image", "chroma1-hd", "")]
        # the generation settings are not in Settings any more: they live in the agent window
        for name in ("image_preset", "video_preset", "video_resolution", "image_steps", "video_steps", "wan_quality"):
            assert not hasattr(d, name), name
    finally:
        host.stop()


def test_status_reports_which_models_are_present(tmp_path, monkeypatch):
    from waerhouse.localgen import install, models as m

    monkeypatch.setattr(m, "models_dir", lambda: tmp_path)
    repo = m.VIDEO_PRESETS["wan-2.2-ti2v-5b"]["repo"]
    folder = m.local_dir_for(repo, tmp_path)
    folder.mkdir(parents=True)
    (folder / m.COMPLETE_MARK).write_text("ok")
    present = install.local_media_status()["present"]
    assert present["video"]["wan-2.2-ti2v-5b"] is True and present["video"]["wan-1.3b"] is False
    assert present["image"]["sdxl-base"] is False
