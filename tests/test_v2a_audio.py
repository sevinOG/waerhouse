"""Video-to-audio / MMAudio tests (private build only; dropped in public export)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_audio_tools import FakeAudio, Turn, _audio_room, _call, _say_as_user, make_mp4, needs_ffmpeg
from tests.test_resilience import Scripted
from waerhouse.rooms import Run
from tests.test_layering_and_chaining import RATE, _band_db, _pcm, _tone, _tones
from waerhouse.localgen import audio_video as av


def test_private_build_includes_mmaudio_preset_and_scheduler_name(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    from waerhouse.gpu_scheduler import friendly_model
    from waerhouse.host.server import Host

    assert Host._preset_for("audio", {}, 0)["id"] == "mmaudio"
    assert friendly_model("diffusers:audio:hkchengrex/MMAudio") == "MMAudio"

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    assert Host._preset_for("audio", {}, 0)["id"] == "mmaudio"
    monkeypatch.setenv("WAERHOUSE_ENABLE_VIDEO_TO_AUDIO", "0")
    with pytest.raises(ValueError):
        Host._preset_for("audio", {}, 0)


@needs_ffmpeg
def test_the_sound_job_writes_its_out_bin_like_the_worker_does(tmp_path):
    from waerhouse.localgen import audio_run
    from waerhouse.localgen.v2a import pipeline as pl

    class Runner:
        def load(self):
            pass

        def generate(self, clip, sync, prompt, *, duration, seed, steps, cfg):
            return np.zeros(int(duration * pl.SAMPLE_RATE), dtype=np.float32) + 0.05

        def close(self):
            pass

    clip = tmp_path / "source.mp4"
    clip.write_bytes(make_mp4(2.0))
    out = tmp_path / "out.bin"
    out.write_bytes(b"")
    result = audio_run.run_audio({"source": str(clip), "out": str(out), "workdir": str(tmp_path), "prompt": ""},
                                 runner_factory=Runner)
    assert result["ok"] and av.probe(out)["has_audio"] and av.probe(out)["has_video"]


@needs_ffmpeg
def test_the_sfx_job_layers_on_a_clip_that_already_has_music(tmp_path):
    from waerhouse.localgen import audio_run
    from waerhouse.localgen.v2a import pipeline as pl

    class Runner:
        def load(self):
            pass

        def generate(self, clip, sync, prompt, *, duration, seed, steps, cfg):
            return _tone(duration, rate=pl.SAMPLE_RATE)

        def close(self):
            pass

    clip = tmp_path / "source.mp4"
    clip.write_bytes(make_mp4(2.0, sound=True))
    out = tmp_path / "out.bin"
    audio_run.run_audio({"source": str(clip), "out": str(out), "workdir": str(tmp_path), "prompt": "footsteps"},
                        runner_factory=Runner)
    tones = _tones(out)
    assert tones["own"] > 50 and tones["new"] > 50, tones


@needs_ffmpeg
def test_effects_job_then_voice_job_the_effects_survive_to_the_end(tmp_path):
    from waerhouse.localgen import audio_run
    from waerhouse.localgen import voice_pipeline as vp
    from waerhouse.localgen.v2a import pipeline as pl
    from waerhouse.localgen.voice_run import run_voice

    class Effects:
        def load(self):
            pass

        def generate(self, clip, sync, prompt, *, duration, seed, steps, cfg):
            return _tone(duration, hz=440.0, rate=pl.SAMPLE_RATE)

        def close(self):
            pass

    class Kokoro:
        def say(self, text, voice, speed):
            return _tone(1.0, hz=1000.0, rate=vp.SAMPLE_RATE)

        def close(self):
            pass

    silent = tmp_path / "silent.mp4"
    silent.write_bytes(make_mp4(5.0))
    fx = tmp_path / "fx.bin"
    audio_run.run_audio({"source": str(silent), "out": str(fx), "workdir": str(tmp_path), "prompt": "footsteps"},
                        runner_factory=Effects)
    voiced = tmp_path / "voiced.bin"
    run_voice({"source": str(fx), "out": str(voiced), "workdir": str(tmp_path), "prompt": "happy sakk day",
               "start": 0.0}, runner_factory=Kokoro)
    after = _pcm(voiced)
    assert len(after) / RATE > 4.8
    late = after[int(3.5 * RATE):int(4.5 * RATE)]
    assert _band_db(late, 440) > _band_db(_pcm(fx)[int(3.5 * RATE):int(4.5 * RATE)], 440) - 3


def test_another_agents_video_gets_no_sound_until_the_user_says_yes(tmp_path, monkeypatch):
    store, engine, fake, media = _audio_room(tmp_path, monkeypatch, [])
    room = store.get_room("lab")
    # the model tries add_audio the moment the clip appears: refused in code, nothing queued
    scripted = Scripted([Turn(text="", tool_calls=[_call("add_audio", media_id=media)]),
                         Turn(text="Want me to add sound to that?")])
    engine.provider_factory = lambda profile, key, session: scripted
    _say_as_user(store, "that looks nice", 1)
    engine.run(room, Run(id="r1", room_id="lab"), "that looks nice")
    assert fake.sound_calls == []
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent" and r.get("kind") == "chat"]
    assert said and "add sound" in said[-1]
    # the user says yes to the offer: now the same call runs
    scripted2 = Scripted([Turn(text="", tool_calls=[_call("add_audio", media_id=media)]), Turn(text="Done.")])
    engine.provider_factory = lambda profile, key, session: scripted2
    _say_as_user(store, "yes please", 2)
    engine.run(room, Run(id="r2", room_id="lab"), "yes please")
    assert len(fake.sound_calls) == 1
    rows = [r for r in store.list_messages("lab", limit=50) if r.get("audio_of") == media]
    assert rows and rows[0]["media_audio"] is True and rows[0]["speaker_id"] == "aud"


@needs_ffmpeg

@needs_ffmpeg
def test_a_failed_sound_job_tells_the_user_what_failed(tmp_path, monkeypatch):
    store, engine, fake, media = _audio_room(tmp_path, monkeypatch, [])
    fake.fail = RuntimeError("AudioVideoError: couldn't put the sound into the clip (Invalid argument)")
    room = store.get_room("lab")
    engine.provider_factory = lambda profile, key, session: Scripted(
        [Turn(text="", tool_calls=[_call("add_audio", media_id=media)]), Turn(text="Sorry, that failed.")])
    _say_as_user(store, "add sound to this please", 1)
    engine.run(room, Run(id="r1", room_id="lab"), "add sound to this please")
    errors = [r["text"] for r in store.list_messages("lab", limit=50) if r.get("kind") == "error"]
    assert errors and "couldn't put the sound into the clip (Invalid argument)" in errors[-1]
    assert "isn't available" not in errors[-1]


def test_windows_music_packages_include_what_loguru_needs_when_installed_without_deps(monkeypatch):
    """pip --no-deps skips loguru's own Windows requirements; the music model's import then fails at runtime."""
    import importlib
    import sys

    from waerhouse.localgen import audio

    monkeypatch.setattr(sys, "platform", "win32")
    try:
        importlib.reload(audio)
        assert audio.PACKAGES["music"]["win32_setctime"] == "win32-setctime"
        assert audio.PACKAGES["music"]["colorama"] == "colorama"
        assert "win32_setctime" not in audio.PACKAGES["audio"]
    finally:
        monkeypatch.undo()
        importlib.reload(audio)
    assert ("win32_setctime" in audio.PACKAGES["music"]) == (sys.platform == "win32")
