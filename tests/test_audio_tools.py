"""Audio tools (sound for a video, music): consent in code, the GPU job plumbing, and the ffmpeg side.

Mocks only: a fake provider stands in for the models; no GPU, no network. Clips are tiny real files made by ffmpeg.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.av_fixtures import ffmpeg_ok, make_mp4
from tests.test_media_backends import Verdicts
from tests.test_resilience import Scripted, _engine
from tests.test_rooms import _agent, _profile, _room
from waerhouse import audio_consent as ac
from waerhouse.localgen import audio_video as av
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import Run, allowed_tool_names
from waerhouse.safety.output_check import ok, register_checker

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_ok(), reason="no ffmpeg")


# --- consent rules (pure text) ---------------------------------------------------------------------------------------

def _row(role, text, **extra):
    return {"role": role, "kind": extra.pop("kind", "chat"), "text": text, **extra}


def _video(speaker="vid", run_id="r0", **extra):
    return _row("agent", "Made a file.", kind="media", media_id="v1", speaker_id=speaker, speaker_name="Vee",
                run_id=run_id, **extra)


def test_nobody_may_add_sound_unasked_and_the_user_decides():
    rows = [_row("user", "make a video of a cat"), _video()]
    assert ac.check_consent(rows, "v1") == (False, "no-request")
    rows.append(_row("user", "add sound to it"))
    assert ac.check_consent(rows, "v1") == (True, "asked")
    rows.append(_row("user", "actually no sound please"))
    assert ac.check_consent(rows, "v1") == (False, "declined")


def test_an_offer_needs_a_yes_and_a_yes_without_an_offer_is_nothing():
    rows = [_video(), _row("user", "sure")]
    assert ac.check_consent(rows, "v1")[0] is False
    rows = [_video(), _row("agent", "Want me to add sound to that?", speaker_id="aud"), _row("user", "yes please")]
    assert ac.check_consent(rows, "v1") == (True, "approved")


def test_music_and_sound_are_asked_for_separately():
    rows = [_video(), _row("user", "add some music to it")]
    assert ac.check_consent(rows, "v1", kind="music") == (True, "asked")
    assert ac.check_consent(rows, "v1", kind="sfx")[0] is False
    assert ac.asks_for_audio("write me a song about rain", "music") and not ac.asks_for_audio("hello there", "music")
    assert ac.music_consent([], "make me a lofi beat") == (True, "asked")
    assert ac.music_consent([], "how are you") == (False, "no-request")
    assert ac.music_consent([], "no music please")[1] == "declined"
    offered = [_row("agent", "Want me to compose a song?", speaker_id="aud")]
    assert ac.music_consent(offered, "yes") == (True, "approved")
    assert ac.music_consent([], "yes")[0] is False


def test_the_turn_hint_only_names_the_tools_the_agent_has():
    rows = [_video(speaker="vid"), ]
    kinds = {"v1": "video"}
    both = ac.turn_hint(rows, kinds, agent_id="aud", agent_name="Aud", sfx=True, music=True)
    assert "ONE short line" in both and "add_audio" in both and "make_music" in both
    only_music = ac.turn_hint(rows, kinds, agent_id="aud", agent_name="Aud", sfx=False, music=True)
    assert "make_music" in only_music and "add_audio" not in only_music
    mine = ac.turn_hint(rows, kinds, agent_id="vid", agent_name="Vee", sfx=True)
    assert "only when the user asks" in mine and "do not offer" in mine


# --- the tools: enforced in code, whatever the model says ------------------------------------------------------------

class FakeAudio:
    media_source = "unit-audio"
    diffusion = False

    def __init__(self):
        self.sound_calls, self.music_calls = [], []
        self.clip = make_mp4(1.0, sound=True)  # a real clip: the output check reads its frames
        self.fail = None  # an exception to raise instead of making sound

    def add_audio(self, video, prompt=""):
        self.sound_calls.append((len(video), prompt))
        if self.fail is not None:
            raise self.fail
        return self.clip, "video/mp4"

    def make_music(self, prompt, lyrics="", seconds=30, video=None):
        self.music_calls.append((prompt, lyrics, seconds, bool(video)))
        return self.clip, "video/mp4"


def _audio_room(tmp_path, monkeypatch, turns, *, adult=True):
    register_checker("unit-audio", lambda: Verdicts(ok()))
    _profile(tmp_path, adult=adult)
    fake = FakeAudio()
    monkeypatch.setattr("waerhouse.rooms.audio_kinds", lambda agent, chat=None: ["sfx", "music"])
    monkeypatch.setattr("waerhouse.rooms.audio_candidates", lambda agent, chat, kind, session=None: [("provider", fake)])
    store, engine, _events = _engine(tmp_path, {"xai": Scripted(turns)})
    aud = _agent("aud", "Aud", reply="always", tool_audio=True)
    aud["tool_audio"] = True
    vid = _agent("vid", "Vee", kind="media", reply="mention")
    room = _room(store, [aud, vid], max_hops=1)
    media = store.save_media(make_mp4(1.0), "video/mp4")
    store.append_message({"id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "vid", "speaker_name": "Vee",
                          "color": "#fff", "text": "Made a file.", "kind": "media", "media_id": media, "run_id": "r0",
                          "media_prompt": "a cat on a sofa", "media_audio": False})
    return store, engine, fake, media


def _say_as_user(store, text, n):
    store.append_message({"id": f"u{n}", "room_id": "lab", "role": "user", "speaker_id": "user", "speaker_name": "You",
                          "color": "#eee", "text": text, "kind": "chat", "media_id": "", "run_id": ""})


def _call(name, **args):
    return ToolCall(id="c1", name=name, arguments=args)


@needs_ffmpeg
def test_standalone_music_only_when_asked(tmp_path, monkeypatch):
    store, engine, fake, _media = _audio_room(tmp_path, monkeypatch, [])
    room = store.get_room("lab")
    scripted = Scripted([Turn(text="", tool_calls=[_call("make_music", prompt="calm piano")]), Turn(text="ok")])
    engine.provider_factory = lambda profile, key, session: scripted
    _say_as_user(store, "just chatting", 1)
    engine.run(room, Run(id="r1", room_id="lab"), "just chatting")
    assert fake.music_calls == []
    scripted = Scripted([Turn(text="", tool_calls=[_call("make_music", prompt="calm piano", seconds=500)]), Turn(text="ok")])
    engine.provider_factory = lambda profile, key, session: scripted
    _say_as_user(store, "make me some calm piano music", 2)
    engine.run(room, Run(id="r2", room_id="lab"), "make me some calm piano music")
    assert len(fake.music_calls) == 1
    prompt, lyrics, seconds, on_video = fake.music_calls[0]
    assert prompt == "calm piano" and seconds <= 120 and on_video is False
    made = [r for r in store.list_messages("lab", limit=50) if r.get("media_music")]
    assert made and made[0]["media_audio"] is True


@needs_ffmpeg
def test_a_minor_gets_no_audio_tools(tmp_path, monkeypatch):
    store, engine, fake, _media = _audio_room(tmp_path, monkeypatch, [], adult=False)
    room = store.get_room("lab")
    scripted = Scripted([Turn(text="", tool_calls=[_call("make_music", prompt="x")]), Turn(text="hi")])
    engine.provider_factory = lambda profile, key, session: scripted
    _say_as_user(store, "make me some music", 1)
    engine.run(room, Run(id="r1", room_id="lab"), "make me some music")
    assert fake.music_calls == []
    assert allowed_tool_names(type("A", (), {"tool_search": False, "tool_fetch": False, "tool_files": False,
                                             "tool_shell": False, "tool_media": False})(), media=False,
                              audio=["sfx", "music"]) == []


def test_audio_tools_are_their_own_class_and_follow_the_agent_settings():
    from waerhouse.agents import Agent, apply_kind_limits, derive_kind

    audio_only = Agent("a", "A", tool_audio=True, toolsets_v=1)
    assert audio_only.to_dict()["tool_audio"] is True and audio_only.to_dict()["tool_media"] is False
    assert derive_kind({"tool_audio": True}) == "media"
    assert apply_kind_limits({"tool_audio": True, "tool_media": True, "toolsets_v": 1}, media_ok=False)["tool_audio"] is False
    names = allowed_tool_names(audio_only, audio=["music"])
    assert names == ["make_music"]
    media_only = Agent("m", "M", tool_media=True, toolsets_v=1)
    assert allowed_tool_names(media_only, audio=[]) == ["make_media"]
    both = Agent("b", "B", tool_media=True, tool_audio=True, toolsets_v=1)
    from waerhouse.features import video_to_audio_enabled

    expected = ["make_media", "add_audio", "make_music"] if video_to_audio_enabled() else ["make_media", "make_music"]
    assert allowed_tool_names(both, audio=["sfx", "music"]) == expected


# --- ffmpeg side -----------------------------------------------------------------------------------------------------

def test_window_planning_and_joining():
    assert av.plan_windows(5.0) == [(0.0, 5.0)]
    windows = av.plan_windows(20.0, 8.0)
    assert len(windows) == 3 and abs(sum(length for _s, length in windows) - 20.0) < 0.01
    joined = av.join_chunks([np.ones(1000, dtype=np.float32), np.ones(1000, dtype=np.float32)], 1000, fade_s=0.1)
    assert joined.shape[0] > 1000 and float(joined.max()) <= 1.5


@needs_ffmpeg
def test_mux_puts_a_track_on_a_clip_and_a_music_card_plays_alone(tmp_path):
    clip = tmp_path / "in.mp4"
    clip.write_bytes(make_mp4(2.0))
    wav = tmp_path / "a.wav"
    av.write_wav(wav, np.stack([np.sin(np.linspace(0, 400, 96000)), np.sin(np.linspace(0, 300, 96000))]).astype(np.float32), 48000)
    out = tmp_path / "out.bin"  # what a job really writes to: no .mp4 name, so the container must be named
    av.mux(clip, wav, out)
    info = av.probe(out)
    assert info["has_audio"] and info["has_video"] and 1.8 < info["duration"] < 2.3
    card = tmp_path / "card.bin"
    av.music_card(wav, card)
    assert av.probe(card)["has_audio"] and av.probe(card)["has_video"]


@needs_ffmpeg
def test_music_job_runs_with_a_fake_model_and_muxes_to_the_clip_length(tmp_path):
    from waerhouse.localgen import music_pipeline as mp
    from waerhouse.localgen.music_run import run_music

    class Runner:
        def generate(self, caption, lyrics="", *, seconds=30.0, seed=42, steps=8):
            self.seen = (caption, lyrics, seconds)
            return np.zeros((2, int(max(seconds, mp.MIN_SECONDS) * mp.SAMPLE_RATE)), dtype=np.float32) + 0.1

    clip = tmp_path / "source.mp4"
    clip.write_bytes(make_mp4(2.0))
    out = tmp_path / "out.bin"
    runner = Runner()
    result = run_music({"source": str(clip), "out": str(out), "workdir": str(tmp_path), "prompt": "calm"},
                       runner_factory=lambda: runner)
    assert result["ok"] and av.probe(out)["has_audio"] and av.probe(out)["duration"] < 3.0
    alone = tmp_path / "alone.bin"
    run_music({"out": str(alone), "workdir": str(tmp_path), "prompt": "calm", "seconds": 12},
              runner_factory=lambda: runner)
    assert av.probe(alone)["duration"] > 10


def test_music_prompt_format_and_limits():
    from waerhouse.localgen import music_pipeline as mp

    caption, lyric = mp.prompt_texts("calm piano", "", 30)
    assert "# Caption\ncalm piano" in caption and "duration: 30 seconds" in caption and "[Instrumental]" in lyric
    assert mp.clamp_seconds(1) == mp.MIN_SECONDS and mp.clamp_seconds(9999) == mp.MAX_SECONDS
    assert mp.latent_frames(10) == 250


def test_music_and_listen_models_are_downloads_not_auto(monkeypatch, tmp_path):
    from waerhouse.localgen import models

    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    music = models.MUSIC_PRESETS["acestep"]
    assert not models.preset_ready(music) and music["size_gb"] > 6
    assert "ACE-Step/Ace-Step1.5" in models.preset_repos(music)
    assert models.patterns_for("ACE-Step/Ace-Step1.5", music)[0] == "acestep-v15-turbo/config.json"
    assert models.music_preset({"local_music_model": "none"}) is None
    assert models.music_preset({"local_music_model": "acestep"})["id"] == "acestep"
    from waerhouse.localgen.audio import listen_state, music_state

    assert music_state({"local_music_model": "acestep"})[0] == "download"
    assert music_state({})[0] == "none" and listen_state()[0] == "download"


def test_download_kinds_include_music_and_listen():
    from waerhouse.host.server import Host

    assert Host._preset_for("music", {}, 0)["id"] == "acestep"
    assert Host._preset_for("listen", {}, 0)["id"] == "whisper-small"


def test_scheduler_names_the_new_job_kinds():
    from waerhouse.gpu_scheduler import friendly_model

    assert friendly_model("diffusers:music:ACE-Step/Ace-Step1.5") == "ACE-Step"
    assert friendly_model("diffusers:listen:openai/whisper-small") == "Whisper"


@needs_ffmpeg
def test_a_mux_failure_says_why_without_a_path_and_leaves_ffmpegs_words_in_the_log(tmp_path, capsys):
    clip = tmp_path / "in.mp4"
    clip.write_bytes(make_mp4(1.0))
    wav = tmp_path / "a.wav"
    av.write_wav(wav, np.zeros(8000, dtype=np.float32), 8000)
    with pytest.raises(av.AudioVideoError) as err:
        av.mux(clip, wav, tmp_path / "no-such-folder" / "out.bin")
    reason = str(err.value)
    assert reason.startswith("couldn't put the sound into the clip (") and len(reason) < 220
    assert str(tmp_path) not in reason and "no-such-folder" not in reason
    logged = capsys.readouterr().err
    assert "ffmpeg-failed mux" in logged and "args=" in logged and "stderr=" in logged and "exe=" in logged


def test_the_real_reason_reaches_the_user_and_the_model_not_a_generic_backend_line():
    from waerhouse.media_backends import media_outcome
    from waerhouse.safety.prompts import SafetyRefusal

    refusal = SafetyRefusal("backend")
    refusal.detail = "RuntimeError: AudioVideoError: couldn't put the sound into the clip (Invalid argument)"
    label, notice, for_model = media_outcome(refusal)
    assert label == "Failed" and "couldn't put the sound into the clip (Invalid argument)" in notice
    assert "isn't available" not in notice and "couldn't put the sound into the clip" in for_model
    bare = SafetyRefusal("backend")                      # nothing more known: the old generic line, unchanged
    assert "isn't available" in media_outcome(bare)[1]
    listed = SafetyRefusal("backend")                    # a backend list keeps its own wording
    listed.reasons = [("local", "load-timeout")]
    listed.detail = "ignored"
    assert "took too long to load" in media_outcome(listed)[1]
