"""Spoken lines: the consent rules that decide what counts as a request for speech, the add_voice tool, the Kokoro
pipeline pieces (no weights needed), the ffmpeg mix, the settings and the panel. Mocks only: no GPU, no network, no model."""

from __future__ import annotations

import numpy as np
import pytest

from tests.av_fixtures import ffmpeg_ok, make_mp4
from tests.test_audio_tools import FakeAudio, _call, _say_as_user, _video, _row, needs_ffmpeg
from tests.test_media_backends import Verdicts
from tests.test_resilience import Scripted, _engine
from tests.test_rooms import _agent, _profile, _room
from waerhouse import audio_consent as ac
from waerhouse.localgen import audio_video as av
from waerhouse.localgen import voice_pipeline as vp
from waerhouse.providers.base import Turn
from waerhouse.rooms import Run, allowed_tool_names
from waerhouse.safety.output_check import ok, register_checker


# --- what counts as asking for speech ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    'add a female voice to this saying "welcome to the sakkverse"',   # the two live messages that were refused
    'try just having the female voice say "welcome to the sakkverse"',
    "tty just the female voice",                                       # a typo'd follow-up on an audio topic
    "narrate this clip", "add a voiceover please", "can you make her speak", 'make it say "hi there"',
])
def test_these_are_requests_for_speech(text):
    assert ac.asks_for_speech(text)
    assert ac.voice_consent([], text) == (True, "asked")


@pytest.mark.parametrize("text", [
    "add some jazz saxophone music", "say hi to Bram", "hello there", "the narrator was great", "what line is this",
    "make me a lofi beat", "add a rain sound",
])
def test_these_are_not(text):
    assert not ac.asks_for_speech(text)
    assert ac.voice_consent([], text)[0] is False


def test_speech_is_not_an_effects_or_music_request_but_music_still_is():
    text = 'add a female voice to this saying "hi"'
    video = _video()
    rows = [video, _row("user", text)]
    assert ac.check_consent(rows, "v1", kind="sfx") == (False, "speech")
    assert ac.check_consent(rows, "v1", kind="voice") == (True, "asked")
    assert ac.music_consent([], text) == (False, "speech")
    assert ac.music_consent([], "add some jazz saxophone music") == (True, "asked")
    assert ac.check_consent([video, _row("user", "add a rain sound")], "v1", kind="sfx")[0] is True
    assert ac.check_consent([video, _row("user", "add a rain sound")], "v1", kind="voice")[0] is False


def test_a_voice_needs_its_own_yes_and_can_be_declined():
    assert ac.voice_consent([], "no voice please") == (False, "declined")
    offered = [_row("agent", "Want me to add a voice saying it?", speaker_id="aud")]
    assert ac.voice_consent(offered, "yes please") == (True, "approved")
    assert ac.voice_consent([], "yes please")[0] is False


def test_the_refusal_text_is_specific():
    assert "aren't supported yet" in ac.refusal_text("speech")
    assert "add_voice" in ac.SPEECH_USE_VOICE
    assert "voice" in ac.refusal_text("no-request", "voice")


def test_the_turn_hint_handles_speech_with_and_without_a_voice_model():
    rows = [_video(), _row("user", 'add a female voice saying "hi"')]
    kinds = {"v1": "video"}
    without = ac.turn_hint(rows, kinds, agent_id="aud", agent_name="Aud", sfx=True, music=True)
    assert "aren't supported yet" in without or "not supported" in without
    with_voice = ac.turn_hint(rows, kinds, agent_id="aud", agent_name="Aud", sfx=True, music=True, voice=True)
    assert "add_voice" in with_voice


# --- what the agent is told it can do ---------------------------------------------------------------------------------

def test_the_capabilities_text_says_what_makes_speech_and_what_does_not():
    from waerhouse import capabilities

    no_voice = capabilities.section("Ada", audio={"sfx": {"provider": "local", "model": "SoundFX"}})
    assert "never speech" in no_voice and "Nothing here can speak" in no_voice and "add_voice" not in no_voice
    both = capabilities.section("Ada", audio={"sfx": {"provider": "local", "model": "SoundFX"},
                                              "voice": {"provider": "local", "model": "Kokoro"}})
    assert "add_voice" in both and "Kokoro" in both and "Nothing here can speak" not in both
    assert "never to add_audio" in both
    only_voice = capabilities.section("Ada", audio={"voice": {"provider": "local", "model": "Kokoro"}})
    assert "add_voice" in only_voice and "add_audio" not in only_voice.replace("never to add_audio", "")


def test_add_voice_belongs_to_the_audio_class():
    from waerhouse.agents import Agent

    both = Agent("b", "B", tool_audio=True, toolsets_v=1)
    from waerhouse.features import video_to_audio_enabled

    expected = ["add_audio", "make_music", "add_voice"] if video_to_audio_enabled() else ["make_music", "add_voice"]
    assert allowed_tool_names(both, audio=["sfx", "music", "voice"]) == expected
    assert allowed_tool_names(both, audio=["voice"]) == ["add_voice"]


# --- the tool, inside a room ------------------------------------------------------------------------------------------

class FakeVoice(FakeAudio):
    def __init__(self):
        super().__init__()
        self.voice_calls = []

    def add_voice(self, text, voice="", speed=1.0, start=0.0, video=None, **_kw):
        self.voice_calls.append({"text": text, "voice": voice, "speed": speed, "start": start, "video": bool(video)})
        if self.fail is not None:
            raise self.fail
        return self.clip, "video/mp4"


def _voice_room(tmp_path, monkeypatch, kinds=("sfx", "music", "voice")):
    register_checker("unit-audio", lambda: Verdicts(ok()))
    _profile(tmp_path, adult=True)
    fake = FakeVoice()
    monkeypatch.setattr("waerhouse.rooms.audio_kinds", lambda agent, chat=None: list(kinds))
    monkeypatch.setattr("waerhouse.rooms.audio_candidates", lambda agent, chat, kind, session=None: [("provider", fake)])
    monkeypatch.setattr("waerhouse.localgen.audio.voice_state", lambda settings: ("ready", ""))
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([])})
    aud = _agent("aud", "Aud", reply="always", tool_audio=True)
    aud["tool_audio"] = True
    vid = _agent("vid", "Vee", kind="media", reply="mention")
    _room(store, [aud, vid], max_hops=1)
    media = store.save_media(make_mp4(1.0, sound=True), "video/mp4")
    store.append_message({"id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "vid", "speaker_name": "Vee",
                          "color": "#fff", "text": "Made a file.", "kind": "media", "media_id": media, "run_id": "r0",
                          "media_prompt": "a cat on a sofa", "media_audio": False})
    return store, engine, fake, media


def _run(store, engine, turns, text, n):
    engine.provider_factory = lambda profile, key, session: Scripted(turns)
    _say_as_user(store, text, n)
    engine.run(store.get_room("lab"), Run(id=f"r{n}", room_id="lab"), text)


@needs_ffmpeg
def test_a_voice_is_made_on_the_clip_only_when_asked(tmp_path, monkeypatch):
    store, engine, fake, media = _voice_room(tmp_path, monkeypatch)
    _run(store, engine, [Turn(text="", tool_calls=[_call("add_voice", media_id=media, text="hi")]), Turn(text="ok")],
         "that looks nice", 1)
    assert fake.voice_calls == []
    words = 'welcome to the sakkverse'
    _run(store, engine, [Turn(text="", tool_calls=[_call("add_voice", media_id=media, text=words, start=0.5,
                                                         voice="af_bella", speed=9)]), Turn(text="Done.")],
         f'add a female voice to this saying "{words}"', 2)
    assert len(fake.voice_calls) == 1
    call = fake.voice_calls[0]
    assert call["text"] == words and call["video"] and call["voice"] == "af_bella" and call["start"] == 0.5
    assert call["speed"] <= vp.MAX_SPEED
    rows = [r for r in store.list_messages("lab", limit=50) if r.get("media_voice")]
    assert rows and rows[0]["media_audio"] is True and rows[0]["speaker_id"] == "aud"


@needs_ffmpeg
def test_a_voice_line_on_its_own_and_the_speech_goes_to_add_voice_not_add_audio(tmp_path, monkeypatch):
    from waerhouse.features import video_to_audio_enabled

    store, engine, fake, media = _voice_room(tmp_path, monkeypatch)
    text = 'try just having the female voice say "welcome to the sakkverse"'
    turns = [Turn(text="", tool_calls=[_call("add_voice", text="welcome to the sakkverse")]),
             Turn(text="Here it is.")]
    if video_to_audio_enabled():
        turns.insert(0, Turn(text="", tool_calls=[_call("add_audio", media_id=media, prompt="a woman saying welcome")]))
    _run(store, engine, turns, text, 1)
    assert fake.sound_calls == []  # the sound model is never run for speech
    assert len(fake.voice_calls) == 1 and fake.voice_calls[0]["video"] is False


@needs_ffmpeg
def test_without_a_voice_model_speech_is_refused_clearly_and_the_user_hears_it(tmp_path, monkeypatch):
    store, engine, fake, media = _voice_room(tmp_path, monkeypatch, kinds=("sfx", "music"))
    text = 'add a female voice to this saying "hi"'
    _run(store, engine, [Turn(text="", tool_calls=[_call("add_audio", media_id=media, prompt="woman saying hi")]),
                         Turn(text="Spoken lines aren't supported yet; I can add sound effects or music instead.")],
         text, 1)
    assert fake.sound_calls == [] and fake.voice_calls == []
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent" and r.get("kind") == "chat"]
    assert said and "aren't supported yet" in said[-1]


@needs_ffmpeg
def test_a_failing_voice_reports_the_real_reason(tmp_path, monkeypatch):
    store, engine, fake, media = _voice_room(tmp_path, monkeypatch)
    fake.fail = RuntimeError("AudioVideoError: the voice would start at 9.0 s but the clip is only 1.0 s long")
    _run(store, engine, [Turn(text="", tool_calls=[_call("add_voice", media_id=media, text="hi", start=9)]),
                         Turn(text="That didn't work.")], 'add a voice saying "hi"', 1)
    assert len(fake.voice_calls) == 1
    assert [r for r in store.list_messages("lab", limit=50) if r.get("media_voice")] == []


# --- the Kokoro pipeline pieces ----------------------------------------------------------------------------------------

def test_voice_names_and_cleaning():
    assert vp.clean_voice("af_bella") == "af_bella" and vp.clean_voice("Heart") == "af_heart"
    assert vp.clean_voice("heart (female)") == "af_heart" and vp.clean_voice("nonsense") == vp.DEFAULT_VOICE
    assert vp.clean_voice("", ["am_adam"]) == "am_adam"
    assert vp.voice_label("af_heart") == "Heart (female, American)" and vp.voice_label("bm_george").startswith("George (male")
    assert vp.voice_names(None)[0] and vp.DEFAULT_VOICE in vp.voice_names(None)


def test_speed_is_clamped():
    assert vp.clamp_speed(99) == vp.MAX_SPEED and vp.clamp_speed(0.01) == vp.MIN_SPEED
    assert vp.clamp_speed("x") == 1.0 and vp.clamp_speed(1.2) == 1.2


def test_phonemes_are_mapped_and_punctuation_kept():
    assert vp.to_kokoro("hɛlˈoʊ") == "hɛlˈO" and vp.to_kokoro("dʒ") == "ʤ" and vp.to_kokoro("ɐ") == "ə"

    class Fake:
        def ipa(self, text):
            return text.upper()

    assert vp.phonemize(Fake(), "hi there, you!") == "HI THERE, YOU!"
    assert vp.sentences("One.  Two! Three?") == ["One.", "Two!", "Three?"] and vp.sentences("   ") == []
    vocab = {"a": 1, "b": 2}
    assert vp.tokenize("abxa", vocab) == [1, 2, 1]


def test_silence_is_trimmed_and_style_rows_load(tmp_path):
    wave = np.concatenate([np.zeros(50000), np.ones(100) * 0.5, np.zeros(50000)]).astype(np.float32)
    assert 100 < vp.trim_silence(wave).size < 5000
    assert vp.trim_silence(np.zeros(10, dtype=np.float32)).size == 10
    np.arange(512 * 256, dtype=np.float32).tofile(tmp_path / "af_x.bin")
    assert vp.load_style(tmp_path, "af_x").shape == (512, 1, 256)


def test_the_runner_speaks_sentence_by_sentence_with_pauses(tmp_path):
    seen = []

    class Session:
        def run(self, _out, feed):
            seen.append(feed["input_ids"].shape[1])
            assert feed["style"].shape == (1, 256) and feed["speed"].dtype == np.float32
            return [np.full((1, 2400), 0.3, dtype=np.float32)]

    class Fake:
        def ipa(self, text):
            return "ab"

    np.zeros(512 * 256, dtype=np.float32).tofile(tmp_path / "af_heart.bin")
    runner = vp.Runner(vp.Files(model=tmp_path / "m.onnx", tokens=tmp_path / "t.json", voices=tmp_path))
    runner.session, runner.espeak, runner.vocab = Session(), Fake(), {"a": 5, "b": 6}
    wave = runner.say("One. Two.", "af_heart", 1.0)
    assert len(seen) == 2 and seen == [4, 4]
    assert wave.dtype == np.float32 and wave.size > 2 * 2400  # two sentences plus a pause between


# --- the job and the ffmpeg mix -----------------------------------------------------------------------------------------

class SpeakRunner:
    def __init__(self):
        self.asked = None
        self.closed = False

    def say(self, text, voice, speed):
        self.asked = (text, voice, speed)
        t = np.linspace(0, 1.0, vp.SAMPLE_RATE, endpoint=False)
        return (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)

    def close(self):
        self.closed = True


@needs_ffmpeg
def test_the_voice_job_lays_the_voice_on_the_clip_like_the_worker_does(tmp_path):
    from waerhouse.localgen.voice_run import run_voice

    clip = tmp_path / "source.mp4"
    clip.write_bytes(make_mp4(2.0, sound=True))
    out = tmp_path / "out.bin"  # the worker's real output name
    runner = SpeakRunner()
    result = run_voice({"source": str(clip), "out": str(out), "workdir": str(tmp_path), "prompt": "hello there",
                        "voice": "af_bella", "speed": 1.1, "start": 0.5}, runner_factory=lambda: runner)
    assert result["ok"] and result["mode"] == "voice" and runner.closed and runner.asked == ("hello there", "af_bella", 1.1)
    info = av.probe(out)
    assert info["has_audio"] and info["has_video"] and 1.8 < info["duration"] < 2.3
    alone = tmp_path / "alone.bin"
    run_voice({"out": str(alone), "workdir": str(tmp_path), "prompt": "hello"}, runner_factory=SpeakRunner)
    assert av.probe(alone)["has_audio"] and av.probe(alone)["has_video"]
    with pytest.raises(av.AudioVideoError):
        run_voice({"out": str(alone), "workdir": str(tmp_path), "prompt": "  "}, runner_factory=SpeakRunner)


def _voice_wav(tmp_path, seconds=1.0):
    wav = tmp_path / "v.wav"
    t = np.linspace(0, seconds, int(24000 * seconds), endpoint=False)
    av.write_wav(wav, (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 24000)
    return wav


def _rms(path, start, length):
    import subprocess

    from waerhouse.safety.frames import find_ffmpeg

    raw = subprocess.run([find_ffmpeg(), "-v", "error", "-ss", str(start), "-t", str(length), "-i", str(path), "-vn", "-ac",
                          "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    return float(np.sqrt((data ** 2).mean())) if data.size else 0.0


@needs_ffmpeg
def test_mixing_with_and_without_the_clips_own_sound(tmp_path):
    wav = _voice_wav(tmp_path)
    for sound in (True, False):
        clip = tmp_path / f"c{sound}.mp4"
        clip.write_bytes(make_mp4(3.0, sound=sound))
        out = tmp_path / f"o{sound}.bin"
        placed = av.mix_voice(clip, wav, out, start=1.0)
        info = av.probe(out)
        assert info["has_audio"] and 2.8 < info["duration"] < 3.3
        assert placed["start"] == 1.0 and not placed.get("cut")
        assert _rms(out, 1.1, 0.7) > 0.05          # the voice is there
        assert _rms(out, 0.0, 0.8) < (0.1 if sound else 0.01)  # and not before its start


@needs_ffmpeg
def test_the_clips_sound_goes_down_while_the_voice_speaks(tmp_path):
    wav = _voice_wav(tmp_path)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(make_mp4(3.0, sound=True))
    ducked, plain = tmp_path / "d.bin", tmp_path / "p.bin"
    av.mix_voice(clip, wav, ducked, start=1.0, duck=True)
    av.mix_voice(clip, wav, plain, start=1.0, duck=False)
    before = _rms(ducked, 0.0, 0.8)
    assert before > 0.01                               # the clip's own sound still plays before the voice
    assert _rms(ducked, 1.2, 0.6) <= _rms(plain, 1.2, 0.6) + 1e-3


@needs_ffmpeg
def test_a_start_past_the_end_is_an_error_and_a_late_one_is_cut(tmp_path):
    wav = _voice_wav(tmp_path, 1.5)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(make_mp4(2.0, sound=True))
    with pytest.raises(av.AudioVideoError, match="only"):
        av.mix_voice(clip, wav, tmp_path / "x.bin", start=5.0)
    placed = av.mix_voice(clip, wav, tmp_path / "y.bin", start=1.5)
    assert placed["cut"] is True and av.probe(tmp_path / "y.bin")["duration"] < 2.4


# --- settings, state, the queue, the model, the host, the panel ------------------------------------------------------

def test_the_voice_model_is_a_download_with_its_own_setting(monkeypatch, tmp_path):
    from waerhouse.localgen import models
    from waerhouse.localgen.audio import PACKAGES, voice_state
    from waerhouse.localgen.gen_settings import GEN_KEYS, normalize_gen

    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    preset = models.VOICE_PRESETS["kokoro"]
    assert preset["repo"] == "onnx-community/Kokoro-82M-v1.0-ONNX" and preset["size_gb"] < 1 and preset["vram_gb"]
    assert not models.preset_ready(preset)
    assert models.voice_preset({"local_voice_model": "none"}) is None
    assert models.voice_preset({"local_voice_model": "kokoro"})["id"] == "kokoro"
    assert voice_state({})[0] == "none" and voice_state({"local_voice_model": "kokoro"})[0] == "download"
    assert set(PACKAGES["voice"]) == {"onnxruntime", "espeakng_loader"}
    assert {"local_voice_model", "local_voice"} <= set(GEN_KEYS)
    fixed = normalize_gen({"local_voice_model": "bogus", "local_voice": "bogus"})
    assert fixed["local_voice_model"] == "none" and fixed["local_voice"] == vp.DEFAULT_VOICE
    assert normalize_gen({"local_voice_model": "Kokoro", "local_voice": "af_nova"})["local_voice"] == "af_nova"


def test_the_queue_names_the_voice_job_and_the_host_downloads_it():
    from waerhouse.gpu_scheduler import friendly_model
    from waerhouse.host.server import Host

    assert friendly_model("diffusers:voice:onnx-community/Kokoro-82M-v1.0-ONNX") == "Kokoro"
    assert Host._preset_for("voice", {}, 0)["id"] == "kokoro"


def test_the_engine_runs_a_voice_through_its_factory_and_never_downloads_by_itself(monkeypatch, tmp_path):
    from waerhouse.localgen import engine as eng
    from waerhouse.localgen import models

    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_voice_model": "kokoro", "local_voice": "af_nova"})
    engine = eng.LocalMediaEngine()
    with pytest.raises(eng.ModelMissing):  # nothing is downloaded: it must not fetch the weights on its own
        engine.add_voice("hello", allow_download=False)
    monkeypatch.setattr(engine, "_ready", lambda preset: True)
    seen = []
    engine.voice_factory = lambda text, voice, speed, start, video, preset: seen.append((text, voice, speed, start, video)) or b"mp4"
    assert engine.add_voice("hello", speed=1.2, start=0.5, video=b"clip") == b"mp4"
    assert seen == [("hello", "af_nova", 1.2, 0.5, b"clip")]
    engine.close() if hasattr(engine, "close") else None


def test_the_audio_panel_has_the_voice_controls():
    from PySide6.QtWidgets import QApplication

    from waerhouse.ui.audio_panel import AudioPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None
    panel = AudioPanel()
    panel.load({"local_voice_model": "kokoro", "local_voice": "af_nova"})
    values = panel.values()
    assert values["local_voice_model"] == "kokoro" and values["local_voice"] == "af_nova"
    assert not hasattr(panel, "download_voice") and panel.voice_name.count() >= 10
    panel.load({})
    assert panel.values()["local_voice_model"] == "none"
