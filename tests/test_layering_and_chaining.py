"""Sound layers stack (a new layer never wipes the clip's own sound) and one request can chain tool calls.

Mocks only: fake runners/providers stand in for video-to-audio, ACE-Step and Kokoro; no GPU, no network, no real generation.
Clips are tiny grey ffmpeg test clips with sine tones as their sound.
"""

from __future__ import annotations

import hashlib
import subprocess

import numpy as np
import pytest

from tests.av_fixtures import ffmpeg_ok, make_mp4
from tests.test_media_backends import Verdicts
from tests.test_resilience import Scripted, _engine
from tests.test_rooms import _agent, _profile, _room
from waerhouse import audio_consent as ac
from waerhouse.localgen import audio_video as av
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import AUDIO_NUDGE_TEXT, MAX_TOOL_ROUNDS, Run, claims_audio_action
from waerhouse.safety.frames import find_ffmpeg
from waerhouse.safety.output_check import ok, register_checker
from waerhouse.winproc import hidden_kwargs

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_ok(), reason="no ffmpeg")
RATE = 16000


def _tones(path) -> dict:
    """Relative strength of the 440 Hz (the clip's own tone) and 1000 Hz (the new layer) in a file's sound."""
    proc = subprocess.run([find_ffmpeg(), "-loglevel", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar",
                           str(RATE), "-f", "f32le", "pipe:1"], capture_output=True, **hidden_kwargs())
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    assert samples.size > RATE // 2, "no sound track"
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(samples.size, 1.0 / RATE)

    def band(hz):
        return float(spectrum[(freqs > hz - 15) & (freqs < hz + 15)].max())

    floor = float(np.median(spectrum)) + 1e-9
    return {"own": band(440) / floor, "new": band(1000) / floor}


def _tone(seconds, hz=1000.0, rate=48000, stereo=False):
    t = np.arange(int(seconds * rate)) / rate
    wave = (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    return np.stack([wave, wave]) if stereo else wave


# --- the ffmpeg side: layer, don't replace ------------------------------------------------------------------------

@needs_ffmpeg
@pytest.mark.parametrize("kind", ["sfx", "music"])
def test_a_new_layer_keeps_the_clips_own_sound(tmp_path, kind):
    clip = tmp_path / "in.mp4"
    clip.write_bytes(make_mp4(2.0, sound=True))  # 440 Hz: e.g. music already on it
    wav = tmp_path / "new.wav"
    av.write_wav(wav, _tone(2.0), 48000)  # 1000 Hz: the new effects / music
    out = tmp_path / "out.bin"
    assert av.mux(clip, wav, out, kind=kind) == {"layered": True}
    info = av.probe(out)
    assert info["has_video"] and info["has_audio"] and 1.8 < info["duration"] < 2.4
    tones = _tones(out)
    assert tones["own"] > 50 and tones["new"] > 50, tones  # both are heard


@needs_ffmpeg
def test_replace_and_a_silent_clip_give_only_the_new_track(tmp_path):
    clip = tmp_path / "in.mp4"
    clip.write_bytes(make_mp4(2.0, sound=True))
    wav = tmp_path / "new.wav"
    av.write_wav(wav, _tone(2.0), 48000)
    out = tmp_path / "out.bin"
    assert av.mux(clip, wav, out, keep=False) == {"layered": False}
    tones = _tones(out)
    assert tones["new"] > 50 and tones["own"] < 10, tones
    silent = tmp_path / "silent.mp4"
    silent.write_bytes(make_mp4(2.0))
    assert av.mux(silent, wav, tmp_path / "o2.bin")["layered"] is False
    stripped = av.strip_audio(make_mp4(1.0, sound=True))
    assert av.has_audio_track(stripped) is False


@needs_ffmpeg
def test_the_music_job_goes_under_the_clips_sound_effects(tmp_path):
    from waerhouse.localgen import music_pipeline as mp
    from waerhouse.localgen.music_run import run_music

    class Runner:
        def generate(self, caption, lyrics="", *, seconds=30.0, seed=42, steps=8):
            return _tone(max(seconds, mp.MIN_SECONDS), rate=mp.SAMPLE_RATE, stereo=True)

    clip = tmp_path / "source.mp4"
    clip.write_bytes(make_mp4(2.0, sound=True))
    out = tmp_path / "out.bin"
    run_music({"source": str(clip), "out": str(out), "workdir": str(tmp_path), "prompt": "jazz sax"},
              runner_factory=Runner)
    tones = _tones(out)
    assert tones["own"] > 50 and tones["new"] > 20, tones
    assert av.probe(out)["duration"] < 2.6


# --- a repeat is the same layer in the same request; a different layer is not -----------------------------------

def test_already_done_is_per_layer_and_per_request():
    rows = [
        {"role": "agent", "kind": "media", "media_id": "fx1", "audio_of": "v1", "run_id": "r1"},
        {"role": "agent", "kind": "media", "media_id": "mu1", "audio_of": "fx1", "run_id": "r2", "media_music": True},
    ]
    assert ac.audio_exists_for(rows, "v1") == "fx1"  # the old question still works
    assert ac.audio_exists_for(rows, "v1", kind="sfx", run_id="r1") == "fx1"
    assert ac.audio_exists_for(rows, "v1", kind="music", run_id="r1") == ""  # music on it is a new layer
    assert ac.audio_exists_for(rows, "v1", kind="sfx", run_id="r9") == ""  # asked again later: allowed
    assert ac.audio_exists_for(rows, "fx1", kind="music", run_id="r2") == "mu1"


def test_audio_promises_are_recognised():
    assert claims_audio_action("Got it — I'll layer the footsteps and teleport whoosh back on top of the music. One sec!")
    assert claims_audio_action("Adding the voice now, one sec")
    assert not claims_audio_action("Here's the clip with the music on it.")
    assert not claims_audio_action("Thanks! Glad you liked it.")


# --- one request, several tool calls, chained ---------------------------------------------------------------------

def test_the_transcript_names_what_each_layer_was_added_to(tmp_path):
    from tests.test_rooms import _profile as profile

    profile(tmp_path, adult=True)
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([])})
    aud = _agent("aud", "Aud", reply="always", tool_audio=True)
    room = _room(store, [aud], max_hops=1)
    from waerhouse.agents import agent_from_dict

    clip = store.save_media(b"\x00" * 64, "video/mp4")
    layered = store.save_media(b"\x01" * 64, "video/mp4")
    for mid, extra in ((clip, {}), (layered, {"audio_of": clip, "media_music": True, "media_audio": True})):
        store.append_message({"id": f"m{mid}", "room_id": "lab", "role": "agent", "speaker_id": "aud",
                              "speaker_name": "Aud", "color": "#fff", "text": "Made a file.", "kind": "media",
                              "media_id": mid, "run_id": "r0", **extra})
    rows = engine._model_messages(agent_from_dict(aud), store.list_messages("lab", limit=40), room=room)
    text = "\n".join(str(r.get("content") or "") for r in rows)
    assert f"made by adding music to media id {clip}" in text


def test_one_message_may_ask_for_effects_and_a_voice_line():
    video = {"role": "agent", "kind": "media", "media_id": "v1", "run_id": "r0", "text": "Made a file."}

    def sfx(text):
        return ac.check_consent([video, {"role": "user", "kind": "chat", "text": text}], "v1", kind="sfx")

    assert sfx("add footstep sounds and a voice saying happy sakk day") == (True, "asked")
    assert sfx('add footstep sound effects, then add voice "happy sakk day"') == (True, "asked")
    assert sfx('add a female voice saying "add sound effects"') == (False, "speech")  # quoted words aren't a request
    assert sfx("add a voice saying hi, no sound effects")[0] is False
    assert sfx('add voice "happy sakk day" during the close up') == (False, "speech")


# --- regression: the first voice line wiped the sound effects (live, 23:31 ET on 2026-11-20) ------------------------

def _band_db(samples, hz, rate=RATE):
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
    freqs = np.fft.rfftfreq(samples.size, 1.0 / rate)
    return 20 * np.log10(float(spectrum[(freqs > hz - 20) & (freqs < hz + 20)].max()) + 1e-9)


def _pcm(path):
    proc = subprocess.run([find_ffmpeg(), "-loglevel", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar",
                           str(RATE), "-f", "f32le", "pipe:1"], capture_output=True, **hidden_kwargs())
    return np.frombuffer(proc.stdout, dtype=np.float32)


@needs_ffmpeg
@pytest.mark.parametrize("duck", [True, False])
def test_a_short_voice_keeps_the_effects_for_the_whole_clip(tmp_path, duck):
    """sidechaincompress/amix stop when their shortest input ends: unpadded, a 1.3 s voice on a 9.8 s clip left 1.3 s
    of sound in the file. The effects must play to the end, and stay audible (ducked, not muted) under the voice."""
    clip = tmp_path / "fx.mp4"
    clip.write_bytes(make_mp4(4.0, sound=True))  # 440 Hz all through: the effects layer
    voice = tmp_path / "voice.wav"
    av.write_wav(voice, _tone(1.0, hz=1000.0, rate=24000) * 2, 24000)  # 1 s line: the Kokoro output
    out = tmp_path / "out.bin"
    av.mix_voice(clip, voice, out, start=1.5, duck=duck)
    total = len(_pcm(out)) / RATE
    assert total > 3.8, f"the sound stops at {total:.2f} s"
    before, after = _pcm(clip), _pcm(out)

    def seg(a, start, end):
        return a[int(start * RATE):int(end * RATE)]

    own_late = _band_db(seg(before, 3.0, 3.8), 440)
    assert abs(_band_db(seg(after, 3.0, 3.8), 440) - own_late) < 3  # after the voice: back at full level
    assert abs(_band_db(seg(after, 0.2, 1.2), 440) - own_late) < 3  # before it too
    under = _band_db(seg(after, 1.8, 2.4), 440)
    assert under > own_late - 14, f"effects ducked {own_late - under:.1f} dB under the voice"  # audible, not muted
    assert _band_db(seg(after, 1.8, 2.4), 1000) > _band_db(seg(after, 3.0, 3.8), 1000) + 30  # the voice is there
