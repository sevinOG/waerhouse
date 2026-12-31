"""Video-to-audio (add_audio) room chaining tests (private build only; dropped in public export)."""

from __future__ import annotations

import hashlib

from tests.test_audio_tools import FakeAudio, make_mp4, needs_ffmpeg
from tests.test_layering_and_chaining import _tone, _tones
from waerhouse.localgen import audio_video as av
from tests.test_media_backends import Verdicts
from tests.test_resilience import Scripted, _engine
from tests.test_rooms import _agent, _profile, _room
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import AUDIO_NUDGE_TEXT, MAX_TOOL_ROUNDS, Run
from waerhouse.safety.output_check import ok, register_checker

class Layers:
    """A fake audio provider: each call returns a NEW clip (a different length so the bytes differ) and records the
    clip it was given, so a test can tell whether the second layer went on the first one's result."""

    media_source = "unit-audio"
    diffusion = False

    def __init__(self):
        self.calls = []
        self.outputs = []

    def _make(self, kind, video, prompt):
        clip = make_mp4(1.0 + 0.2 * len(self.outputs), sound=True)
        self.calls.append((kind, hashlib.sha256(bytes(video or b"")).hexdigest() if video else "", prompt,
                           av.has_audio_track(bytes(video)) if video else None))
        self.outputs.append(hashlib.sha256(clip).hexdigest())
        return clip, "video/mp4"

    def add_audio(self, video, prompt=""):
        return self._make("sfx", video, prompt)

    def make_music(self, prompt, lyrics="", seconds=30, video=None):
        return self._make("music", video, prompt)

    def add_voice(self, text, voice="", speed=1.0, start=0.0, video=None, **_kw):
        return self._make("voice", video, text)


def _layer_room(tmp_path, monkeypatch):
    register_checker("unit-audio", lambda: Verdicts(ok()))
    _profile(tmp_path, adult=True)
    fake = Layers()
    monkeypatch.setattr("waerhouse.rooms.audio_kinds", lambda agent, chat=None: ["sfx", "music", "voice"])
    monkeypatch.setattr("waerhouse.rooms.audio_candidates", lambda agent, chat, kind, session=None: [("provider", fake)])
    monkeypatch.setattr("waerhouse.localgen.audio.voice_state", lambda settings: ("ready", ""))
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([])})
    aud = _agent("aud", "Aud", reply="always", tool_audio=True)
    aud["tool_audio"] = True
    _room(store, [aud], max_hops=1)
    original = make_mp4(2.0)
    media = store.save_media(original, "video/mp4")
    store.append_message({"id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "aud", "speaker_name": "Aud",
                          "color": "#fff", "text": "Made a file.", "kind": "media", "media_id": media, "run_id": "r0",
                          "media_prompt": "a hedgehog falls down the stairs", "media_audio": False})
    return store, engine, fake, media, hashlib.sha256(original).hexdigest()


def _ask(store, engine, turns, text, n=1, reply_to=""):
    seen = []
    scripted = Scripted(turns)
    orig = scripted.chat

    def chat(messages=None, **kw):
        seen.append({"messages": list(messages or []), "tools": kw.get("tools")})
        return orig(messages, **kw)

    scripted.chat = chat
    engine.provider_factory = lambda profile, key, session: scripted
    store.append_message({"id": f"u{n}", "room_id": "lab", "role": "user", "speaker_id": "user", "speaker_name": "You",
                          "color": "#eee", "text": text, "kind": "chat", "media_id": "", "run_id": ""})
    engine.run(store.get_room("lab"), Run(id=f"r{n}", room_id="lab", reply_media_id=reply_to), text)
    return scripted, seen


def _call(cid, name, **args):
    return ToolCall(id=cid, name=name, arguments=args)


@needs_ffmpeg
def test_the_model_chains_a_second_layer_onto_the_first_ones_result(tmp_path, monkeypatch):
    store, engine, fake, media, _orig = _layer_room(tmp_path, monkeypatch)
    turns = [
        Turn(text="", tool_calls=[_call("call_0", "add_audio", media_id=media, prompt="footsteps and a whoosh")]),
        # the next round: the model names the ORIGINAL clip again; it must land on the clip that now has effects
        Turn(text="", tool_calls=[_call("call_0", "make_music", media_id=media, prompt="discordant synths")]),
        Turn(text="Effects and music are both on it."),
    ]
    scripted, seen = _ask(store, engine, turns, "add footsteps sound effects and then some discordant music to it")
    assert [c[0] for c in fake.calls] == ["sfx", "music"]
    assert fake.calls[1][1] == fake.outputs[0]  # music went onto the effects clip, not the silent original
    assert seen[1]["tools"]  # tools were still offered after the first round
    ids = [m.get("tool_call_id") for m in seen[2]["messages"] if m.get("role") == "tool"]
    assert len(ids) == len(set(ids)) == 2  # Ollama's call_0 twice became two distinct ids
    made = [r for r in store.list_messages("lab", limit=50) if r.get("audio_of")]
    assert len(made) == 2 and made[0]["audio_of"] == media and made[1]["audio_of"] == made[0]["media_id"]
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent" and r["kind"] == "chat"]
    assert said[-1] == "Effects and music are both on it."


@needs_ffmpeg
def test_two_calls_in_one_round_both_run_and_stack(tmp_path, monkeypatch):
    store, engine, fake, media, _orig = _layer_room(tmp_path, monkeypatch)
    turns = [
        Turn(text="", tool_calls=[_call("a", "add_audio", media_id=media, prompt="footsteps"),
                                  _call("b", "add_voice", media_id=media, text="happy sakk day", start=1)]),
        Turn(text="Done, both are on."),
    ]
    _ask(store, engine, turns, "add footstep sounds and a voice saying happy sakk day", reply_to=media)
    assert [c[0] for c in fake.calls] == ["sfx", "voice"]
    assert fake.calls[1][1] == fake.outputs[0]


@needs_ffmpeg
def test_a_repeated_call_in_a_later_round_does_not_run_again(tmp_path, monkeypatch):
    store, engine, fake, media, _orig = _layer_room(tmp_path, monkeypatch)
    again = _call("call_0", "add_audio", media_id=media, prompt="footsteps")
    turns = [Turn(text="", tool_calls=[again]), Turn(text="", tool_calls=[again]), Turn(text="Footsteps are on.")]
    _scripted, seen = _ask(store, engine, turns, "add footstep sounds to it")
    assert len(fake.calls) == 1
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent" and r["kind"] == "chat"]
    assert said[-1] == "Footsteps are on."
    assert seen[-1]["tools"] is None  # the repeat round ended the loop; the answer came without tools


@needs_ffmpeg
def test_the_rounds_are_capped_when_a_cap_is_set(tmp_path, monkeypatch):
    import waerhouse.rooms as rooms_mod
    monkeypatch.setattr(rooms_mod, "MAX_TOOL_ROUNDS", 4)
    store, engine, fake, media, _orig = _layer_room(tmp_path, monkeypatch)
    turns = [Turn(text="", tool_calls=[_call(f"c{i}", "add_audio", media_id=media, prompt=f"layer {i}")])
             for i in range(4 + 3)] + [Turn(text="That's plenty.")]
    _scripted, seen = _ask(store, engine, turns, "add sound effects to it, lots of layers")
    assert len(fake.calls) == 4
    assert seen[-1]["tools"] is None


@needs_ffmpeg
def test_by_default_there_is_no_round_cap(tmp_path, monkeypatch):
    assert MAX_TOOL_ROUNDS == 0
    store, engine, fake, media, _orig = _layer_room(tmp_path, monkeypatch)
    turns = [Turn(text="", tool_calls=[_call(f"c{i}", "add_audio", media_id=media, prompt=f"layer {i}")])
             for i in range(10)] + [Turn(text="That's plenty.")]
    _ask(store, engine, turns, "add sound effects to it, lots of layers")
    assert len(fake.calls) == 10


@needs_ffmpeg
def test_a_promised_layer_without_a_call_gets_one_nudge_then_runs(tmp_path, monkeypatch):
    store, engine, fake, media, _orig = _layer_room(tmp_path, monkeypatch)
    turns = [
        Turn(text="Got it — I'll layer the footsteps and teleport whoosh back on top of the music. One sec!"),
        Turn(text="", tool_calls=[_call("x", "add_audio", media_id=media, prompt="footsteps, teleport whoosh")]),
        Turn(text="Footsteps are back on, over the music."),
    ]
    _scripted, seen = _ask(store, engine, turns, "run the sfx tool again to bring back the footsteps sounds")
    assert seen[1]["messages"][-1] == {"role": "user", "content": AUDIO_NUDGE_TEXT}
    assert len(fake.calls) == 1


@needs_ffmpeg
def test_replace_audio_takes_the_old_sound_out_first(tmp_path, monkeypatch):
    store, engine, fake, _media, _orig = _layer_room(tmp_path, monkeypatch)
    loud = store.save_media(make_mp4(2.0, sound=True), "video/mp4")
    store.append_message({"id": "m2", "room_id": "lab", "role": "agent", "speaker_id": "aud", "speaker_name": "Aud",
                          "color": "#fff", "text": "Made a file.", "kind": "media", "media_id": loud, "run_id": "r0",
                          "media_prompt": "a hedgehog", "media_audio": True})
    _ask(store, engine, [Turn(text="", tool_calls=[_call("k", "make_music", media_id=loud, prompt="calm piano")]),
                         Turn(text="ok")], "add some calm piano music to it", n=1)
    _ask(store, engine, [Turn(text="", tool_calls=[_call("k", "make_music", media_id=loud, prompt="lofi",
                                                         replace_audio=True)]),
                         Turn(text="ok")], "replace the music on it with lofi music", n=2)
    assert [c[3] for c in fake.calls] == [True, False]  # kept the first time; taken out when asked to replace



