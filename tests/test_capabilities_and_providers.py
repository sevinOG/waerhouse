"""Dynamic system prompts (personality untouched + a capabilities section built each turn) and the provider
abstraction (native / local / cloud) behind the Media and Audio tool classes. Mocks only.
"""

from __future__ import annotations

import pytest

from tests.test_resilience import Scripted, _engine
from tests.test_rooms import _agent, _profile, _room
from waerhouse import capabilities, media_providers as mp
from waerhouse.providers.base import Turn
from waerhouse.rooms import Run, chat_system, media_candidates

PERSONALITY = "  You are a gruff lighthouse keeper.\n\nSpeak in short lines — ünïcode ok.\t \n"

LOCAL_VIDEO = {"provider": "local", "model": "Wan 2.2 5B", "part_s": 7.6, "max_s": 20, "resolution": "832x480"}
LOCAL_IMAGE = {"provider": "local", "model": "Chroma"}
MEDIA = {"image": LOCAL_IMAGE, "video": LOCAL_VIDEO}
AUDIO = {"sfx": {"provider": "local", "model": "SoundFX"}, "music": {"provider": "local", "model": "ACE-Step", "max_s": 120}}


# --- the personality is never touched --------------------------------------------------------------------------------

@pytest.mark.parametrize("caps", [
    None, {}, {"media": MEDIA}, {"audio": AUDIO}, {"media": MEDIA, "audio": AUDIO, "watch": {"vision": "native"}},
    {"tools": False, "media": MEDIA},
])
def test_personality_is_preserved_byte_for_byte(caps):
    text = chat_system("Ada", PERSONALITY, ["Bram"], caps=caps)
    assert text.endswith("\n\n" + PERSONALITY) and PERSONALITY in text
    assert text.startswith("You are Ada, talking in a group chat.")


def test_blank_personality_adds_nothing():
    assert "\n\n\n" not in chat_system("Ada", "   ", None, caps={"media": MEDIA})
    assert chat_system("Ada", "", None) == "You are Ada, talking in a group chat."


# --- different configs, different sections ---------------------------------------------------------------------------

def _section(**kw):
    return capabilities.section("Ada", **kw)


def test_each_tool_class_appears_only_when_on():
    nothing = _section()
    media = _section(media=MEDIA)
    audio = _section(audio=AUDIO)
    both = _section(media=MEDIA, audio=AUDIO)
    assert nothing == ""
    assert "make_media" in media and "make_music" not in media and "add_audio" not in media
    assert "make_music" in audio and "add_audio" in audio and "make_media" not in audio
    assert "make_media" in both and "make_music" in both
    assert len({nothing, media, audio, both}) == 4
    only_music = _section(audio={"music": AUDIO["music"]})
    assert "make_music" in only_music and "add_audio" not in only_music and "SoundFX" not in only_music


def test_the_section_names_the_provider_and_the_limits():
    text = _section(media=MEDIA)
    assert "Wan 2.2 5B" in text and "on this machine" in text and "7.6 s" in text and "832x480" in text and "20 s" in text
    assert "Chroma" in text
    native = _section(media={"video": {"provider": "native"}})
    assert "by your own model" in native and "Wan" not in native
    cloud = _section(media={"image": {"provider": "cloud", "model": "Imagine"}})
    assert "Imagine (cloud)" in cloud and "video" not in cloud
    music = _section(audio=AUDIO)
    assert "120 s at most" in music and "ACE-Step" in music and "SoundFX" in music


def test_the_rules_are_in_and_are_short():
    text = _section(media=MEDIA, audio=AUDIO)
    low = text.lower()
    assert "when the user or another member asks" in low and "only when the user asks" in low
    assert "offer in one short line" in low and "until the user says yes" in low
    assert "age and safety checks" in low
    assert len(text) < 1800
    assert len(_section(media=MEDIA)) < 900


def test_group_and_done_depend_on_the_model_taking_tools():
    with_done = _section(others=["Bram"], can_done=True)
    without = _section(others=["Bram"], can_done=False)
    assert "call the done tool" in with_done and "done tool" not in without and "empty reply" in without
    assert "done tool" not in _section(others=["Bram"], can_done=True, tools=False)
    assert _section(others=None) == ""


def test_nothing_is_said_about_tools_a_model_that_cannot_call_tools_has():
    text = _section(media=MEDIA, audio=AUDIO, tools=False, watch={"vision": "native"})
    for word in ("make_media", "make_music", "add_audio", "watch_video"):
        assert word not in text


def test_an_agent_without_media_is_told_so_and_pointed_to_who_has_it():
    text = chat_system("Ada", "x", None, can_make_media=False, media_agents=["Cora"])
    assert "cannot create" in text and "@Cora" in text and "make_media" not in text


def test_watching_is_described_only_when_available():
    assert "watch_video" not in _section(media=MEDIA)
    own = _section(watch={"vision": "native"})
    helper = _section(watch={"vision": "helper", "model": "qwen3-vl:4b-instruct", "hears": True})
    assert "your own vision" in own and "said in it" not in own
    assert "qwen3-vl:4b-instruct" in helper and "said in it" in helper


# --- the same through the room engine (what the model really receives) ----------------------------------------------

class Seeing(Scripted):
    kind = "xai"

    def lacks_vision(self, model):
        return False

    def capabilities(self, model):
        return ["tools", "vision"]


def _system(tmp_path, monkeypatch, agent_extra, *, media=None, audio=None, provider_cls=Seeing, kinds=None):
    _profile(tmp_path)
    provider = provider_cls([Turn(text="hi")])
    seen = []
    orig = provider.chat
    provider.chat = lambda messages=None, **k: (seen.append(messages), orig(messages, **k))[1]
    monkeypatch.setattr("waerhouse.rooms.RoomEngine._media_status", lambda self, agent, p: media)
    monkeypatch.setattr("waerhouse.rooms.audio_kinds", lambda agent, chat=None: list(kinds or []))
    monkeypatch.setattr("waerhouse.rooms.RoomEngine._audio_status", lambda self, agent, p, k: audio)
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    agent = _agent("ada", "Ada", reply="always", toolsets_v=1, **agent_extra)
    agent["tool_audio"] = bool(agent_extra.get("tool_audio"))
    room = _room(store, [agent], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "hello there")
    return seen[0][0]["content"]


def test_a_chat_only_agent_hears_nothing_about_tools(tmp_path, monkeypatch):
    text = _system(tmp_path, monkeypatch, {})
    for word in ("make_media", "make_music", "add_audio", "watch_video", "done tool"):
        assert word not in text
    assert text.endswith("Be brief.")


def test_a_media_agent_and_an_audio_agent_get_different_prompts(tmp_path, monkeypatch):
    media = _system(tmp_path / "a", monkeypatch, {"tool_media": True}, media={"image": LOCAL_IMAGE, "video": LOCAL_VIDEO})
    audio = _system(tmp_path / "b", monkeypatch, {"tool_audio": True}, audio=AUDIO, kinds=["sfx", "music"])
    plain = _system(tmp_path / "c", monkeypatch, {})
    assert "make_media" in media and "make_music" not in media and "Wan 2.2 5B" in media
    assert "make_music" in audio and "add_audio" in audio and "make_media" not in audio
    assert len({media, audio, plain}) == 3
    assert media.endswith("Be brief.") and audio.endswith("Be brief.")


def test_media_that_cannot_run_is_not_mentioned_as_a_tool(tmp_path, monkeypatch):
    # media box on, but nothing downloaded and no key: no make_media text, the agent is told it can't
    text = _system(tmp_path, monkeypatch, {"tool_media": True}, media=None)
    assert "make_media" not in text and "cannot create" in text


def test_a_model_that_cannot_see_has_no_watch_tool_text(tmp_path, monkeypatch):
    class Blind(Seeing):
        def lacks_vision(self, model):
            return True

    monkeypatch.setattr("waerhouse.rooms.RoomEngine._helper_ready", lambda self, model: False)
    text = _system(tmp_path, monkeypatch, {}, provider_cls=Blind)
    assert "watch_video" not in text


# --- providers: native / local / cloud ------------------------------------------------------------------------------

def test_the_choice_normalizes_and_native_is_empty_for_every_model_today():
    assert mp.normalize_choice("NATIVE") == "native" and mp.normalize_choice("weird") == "auto" and mp.normalize_choice(None) == "auto"
    assert mp.native_caps("ollama", "qwen3:8b") == frozenset() and mp.native_caps("xai", "grok-4") == frozenset()
    assert mp.native_provider(object(), "grok-4", "image") is None


def test_native_capability_metadata_turns_a_model_into_a_native_provider(monkeypatch):
    class Chat:
        kind = "fancy"

        def generate_image(self, prompt, aspect="", source=None):
            return b"png", "image/png"

    monkeypatch.setattr(mp, "NATIVE_MODELS", (("^fancy:big-.*", frozenset({"image"})),))
    chat = Chat()
    assert mp.native_caps("fancy", "big-1") == frozenset({"image"})
    assert mp.native_provider(chat, "big-1", "image") is chat
    assert mp.native_provider(chat, "big-1", "video") is None and mp.native_provider(chat, "small", "image") is None


def test_order_default_explicit_and_unavailable():
    local, cloud = ("local", "L"), ("imagine", "C")
    assert mp.order("auto", native=None, backends=[local, cloud]) == [local, cloud]
    assert mp.order("auto", native="N", backends=[local, cloud])[0] == ("provider", "N")  # native first
    assert mp.order("local", native="N", backends=[cloud, local]) == [local]
    assert mp.order("cloud", native="N", backends=[local, cloud]) == [cloud]
    assert mp.order("native", native=None, backends=[local, cloud]) == []  # taken at its word: nothing behind its back
    assert mp.order("native", native="N", backends=[local]) == [("provider", "N")]
    assert mp.label_for("provider") == "native" and mp.label_for("local") == "local" and mp.label_for("imagine") == "cloud"


def test_media_candidates_follow_the_agent_provider_choice(tmp_path, monkeypatch):
    from waerhouse.agents import Agent
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store

    store, secrets = Store(tmp_path), Secrets()
    store.upsert_provider({"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1", "name": "xAI"})
    secrets.set_key("xai", "sk-test")

    def ids(choice, chat=object()):
        agent = Agent("a", "A", provider_id="xai", media_provider=choice, toolsets_v=1, tool_media=True)
        return [name for name, _p in media_candidates(agent, chat, "image", store=store, secrets=secrets, session=None)]

    assert ids("auto") == ["local", "imagine"]  # today's behaviour for the models that exist
    assert ids("local") == ["local"] and ids("cloud") == ["imagine"] and ids("native") == []

    class Native:
        kind = "fancy"
        media_source = "fancy"

        def generate_image(self, *a, **k):
            return b"", ""

    assert ids("auto", Native())[0] == "provider" and ids("native", Native()) == ["provider"]


def test_audio_kinds_need_the_box_and_a_provider(monkeypatch):
    from waerhouse.agents import Agent
    from waerhouse.rooms import audio_candidates, audio_kinds

    monkeypatch.setattr("waerhouse.localgen.audio.audio_state", lambda s: ("none", ""))
    monkeypatch.setattr("waerhouse.localgen.audio.music_state", lambda s: ("ok", ""))
    monkeypatch.setattr("waerhouse.localgen.audio.voice_state", lambda s: ("download", "no"))
    monkeypatch.setattr("waerhouse.localgen.audio.lipsync_state", lambda s: ("none", ""))
    off = Agent("a", "A", toolsets_v=1, gen={"local_music_model": "acestep"})
    on = Agent("a", "A", toolsets_v=1, tool_audio=True, gen={"local_music_model": "acestep"})
    assert audio_kinds(off) == []                      # the box is its own switch
    assert audio_kinds(on) == ["music"]                # downloaded music model; voice not downloaded
    cloud = Agent("a", "A", toolsets_v=1, tool_audio=True, audio_provider="cloud")
    assert audio_kinds(cloud) == []                    # no cloud audio API: unavailable, not silently local
    native = Agent("a", "A", toolsets_v=1, tool_audio=True, audio_provider="native")
    assert audio_kinds(native) == []
    assert [pid for pid, _p in audio_candidates(on, object(), "music")] == ["local"]
    assert audio_candidates(on, object(), "voice") == []


# --- the host saves the new agent fields ------------------------------------------------------------------------------

def test_the_host_saves_tool_audio_and_the_provider_choices_and_refuses_them_for_a_minor(tmp_path):
    from tests.test_ui import _host
    from waerhouse.client import ClientError, HostClient

    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        made = client.create_agent(name="Ada", kind="chat", reply_mode="always", provider_id="xai", model="grok-4",
                                   personality="Be brief.", toolsets_v=1, tool_audio=True, tool_media=False,
                                   media_provider="local", audio_provider="weird",
                                   gen={"local_music_model": "acestep", "local_audio_model": "none"})
        assert made["tool_audio"] is True and made["tool_media"] is False       # its own switch, independent of media
        assert made["media_provider"] == "local" and made["audio_provider"] == "auto"   # junk falls back to auto
        assert made["gen"]["local_music_model"] == "acestep"
        again = client.update_agent(made["id"], toolsets_v=1, tool_media=True, tool_audio=False, audio_provider="native")
        assert again["tool_media"] is True and again["tool_audio"] is False and again["audio_provider"] == "native"
        stored = next(a for a in client.list_agents() if a["id"] == made["id"])
        assert stored["media_provider"] == "local" and stored["audio_provider"] == "native"
        assert stored["personality"] == "Be brief."
    finally:
        host.stop()
    kid_home = tmp_path / "kid"
    kid_home.mkdir()
    host = _host(kid_home, adult=False)
    try:
        client = HostClient(host.base_url(), host.token)
        with pytest.raises(ClientError):
            client.create_agent(name="Ada", kind="chat", reply_mode="always", provider_id="xai", model="grok-4",
                                personality="x", toolsets_v=1, tool_audio=True)
    finally:
        host.stop()
