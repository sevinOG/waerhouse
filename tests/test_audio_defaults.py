"""Audio tools box on, every audio model left at "none" (a new agent's default): the downloaded models are used, so the
agent is really offered add_audio / make_music. Live: Atomic Inkling (llama.cpp) had the box on and was offered only
watch_video and done, and said it had no audio tools. Model files and packages are mocked."""

from __future__ import annotations

import pytest

from waerhouse.agents import agent_from_dict
from waerhouse.rooms import allowed_tool_names, audio_kinds

INKLING = {"id": "f09873a673ac", "name": "Atomic Inkling", "provider_id": "llamacpp", "model": "atomic-inkling-2-mini",
           "toolsets_v": 1, "tool_media": False, "tool_audio": True, "audio_provider": "auto",
           "gen": {"local_audio_model": "none", "local_music_model": "none", "local_voice_model": "none",
                   "local_lipsync_model": "none"}}


@pytest.fixture
def downloaded(monkeypatch):
    from waerhouse.localgen.models import AUDIO_PRESETS

    ready = set(AUDIO_PRESETS.keys()) | {"acestep", "kokoro", "latentsync"}

    def preset_ready(preset, root=None):
        return any(key in str(preset).lower() for key in ready) and "missing" not in str(preset).lower()

    monkeypatch.setattr("waerhouse.localgen.models.preset_ready", preset_ready)
    monkeypatch.setattr("waerhouse.localgen.audio.missing_packages", lambda kind: [])
    orig_find_spec = __import__("importlib.util").util.find_spec
    monkeypatch.setattr("waerhouse.localgen.audio.importlib.util.find_spec",
                        lambda name: orig_find_spec(name) if str(name).startswith("waerhouse.") else object())
    return ready


def test_audio_box_with_all_models_none_gets_the_downloaded_models(downloaded):
    from waerhouse.features import video_to_audio_enabled
    from waerhouse.localgen.models import DEFAULT_AUDIO

    agent = agent_from_dict(INKLING)
    assert agent.gen["local_music_model"] == "acestep"
    assert agent.gen["local_voice_model"] == "kokoro" and agent.gen["local_lipsync_model"] == "latentsync"
    kinds = audio_kinds(agent)
    names = allowed_tool_names(agent, media=True, silent=True, watch=True)
    assert "music" in kinds and "make_music" in names and "make_media" not in names
    if video_to_audio_enabled():
        assert agent.gen["local_audio_model"] == DEFAULT_AUDIO
        assert "sfx" in kinds and "add_audio" in names
    else:
        assert agent.gen["local_audio_model"] == "none"
        assert "sfx" not in kinds and "add_audio" not in names


def test_a_model_the_user_picked_is_kept_and_nothing_changes_with_the_box_off(downloaded):
    picked = agent_from_dict({**INKLING, "gen": {**INKLING["gen"], "local_music_model": "acestep"}})
    assert picked.gen["local_music_model"] == "acestep" and picked.gen["local_audio_model"] == "none"
    off = agent_from_dict({**INKLING, "tool_audio": False})
    assert off.gen["local_audio_model"] == "none" and audio_kinds(off) == []


def test_nothing_downloaded_stays_none(monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.preset_ready", lambda preset, root=None: False)
    agent = agent_from_dict(INKLING)
    assert agent.gen["local_audio_model"] == "none" and audio_kinds(agent) == []
