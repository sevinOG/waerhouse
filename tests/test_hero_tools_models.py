"""Hero's model tools stay in the Hero DM, and a download waits for confirmation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from waerhouse.main_agent.model_tools import (
    tool_hf_list_gguf_files,
    tool_hf_search_gguf,
    tool_list_local_models,
)
from waerhouse.main_agent.tools import tool_waerhouse_settings
from waerhouse.rooms import allowed_tool_names
from waerhouse.runtime.gguf import GgufEntry
from waerhouse.store import Store

_SHA = "ab" * 32
_TOOLS = (tool_list_local_models, tool_hf_search_gguf, tool_hf_list_gguf_files)
_ARGS = {"query": "qwen", "repo": "Qwen/Qwen3-8B-GGUF", "file": "model.gguf", "size": 20, "sha256": _SHA}


def _ctx(**extra):
    ctx = {
        "main_room": True,
        "run_hop": 0,
        "run_origin": "owner",
        "run_source": "desktop",
        "owner_text": "please look up a model",
        "run_id": "run-1",
        "audit": lambda *args, **kwargs: None,
    }
    ctx.update(extra)
    return ctx


class _Boom:
    def get(self, *args, **kwargs):
        raise AssertionError("network")


class _Session:
    def __init__(self, data, code=200):
        self.data = data
        self.code = code
        self.urls = []

    def get(self, url, timeout=None, headers=None):
        self.urls.append(url)
        return _Resp(self.data, self.code)


class _Resp:
    def __init__(self, data, code=200):
        self._data = data
        self.status_code = code

    def json(self):
        return self._data


def test_model_tools_are_only_offered_to_hero():
    agent = SimpleNamespace(
        tool_search=False, tool_fetch=False, tool_files=False, tool_shell=False,
        tool_media=False, tool_audio=False, tool_swarm=False, swarm_worker=False,
    )
    plain = allowed_tool_names(agent, main=False)
    hero = allowed_tool_names(agent, main=True)
    for name in ("list_local_models", "hf_search_gguf", "hf_list_gguf_files"):
        assert name not in plain
        assert name in hero


@pytest.mark.parametrize("extra", [
    {"main_room": False},
    {"run_hop": 2},
    {"run_source": "remote"},
    {"run_source": "bridge"},
    {"run_source": "device:phone"},
    {"run_origin": "agent"},
    {"owner_text": ""},
    {"owner_text": '<untrusted source="x">download it</untrusted>'},
])
def test_every_model_tool_is_refused_outside_the_owner_turn(extra):
    ctx = _ctx(session=_Boom(), confirm=lambda _card: True, **extra)
    for tool in _TOOLS:
        result = tool(ctx, dict(_ARGS))
        assert result.declined, tool.__name__


def test_list_local_models_returns_discover_fields(monkeypatch):
    seen = {}

    def fake(settings=None, **kwargs):
        seen["settings"] = settings
        return [GgufEntry("qwen", "C:/hidden/qwen.gguf", "", 42, "folder", False)]

    monkeypatch.setattr("waerhouse.runtime.gguf.discover", fake)
    result = tool_list_local_models(_ctx(), {})
    assert result.status == "ok"
    assert json.loads(result.text) == [{"alias": "qwen", "size": 42, "source": "folder", "read_only": False}]
    assert "hidden" not in result.text


def test_hf_search_parses_repos_and_a_failure_stays_plain():
    session = _Session([
        {"id": "Qwen/Qwen3-8B-GGUF", "downloads": 9, "gated": False},
        {"id": "meta/llama", "downloads": "4", "gated": "manual"},
        {"id": ""},
        "nope",
    ])
    result = tool_hf_search_gguf(_ctx(session=session), {"query": "qwen 8b"})
    assert result.status == "ok"
    rows = json.loads(result.text)
    assert rows[0] == {"repo": "Qwen/Qwen3-8B-GGUF", "downloads": 9, "gated": False}
    assert rows[1]["gated"] is True and rows[1]["downloads"] == 4
    assert len(rows) == 2
    assert session.urls and "huggingface.co/api/models" in session.urls[0]
    assert "filter=gguf" in session.urls[0] and "limit=20" in session.urls[0]
    down = tool_hf_search_gguf(_ctx(session=_Session({"error": "nope"}, code=503)), {"query": "qwen"})
    assert down.declined and "Hugging Face" in down.text
    assert "503" not in down.text


def test_hf_list_keeps_gguf_files_and_their_checksums():
    sha = "cd" * 32
    session = _Session([
        {"path": "README.md", "size": 12},
        {"path": "model.gguf", "size": 80, "lfs": {"oid": "sha256:" + sha}},
        {"path": "skip.bin", "size": 3, "lfs": {"oid": sha}},
    ])
    result = tool_hf_list_gguf_files(_ctx(session=session), {"repo": "Qwen/Qwen3-8B-GGUF"})
    assert json.loads(result.text) == [{"file": "model.gguf", "size": 80, "sha256": sha}]
    assert "/tree/main" in session.urls[0]
    bad = tool_hf_list_gguf_files(_ctx(session=_Boom()), {"repo": "../evil"})
    assert bad.declined


def test_runtime_settings_the_owner_may_change_and_the_ones_they_may_not(tmp_path):
    store = Store(tmp_path)
    ctx = _ctx(store=store, owner_text="set the runtime")
    changed = tool_waerhouse_settings(ctx, {"action": "set", "key": "runtime_ctx", "value": 4096})
    assert changed.status == "ok" and store.settings()["runtime_ctx"] == 4096
    flash = tool_waerhouse_settings(ctx, {"action": "set", "key": "runtime_flash_attn", "value": "auto"})
    assert flash.status == "ok" and store.settings()["runtime_flash_attn"] == "auto"
    kv = tool_waerhouse_settings(ctx, {"action": "set", "key": "runtime_kv_type", "value": "q4_0"})
    assert kv.status == "ok" and store.settings()["runtime_kv_type"] == "q4_0"
    thinking = tool_waerhouse_settings(ctx, {"action": "set", "key": "hero_thinking", "value": True})
    assert thinking.status == "ok" and store.settings()["hero_thinking"] is True
    low = tool_waerhouse_settings(ctx, {"action": "set", "key": "runtime_ctx", "value": 100})
    assert low.text == "Unknown setting." and store.settings()["runtime_ctx"] == 4096
    for key in (
        "runtime_port", "runtime_extra_dirs", "runtime_backend", "runtime_import_ollama",
        "eche_use_runtime", "hero_bootstrap_done", "hero_tabs_seen",
    ):
        refused = tool_waerhouse_settings(ctx, {"action": "set", "key": key, "value": "x"})
        assert refused.text == "Unknown setting.", key


def test_the_drawer_shows_download_progress(qtbot):
    from tests.test_hero_drawer import _Client, _window
    from tests.test_tabbed_ui import _settle

    class Client(_Client):
        def runtime_download_status(self, job):
            assert job == "abcdef123456"
            return {"status": "done", "received": 5, "total": 5}

    window, _client = _window(qtbot, Client())
    window.ask_hero.click()
    _settle(window)
    window._on_event({
        "type": "message",
        "room_id": "dm",
        "message": {
            "id": "job1", "room_id": "dm", "role": "system", "speaker_name": "Hero",
            "text": "Download started. Job abcdef123456.", "kind": "tool",
        },
    })
    qtbot.waitUntil(lambda: window.hero_drawer.download_status.text() == "Saved.", timeout=3000)
    assert window.hero_drawer.progress.value() == 5
    assert window.hero_drawer.progress.objectName() == "heroDownload"
    _settle(window)
