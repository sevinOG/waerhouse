"""Hero's GGUF download tool tests (private build only; dropped in public export)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from waerhouse.rooms import allowed_tool_names
from waerhouse.runtime.gguf_tool import tool_download_gguf

_SHA = "ab" * 32
_ARGS = {"repo": "Qwen/Qwen3-8B-GGUF", "file": "model.gguf", "size": 20, "sha256": _SHA}


def _ctx(**extra):
    ctx = {
        "main_room": True,
        "run_hop": 0,
        "run_origin": "owner",
        "run_source": "desktop",
        "owner_text": "please download a model",
        "run_id": "run-1",
        "audit": lambda *args, **kwargs: None,
    }
    ctx.update(extra)
    return ctx


class _Boom:
    def get(self, *args, **kwargs):
        raise AssertionError("network")


class _Resp:
    def __init__(self, data, code=200):
        self._data = data
        self.status_code = code

    def json(self):
        return self._data


class _Session:
    def __init__(self, data, code=200):
        self.data = data
        self.code = code
        self.urls = []

    def get(self, url, timeout=None, headers=None):
        self.urls.append(url)
        return _Resp(self.data, self.code)


def test_download_gguf_offered_only_to_hero_in_private_build(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    agent = SimpleNamespace(
        tool_search=False, tool_fetch=False, tool_files=False, tool_shell=False,
        tool_media=False, tool_audio=False, tool_swarm=False, swarm_worker=False,
    )
    assert "download_gguf" not in allowed_tool_names(agent, main=False)
    assert "download_gguf" in allowed_tool_names(agent, main=True)

    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "1")
    assert "download_gguf" in allowed_tool_names(agent, main=True)
    monkeypatch.setenv("WAERHOUSE_ENABLE_GGUF_DOWNLOAD", "0")
    assert "download_gguf" not in allowed_tool_names(agent, main=True)
    refused = tool_download_gguf(_ctx(confirm=lambda _card: True), dict(_ARGS))
    assert refused.declined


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
def test_download_gguf_refused_outside_owner_turn(extra):
    ctx = _ctx(session=_Boom(), confirm=lambda _card: True, **extra)
    result = tool_download_gguf(ctx, dict(_ARGS))
    assert result.declined


def test_download_is_refused_without_confirm_and_for_other_names():
    cards = []

    def confirm(card):
        cards.append(card)
        return True

    args = {"repo": "Qwen/Qwen3-8B-GGUF", "file": "model.gguf", "size": 20, "sha256": _SHA}
    missing = tool_download_gguf(_ctx(), args)
    assert missing.declined and "confirm" in missing.text.lower()
    denied = tool_download_gguf(_ctx(confirm=lambda card: cards.append(card) or False), args)
    assert denied.declined and cards
    cards.clear()
    for name in ("model.bin", "../model.gguf", "nested/model.gguf", "model.gguf.txt"):
        refused = tool_download_gguf(_ctx(confirm=confirm), {"repo": "Qwen/Qwen3-8B-GGUF", "file": name, "size": 20, "sha256": _SHA})
        assert refused.declined, name
    assert cards == []


def test_download_confirms_the_card_then_starts_a_job(monkeypatch):
    sha = _SHA
    session = _Session([{"path": "model.gguf", "size": 1234, "lfs": {"oid": sha}}])
    cards = []
    jobs = []
    notes = []

    def confirm(card):
        cards.append(card)
        return True

    def start(body):
        jobs.append(dict(body))
        return {"id": "abcdef123456", "status": "running"}

    def background(*args, **kwargs):
        raise AssertionError("the host job was not used")

    monkeypatch.setattr("waerhouse.runtime.gguf_tool._background", background)
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 9)
    rows = []

    def audit(event, required=False, **fields):
        rows.append((event, required, fields))

    result = tool_download_gguf(_ctx(
        session=session, confirm=confirm, start_gguf=start, progress=notes.append,
        audit=audit, api_key="sk-LEAK",
    ), {"repo": "Qwen/Qwen3-8B-GGUF", "file": "model.gguf"})
    assert result.status == "ok" and "abcdef123456" in result.text
    assert "sk-LEAK" not in result.text and "sk-LEAK" not in cards[0]
    assert "Qwen/Qwen3-8B-GGUF" in cards[0]
    assert "model.gguf" in cards[0]
    assert "1234" in cards[0] and sha in cards[0]
    assert "Destination:" in cards[0] and "Free disk:" in cards[0]
    assert jobs == [{"repo": "Qwen/Qwen3-8B-GGUF", "file": "model.gguf", "size": 1234, "sha256": sha}]
    assert notes and notes[0] == result.text
    assert any(required and fields.get("outcome") == "confirmed" for _event, required, fields in rows)


def test_a_failed_audit_does_not_start_the_download():
    started = []

    def fail(event, required=False, **fields):
        if required:
            raise OSError("disk")

    result = tool_download_gguf(_ctx(
        confirm=lambda _card: True,
        start_gguf=lambda body: started.append(body) or {"id": "abcdef123456"},
        audit=fail,
    ), {"repo": "Qwen/Qwen3-8B-GGUF", "file": "model.gguf", "size": 20, "sha256": _SHA})
    assert started == []
    assert result.status == "error" and "not started" in result.text
