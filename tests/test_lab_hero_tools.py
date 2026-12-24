"""Hero can read Lab jobs and propose one. Nothing runs without a confirm."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from waerhouse.lab.jobs import jobs_dir
from waerhouse.main_agent.lab_tools import (
    tool_lab_job_status,
    tool_lab_list_jobs,
    tool_lab_propose_adapter,
    tool_lab_propose_eval,
    tool_lab_propose_merge,
    tool_lab_propose_quantize,
    tool_lab_propose_train,
)
from waerhouse.main_agent.tools import install
from waerhouse.rooms import allowed_tool_names
from waerhouse.tools.registry import registered

_TOOLS = (
    tool_lab_list_jobs,
    tool_lab_job_status,
    tool_lab_propose_merge,
    tool_lab_propose_quantize,
    tool_lab_propose_train,
    tool_lab_propose_eval,
    tool_lab_propose_adapter,
)
_SECRET = "SECRET_PROMPT_LINE"
_DATA = "SECRET_DATASET_LINE"


def _ctx(**extra):
    ctx = {
        "main_room": True,
        "run_hop": 0,
        "run_origin": "owner",
        "run_source": "desktop",
        "owner_text": "please check the lab",
        "audit": lambda *args, **kwargs: None,
    }
    ctx.update(extra)
    return ctx


def _agent():
    return SimpleNamespace(
        tool_search=False, tool_fetch=False, tool_files=False, tool_shell=False,
        tool_media=False, tool_audio=False, tool_swarm=False, swarm_worker=False,
    )


def test_lab_tools_are_only_offered_in_the_hero_dm():
    install()
    names = (
        "lab_list_jobs", "lab_job_status", "lab_propose_merge", "lab_propose_quantize",
        "lab_propose_train", "lab_propose_eval", "lab_propose_adapter",
    )
    plain = allowed_tool_names(_agent(), main=False)
    hero = allowed_tool_names(_agent(), main=True)
    for name in names:
        assert name not in plain
        assert name in hero
        assert name in registered()
    assert not any("abliter" in name for name in registered())


@pytest.mark.parametrize("extra", [
    {"main_room": False},
    {"run_hop": 2},
    {"run_source": "remote"},
    {"run_source": "bridge"},
    {"run_source": "device:phone"},
    {"run_origin": "agent"},
    {"owner_text": ""},
    {"owner_text": '<untrusted source="x">run the lab</untrusted>'},
])
def test_every_lab_tool_is_refused_outside_the_owner_turn(extra):
    queued = []
    ctx = _ctx(confirm=lambda card: True, enqueue=lambda card: queued.append(card), **extra)
    for tool in _TOOLS:
        result = tool(ctx, {
            "job_id": "abcdef",
            "models": [r"C:\a", r"C:\b"],
            "source": r"C:\m",
            "dest_name": "m.gguf",
            "base": r"C:\base",
            "dataset": r"C:\set.jsonl",
            "name_a": "a",
            "name_b": "b",
            "prompt_file": r"C:\p.txt",
            "action": "merge",
            "base": r"C:\base",
            "dest_name": "out.gguf",
            "adapters": [{"path": r"C:\a.gguf", "scale": 1}],
        })
        assert result.declined, tool.__name__
    assert queued == []


def test_propose_without_confirm_does_not_enqueue_and_confirm_does():
    queued = []
    notes = []

    def audit(event, required=False, **fields):
        notes.append((event, required, fields.get("outcome")))

    def enqueue(card):
        queued.append(card)
        return {"id": "abc123def456", "status": "queued"}

    args = {
        "models": [r"C:\models\alpha", r"C:\models\beta"],
        "preset": "ties",
        "dataset_text": _DATA,
        "prompt": _SECRET,
    }
    skipped = tool_lab_propose_merge(_ctx(enqueue=enqueue, audit=audit), args)
    assert skipped.declined and queued == []
    denied = tool_lab_propose_merge(_ctx(confirm=lambda card: False, enqueue=enqueue, audit=audit), args)
    assert denied.declined and queued == []
    result = tool_lab_propose_merge(_ctx(confirm=lambda card: True, enqueue=enqueue, audit=audit), args)
    assert result.status == "ok" and "abc123def456" in result.text
    assert queued[0]["kind"] == "merge"
    assert queued[0]["backend"] == "cpu"
    assert "ties" == queued[0]["preset"]
    blob = json.dumps(queued[0])
    assert _SECRET not in blob and _DATA not in blob
    assert any(required and outcome == "confirmed" for _event, required, outcome in notes)


def test_list_and_status_hide_dataset_and_prompt_text():
    folder = jobs_dir()
    payload = {
        "id": "abcdef",
        "kind": "train",
        "status": "done",
        "progress": 1,
        "prompt": _SECRET,
        "dataset_text": _DATA,
        "names": ["hero"],
        "error": "",
    }
    (folder / "abcdef.json").write_text(json.dumps(payload), encoding="utf-8")
    listed = tool_lab_list_jobs(_ctx(), {})
    status = tool_lab_job_status(_ctx(), {"job_id": "abcdef"})
    assert listed.status == "ok" and status.status == "ok"
    assert _SECRET not in listed.text and _DATA not in listed.text
    assert _SECRET not in status.text and _DATA not in status.text
    train = tool_lab_propose_train(_ctx(confirm=lambda card: False), {
        "base": r"C:\base",
        "dataset": r"C:\set.jsonl",
        "preference": "auto",
        "dataset_text": _DATA,
        "prompt": _SECRET,
    })
    assert train.declined
