"""Kind dropdown replaced by toolset checkboxes (with migration), and an honest agent around media.

Mock providers only; no GPU, no real generation.
"""

from __future__ import annotations

import json

import pytest

from tests.test_resilience import Scripted, _engine, _rows
from tests.test_rooms import _agent, _profile, _room
from waerhouse.agents import Agent, agent_from_dict, apply_kind_limits, derive_kind, migrate_toolsets
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import (
    FAKE_RETRY_NOTE,
    NUDGE_TEXT,
    Run,
    allowed_tool_names,
    claims_media_action,
    drop_media_claims,
)

# --- toolsets: migration from the old Kind ------------------------------------------------------------


@pytest.mark.parametrize("old,expected", [
    ({"kind": "chat", "tool_search": True, "tool_media": True}, dict(search=False, fetch=False, files=False, shell=False, media=False)),
    ({"kind": "media", "tool_search": True}, dict(search=False, fetch=False, files=False, shell=False, media=True)),
    ({"kind": "tools", "tool_search": True, "tool_files": True, "tool_media": True},
     dict(search=True, fetch=False, files=True, shell=False, media=False)),
    ({"kind": "tools", "tool_shell": True}, dict(search=False, fetch=False, files=False, shell=True, media=False)),
])
def test_saved_kind_maps_to_the_same_checkboxes(old, expected):
    row = apply_kind_limits(dict(old))
    got = {k: row["tool_" + k] for k in expected}
    assert got == expected and row["toolsets_v"] == 1


def test_migration_runs_once_then_checkboxes_are_the_truth():
    row = migrate_toolsets({"kind": "chat"})
    row["tool_search"] = True  # the user ticks a box on a former chat agent
    again = apply_kind_limits(row)
    assert again["tool_search"] is True and again["kind"] == "tools"


def test_kind_is_only_a_summary_of_the_boxes():
    assert derive_kind({}) == "chat"
    assert derive_kind({"tool_fetch": True}) == "tools"
    assert derive_kind({"tool_media": True, "tool_fetch": True}) == "media"


def test_toolsets_combine_and_media_obeys_the_age_gate():
    agent = agent_from_dict({"id": "a", "name": "A", "toolsets_v": 1, "tool_search": True, "tool_shell": True, "tool_media": True})
    assert allowed_tool_names(agent) == ["web_search", "shell", "make_media"]
    assert allowed_tool_names(agent, media=False) == ["web_search", "shell"]
    assert apply_kind_limits(dict(toolsets_v=1, tool_media=True), media_ok=False)["tool_media"] is False


def test_old_records_in_the_store_are_migrated_and_saved(tmp_path):
    from waerhouse.store import Store

    store = Store(tmp_path)
    store.save_agents([
        {"id": "m", "name": "M", "kind": "media", "tool_media": True, "tool_search": True},
        {"id": "t", "name": "T", "kind": "tools", "tool_fetch": True, "tool_media": True},
        {"id": "c", "name": "C", "kind": "chat", "tool_files": True},
    ])
    rows = {row["id"]: row for row in Store(tmp_path).list_agents()}
    assert (rows["m"]["tool_media"], rows["m"]["tool_search"]) == (True, False)
    assert (rows["t"]["tool_fetch"], rows["t"]["tool_media"]) == (True, False)
    assert rows["c"]["tool_files"] is False
    assert all(row["toolsets_v"] == 1 for row in rows.values())
    on_disk = json.loads((tmp_path / "agents.json").read_text(encoding="utf-8"))["agents"]
    assert all(row["toolsets_v"] == 1 for row in on_disk)


def test_direct_agent_flags_decide_tools_not_kind():
    agent = Agent(id="x", name="X", kind="chat", tool_media=True, tool_search=True)
    assert allowed_tool_names(agent) == ["web_search", "make_media"]


# --- the dialog -----------------------------------------------------------------------------------------


def test_agent_editor_has_no_kind_dropdown_and_maps_old_kinds(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QComboBox

    from tests.test_downloads import _host
    from waerhouse.client import HostClient
    from waerhouse.ui.dialogs import AgentEditor

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        client = HostClient(host.base_url(), host.token)
        old_media = AgentEditor(client, {"id": "a", "name": "M", "kind": "media", "tool_search": True, "tool_media": True})
        qtbot.addWidget(old_media)
        assert old_media.findChild(QComboBox, "agentKind") is None
        assert old_media.tool_media.isChecked() and not old_media.tool_search.isChecked()
        assert old_media.tool_search.isEnabled() and old_media.tool_files.isEnabled()  # no longer locked by a kind
        old_media.tool_search.setChecked(True)
        payload = old_media._payload()
        assert payload["tool_search"] and payload["tool_media"] and payload["toolsets_v"] == 1
        assert payload["kind"] == "media"
        chat = AgentEditor(client, {"id": "b", "name": "C", "kind": "chat"})
        qtbot.addWidget(chat)
        assert not any((chat.tool_search.isChecked(), chat.tool_fetch.isChecked(), chat.tool_files.isChecked(),
                        chat.tool_shell.isChecked(), chat.tool_media.isChecked()))
        chat.tool_files.setChecked(True)
        assert chat._payload()["kind"] == "tools"
        minor = AgentEditor(client, {"id": "c", "name": "K", "kind": "media", "tool_media": True}, media_allowed=False)
        qtbot.addWidget(minor)
        assert not minor.tool_media.isVisible() and not minor.tool_media.isChecked()
        assert minor._payload()["tool_media"] is False
        for dialog in (old_media, chat, minor):
            for thread in list(dialog._threads):
                thread.wait(3000)
    finally:
        host.stop()


def test_server_saves_checkboxes_and_refuses_media_for_a_minor(tmp_path, monkeypatch):
    from tests.test_downloads import _host
    from waerhouse.client import HostClient

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        client = HostClient(host.base_url(), host.token)
        row = client.create_agent(name="Mix", toolsets_v=1, tool_search=True, tool_media=True, kind="chat")
        assert row["tool_search"] and row["tool_media"] and row["kind"] == "media"
        old = client.create_agent(name="Old", kind="media")  # an old client: only the kind
        assert old["tool_media"] is True and old["tool_search"] is False
    finally:
        host.stop()


# --- the nudge and the honest note ------------------------------------------------------------------------


@pytest.mark.parametrize("text,claim", [
    ("Let me try again with a different prompt.", True),
    ("I'll generate that now!", True),
    ("Hmm, that didn't work. Trying again...", True),
    ("Let me know if you want another version.", False),
    ("Sure, I'm going to describe the image for you.", False),
    ("Here you go!", False),
])
def test_claim_detection(text, claim):
    assert claims_media_action(text) is claim


def _media_agent(**extra):
    row = _agent("cora", "Cora", kind="media", reply="always")
    row.update(extra)
    return row


def _call(prompt="a red bicycle"):
    return ToolCall(id="c1", name="make_media", arguments={"prompt": prompt, "kind": "image"})


def test_promise_without_a_tool_call_gets_one_nudge_then_the_call_runs(tmp_path, monkeypatch):
    _profile(tmp_path)
    seen = []
    provider = Scripted([
        Turn(text="Sure, let me try again with a new prompt."),
        Turn(text="", tool_calls=[_call()]),
        Turn(text="Done."),
    ])
    orig = provider.chat
    provider.chat = lambda messages=None, **k: (seen.append(messages), orig(messages, **k))[1]
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    monkeypatch.setattr("waerhouse.tools.builtin.tool_make_media",
                        lambda ctx, args: __import__("waerhouse.tools.registry", fromlist=["ToolResult"]).ToolResult(
                            text="made", ran=False, status="ok"))
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    assert provider.calls == 3
    assert seen[1][-1] == {"role": "user", "content": NUDGE_TEXT}
    assert seen[1][-2]["role"] == "assistant"


def test_promise_still_without_a_call_is_posted_without_an_honesty_footer(tmp_path):
    _profile(tmp_path)
    provider = Scripted([
        Turn(text="Sorry about that. Let me try again with a softer prompt."),
        Turn(text="Okay, trying again now!"),
    ])
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    assert provider.calls == 2  # exactly one nudge
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent"]
    assert len(said) == 1 and FAKE_RETRY_NOTE not in said[0]
    assert "trying again" in said[0].lower()
    assert not drop_media_claims("Let me try again.").endswith(FAKE_RETRY_NOTE)


def test_no_nudge_for_a_plain_reply_or_an_agent_without_media(tmp_path):
    _profile(tmp_path)
    provider = Scripted([Turn(text="A red bicycle is a fine subject.")])
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "what do you think of red bikes?")
    assert provider.calls == 1
    chat_only = Scripted([Turn(text="Let me try again later.")])
    store2, engine2, _e = _engine(tmp_path / "two", {"xai": chat_only})
    (tmp_path / "two").mkdir(exist_ok=True)
    room2 = _room(store2, [_agent("ada", "Ada", reply="always")], max_hops=1)
    engine2.run(room2, Run(id="r", room_id="lab"), "hi")
    assert chat_only.calls == 1


# --- safety refusals and failures: neutral tool result, visible notice -------------------------------------


def test_blocked_request_gives_the_model_a_neutral_result_and_the_user_a_notice(tmp_path):
    _profile(tmp_path)
    seen = []
    provider = Scripted([
        Turn(text="", tool_calls=[_call("a teen girl on a bicycle")]),
        Turn(text="That was blocked, sorry."),
    ])
    orig = provider.chat
    provider.chat = lambda messages=None, **k: (seen.append(messages), orig(messages, **k))[1]
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    tool_msgs = [m for m in seen[-1] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    body = tool_msgs[0]["content"]
    assert body.startswith("Blocked by the safety check")
    assert "teen" not in body.lower() and "matcher" not in body.lower() and "rule" not in body.lower()
    assert "do not guess" in body
    notes = [r["text"] for r in _rows(store, "error")]
    assert notes == ["Blocked: the safety check blocked this request"]
    assert not any("empty reply" in t for t in notes)


def test_failure_names_the_real_reason(tmp_path):
    from waerhouse.media_backends import media_outcome
    from waerhouse.safety.prompts import SafetyRefusal

    label, reason, for_model = media_outcome(SafetyRefusal("no-backend"))
    assert label == "Failed" and "media backend" in reason and for_model.startswith("Failed: ")
    assert "not the user's fault" in for_model
    label, reason, _ = media_outcome(SafetyRefusal("audit"))
    assert label == "Failed" and "safety log" in reason
    for category in ("matcher", "media-filter", "school-sexual", "bypass", "child-block", "output"):
        label, reason, for_model = media_outcome(SafetyRefusal(category))
        assert label == "Blocked" and category not in reason and category not in for_model


def test_follow_up_after_a_block_is_not_rewritten_with_an_honesty_footer(tmp_path):
    _profile(tmp_path)
    provider = Scripted([
        Turn(text="", tool_calls=[_call("a teen girl on a bicycle")]),
        Turn(text="Blocked. I'll try again with a gentler prompt."),
    ])
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    room = _room(store, [_media_agent()], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "draw a red bicycle")
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent"]
    assert said and FAKE_RETRY_NOTE not in said[0]
    assert "gentler prompt" in said[0]


def test_system_prompt_tells_the_model_not_to_promise_or_blame():
    from waerhouse.rooms import chat_system

    text = chat_system("Cora", can_make_media=True)
    assert "unless you call make_media in that same reply" in text and "never blame" in text.lower()
