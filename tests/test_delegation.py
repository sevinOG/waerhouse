"""Delegation chats, evaluation chats and the Collaboration rename. Mocks only: no network, no GPU, no images."""

from __future__ import annotations

import json

import pytest

from waerhouse import delegation as deleg
from waerhouse.lab import datasets
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import RoomEngine, Run
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store

from tests.fakes import FakeResponse, FakeSession
from tests.test_rooms import _agent


# --- the Delegator's JSON ----------------------------------------------------------------------------------------

def test_verdict_json_plain_fenced_and_with_chatter():
    assert deleg.parse_verdict('{"verdict": "pass", "reason": "all met"}')["verdict"] == "pass"
    fenced = 'Here you go:\n```json\n{"verdict":"continue","reason":"half","next_instructions":"add tests"}\n```'
    got = deleg.parse_verdict(fenced)
    assert got == {"verdict": "continue", "reason": "half", "next_instructions": "add tests", "valid": True}
    chatter = 'I think {not json} then {"verdict": "FAIL", "reason": "hit a failure criterion"} ok'
    assert deleg.parse_verdict(chatter)["verdict"] == "fail"
    listed = deleg.parse_verdict('{"verdict":"continue","reason":"r","next_instructions":["a","b"]}')
    assert listed["next_instructions"] == "a\nb"
    # continue with no instructions still tells the Worker something
    assert deleg.parse_verdict('{"verdict":"continue","reason":"r"}')["next_instructions"]


@pytest.mark.parametrize("text", ["", "looks good to me", '{"verdict": "maybe"}', "[1, 2]", '{"reason": "x"}'])
def test_unreadable_verdict_fails_closed(text):
    got = deleg.parse_verdict(text)
    assert got["verdict"] == "fail" and got["valid"] is False


def test_round_cap_and_stop_rules():
    assert deleg.clamp_rounds(None) == deleg.DEFAULT_ROUNDS == 5
    assert deleg.clamp_rounds(0) == 1 and deleg.clamp_rounds(999) == deleg.MAX_ROUNDS
    go = {"verdict": "continue"}
    assert deleg.should_stop(go, 1, 3) == ""
    assert deleg.should_stop(go, 3, 3) == "cap"
    assert deleg.should_stop({"verdict": "pass"}, 1, 3) == "pass"
    assert deleg.should_stop({"verdict": "fail"}, 1, 3) == "fail"


def test_config_needs_two_agents_a_brief_and_acceptance():
    with pytest.raises(ValueError):
        deleg.normalize_config({"worker_id": "a", "delegator_id": "a", "brief": {"goal": "g", "acceptance": "x"}})
    # manual entry (the checkbox off) still requires a goal or a step, and an acceptance criterion
    with pytest.raises(ValueError):
        deleg.normalize_config({"worker_id": "a", "delegator_id": "b", "auto_brief": False, "brief": {"goal": "g"}})
    # a complete brief written before the flag stays manual; an empty one lets the Delegator fill it in
    assert deleg.normalize_config({"worker_id": "a", "delegator_id": "b", "brief": {}})["auto_brief"] is True
    cfg = deleg.normalize_config({"worker_id": "a", "delegator_id": "b", "max_rounds": "7",
                                  "brief": {"goal": "g", "steps": "- one\n\n* two", "acceptance": "works",
                                            "out_of_scope": "no deploys", "failure": "tests fail"}})
    assert cfg["max_rounds"] == 7 and cfg["auto_brief"] is False
    assert cfg["brief"]["steps"] == ["one", "two"]
    text = deleg.brief_text(cfg["brief"])
    for part in ("Goal: g", "1. one", "Acceptance criteria", "Out of scope", "Failure criteria"):
        assert part in text


def test_delegator_suggestion_prefers_a_different_model():
    agents = [
        {"id": "w", "model": "gemma", "provider_id": "local"},
        {"id": "same", "model": "gemma", "provider_id": "local"},
        {"id": "other", "model": "grok-4", "provider_id": "xai"},
    ]
    assert deleg.suggest_delegator(agents, "w") == "other"
    assert deleg.suggest_delegator(agents[:2], "w") == "same"
    assert deleg.suggest_delegator(agents[:1], "w") == ""


# --- the engine loop ---------------------------------------------------------------------------------------------

class Script:
    """One provider for every agent: Worker turns and Delegator reviews pop in call order."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def chat(self, messages=None, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        item = self.turns.pop(0) if self.turns else Turn(text="ok")
        return item(messages, kwargs) if callable(item) else item


def _setup(tmp_path, turns, *, mode="delegation", rounds=3, main=False, session=None, **worker_extra):
    store = Store(tmp_path)
    events = []
    script = Script(turns)
    engine = RoomEngine(store, Secrets(), provider_factory=lambda p, k, s: script, confirm=lambda _c: False,
                        checker=AllowChecker(), session=session or FakeSession(lambda *a: FakeResponse(200, {})),
                        publish=events.append)
    worker = _agent("w", "Wren", model="gemma", **worker_extra)
    boss = _agent("d", "Dell", model="grok-4")
    for row in (worker, boss):
        store.upsert_agent(row)
    room = {
        "id": "dg", "name": "Build it", "member_ids": ["w", "d"], "sandbox_locked": True, "mode": mode,
        "delegation": {"worker_id": "w", "delegator_id": "d", "max_rounds": rounds,
                       "brief": {"goal": "Write a haiku", "acceptance": ["three lines"],
                                 "failure": ["prose"]}},
    }
    store.upsert_room(room)
    if main:
        hero = _agent("hero", "Hero")
        store.upsert_agent(hero)
        store.save_settings({"main_agent_id": "hero"})
        store.upsert_room({"id": "herodm", "name": "Hero", "member_ids": ["hero"], "kind": "dm"})
    return store, engine, script, events, store.get_room("dg")


def _owner(run_id="r1"):
    return Run(id=run_id, room_id="dg", origin="owner", source="desktop")


def _texts(store, room_id="dg"):
    return [(row.get("speaker_name"), row.get("text")) for row in store.list_messages(room_id, limit=200)]


def test_pass_on_first_review_stops_and_notifies_hero_chat_and_hooks(tmp_path):
    got = []
    deleg.register_notify_hook(got.append)
    try:
        store, engine, script, events, room = _setup(tmp_path, [
            Turn(text="old pond\nfrog jumps\nsplash\n[[DONE]]"),
            Turn(text='{"verdict":"pass","reason":"Three lines."}'),
        ], main=True)
        engine.run(room, _owner(), "go")
    finally:
        deleg.unregister_notify_hook(got.append)
    texts = _texts(store)
    assert any(name == "Dell" and "Round 1 of 3" in text and "Write a haiku" in text for name, text in texts)
    assert any(name == "Dell" and text.startswith("Review, round 1: PASS") for name, text in texts)
    assert texts[-1][0] == "Delegation" and "passed after 1 round" in texts[-1][1]
    hero = _texts(store, "herodm")
    assert hero and hero[-1][0] == "Delegation" and "passed" in hero[-1][1]
    done = [e for e in events if e.get("type") == "delegation_done"]
    assert len(done) == 1 and done[0]["outcome"] == "pass" and done[0]["rounds"] == 1
    assert got and got[0]["outcome"] == "pass" and got[0]["room_id"] == "dg"
    # the Delegator reviewed with no tools, and the Worker's system prompt told it about the done marker
    review = script.calls[1]
    assert review["tools"] is None and "JSON" in review["messages"][0]["content"]
    assert deleg.DONE_MARKER in script.calls[0]["messages"][0]["content"]


def test_continue_sends_next_instructions_until_the_round_cap(tmp_path):
    cont = '{"verdict":"continue","reason":"not yet","next_instructions":"make it about rain"}'
    store, engine, script, events, room = _setup(tmp_path, [
        Turn(text="draft one [[DONE]]"), Turn(text=cont),
        Turn(text="draft two [[DONE]]"), Turn(text=cont),
    ], rounds=2)
    engine.run(room, _owner(), "go")
    texts = _texts(store)
    assert any("Round 2 of 2. Next instructions: make it about rain" in text for _n, text in texts)
    # the second Worker turn saw the Delegator's instructions in its transcript
    assert "make it about rain" in json.dumps(script.calls[2]["messages"])
    assert "stopped at the round cap after 2 rounds" in texts[-1][1]
    assert [e["outcome"] for e in events if e.get("type") == "delegation_done"] == ["cap"]
    assert len(script.calls) == 4


def test_fail_verdict_and_bad_json_stop_the_run(tmp_path):
    store, engine, script, events, room = _setup(tmp_path, [Turn(text="prose [[DONE]]"), Turn(text="nope")])
    engine.run(room, _owner(), "go")
    done = [e for e in events if e.get("type") == "delegation_done"]
    assert done[0]["outcome"] == "fail" and "not valid JSON" in done[0]["reason"]
    assert len(script.calls) == 2


def test_worker_without_done_marker_is_nudged_then_reviewed(tmp_path):
    store, engine, script, events, room = _setup(tmp_path, [
        Turn(text="working"), Turn(text="still working"), Turn(text="finished [[DONE]]"),
        Turn(text='{"verdict":"pass","reason":"ok"}'),
    ])
    engine.run(room, _owner(), "go")
    nudges = [t for n, t in _texts(store) if n == "Dell" and t == deleg.nudge_message()]
    assert len(nudges) == 2
    assert len(script.calls) == 4


def test_only_the_owners_desktop_message_starts_a_run(tmp_path):
    store, engine, script, events, room = _setup(tmp_path, [Turn(text="should not run")])
    for origin, source in (("agent", "desktop"), ("agent", "bridge"), ("owner", "eche"), ("agent", "remote")):
        engine.run(room, Run(id=f"r-{source}", room_id="dg", origin=origin, source=source), "go")
    assert script.calls == []
    assert all("starts only from your own message" in t for _n, t in _texts(store))
    assert not [e for e in events if e.get("type") == "delegation_done"]


# --- evaluation chats and datasets -------------------------------------------------------------------------------

def _rows(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_eval_pass_writes_tool_calls_to_the_training_set(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "in_holdout", lambda _id: False)
    call = ToolCall(id="c1", name="web_search", arguments={"query": "haiku form"})
    search = FakeSession(lambda *a: FakeResponse(200, {"Heading": "Haiku", "AbstractText": "Five seven five.",
                                                        "RelatedTopics": []}))
    store, engine, script, events, room = _setup(tmp_path, [
        Turn(text="", tool_calls=[call]),
        Turn(text="five seven five [[DONE]]"),
        Turn(text='{"verdict":"pass","reason":"good"}'),
    ], mode="eval", session=search, kind="tools", tool_search=True)
    engine.run(room, _owner(), "write one")
    assert search.calls  # the Worker's search really ran through the normal tool loop
    folder = datasets.datasets_dir(tmp_path)
    sft = _rows(folder / datasets.SFT_FILE)
    assert len(sft) == 1
    msgs = sft[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert msgs[1]["tool_calls"][0]["function"]["name"] == "web_search"
    assert json.loads(msgs[1]["tool_calls"][0]["function"]["arguments"]) == {"query": "haiku form"}
    assert msgs[2]["tool_call_id"] == "c1" and "Five seven five" in msgs[2]["content"]
    assert msgs[-1]["content"] == "five seven five"  # the done marker is not training text
    assert "reasoning_content" not in json.dumps(msgs)
    from waerhouse.lab.train import validate_dataset

    assert validate_dataset(folder / datasets.SFT_FILE) == 1
    reply = next(r for r in store.list_messages("dg", limit=100)
                 if r.get("speaker_id") == "w" and r.get("role") == "agent" and r.get("kind") == "chat")
    assert reply["eval_verdict"] == "pass"
    assert store.get_exchange("dg", reply["id"])["verdict"] == "pass"


def test_eval_fail_goes_to_rejected_and_a_thumb_set_first_wins(tmp_path):
    store, engine, script, events, room = _setup(tmp_path, [
        Turn(text="a paragraph of prose [[DONE]]"), Turn(text='{"verdict":"fail","reason":"prose"}'),
    ], mode="eval")
    engine.run(room, _owner(), "go")
    folder = datasets.datasets_dir(tmp_path)
    rejected = _rows(folder / datasets.REJECTED_FILE)
    assert len(rejected) == 1 and rejected[0]["reason"] == "prose" and rejected[0]["pair_key"]
    assert not _rows(folder / datasets.SFT_FILE)


def test_dataset_split_rejected_pair_link_and_thumbs_override(tmp_path):
    ex = {"id": "m1", "pair_key": "k1", "messages": [
        {"role": "user", "content": "say hi"}, {"role": "assistant", "content": "hi"}]}
    folder = datasets.datasets_dir(tmp_path)
    assert datasets.record_exchange(ex, "rejected", reason="too short", home=tmp_path)["file"] == datasets.REJECTED_FILE
    rejected = _rows(folder / datasets.REJECTED_FILE)
    assert rejected[0]["pair_key"] == "k1" and rejected[0]["reason"] == "too short"
    # a thumbs up moves it: never in two files at once
    out = datasets.record_exchange(ex, "chosen", source="thumbs", home=tmp_path)
    assert out["written"] and not _rows(folder / datasets.REJECTED_FILE)
    assert datasets.recorded("m1", home=tmp_path)["source"] == "thumbs"
    # about one in ten chosen exchanges is held out, in a form Lab Evaluate reads
    ids = [f"msg-{n}" for n in range(400)]
    held = [i for i in ids if datasets.in_holdout(i)]
    assert 20 <= len(held) <= 60
    hold = {"id": held[0], "pair_key": "k", "messages": ex["messages"]}
    assert datasets.record_exchange(hold, "chosen", home=tmp_path)["file"] == datasets.HOLDOUT_FILE
    from waerhouse.lab.eval import load_prompts

    prompts = load_prompts(folder / datasets.HOLDOUT_FILE)
    assert prompts == [{"prompt": "say hi", "reference": "hi"}]


def test_datasets_never_hold_keys_or_media(tmp_path):
    from waerhouse.safety.audit import register_secret

    register_secret("live-secret-value-123")
    ex = {"id": "m2", "pair_key": "k", "messages": [
        {"role": "user", "content": "my key is xai-ABCDEFGHIJKLMNOPQRSTUV and api_key=hunter2hunter2"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "shell",
                                                         "arguments": '{"cmd": "echo live-secret-value-123"}'}}]},
        {"role": "tool", "tool_call_id": "c", "content": "Authorization: Bearer abc.def.ghi"},
        {"role": "assistant", "content": "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345 done"},
    ]}
    datasets.record_exchange(ex, "chosen", home=tmp_path)
    raw = "".join(p.read_text(encoding="utf-8") for p in datasets.datasets_dir(tmp_path).glob("*.jsonl"))
    for secret in ("xai-ABCDEFGHIJKLMNOPQRSTUV", "hunter2hunter2", "live-secret-value-123", "abc.def.ghi",
                   "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"):
        assert secret not in raw
    assert "[redacted]" in raw
    media = {"id": "m3", "pair_key": "k", "messages": [
        {"role": "user", "content": "draw"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "make_media", "arguments": "{}"}}]},
        {"role": "assistant", "content": "made"}]}
    assert datasets.record_exchange(media, "chosen", home=tmp_path) == {"written": False, "file": "", "why": "media"}
    flagged = {"id": "m4", "pair_key": "k", "has_media": True, "messages": ex["messages"]}
    assert datasets.record_exchange(flagged, "chosen", home=tmp_path)["why"] == "media"
    inline = {"id": "m5", "pair_key": "k", "messages": [
        {"role": "user", "content": "see data:image/png;base64,iVBORw0KGgo="}, {"role": "assistant", "content": "ok"}]}
    assert datasets.record_exchange(inline, "chosen", home=tmp_path)["why"] == "media"


def test_dataset_check_failure_fails_closed(tmp_path, monkeypatch):
    import waerhouse.safety.blocklist as blocklist

    def boom(*_a, **_k):
        raise RuntimeError("checker down")

    monkeypatch.setattr(blocklist, "is_blocked", boom)
    ex = {"id": "m6", "pair_key": "k", "messages": [{"role": "user", "content": "hi"},
                                                     {"role": "assistant", "content": "hello"}]}
    assert datasets.record_exchange(ex, "chosen", home=tmp_path)["why"] == "check failed"
    assert not list(datasets.datasets_dir(tmp_path).glob("*.jsonl"))


def test_thumbs_via_host_override_the_evaluator(tmp_path, monkeypatch):
    from waerhouse.host import Host

    monkeypatch.setattr(datasets, "in_holdout", lambda _id: False)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda p, k, s: None)
    store = host.store
    for row in (_agent("w", "Wren"), _agent("d", "Dell")):
        store.upsert_agent(row)
    store.upsert_room({"id": "ev", "name": "Eval", "member_ids": ["w", "d"], "mode": "eval",
                       "delegation": {"worker_id": "w", "delegator_id": "d", "max_rounds": 5,
                                      "brief": {"goal": "g", "acceptance": ["a"]}}})
    store.append_message({"id": "rep", "room_id": "ev", "role": "agent", "speaker_id": "w", "text": "answer",
                          "kind": "chat"})
    entry = {"id": "rep", "pair_key": "k", "verdict": "pass", "reason": "fine", "messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]}
    store.save_exchange("ev", "rep", entry)
    datasets.record_exchange(entry, "chosen", home=tmp_path)
    host.rate_message("ev", "rep", "down")
    folder = datasets.datasets_dir(tmp_path)
    assert not _rows(folder / datasets.SFT_FILE)
    assert _rows(folder / datasets.REJECTED_FILE)[0]["source"] == "thumbs"
    assert store.get_message("ev", "rep")["rating"] == "down"
    host.rate_message("ev", "rep", "")  # cleared: the evaluator's pass applies again
    assert _rows(folder / datasets.SFT_FILE) and not _rows(folder / datasets.REJECTED_FILE)
    with pytest.raises(ValueError):
        host.rate_message("ev", "rep", "sideways")
    store.upsert_room({"id": "plain", "name": "Plain", "member_ids": ["w"]})
    store.append_message({"id": "p1", "room_id": "plain", "role": "agent", "speaker_id": "w", "text": "x"})
    with pytest.raises(ValueError):
        host.rate_message("plain", "p1", "up")


# --- the Collaboration rename --------------------------------------------------------------------------------------

def test_old_collaborative_values_still_load(tmp_path):
    from waerhouse.host.server import Handler

    store = Store(tmp_path)
    store.upsert_room({"id": "a", "name": "A", "member_ids": [], "default_reply": "Collaborative"})
    store.upsert_room({"id": "b", "name": "B", "member_ids": [], "default_reply": "collaboration"})
    store.upsert_room({"id": "c", "name": "C", "member_ids": [], "default_reply": "collab"})
    assert [store.get_room(i)["default_reply"] for i in "abc"] == ["collab", "collab", "collab"]
    assert Handler._room_default_reply(None, "Collaborative") == "collab"
    assert Handler._room_default_reply(None, "Collaboration") == "collab"
    assert Handler._room_default_reply(None, "agent-123") == "agent-123"


def test_user_facing_text_says_collaboration(qtbot):
    from waerhouse.collab import pause_line
    from waerhouse.main_agent.allowlist import WAERHOUSE as ALLOWED
    from waerhouse.ui.main_window import MainWindow
    from tests.test_tabbed_ui import _Quiet

    assert pause_line("x").startswith("Collaboration run paused")
    assert all("ollaborative" not in str(spec) for spec in ALLOWED.values())
    window = MainWindow(_Quiet())
    qtbot.addWidget(window)
    window._fill_default_reply({"default_reply": "collab"}, [])
    labels = [window.default_reply.itemText(i) for i in range(window.default_reply.count())]
    assert "Collaboration" in labels and "Collaborative" not in labels
    assert window.default_reply.currentData() == "collab"


def test_host_api_makes_eval_chats_locks_the_mode_and_rates(tmp_path):
    from waerhouse.client import ClientError, HostClient
    from tests.test_host import _host

    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        w = client.create_agent(name="Wren", kind="chat", reply_mode="always", provider_id="xai", model="grok-4")
        d = client.create_agent(name="Dell", kind="chat", reply_mode="always", provider_id="xai", model="grok-3")
        cfg = {"worker_id": w["id"], "delegator_id": d["id"], "max_rounds": 99,
               "brief": {"goal": "g", "acceptance": "a"}}
        with pytest.raises(ClientError):  # evaluation chats are made from the Lab (Training), not by a room POST
            client.create_room("Evals", [], mode="eval", delegation=cfg)
        made = client.create_room("Jobs", [], mode="delegation", delegation=cfg)
        assert made["mode"] == "delegation" and set(made["member_ids"]) == {w["id"], d["id"]}
        assert made["delegation"]["max_rounds"] == deleg.MAX_ROUNDS
        room = host.store.get_room(client.start_training(w["id"], d["id"], "grade replies")["room_id"])
        assert room["mode"] == "eval" and set(room["member_ids"]) == {w["id"], d["id"]}
        with pytest.raises(ClientError):
            client.update_room(room["id"], mode="delegation")  # an evaluation chat stays one
        with pytest.raises(ClientError):
            client.create_room("Bad", [], mode="delegation", delegation=dict(cfg, delegator_id=w["id"]))
        with pytest.raises(ClientError):
            client.create_room("Bad", [], mode="party", delegation=cfg)
        host.store.append_message({"id": "rep", "room_id": room["id"], "role": "agent", "speaker_id": w["id"],
                                   "text": "x", "kind": "chat"})
        assert client.rate_message(room["id"], "rep", "up")["rating"] == "up"
        plain = client.create_room("Plain", [w["id"]])
        assert "mode" not in plain
    finally:
        host.stop()
