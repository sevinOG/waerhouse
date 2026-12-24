"""Unprompted posts from a registered bridge bot (bridge/posts): signing with the bot's stored key, the CLI, the app's
checks (bot, signature, room, membership) with redacted audit rows, posting as the bot's agent, starting a run like a
user message (superseding an older Collaborative run), no reply from the poster to its own post, and --no-run."""

from __future__ import annotations

import io
import json
import threading
import time

import pytest

from tests.test_host import _write_profile
from tests.test_rooms import _agent
from waerhouse.bridge import bots, posts
from waerhouse.providers.base import Turn
from waerhouse.rooms import Run
from waerhouse.secrets import Secrets

KEY = "sk-post-0123456789abcdef9c1e"


class Recorder:
    def __init__(self, calls, who):
        self.calls, self.who = calls, who

    def chat(self, messages=None, **kw):
        self.calls.append(self.who)
        return Turn(text=f"reply from {self.who} {len(self.calls)}")


def _setup(tmp_path, *, collab=True):
    from waerhouse.host.server import Host

    _write_profile(tmp_path)
    calls = []
    host = Host(tmp_path, provider_factory=lambda profile, key, sess: Recorder(calls, profile.get("kind")))
    store = host.store
    store.upsert_provider({"id": "gb", "name": "Grok Bot", "kind": "bridge", "base_url": "", "reply_timeout_s": 30})
    bots.register("Routine", "https://example.test/hook", KEY, home=tmp_path)
    lead = _agent("lead", "lead dev", provider_id="gb", bridge_bot="routine")
    ink = _agent("ink", "Inkling")
    for row in (lead, ink):
        store.upsert_agent(row)
    store.upsert_room({"id": "lab", "name": "test 2", "member_ids": ["lead", "ink"],
                       "default_reply": "collab" if collab else "first"})
    store.upsert_room({"id": "other", "name": "Other", "member_ids": ["ink"], "default_reply": "collab"})
    return host, calls


def _wait(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _audit(tmp_path):
    path = tmp_path / "logs" / "audit.jsonl"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_write_post_signs_without_the_key_and_refuses_unknown_or_keyless_bots(tmp_path):
    bots.register("Routine", "https://example.test/hook", KEY, home=tmp_path)
    row = posts.write_post("routine", "lab", "  hello room  ", home=tmp_path)
    data = json.loads((posts.posts_dir(tmp_path) / f"{row['id']}.json").read_text(encoding="utf-8"))
    assert data["bot"] == "routine" and data["text"] == "hello room" and data["run"] is True
    assert data["sig"] == posts.sign(data, KEY) and KEY not in json.dumps(data)
    with pytest.raises(ValueError, match="no registered bot"):
        posts.write_post("nobody", "lab", "hi", home=tmp_path)
    bots.register("Keyless", "https://example.test/k", "", home=tmp_path)
    with pytest.raises(ValueError, match="no key"):
        posts.write_post("Keyless", "lab", "hi", home=tmp_path)
    with pytest.raises(ValueError, match="empty"):
        posts.write_post("routine", "lab", "   ", home=tmp_path)


def test_cli_post_queues_a_signed_post(tmp_path, monkeypatch, capsys):
    from waerhouse.bridge.__main__ import main

    host, _calls = _setup(tmp_path)
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    monkeypatch.setattr("sys.stdin", io.StringIO("Status: the bridge can post now."))
    assert main(["post", "--room", "test 2", "--agent", "Routine", "--stdin", "--no-run"]) == 0
    out = capsys.readouterr().out
    assert "queued for room test 2 as Routine (no run)" in out and KEY not in out
    files = posts.pending(tmp_path)
    assert len(files) == 1 and json.loads(files[0].read_text())["run"] is False
    monkeypatch.setattr("sys.stdin", io.StringIO("hi"))
    assert main(["post", "--room", "nope", "--agent", "Routine", "--stdin"]) == 2
    assert "no such room" in capsys.readouterr().err


def test_post_lands_as_the_agent_and_wakes_the_others_not_itself(tmp_path):
    host, calls = _setup(tmp_path)
    posts.write_post("Routine", "test 2", "Inkling, the clip is ready for sound.", home=tmp_path)
    assert host.process_posts() == 1
    rows = host.store.list_messages("lab", limit=20)
    mine = [r for r in rows if r.get("speaker_id") == "lead"]
    assert mine[0]["text"] == "Inkling, the clip is ready for sound." and mine[0]["role"] == "agent"
    assert mine[0].get("unprompted") is True
    assert _wait(lambda: all(r.finished.is_set() for r in host.runs.values()) and calls)
    assert calls[0] == "xai"  # round one: Inkling only; the poster (bridge) was not asked about its own post
    assert "bridge_post" in _audit(tmp_path) and KEY not in _audit(tmp_path)
    status = json.loads(next((posts.posts_dir(tmp_path) / "done").glob("*.status.json")).read_text())
    assert status["status"] == "accepted"
    host.stop()


def test_engine_round_one_skips_the_poster(tmp_path):
    from tests.test_rooms import Script, _engine, _room

    lead, ink, nova = _agent("lead", "Lead"), _agent("ink", "Inkling"), _agent("nova", "Nova")
    store, engine, log = _engine(tmp_path, [Turn(text="ink here"), Turn(text="nova here")])
    seen = []
    script = Script([Turn(text="ink here"), Turn(text="nova here")], log)
    engine._provider = lambda agent: (seen.append(agent.id), script)[1]
    room = _room(store, [lead, ink, nova], max_hops=1, default_reply="collab")
    engine.run(room, Run(id="r", room_id="lab", posted_by="lead", post_text="@Inkling ready"), "")
    assert "lead" not in seen[:2] and set(seen[:2]) == {"ink", "nova"}


def test_no_run_posts_without_waking_anyone(tmp_path):
    host, calls = _setup(tmp_path)
    posts.write_post("Routine", "lab", "Just a note.", run=False, home=tmp_path)
    assert host.process_posts() == 1
    time.sleep(0.2)
    assert not host.runs and not calls
    assert [r["text"] for r in host.store.list_messages("lab", limit=5)] == ["Just a note."]
    host.stop()


def test_a_post_supersedes_an_older_collab_run(tmp_path):
    host, _calls = _setup(tmp_path)
    older = Run(id="older", room_id="lab")
    host.runs[older.id] = older  # still going
    posts.write_post("Routine", "lab", "New direction.", home=tmp_path)
    assert host.process_posts() == 1
    assert older.superseded.is_set() and not older.cancel.is_set()
    assert _wait(lambda: all(r.finished.is_set() for r in host.runs.values() if r.id != "older"))
    host.stop()


@pytest.mark.parametrize("case,why", [
    ("tampered", "bad signature"),
    ("unknown_room", "no such room"),
    ("not_member", "no member of that room is this bot's agent"),
    ("unknown_bot", "unknown bot"),
])
def test_rejected_posts_are_audited_without_text_or_key(tmp_path, case, why):
    host, calls = _setup(tmp_path)
    secret_text = "SECRET-BODY-should-not-be-audited"
    room = {"unknown_room": "no room like this", "not_member": "Other"}.get(case, "lab")
    row = posts.write_post("Routine", room, secret_text, home=tmp_path)
    path = posts.posts_dir(tmp_path) / f"{row['id']}.json"
    data = json.loads(path.read_text())
    if case == "tampered":
        data["text"] = secret_text + " (edited)"
    if case == "unknown_bot":
        data["bot"] = "someone-else"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert host.process_posts() == 0
    assert not [r for r in host.store.list_messages("lab", limit=20) + host.store.list_messages("other", limit=20)
                if secret_text in str(r.get("text"))]
    audit = _audit(tmp_path)
    assert "bridge_post_rejected" in audit and why in audit
    assert secret_text not in audit and KEY not in audit and data["sig"] not in audit
    status = json.loads((posts.posts_dir(tmp_path) / "done" / f"{row['id']}.status.json").read_text())
    assert status["status"] == "rejected: " + why and not host.runs and not calls
    host.stop()


def test_the_running_app_picks_posts_up_by_itself(tmp_path, monkeypatch):
    host, _calls = _setup(tmp_path)
    monkeypatch.setattr(type(host), "POSTS_POLL_S", 0.05)
    host.start()
    try:
        posts.write_post("Routine", "lab", "Picked up by the watcher.", run=False, home=tmp_path)
        assert _wait(lambda: any(r.get("text") == "Picked up by the watcher."
                                 for r in host.store.list_messages("lab", limit=5)))
    finally:
        host.stop()
