"""The Grok Bot bridge provider: request/reply files, webhook ping, timeout, cancel, malformed replies, tool calls
through the normal safety path, the CLI, pruning. Everything local and mocked; no network."""

from __future__ import annotations

import io
import json
import os
import threading
import time

import pytest

from tests.fakes import FakeResponse, FakeSession
from tests.test_rooms import _agent, _room
from waerhouse import bridge
from waerhouse.providers.base import ProviderError, build_provider
from waerhouse.providers.bridge import KEY_HEADER, BridgeCancelled, BridgeProvider, BridgeTimeout
from waerhouse.rooms import RoomEngine, Run
from waerhouse.safety.checker import AllowChecker
from waerhouse.secrets import Secrets
from waerhouse.store import Store

TOOLS = [{"type": "function", "function": {"name": "shell", "parameters": {"type": "object"}}}]


def _responder(home, answers, seen=None, stop=None):
    """A fake Grok Bot: answers each new inbox request in order (a dict, a raw string, or a callable)."""
    answers = list(answers)
    done = set()

    def loop():
        deadline = time.monotonic() + 10
        while answers and time.monotonic() < deadline and not (stop and stop.is_set()):
            for row in bridge.list_requests(home):
                if row["id"] in done or row.get("replied"):
                    continue
                done.add(row["id"])
                req = bridge.load_request(row["id"], home)
                if seen is not None:
                    seen.append(req)
                answer = answers.pop(0)
                if callable(answer):
                    answer(row["id"], req)
                elif isinstance(answer, str):  # raw bytes written by hand: no validation
                    (bridge.bridge_dir(home) / "outbox" / f"{row['id']}.json").write_text(answer, encoding="utf-8")
                else:
                    bridge.write_reply(row["id"], answer, home)
                break
            time.sleep(0.01)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def _provider(home, **kw):
    kw.setdefault("poll_s", 0.01)
    return BridgeProvider(FakeSession(lambda *a: FakeResponse(200, {})), home=home, **kw)


def test_round_trip_writes_the_request_and_returns_the_reply(tmp_path):
    seen = []
    provider = _provider(tmp_path)
    states = []
    provider.bind_run(agent_name="Lead Dev", agent_id="lead", room_id="lab", room_name="Lab", run_id="r1",
                      waiting=states.append)
    _responder(tmp_path, [{"role": "assistant", "content": "Hello from Grok Bot."}], seen)
    turn = provider.chat([{"role": "system", "content": "sys"},
                          {"role": "user", "content": [{"type": "text", "text": "hi"},
                                                       {"type": "image_url", "image_url": {"url": "data:..."}}]}],
                         tools=TOOLS)
    assert turn.text == "Hello from Grok Bot." and not turn.tool_calls
    req = seen[0]
    assert req["agent"] == "Lead Dev" and req["room"] == "Lab" and req["id"] == provider.last_request_id
    assert req["created"] and req["deadline"] and req["tools"] == TOOLS
    assert req["messages"][1] == {"role": "user", "content": "hi\n[1 image omitted]"}  # no image ever on disk
    root = bridge.bridge_dir(tmp_path)
    rid = req["id"]
    assert not (root / "inbox" / f"{rid}.json").exists() and not (root / "outbox" / f"{rid}.json").exists()
    assert (root / "done" / f"{rid}.request.json").exists() and (root / "done" / f"{rid}.reply.json").exists()
    assert json.loads((root / "done" / f"{rid}.status.json").read_text())["status"] == "answered"
    assert states == [True, False]


def test_webhook_gets_only_id_agent_room_and_the_key_header(tmp_path):
    posts = []

    def handler(method, url, body, headers):
        posts.append((url, body, dict(headers or {})))
        return FakeResponse(200, {})

    session = FakeSession(handler)
    provider = BridgeProvider(session, api_key="hook-secret", base_url="https://hook.example/x", home=tmp_path,
                              poll_s=0.01)
    provider.bind_run(agent_name="Lead Dev", room_id="lab", room_name="Lab")
    _responder(tmp_path, [{"content": "ok"}])
    provider.chat([{"role": "user", "content": "hi"}])
    url, body, headers = posts[0]
    assert url == "https://hook.example/x" and set(body) == {"id", "agent", "room"}
    assert body["agent"] == "Lead Dev" and headers[KEY_HEADER] == "hook-secret"
    assert "hook-secret" not in "".join(p.read_text() for p in (bridge.bridge_dir(tmp_path) / "done").iterdir())
    assert "hook-secret" not in repr(provider)


def test_no_webhook_just_writes_the_file(tmp_path):
    session = FakeSession(lambda *a: pytest.fail("no webhook is set: nothing may be posted"))
    provider = BridgeProvider(session, home=tmp_path, poll_s=0.01)
    _responder(tmp_path, [{"content": "ok"}])
    assert provider.chat([{"role": "user", "content": "hi"}]).text == "ok"


def test_timeout_is_a_plain_line_and_the_request_is_filed(tmp_path):
    ticks = iter(range(0, 10_000, 100))
    provider = _provider(tmp_path, reply_timeout_s=300, clock=lambda: next(ticks), sleep=lambda s: None)
    with pytest.raises(BridgeTimeout) as info:
        provider.chat([{"role": "user", "content": "hi"}])
    rid = provider.last_request_id
    assert str(info.value) == f"Grok Bot did not reply within 300 s (bridge request {rid}); nothing was done"
    status = json.loads((bridge.bridge_dir(tmp_path) / "done" / f"{rid}.status.json").read_text())
    assert status["status"] == "timeout"
    from waerhouse.rooms import short_reason

    assert short_reason(info.value) == str(info.value)


def test_stop_cancels_and_writes_the_cancel_marker(tmp_path):
    stop = threading.Event()
    provider = _provider(tmp_path)
    provider.bind_run(cancelled=stop.is_set)
    threading.Timer(0.1, stop.set).start()
    with pytest.raises(BridgeCancelled):
        provider.chat([{"role": "user", "content": "hi"}])
    rid = provider.last_request_id
    done = bridge.bridge_dir(tmp_path) / "done"
    assert json.loads((done / f"{rid}.cancel.json").read_text())["reason"] == "stopped by the user"
    assert not list((bridge.bridge_dir(tmp_path) / "inbox").iterdir())


def test_cancel_from_the_cli_side_ends_the_wait(tmp_path):
    provider = _provider(tmp_path)
    _responder(tmp_path, [lambda rid, req: bridge.write_cancel(rid, tmp_path)])
    with pytest.raises(BridgeCancelled, match="was cancelled"):
        provider.chat([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("raw, why", [
    ("not json", "not JSON"),
    ('{"role": "user", "content": "hi"}', "role must be 'assistant'"),
    ('{"content": ""}', "neither text content nor tool calls"),
    ('{"content": 5}', "content must be a string"),
    ('{"tool_calls": [{"function": {"name": "rm_rf", "arguments": "{}"}}]}', "was not offered"),
    ('{"tool_calls": [{"function": {"name": "shell", "arguments": "{oops"}}]}', "arguments are not valid JSON"),
    ('{"tool_calls": [{"function": {"name": "shell", "arguments": "[1]"}}]}', "must be a JSON object"),
])
def test_malformed_replies_are_refused(tmp_path, raw, why):
    req = {"tools": TOOLS}
    message, problems = bridge.validate_reply(raw, req)
    assert message is None and any(why in p for p in problems)
    provider = _provider(tmp_path)
    _responder(tmp_path, [raw])  # written by hand, past the CLI's check
    with pytest.raises(ProviderError, match="reply was not valid"):
        provider.chat([{"role": "user", "content": "hi"}], tools=TOOLS)
    status = json.loads((bridge.bridge_dir(tmp_path) / "done" / f"{provider.last_request_id}.status.json").read_text())
    assert status["status"].startswith("rejected")


def test_valid_reply_shapes_are_accepted():
    req = {"tools": TOOLS}
    for raw in ({"role": "assistant", "content": "hi"},
                {"message": {"content": None, "tool_calls": [{"function": {"name": "shell",
                                                                           "arguments": {"command": "dir"}}}]}},
                {"choices": [{"message": {"content": "x"}}]}):
        message, problems = bridge.validate_reply(raw, req)
        assert message is not None and not problems


def _bridge_engine(tmp_path, confirm):
    store = Store(tmp_path)
    store.upsert_provider({"id": "gb", "name": "Grok Bot", "kind": "bridge", "base_url": "", "reply_timeout_s": 30})
    events = []

    def factory(profile, key, sess):
        assert profile["kind"] == "bridge"
        return BridgeProvider(sess, api_key=key, base_url=profile.get("base_url", ""), home=tmp_path,
                              reply_timeout_s=profile.get("reply_timeout_s"), poll_s=0.01)

    engine = RoomEngine(store, Secrets(), provider_factory=factory, confirm=confirm, checker=AllowChecker(),
                        session=FakeSession(lambda *a: FakeResponse(200, {})), publish=events.append)
    return store, engine, events


def test_tool_calls_from_the_bridge_go_through_the_always_ask_check(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr("waerhouse.tools.builtin.subprocess.run", lambda *a, **k: (ran.append(a), type(
        "P", (), {"returncode": 0, "stdout": "ok", "stderr": ""})())[1])
    asked = []

    def confirm(command):
        asked.append(command)
        return False  # the user says no

    store, engine, events = _bridge_engine(tmp_path, confirm)
    lead = _agent("lead", "Lead Dev", kind="tools", tool_shell=True, auto_approve_tools=True, provider_id="gb")
    seen = []
    _responder(tmp_path, [
        {"content": None, "tool_calls": [{"id": "c1", "type": "function",
                                          "function": {"name": "shell", "arguments": json.dumps(
                                              {"command": "pip install requests"})}}]},
        {"content": "The install was declined, so nothing changed."},
    ], seen)
    room = _room(store, [lead], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "install requests")
    assert asked and "pip install" in asked[0]  # auto-approve on, still asked: installs are always-ask
    assert not [a for a in ran if "pip" in str(a)]  # declined: never ran
    said = [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent"]
    assert said[-1] == "The install was declined, so nothing changed."
    assert seen[0]["tools"] and any(m.get("role") == "tool" for m in seen[1]["messages"])  # the result went back
    states = [e.get("state") for e in events if e.get("type") == "activity"]
    assert "bridge_wait" in states


def test_bridge_timeout_posts_a_clear_chat_line(tmp_path):
    store, engine, _events = _bridge_engine(tmp_path, lambda _c: False)
    store.upsert_provider({"id": "gb", "name": "Grok Bot", "kind": "bridge", "base_url": "", "reply_timeout_s": 30})
    lead = _agent("lead", "Lead Dev", provider_id="gb")
    room = _room(store, [lead], max_hops=1)
    import waerhouse.providers.bridge as pb

    real = pb.BridgeProvider.__init__

    def fast(self, *a, **k):
        real(self, *a, **k)
        ticks = iter(range(0, 10_000, 10))
        self.clock, self.sleep = (lambda: next(ticks)), (lambda s: None)

    pb.BridgeProvider.__init__ = fast
    try:
        engine.run(room, Run(id="r", room_id="lab"), "hi")
    finally:
        pb.BridgeProvider.__init__ = real
    errors = [r["text"] for r in store.list_messages("lab", limit=50) if r.get("kind") == "error"]
    assert errors and errors[-1].startswith("Couldn't reply: Grok Bot did not reply within 30 s (bridge request ")


def test_build_provider_and_swarm_rules(tmp_path):
    p = build_provider({"kind": "bridge", "base_url": "", "reply_timeout_s": 900}, "", FakeSession(lambda *a: None))
    assert isinstance(p, BridgeProvider) and p.reply_timeout_s == 900 and p.kind == "bridge"
    assert build_provider({"kind": "bridge"}, "", None).reply_timeout_s == 600
    # never a swarm worker (too slow): the worker pool only takes local Ollama agents
    store, engine, _ = _bridge_engine(tmp_path, lambda _c: False)
    store.upsert_agent(_agent("lead", "Lead Dev", provider_id="gb", swarm_worker=True))
    assert engine._swarm_pool() == []


def test_bridge_orchestrator_waits_its_own_reply_timeout(tmp_path, monkeypatch):
    """As an orchestrator, the swarm waits at least the bridge's reply timeout (not the 300 s cloud default)."""
    from waerhouse.swarm import tool as swarm_tool

    captured = {}

    class FakeRun:
        def __init__(self, goal, **kw):
            captured.update(kw)
            self.stop_reason, self.accepted, self.failed, self.rounds, self.outcome, self.stage = "", {}, {}, 1, "", ""

        def run(self):
            return "Swarm finished after 1 round. Accepted 0, failed 0."

        def _open(self):
            return []

    monkeypatch.setattr("waerhouse.swarm.runner.SwarmRun", FakeRun)
    provider = _provider(tmp_path, reply_timeout_s=1200)
    from tests.test_swarm import Sched

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: Sched())
    ctx = {"allow_swarm": True, "provider": provider, "settings": {}, "home": str(tmp_path / "home"),
           "session": None, "ollama_url": "http://pc:11434", "agent_name": "Lead Dev"}
    swarm_tool.tool_process_swarm(ctx, {"goal": "write a parser"})
    assert captured["orchestrator_timeout_s"] == 1200.0 and captured["orchestrator_total_s"] == 1200.0


def test_cli_list_show_reply_cancel(tmp_path, monkeypatch, capsys):
    from waerhouse.bridge.__main__ import main

    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    root = bridge.bridge_dir(tmp_path)
    req = {"id": "abc123", "agent": "Lead Dev", "room": "Lab", "created": "t", "deadline": "d",
           "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
    bridge.write_atomic(root / "inbox" / "abc123.json", req)
    assert main(["list"]) == 0 and '"id": "abc123"' in capsys.readouterr().out
    assert main(["show", "abc123"]) == 0 and json.loads(capsys.readouterr().out) == req
    monkeypatch.setattr("sys.stdin", io.StringIO('{"tool_calls": [{"function": {"name": "nope", "arguments": "{}"}}]}'))
    assert main(["reply", "abc123", "--stdin"]) == 2 and "was not offered" in capsys.readouterr().err
    assert not (root / "outbox" / "abc123.json").exists()  # refused: nothing written
    monkeypatch.setattr("sys.stdin", io.StringIO('{"content": "done"}'))
    assert main(["reply", "abc123", "--stdin"]) == 0
    assert json.loads((root / "outbox" / "abc123.json").read_text())["content"] == "done"
    assert not [p for p in (root / "outbox").iterdir() if p.name.endswith(".tmp")]  # atomic: no temp left
    assert main(["cancel", "abc123"]) == 0 and (root / "cancel" / "abc123").exists()
    assert main(["show", "../etc"]) == 2 and "not a bridge request id" in capsys.readouterr().err


def test_done_files_are_pruned_after_seven_days(tmp_path):
    done = bridge.bridge_dir(tmp_path) / "done"
    old, new = done / "a.request.json", done / "b.request.json"
    old.write_text("{}")
    new.write_text("{}")
    week = time.time() - 8 * 86400
    os.utime(old, (week, week))
    assert bridge.prune(tmp_path) == 1 and not old.exists() and new.exists()


_APP = None


def test_providers_dialog_names_the_bridge_fields():
    from PySide6.QtWidgets import QApplication

    from waerhouse.ui.dialogs import ProvidersDialog

    global _APP
    _APP = QApplication.instance() or QApplication([])

    class Client:
        def __getattr__(self, name):
            def call(*a, **k):
                raise RuntimeError("offline")
            return call

    dialog = ProvidersDialog(Client())
    try:
        dialog.kind.setCurrentText("bridge")
        form = dialog._form
        # no typed webhook URL or key for the bridge: agents pick a registered bot; the note says how to register
        assert dialog.base_url.isHidden() and dialog.key.isHidden() and dialog.key_status.isHidden()
        assert not dialog.bridge_note.isHidden() and "waerhouse.bridge register" in dialog.bridge_note.text()
        assert form.labelForField(dialog.reply_timeout).text() == "Bridge reply timeout (s)"
        assert dialog.reply_timeout.value() == 600 and not dialog.reply_timeout.isHidden()
        dialog.kind.setCurrentText("xai")
        assert form.labelForField(dialog.base_url).text() == "Base URL" and dialog.reply_timeout.isHidden()
        assert not dialog.base_url.isHidden() and not dialog.key.isHidden() and dialog.bridge_note.isHidden()
    finally:
        dialog._touched = False
        dialog.close()
        dialog.deleteLater()
