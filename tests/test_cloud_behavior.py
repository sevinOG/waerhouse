"""Cloud-model behaviour (Gork live test on 23dc3de): announced steps that never ran, a swarm plan that timed out,
a false media note, a passing swarm file lost to a later broken attempt, and 'finished' with a failed task."""

from __future__ import annotations

import json

import pytest

from tests.fakes import FakeResponse, FakeSession
from tests.test_rooms import _agent, _engine, _room
from tests.test_swarm import GOOD_PY, Orchestrator, Workers, _swarm
from waerhouse.providers.base import ProviderError, ToolCall, Turn
from waerhouse.rooms import ACTION_NUDGE, FAKE_RETRY_NOTE, Run, announces_action
from waerhouse.swarm.workers import WorkerResult


def _search(q="waerhouse"):
    return ToolCall(id="s1", name="web_search", arguments={"query": q})


def _said(store):
    return [r["text"] for r in store.list_messages("lab", limit=50) if r["role"] == "agent"]


def _nudges(log):
    return [c for c in log if (c.get("messages") or [{}])[-1].get("content") == ACTION_NUDGE]


# --- 1. dead-end promises ------------------------------------------------------------------------------------------

def test_announce_detector_counts_steps_not_offers_or_later_plans():
    assert announces_action("The swarm finished. I'll check what it actually left, and I won't complete anything.")
    assert announces_action("Let me run the tests now.")
    assert announces_action("I'm going to rerun the swarm with smaller tasks.")
    assert not announces_action("Want me to check the logs?")
    assert not announces_action("If you want, I'll run it again.")
    assert not announces_action("Next test I'll use smaller tasks.")
    assert not announces_action("Done. The file is written and the tests pass.")


@pytest.mark.parametrize("mode", ["first", "all", "collab"])
def test_announced_step_without_a_tool_call_gets_one_nudge_and_then_acts(tmp_path, mode):
    ada = _agent("ada", "Ada", tool_search=True, toolsets_v=1)
    store, engine, log = _engine(tmp_path, [
        Turn(text="I'll check what the search says."),          # announced, no call: the old run ended here
        Turn(text="", tool_calls=[_search()]),                   # nudged: it acts
        Turn(text="Found it: nothing new."),
    ])
    room = _room(store, [ada], max_hops=1, default_reply=mode)
    engine.run(room, Run(id="r", room_id="lab"), "check it")
    assert len(_nudges(log)) == 1
    assert log[1].get("tools")  # the nudge keeps the tools offered
    assert _said(store)[-1] == "Found it: nothing new."
    assert "I'll check" not in " ".join(_said(store))


def test_announce_after_a_tool_round_is_nudged_once(tmp_path):
    ada = _agent("ada", "Ada", tool_search=True, toolsets_v=1)
    store, engine, log = _engine(tmp_path, [
        Turn(text="", tool_calls=[_search("one")]),
        Turn(text="The search finished. I'll check what it actually left."),   # the live dead end
        Turn(text="", tool_calls=[_search("two")]),
        Turn(text="Checked: two results, both old."),
    ])
    room = _room(store, [ada], max_hops=1, default_reply="first")
    engine.run(room, Run(id="r", room_id="lab"), "search")
    assert len(_nudges(log)) == 1
    assert _said(store)[-1] == "Checked: two results, both old."


def test_nudge_happens_only_once_and_an_honest_answer_ends_the_turn(tmp_path):
    ada = _agent("ada", "Ada", tool_search=True, toolsets_v=1)
    store, engine, log = _engine(tmp_path, [
        Turn(text="Let me search for that."),
        Turn(text="Let me search for that, really."),   # still no call: no second nudge
    ])
    room = _room(store, [ada], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "find it")
    assert len(_nudges(log)) == 1 and len(log) == 2


def test_offers_and_agents_without_tools_are_not_nudged(tmp_path):
    ada = _agent("ada", "Ada", tool_search=True, toolsets_v=1)
    store, engine, log = _engine(tmp_path, [Turn(text="Want me to search for it? Let me know.")])
    engine.run(_room(store, [ada], max_hops=1), Run(id="r", room_id="lab"), "hi")
    assert not _nudges(log) and len(log) == 1
    plain = _agent("bo", "Bo")
    store2, engine2, log2 = _engine(tmp_path / "b", [Turn(text="I'll check that.")])
    engine2.run(_room(store2, [plain], max_hops=1), Run(id="r", room_id="lab"), "hi")
    assert not _nudges(log2) and len(log2) == 1


def test_system_prompt_says_act_instead_of_announcing_for_agents_with_tools(tmp_path):
    ada = _agent("ada", "Ada", tool_search=True, toolsets_v=1)
    store, engine, log = _engine(tmp_path, [Turn(text="ok")])
    engine.run(_room(store, [ada], max_hops=1), Run(id="r", room_id="lab"), "hi")
    assert "instead of announcing it" in log[0]["messages"][0]["content"]
    plain = _agent("bo", "Bo")
    store2, engine2, log2 = _engine(tmp_path / "b", [Turn(text="ok")])
    engine2.run(_room(store2, [plain], max_hops=1), Run(id="r", room_id="lab"), "hi")
    assert "instead of announcing it" not in log2[0]["messages"][0]["content"]


# --- 3. the false media note -------------------------------------------------------------------------------------

def test_no_media_note_after_a_run_that_never_offered_or_called_media(tmp_path):
    ada = _agent("ada", "Ada", tool_search=True, toolsets_v=1)
    store, engine, _log = _engine(tmp_path, [
        Turn(text="", tool_calls=[_search()]),
        Turn(text="The swarm died before any worker started. Want me to try again and make it smaller?"),
    ])
    engine.run(_room(store, [ada], max_hops=1), Run(id="r", room_id="lab"), "go")
    said = _said(store)
    assert said and FAKE_RETRY_NOTE not in said[-1] and "swarm died" in said[-1]


# --- 2. the swarm plan timeout: streamed answers ------------------------------------------------------------------

class _Stream:
    def __init__(self, lines, status=200, fail=None):
        self.lines, self.status_code, self.fail, self.text, self.closed = lines, status, fail, "boom", False

    def iter_lines(self, decode_unicode=True):
        for line in self.lines:
            yield line
        if self.fail is not None:
            raise self.fail

    def close(self):
        self.closed = True


class _StreamSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def post(self, url, json=None, headers=None, timeout=None, stream=False, **kw):
        self.calls.append({"url": url, "json": json, "timeout": timeout, "stream": stream})
        return self.response


def _chunk(**delta):
    return "data: " + json.dumps({"choices": [{"delta": delta}]})


def test_xai_stream_joins_chunks_and_times_out_per_chunk():
    from waerhouse.providers.xai import XaiProvider

    resp = _Stream([": keep-alive", "", _chunk(reasoning_content="thinking"), _chunk(content='{"tasks"'),
                    _chunk(content=": []}"), "data: [DONE]"])
    session = _StreamSession(resp)
    turn = XaiProvider(session, api_key="k").chat([{"role": "user", "content": "plan"}], timeout=300, stream=True,
                                                  total_timeout=900, max_tokens=3000)
    assert turn.text == '{"tasks": []}' and resp.closed
    call = session.calls[0]
    assert call["stream"] is True and call["json"]["stream"] is True and call["timeout"] == (10, 300.0)
    assert call["json"]["max_tokens"] == 3000


def test_xai_stream_names_silence_and_total_limits_and_http_errors():
    import requests

    from waerhouse.providers.xai import StreamTimeout, XaiProvider

    silent = _Stream([_chunk(content="{")], fail=requests.ConnectionError("Read timed out."))
    with pytest.raises(StreamTimeout, match="no output for 300 s"):
        XaiProvider(_StreamSession(silent), api_key="k").chat([], timeout=300, stream=True)
    endless = _Stream([_chunk(content="x")] * 3)
    with pytest.raises(StreamTimeout, match="longer than 0 s in total"):
        XaiProvider(_StreamSession(endless), api_key="k").chat([], timeout=300, stream=True, total_timeout=0)
    with pytest.raises(ProviderError, match="HTTP 500"):
        XaiProvider(_StreamSession(_Stream([], status=500)), api_key="k").chat([], timeout=300, stream=True)


def test_stream_timeout_reads_plainly_in_the_swarm_report():
    from waerhouse.providers.xai import StreamTimeout

    def silent(_messages):
        raise StreamTimeout("no output for 300 s")

    run = _swarm(Orchestrator([silent]), agent_name="Gork", orchestrator_timeout_s=300, orchestrator_total_s=900)
    text = run.run()
    assert "Gork did not answer in time (no output for 300 s)" in text and run.outcome == "orchestrator_timeout"


def test_plan_is_capped_trimmed_and_says_its_limits():
    from waerhouse.swarm.runner import PLAN_GOAL_CHARS, PLAN_MAX_TOKENS

    seen = {}

    def orch(messages, max_tokens=4096):
        seen.setdefault("max_tokens", max_tokens)
        seen.setdefault("goal", messages[-1]["content"])
        return json.dumps({"tasks": []})

    lines = []
    run = SwarmRunFactory(orch, "x" * 9000, lines, orchestrator_timeout_s=300, orchestrator_total_s=900)
    run.run()
    assert seen["max_tokens"] == PLAN_MAX_TOKENS
    assert len(seen["goal"]) < PLAN_GOAL_CHARS + 300 and "goal cut at 2000 of 9000 characters" in seen["goal"]
    assert run.goal == "x" * 9000  # only the planner's copy is cut
    assert lines[0].startswith("Swarm: Gork is planning (stops after 300 s with no output, 900 s at most)")


def SwarmRunFactory(orch, goal, lines, **kw):
    from tests.test_swarm import ROOMY, Sched
    from waerhouse.swarm.runner import SwarmRun

    return SwarmRun(goal, orchestrator=orch, workers=Workers(), probes=ROOMY, scheduler=Sched(), agent_name="Gork",
                    progress=lines.append, **kw)


def test_process_swarm_streams_the_orchestrator_with_both_limits(tmp_path, monkeypatch):
    """The tool passes stream=True, the silence limit and the total cap to a provider that takes them."""
    import tests.test_rooms as tr
    from tests.test_swarm import GB, Sched

    class StreamScript(tr.Script):
        def chat(self, messages=None, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model="",
                 timeout=None, stream=False, total_timeout=None):
            return super().chat(messages, tools=tools, max_tokens=max_tokens, timeout=timeout, stream=stream,
                                total_timeout=total_timeout)

    class FakeSched(Sched):
        def _free_vram(self):
            return 20 * GB

        def _foot(self, key):
            return 2 * GB

        def _is_loaded(self, key):
            return False

    from tests.test_swarm import _stub_llama

    monkeypatch.setattr(tr, "Script", StreamScript)
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: FakeSched())
    monkeypatch.setattr("waerhouse.swarm.capacity.free_ram_bytes", lambda: 64 * GB)
    _stub_llama(monkeypatch, [json.dumps({"summary": "one"})])

    def refuse_ollama(method, url, body, headers):
        assert "11434" not in str(url) and "/api/chat" not in str(url) and "/api/tags" not in str(url), url
        return FakeResponse(200, {})

    from waerhouse.safety.audit import set_home

    orc = _agent("orc", "Orc", tool_swarm=True, toolsets_v=1)
    store, engine, log = tr._engine(tmp_path, [
        Turn(text="", tool_calls=[ToolCall("1", "process_swarm", {"goal": "summarize a note"})]),
        Turn(text=json.dumps({"tasks": [{"id": "a", "kind": "summarize", "instructions": "a", "inputs": "t"}]})),
        Turn(text=json.dumps({"accept": ["a"], "done": True})),
        Turn(text="All done."),
    ], session=FakeSession(refuse_ollama))
    set_home(store.home)
    engine.run(_room(store, [orc], max_hops=1), Run(id="sw", room_id="lab"), "use the swarm")
    plan_call, review_call = log[1], log[2]
    assert plan_call["stream"] is True and plan_call["timeout"] == 300.0 and plan_call["total_timeout"] == 900.0
    assert plan_call["max_tokens"] == 3000 and review_call["max_tokens"] == 4096
    assert "All done." in _said(store) and FAKE_RETRY_NOTE not in " ".join(_said(store))


# --- A. a passing file is never lost to a later broken attempt ----------------------------------------------------

BAD = "def f(:\n    pass\n"


def _game_run(tmp_path, attempts, reviews):
    answers = iter(attempts)

    def answer(task, i):
        content = next(answers)
        if content is None:
            return WorkerResult(task_id=task["id"], worker=1, status="invalid", attempts=2,
                                error="minesweeper.py is not valid Python (line 50: unexpected character after line "
                                      "continuation character)")
        return {"path": "minesweeper.py", "content": content, "summary": "game"}

    plan = {"tasks": [{"id": "game", "kind": "write_file", "instructions": "game", "files": ["minesweeper.py"]}]}
    orch = Orchestrator([plan, *reviews])
    run = _swarm(orch, Workers(answer), out_dir=tmp_path / "out", agent_name="Gork")
    return run, orch


def test_the_0ce13439_case_passing_round_kept_and_accepted_after_a_broken_redo(tmp_path):
    run, orch = _game_run(tmp_path, [GOOD_PY, None], [
        {"accept": [], "redo": [{"id": "game", "instructions": "add flags", "reason": "no flag command"}],
         "done": False},
        {"accept": ["game"], "done": True},   # sees the round-1 passing version, not the broken one
    ])
    text = run.run()
    out = tmp_path / "out"
    assert (out / "minesweeper.py").read_text() == GOOD_PY
    assert "game" in run.accepted and run.outcome == ""
    second_review = orch.seen[2][-1]["content"]
    assert "status: ok" in second_review and "earlier passing version from round 1" in second_review
    status = json.loads((out / "swarm_status.json").read_text())
    first, second = status["attempts"]
    assert first["status"] == "ok" and first["accepted"] is False and first["review"] == "no flag command"
    assert second["status"] == "invalid" and second["kept_earlier_round"] == 1 and second["earlier_accepted"] is True
    assert "Swarm finished after 2 rounds. Accepted 1, failed 0." in text


def test_a_passing_version_the_review_never_accepts_is_kept_apart_with_its_reason(tmp_path):
    run, _orch = _game_run(tmp_path, [GOOD_PY, None], [
        {"accept": [], "redo": [{"id": "game", "instructions": "more features"}], "done": False},
        {"accept": [], "done": True},
    ])
    text = run.run()
    out = tmp_path / "out"
    assert not (out / "minesweeper.py").exists()  # not delivered: never accepted
    assert (out / "not_accepted" / "minesweeper.py").read_text() == GOOD_PY  # the broken attempt never replaced it
    assert run.outcome == "failed"
    assert "not_accepted/minesweeper.py (passed its check in round 1; review: more features)" in text
    status = json.loads((out / "swarm_status.json").read_text())
    assert status["outcome"] == "failed" and "game (" in status["stop_reason"]
    assert status["tasks"][0]["best_round"] == 1 and status["tasks"][0]["review"]


def test_a_rejected_passing_result_without_a_reason_is_recorded_as_such(tmp_path):
    run, _orch = _game_run(tmp_path, [GOOD_PY], [{"accept": [], "done": True}])
    run.run()
    status = json.loads((tmp_path / "out" / "swarm_status.json").read_text())
    assert status["attempts"][0]["review"] == "the review neither accepted it nor said why"
    assert status["outcome"] == "failed" and status["stop_reason"].startswith("not finished: 1 task failed - game "
                                                                              "(not accepted: the review neither")


# --- A. file replies as raw text, and the escaping repair ---------------------------------------------------------

def test_file_tasks_ask_for_raw_text_blocks_and_parse_them():
    from tests.test_swarm import FILE_TASK, _worker_seq
    from waerhouse.swarm.workers import SwarmWorkers

    reply = ("=== FILE: minesweeper.py ===\n" + GOOD_PY + "=== END FILE ===\nSUMMARY: the menu")
    provider = _worker_seq([(reply, "stop")])
    res = SwarmWorkers(provider, "qwen2.5:3b").run_task(dict(FILE_TASK), 1)
    assert res.status == "ok" and res.value["content"] == GOOD_PY and res.value["summary"] == "the menu"
    messages, kw = provider.calls[0]
    assert kw.get("tools") is None  # no JSON schema wrapper: code is not squeezed into a JSON string
    assert "=== FILE: path/of/the/file ===" in messages[1]["content"]


def test_a_double_escaped_json_file_is_repaired_only_when_certain():
    from waerhouse.swarm.deliverables import parse_file_reply, repair_escaping

    doubled = 'x = 1\nprint(\\"hi\\")\n'  # `\"` written out: 'unexpected character after line continuation'
    value, problems = parse_file_reply("write_file", json.dumps({"path": "a.py", "content": doubled, "summary": "s"}))
    assert not problems and value["content"] == 'x = 1\nprint("hi")\n'
    assert repair_escaping("a.py", GOOD_PY) == GOOD_PY  # valid code is never touched
    assert repair_escaping("a.md", doubled) == doubled
    assert repair_escaping("a.py", BAD) == BAD  # still broken after unescaping: left as it was


def test_readme_with_its_own_code_fences_survives_the_block_format():
    from waerhouse.swarm.deliverables import parse_file_reply

    text = "=== FILE: README.md ===\n# Game\n```\npython minesweeper.py\n```\n=== END FILE ===\nSUMMARY: readme"
    value, _ = parse_file_reply("write_file", text)
    assert value["content"] == "# Game\n```\npython minesweeper.py\n```\n"
