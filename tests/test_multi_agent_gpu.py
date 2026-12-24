"""Several local-model agents in one chat: the GPU budget and batching, the wait text, cancel by run, and the silent
`done`. Mocked Ollama and mocked providers only; nothing touches a GPU."""

from __future__ import annotations

import threading
import time

import pytest

from waerhouse.gpu_budget import GB, VramBudget, guess_bytes
from waerhouse.gpu_scheduler import SchedulerTimeout, get_scheduler, run_scope, wait_text
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import Run, Trigger, allowed_tool_names, chat_system, routing_hint

from tests.test_rooms import _agent, _engine, _names, _room

SIZES = {"small": 3 * GB, "mid": 6 * GB, "q27": int(14.5 * GB), "big30": 16 * GB, "other30": 16 * GB}


class Card:
    """A mocked Ollama + card: what is loaded, in what order things were unloaded and run."""

    def __init__(self, sched):
        self.loaded: list[str] = []
        self.log: list[tuple] = []
        sched.ps_models = lambda: list(self.loaded)
        sched.size_lookup = lambda name: SIZES.get(name)
        sched.on_unload = self._unload
        sched.on_verify = lambda key: key.split(":", 1)[1] not in self.loaded
        sched.vram_free = None
        self.sched = sched

    def _unload(self, key):
        name = key.split(":", 1)[1]
        self.log.append(("unload", name))
        if name in self.loaded:
            self.loaded.remove(name)

    def job(self, name):
        def fn():
            if name not in self.loaded:
                self.loaded.append(name)
            self.log.append(("run", name))
        return fn

    def run(self, name, **kw):
        return self.sched.run("ollama:" + name, self.job(name), step=kw.pop("step", "chat"), **kw)


@pytest.fixture
def card():
    sched = get_scheduler()
    sched.vacate_wait = 0.0
    return Card(sched)


def test_budget_arithmetic():
    b = VramBudget(24, 4)
    assert b.usable == 20 * GB
    assert b.fits([int(6 * GB)], int(10 * GB))
    assert not b.fits([int(12 * GB)], int(10 * GB))
    assert not b.fits([None], int(1 * GB))  # an unknown size never counts as fitting
    assert b.plan([("a", 8 * GB), ("b", 8 * GB)], 6 * GB) == ["b"]  # most recent first: a stays, b goes
    assert b.plan([("a", 8 * GB)], 21 * GB) is None
    assert guess_bytes("something:27b") > 10 * GB and guess_bytes("plain") is None


def test_models_that_fit_stay_loaded_together(card):
    card.run("small")
    card.run("mid")
    card.run("small")
    assert card.loaded == ["small", "mid"]
    assert [e for e in card.log if e[0] == "unload"] == []


def test_models_that_do_not_fit_swap_and_unload_before_the_load(card):
    card.run("q27")
    card.run("big30")  # 14.5 + 16 (with caches) does not fit in 20 GB
    assert card.log == [("run", "q27"), ("unload", "q27"), ("run", "big30")]
    assert card.loaded == ["big30"]
    card.run("small")  # 16*1.12 + 3*1.12 = 21.3 > 20: swap again
    assert ("unload", "big30") in card.log


def test_least_recently_used_goes_first_and_only_as_far_as_needed(card):
    card.run("mid")
    card.run("small")
    card.run("q27")  # needs 16.2: both others (7.4 + 3.4) cannot stay, but small + q27 fits? 16.2+3.4=19.6 <= 20
    assert card.loaded == ["small", "q27"]
    assert ("unload", "mid") in card.log and ("unload", "small") not in card.log


def test_unknown_model_size_means_swap(card):
    card.run("small")
    card.run("mystery")
    assert ("unload", "small") in card.log


def test_media_never_starts_while_a_chat_model_is_loaded(card):
    card.run("small")
    card.run("mid")
    assert card.loaded == ["small", "mid"]
    seen = {}
    card.sched.run("diffusers:video:wan", lambda: seen.update(loaded=list(card.loaded)), step="generate", label="video")
    assert seen["loaded"] == []  # both chat models were unloaded and checked gone before the job ran
    assert {e for e in card.log if e[0] == "unload"} == {("unload", "small"), ("unload", "mid")}


def test_needs_swap_reflects_the_budget(card):
    card.run("small")
    assert not card.sched.needs_swap("ollama:small")
    assert not card.sched.needs_swap("ollama:mid")
    assert card.sched.needs_swap("ollama:big30")  # 3.4 + 17.9 = 21.3 > 20: must swap
    assert card.sched.needs_swap("diffusers:video:wan")


def _hold(sched, key="ollama:a", agent="Ada"):
    started, release = threading.Event(), threading.Event()

    def fn():
        started.set()
        assert release.wait(5)

    t = threading.Thread(target=lambda: sched.run(key, fn, step="chat", agent=agent))
    t.start()
    assert started.wait(3)
    return t, release


def _submit(sched, order, name, key, agent="X"):
    t = threading.Thread(target=lambda: sched.run(key, lambda: order.append(name), step="chat", agent=agent))
    t.start()
    return t


def _queue_up(sched, order, specs):
    """Enqueue the jobs one at a time, in this order (each is waiting before the next is submitted)."""
    threads = []
    for i, (name, key) in enumerate(specs, 1):
        threads.append(_submit(sched, order, name, key))
        _until(lambda: len(sched.snapshot()["waiting"]) >= i)
    return threads


def _until(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    raise AssertionError("timeout")


def test_consecutive_turns_of_the_loaded_model_are_batched_without_starving_anyone(card):
    sched = card.sched
    sched.max_bypass = 2
    sched.batch_wait = 60
    holder, release = _hold(sched, "ollama:big30", "Ada")  # q-model 'big30' is running (and loaded)
    order = []
    threads = _queue_up(sched, order, [("other", "ollama:other30"), ("big-1", "ollama:big30"),
                                       ("big-2", "ollama:big30"), ("big-3", "ollama:big30")])
    release.set()
    for t in [holder] + threads:
        t.join(5)
    # the oldest job (another model) waits for two batched turns, then goes: bounded bypass
    assert order == ["big-1", "big-2", "other", "big-3"]


def test_batch_wait_zero_is_plain_fifo(card):
    sched = card.sched
    sched.batch_wait = 0.0
    holder, release = _hold(sched, "ollama:big30")
    order = []
    threads = _queue_up(sched, order, [("other", "ollama:other30"), ("big", "ollama:big30")])
    release.set()
    for t in [holder] + threads:
        t.join(5)
    assert order == ["other", "big"]


def test_waiting_jobs_say_what_they_wait_for(card):
    sched = card.sched
    holder, release = _hold(sched, "ollama:big30", "Ada")
    t = _submit(sched, [], "w", "ollama:other30", agent="Bram")
    _until(lambda: sched.snapshot()["waiting"])
    row = sched.snapshot()["waiting"][0]
    assert row["wait_text"] == "Waiting for GPU: Ada is replying"
    assert row["swap"] is True
    release.set()
    holder.join(5)
    t.join(5)


def test_wait_text_for_media_and_unnamed_jobs():
    class J:
        agent, step, label = "Bram", "generate", "video"

    assert wait_text(J) == "Waiting for GPU: Bram is generating video"

    class K:
        agent, step, label = "", "check", ""

    assert wait_text(K) == "Waiting for GPU: checking a safety step"


def test_stop_cancels_a_runs_queued_jobs_only(card):
    sched = card.sched
    holder, release = _hold(sched, "ollama:big30", "Ada")
    result = {}

    def queued(run_id, key):
        def go():
            with run_scope(run_id):
                try:
                    sched.run(key, lambda: result.setdefault(run_id, "ran"), step="chat", agent="Bram")
                except SchedulerTimeout as exc:
                    result[run_id] = str(exc)
        t = threading.Thread(target=go)
        t.start()
        return t

    t1, t2 = queued("run-1", "ollama:other30"), queued("run-2", "ollama:big30")
    _until(lambda: len(sched.snapshot()["waiting"]) == 2)
    assert sched.cancel_run("run-1") == 1
    t1.join(3)
    assert result["run-1"] == "cancelled"
    release.set()
    holder.join(5)
    t2.join(5)
    assert result["run-2"] == "ran"


def test_waiting_behind_a_long_media_job_is_not_a_queue_timeout(card):
    sched = card.sched
    sched.queue_timeout = 0.3
    started, release = threading.Event(), threading.Event()

    def media():
        started.set()
        assert release.wait(5)

    m = threading.Thread(target=lambda: sched.run("diffusers:video:wan", media, step="generate", agent="Bram"))
    m.start()
    assert started.wait(3)
    out = {}
    t = threading.Thread(target=lambda: out.update(v=_try(lambda: sched.run("ollama:small", lambda: "ok", step="chat"))))
    t.start()
    time.sleep(1.0)  # well past queue_timeout
    assert t.is_alive()
    release.set()
    m.join(5)
    t.join(5)
    assert out["v"] == "ok"


def _try(fn):
    try:
        return fn()
    except SchedulerTimeout as exc:
        return str(exc)


def test_a_waiting_turn_still_times_out_behind_chat_jobs(card):
    sched = card.sched
    sched.queue_timeout = 0.3
    holder, release = _hold(sched, "ollama:big30", "Ada")
    out = {}
    t = threading.Thread(target=lambda: out.update(v=_try(lambda: sched.run("ollama:other30", lambda: "x", step="chat"))))
    t.start()
    t.join(3)
    assert out["v"] == "queue-timeout"
    release.set()
    holder.join(5)


# ---- the silent done, routing hints and the bot-to-bot guard --------------------------------------------------


def _ids(store):
    return [(r["speaker_name"], r["kind"], r["text"]) for r in store.list_messages("lab", limit=50) if r["role"] in ("agent", "system")]


def _worker_log(monkeypatch):
    seen = []
    from waerhouse import worker_log

    monkeypatch.setattr(worker_log, "log", lambda event, text="", **kw: seen.append((event, text, kw)))
    return seen


def test_routing_hint_wording():
    t = Trigger(not_for_me=True, addressed_names=["Ada"])
    assert "addressed to Ada" in routing_hint("Bram", t) and "call done" in routing_hint("Bram", t)
    assert "includes you" in routing_hint("Ada", Trigger(addressed_names=["Ada"]))
    assert "another agent (Ada)" in routing_hint("Bram", Trigger(from_bot=True), "Ada")
    assert routing_hint("Bram", Trigger()) == ""
    assert routing_hint("Solo", Trigger(sole=True, from_bot=True)) == ""


def test_group_prompt_mentions_staying_silent_and_done_is_offered_only_in_groups():
    assert "call the done tool" in chat_system("Ada", "", ["Bram"])
    assert "done tool" not in chat_system("Ada", "", [])
    ada = type("A", (), dict(tool_search=False, tool_fetch=False, tool_files=False, tool_shell=False, tool_media=False))()
    assert allowed_tool_names(ada, silent=True) == ["done"] and allowed_tool_names(ada) == []


def test_done_posts_nothing_logs_a_deliberate_skip_and_frees_the_queue_slot(tmp_path, monkeypatch):
    seen = _worker_log(monkeypatch)
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always", tool_media=True)
    store, engine, log = _engine(tmp_path, [Turn(text="hello from ada"), Turn(tool_calls=[ToolCall(id="1", name="done", arguments={})])])
    room = _room(store, [ada, bram], max_hops=2)
    engine.run(room, Run(id="r", room_id="lab"), "@Ada hello")
    kinds = _ids(store)
    assert kinds == [("Ada", "chat", "hello from ada")]  # no Bram line, no error line, no placeholder
    assert any(e[0] == "deliberate-skip" and e[1] == "chose done" and e[2]["agent"] == "Bram" for e in seen)
    assert get_scheduler().snapshot()["running"] is None and not get_scheduler()._chains  # the chain (queue slot) is closed


def test_empty_reply_to_a_bot_message_is_silent_but_to_a_user_message_is_an_error(tmp_path, monkeypatch):
    seen = _worker_log(monkeypatch)
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always")
    # hop 0: Ada answers the user, hop 1: Bram answers Ada with nothing -> silent
    store, engine, _log = _engine(tmp_path / "bot", [Turn(text="hi"), Turn(text="")])
    engine.run(_room(store, [ada, bram], max_hops=2), Run(id="r", room_id="lab"), "@Ada hello")
    assert _ids(store) == [("Ada", "chat", "hi")]
    assert any(e[0] == "deliberate-skip" for e in seen)
    # the user addressed Bram and Bram says nothing -> the existing error stays
    store, engine, _log = _engine(tmp_path / "user", [Turn(text=""), Turn(text="")])  # the nudge gets nothing either
    engine.run(_room(store, [ada, bram], max_hops=1), Run(id="r", room_id="lab"), "@Bram hello")
    assert _ids(store) == [("Bram", "error", "Couldn't reply: the model sent an empty reply")]


def test_an_empty_reply_to_the_user_is_asked_again_once_and_the_answer_is_posted(tmp_path, monkeypatch):
    seen = _worker_log(monkeypatch)
    ada = _agent("ada", "Ada", reply="always")
    store, engine, log = _engine(tmp_path, [Turn(text=""), Turn(text="Here is my answer.")])
    engine.run(_room(store, [ada], max_hops=1), Run(id="r", room_id="lab"), "hello")
    assert _ids(store) == [("Ada", "chat", "Here is my answer.")]
    assert any(e[0] == "deliberate-skip" and "asked again" in e[1] for e in seen)


def test_the_only_agent_returning_nothing_still_shows_the_error(tmp_path):
    ada = _agent("ada", "Ada", reply="always")
    store, engine, _log = _engine(tmp_path, [Turn(text=""), Turn(text="")])
    engine.run(_room(store, [ada], max_hops=1), Run(id="r", room_id="lab"), "hello")
    assert _ids(store) == [("Ada", "error", "Couldn't reply: the model sent an empty reply")]


def test_agents_who_were_not_addressed_get_the_hint_and_stay_silent_with_nothing_posted(tmp_path, monkeypatch):
    seen = _worker_log(monkeypatch)
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always")
    # the user replies to Ada; Ada answers; Bram (always-on, not addressed) gets a hop-1 turn and says nothing
    store, engine, log = _engine(tmp_path, [Turn(text="answer"), Turn(text="")])
    engine.run(_room(store, [ada, bram], max_hops=2), Run(id="r", room_id="lab"), "what now?", reply_to="ada")
    assert _ids(store) == [("Ada", "chat", "answer")]
    bram_turn = log[1]["messages"]
    assert "not addressed to you (Bram)" in "\n".join(str(m.get("content")) for m in bram_turn) or "from another agent" in "\n".join(str(m.get("content")) for m in bram_turn)
    assert "done" in [t["function"]["name"] for t in (log[1]["tools"] or [])]


def test_an_unaddressed_local_agent_whose_turn_would_swap_is_skipped_without_a_turn(tmp_path, monkeypatch):
    seen = _worker_log(monkeypatch)
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always", provider_id="ollama", model="big30")
    store, engine, log = _engine(tmp_path, [Turn(text="answer"), Turn(text="should not be asked")])
    store.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://localhost:11434"})
    sched = get_scheduler()
    sched.size_lookup = lambda name: SIZES.get(name)
    sched._loaded["ollama:other30"] = time.time()  # another local model is on the card and Bram's would not fit with it
    sched._resident = "ollama:other30"
    engine.run(_room(store, [ada, bram], max_hops=2), Run(id="r", room_id="lab"), "@Ada hi")
    assert _ids(store) == [("Ada", "chat", "answer")] and len(log) == 1  # Bram's model was never asked
    assert any(e[0] == "deliberate-skip" and "swap" in e[1] and e[2]["agent"] == "Bram" for e in seen)


def test_an_unaddressed_agent_whose_model_is_resident_still_gets_the_turn(tmp_path):
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always", provider_id="ollama", model="small")
    store, engine, log = _engine(tmp_path, [Turn(text="answer"), Turn(text="chiming in")])
    store.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://localhost:11434"})
    sched = get_scheduler()
    sched.size_lookup = lambda name: SIZES.get(name)
    sched._loaded["ollama:small"] = time.time()
    sched._resident = "ollama:small"
    engine.run(_room(store, [ada, bram], max_hops=2), Run(id="r", room_id="lab"), "@Ada hi")
    assert [row[0] for row in _ids(store)] == ["Ada", "Bram"]


def test_a_bot_to_bot_chain_is_capped(tmp_path, monkeypatch):
    seen = _worker_log(monkeypatch)
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always")
    turns = [Turn(text=f"line {i}") for i in range(20)]
    store, engine, log = _engine(tmp_path, turns)
    store.save_settings({"max_bot_chain": 3})
    room = _room(store, [ada, bram], max_hops=10)
    engine.run(room, Run(id="r", room_id="lab"), "go")
    assert _names(store) == ["Ada", "Bram", "Ada"]  # the cap of 3 agent messages stops the chain
    assert any(e[0] == "deliberate-skip" and "cap" in e[1] for e in seen)



def test_a_cloud_turn_does_not_wait_for_a_busy_gpu_or_ask_the_local_agent_it_mentioned(tmp_path, monkeypatch, card):
    """The user's @Gork question must finish while a local image job is running.

    Gork (xAI) often names the media agent in its reply; that used to start a hop-1 Qwen
    turn that queued behind the GPU job, so the cloud run appeared to wait for the card.
    """
    from waerhouse.rooms import RoomEngine
    from waerhouse.safety.checker import AllowChecker
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store
    from tests.fakes import FakeResponse, FakeSession
    from tests.test_rooms import Script

    seen = _worker_log(monkeypatch)
    gork = _agent("gork", "Gork", reply="auto")
    qwen = _agent("qwen", "Qwen", reply="auto", provider_id="ollama", model="big30", tool_media=True)
    gork_script = Script(
        [Turn(text="Hey — I'm here. I can't make images though; that's @Qwen.")],
        [],
    )

    class QwenProv:
        def chat(self, *args, **kwargs):
            raise AssertionError("Qwen was asked while the GPU was busy")

    store = Store(tmp_path)
    store.upsert_provider({"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1"})
    store.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://localhost:11434"})

    def factory(profile, key, sess):
        if (profile or {}).get("kind") == "ollama":
            return QwenProv()
        return gork_script

    engine = RoomEngine(
        store, Secrets(), provider_factory=factory, confirm=lambda _c: False,
        checker=AllowChecker(), session=FakeSession(lambda *a: FakeResponse(200, {})),
        publish=lambda event: None,
    )
    room = _room(store, [qwen, gork], max_hops=2, default_reply="qwen")
    holder, release = _hold(card.sched, "diffusers:image:chroma", "Qwen")
    finished = threading.Event()
    error = []

    def go():
        try:
            engine.run(room, Run(id="cloud", room_id="lab"), "@Gork hey")
        except Exception as exc:
            error.append(exc)
        finally:
            finished.set()

    t = threading.Thread(target=go)
    t.start()
    assert finished.wait(3), "cloud run waited for the GPU job"
    t.join(1)
    assert not error
    assert _names(store) == ["Gork"]
    assert any(
        e[0] == "deliberate-skip" and "GPU is busy" in e[1] and e[2]["agent"] == "Qwen"
        for e in seen
    )
    release.set()
    holder.join(5)


def test_all_mention_posts_the_cloud_reply_before_the_local_agent_waits_on_the_gpu(tmp_path, card):
    """@all: Gork must answer immediately; Qwen may wait for the card, but not in front of Gork."""
    from waerhouse.rooms import RoomEngine
    from waerhouse.safety.checker import AllowChecker
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store
    from tests.fakes import FakeResponse, FakeSession
    from tests.test_rooms import Script

    gork = _agent("gork", "Gork", reply="auto")
    qwen = _agent("qwen", "Qwen", reply="auto", provider_id="ollama", model="big30")
    gork_script = Script([Turn(text="cloud hello")], [])
    started_qwen = threading.Event()

    class QwenProv:
        def chat(self, *args, **kwargs):
            def job():
                started_qwen.set()
                return Turn(text="local hello")
            return card.sched.run("ollama:big30", job, step="chat", agent="Qwen")

    store = Store(tmp_path)
    store.upsert_provider({"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1"})
    store.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://localhost:11434"})

    def factory(profile, key, sess):
        if (profile or {}).get("kind") == "ollama":
            return QwenProv()
        return gork_script

    engine = RoomEngine(
        store, Secrets(), provider_factory=factory, confirm=lambda _c: False,
        checker=AllowChecker(), session=FakeSession(lambda *a: FakeResponse(200, {})),
        publish=lambda event: None,
    )
    room = _room(store, [qwen, gork], max_hops=1)
    holder, release = _hold(card.sched, "diffusers:image:chroma", "Qwen")
    t = threading.Thread(target=lambda: engine.run(room, Run(id="all", room_id="lab"), "@all hi"))
    t.start()
    _until(lambda: "Gork" in _names(store))
    assert _names(store) == ["Gork"]
    _until(lambda: bool(card.sched.snapshot()["waiting"]))
    assert t.is_alive() and not started_qwen.is_set()
    release.set()
    t.join(5)
    holder.join(5)
    assert _names(store) == ["Gork", "Qwen"]
    assert started_qwen.is_set()


def test_the_chat_shows_what_a_waiting_agent_is_waiting_for(qtbot, tmp_path, monkeypatch):
    from tests.test_ui import _host, _window

    import waerhouse.ui.activity as activity
    from waerhouse.ui.main_window import Bubble

    clock = {"t": 1000.0}
    monkeypatch.setattr(activity, "now", lambda: clock["t"])
    host = _host(tmp_path)
    window = None
    try:
        _client, window = _window(qtbot, host)
        window._add_message({"id": "m-bram", "room_id": "", "role": "agent", "speaker_id": "bram",
                             "speaker_name": "Bram", "text": "working", "kind": "chat"})
        window._on_event({"type": "activity", "agent_id": "bram", "state": "thinking"})
        bubble = [b for b in window.transcript.findChildren(Bubble) if b.speaker_id == "bram"][-1]
        assert bubble.activity_icon.text() == "✎"
        assert "Thinking" in bubble.activity_icon.toolTip()
        window._on_event({"type": "activity", "agent_id": "bram", "state": "gpu_wait"})
        clock["t"] = 1042.0
        window._show_status({"queue": {"running": None, "waiting": 1, "waiting_jobs": [
            {"id": "j1", "agent": "Bram", "model": "big30", "step": "chat",
             "wait_text": "Waiting for GPU: Ada is replying", "swap": True}]}})
        tip = bubble.activity_icon.toolTip()
        assert bubble.activity_icon.text() == "⏳"
        assert "Waiting for GPU" in tip and "0:42" in tip and "a model swap comes first" in tip
        assert window.findChild(type(window.status_label), "typing") is None
        window._on_event({"type": "activity", "agent_id": "bram", "state": ""})
        assert bubble.activity_icon.text() == ""
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_two_addressed_local_agents_queue_and_run_in_order_after_the_gpu_is_free(tmp_path, card):
    """Two @mentioned local agents must both run after the card is free.

    The skip-when-busy logic in 0fe30b4 does not drop hop-0 addressed locals; the hole was
    already there: hop 0 ran each local to completion before starting the next, so the second
    was never queued while the first worked, and could be missed after a long media chain.
    """
    from waerhouse.rooms import RoomEngine
    from waerhouse.safety.checker import AllowChecker
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store
    from tests.fakes import FakeResponse, FakeSession

    qwen = _agent("qwen", "Qwen", reply="auto", provider_id="ollama", model="big30")
    small = _agent("small", "Small", reply="auto", provider_id="ollama", model="small")
    started = {}
    store = Store(tmp_path)
    store.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://localhost:11434"})
    room = _room(store, [qwen, small], max_hops=1)

    class ByModel:
        def chat(self, *args, **kwargs):
            model = str(kwargs.get("model") or "")
            name, key = ("Small", "ollama:small") if model == "small" else ("Qwen", "ollama:big30")
            def job(name=name):
                started[name] = True
                return Turn(text=f"{name} hello")
            return card.sched.run(key, job, step="chat", agent=name)

    engine = RoomEngine(
        store, Secrets(), provider_factory=lambda profile, key, sess: ByModel(),
        confirm=lambda _c: False, checker=AllowChecker(),
        session=FakeSession(lambda *a: FakeResponse(200, {})), publish=lambda event: None,
    )
    holder, release = _hold(card.sched, "diffusers:image:chroma", "Busy")
    t = threading.Thread(target=lambda: engine.run(room, Run(id="both", room_id="lab"), "@Qwen @Small hi"))
    t.start()
    _until(lambda: len(card.sched.snapshot()["waiting"]) >= 2)
    waiting = [row["agent"] for row in card.sched.snapshot()["waiting"]]
    assert waiting == ["Qwen", "Small"]
    assert t.is_alive() and not started
    release.set()
    t.join(5)
    holder.join(5)
    assert started == {"Qwen": True, "Small": True}
    assert _names(store) == ["Qwen", "Small"]

