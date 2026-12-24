"""A llama.cpp server and an Ollama model can't share the card: the queue's swap view, batching and the room's
"would need a model swap" skip see both. Mocks only, no GPU, no real llama-server."""

from __future__ import annotations

import time

import pytest

from waerhouse import gpu_scheduler
from waerhouse.gpu_scheduler import GpuScheduler, get_scheduler
from waerhouse.providers.base import Turn
from waerhouse.rooms import Run

from tests.test_multi_agent_gpu import SIZES, _hold, _queue_up, _worker_log
from tests.test_rooms import _agent, _engine, _room

INK = "llamacpp:atomic-inkling-2-mini"
QWEN = "ollama:orcarouter/Qwen3.8 27B Instruct"


@pytest.fixture
def served(monkeypatch):
    """What the app's llama-servers serve right now (lower-case model names)."""
    now: list[str] = []
    monkeypatch.setattr(gpu_scheduler, "_llama_served", lambda: list(now))
    return now


def test_an_ollama_model_needs_a_swap_while_a_llama_server_holds_the_card(served):
    sched = GpuScheduler()
    served.append("atomic-inkling-2-mini")
    assert sched.needs_swap(QWEN) is True
    served.clear()
    sched._resident = INK  # what the queue last ran, server state unknown
    assert sched.needs_swap(QWEN) is True
    sched._resident = ""
    assert sched.needs_swap(QWEN) is False  # an empty card


def test_a_llama_model_needs_a_swap_while_ollama_or_another_server_holds_the_card(served):
    sched = GpuScheduler()
    sched._loaded = {QWEN: time.time()}
    sched._resident = QWEN
    assert sched.needs_swap(INK) is True  # starting the server unloads every Ollama model
    sched._loaded, sched._resident = {}, ""
    served.append("some-other-gguf")
    assert sched.needs_swap(INK) is True  # another llama-server this app runs is stopped first
    served[:] = ["atomic-inkling-2-mini"]
    assert sched.needs_swap(INK) is False  # its server is already up with this model
    sched._loaded = {QWEN: time.time()}
    assert sched.needs_swap(INK) is False  # nothing loads or unloads: the server is serving it now
    served.clear()
    sched._loaded = {}
    assert sched.needs_swap(INK) is False  # nothing on the card


def test_the_real_served_view_reads_the_app_s_running_servers(monkeypatch):
    from waerhouse.providers import llamacpp_server

    class Srv:
        def __init__(self, model):
            self.model = model

    class Mgr:
        def running(self):
            return [Srv("Atomic-Inkling-2-Mini")]

    monkeypatch.setattr(llamacpp_server, "_MANAGER", Mgr())
    sched = GpuScheduler()
    assert sched.needs_swap(QWEN) is True and sched.needs_swap(INK) is False
    monkeypatch.setattr(llamacpp_server, "_MANAGER", None)
    assert sched.needs_swap(QWEN) is False


def test_a_stopped_server_is_no_longer_resident(served):
    sched = GpuScheduler()
    sched._resident = INK
    served.append("atomic-inkling-2-mini")
    sched.forget_llama_resident()
    assert sched._resident == INK  # still running
    served.clear()
    sched.forget_llama_resident()
    assert sched._resident == "" and sched.needs_swap(QWEN) is False


def test_queued_turns_for_the_served_llama_model_are_batched(served):
    sched = get_scheduler()
    sched.max_bypass = 2
    sched.batch_wait = 60
    sched.vacate_wait = 0.0
    sched.on_unload = lambda key: None
    sched.on_verify = lambda key: True
    sched._ps_detail = lambda: []
    sched._wait_vacated = lambda: None
    sched._diffusers_loaded = lambda: False
    served.append("atomic-inkling-2-mini")
    holder, release = _hold(sched, INK, "Inkling")  # Inkling's server is up and replying
    order: list[str] = []
    threads = _queue_up(sched, order, [("qwen", QWEN), ("ink-1", INK), ("ink-2", INK), ("ink-3", INK)])
    release.set()
    for t in [holder] + threads:
        t.join(5)
    # the Qwen turn (a swap) waits for two batched Inkling turns, then goes: bounded bypass, no ping-pong
    assert order == ["ink-1", "ink-2", "qwen", "ink-3"]


def test_a_model_card_read_logs_no_fake_replying_pair(monkeypatch):
    seen = []
    monkeypatch.setattr(gpu_scheduler, "log_vram", lambda text, **kw: seen.append(text))
    sched = get_scheduler()
    phases = []
    assert sched.run(QWEN, lambda: phases.append(sched._current.phase) or "caps", label="show") == "caps"
    assert phases == ["Reading model card"]
    assert not any("Replying" in text or "Reading model card" in text for text in seen)


def test_an_unaddressed_follow_up_on_the_other_backend_is_skipped(tmp_path, monkeypatch, served):
    seen = _worker_log(monkeypatch)
    ada = _agent("ada", "Ada", reply="always")
    bram = _agent("bram", "Bram", reply="always", provider_id="ollama", model="q27")
    store, engine, log = _engine(tmp_path, [Turn(text="answer"), Turn(text="should not be asked")])
    store.upsert_provider({"id": "ollama", "kind": "ollama", "base_url": "http://localhost:11434"})
    sched = get_scheduler()
    sched.size_lookup = lambda name: SIZES.get(name)
    served.append("atomic-inkling-2-mini")  # Atomic Inkling's llama-server holds the card; nothing in Ollama
    sched._resident = INK
    assert not sched._loaded
    engine.run(_room(store, [ada, bram], max_hops=2), Run(id="r", room_id="lab"), "@Ada hi")

    assert len(log) == 1  # Bram's Ollama model was never asked: no stop/reload of the llama-server for a follow-up
    assert any(e[0] == "deliberate-skip" and e[1] == "not addressed; would need a model swap"
               and e[2]["agent"] == "Bram" for e in seen)
