"""Local SDXL / Wan on the GPU is the default; Imagine is a chosen backend or an announced fallback.

Mocks only: no GPU generation, no network.
"""

from __future__ import annotations

from datetime import date

import pytest

from tests.test_media_backends import ADULT, Backend, _audit_rows, _png, _setup
from waerhouse import media_backends as mb
from waerhouse.agents import Agent, agent_from_dict
from waerhouse.providers.base import ProviderError
from waerhouse.safety.checker import AllowChecker

BOTH_OLD = [{"id": "imagine", "enabled": True}, {"id": "local", "enabled": True}]  # what the app saved for "auto"


def test_both_enabled_without_an_explicit_order_means_local_first():
    # the saved row of an agent made before this change: both on, Imagine listed first, no version
    row = {"id": "a", "name": "A", "kind": "media", "media_backend": "auto", "media_backends": BOTH_OLD}
    assert mb.enabled_for(row, "image") == ["local", "imagine"]
    assert mb.enabled_for(row, "video") == ["local", "imagine"]
    agent = agent_from_dict(row)
    saved = agent.to_dict()
    assert [i["id"] for i in saved["media_backends"]] == ["local", "imagine"] and saved["media_backends_v"] == 2
    assert mb.enabled_for(agent, "image") == ["local", "imagine"]
    # a fresh agent and a missing list: local first, Imagine second
    assert mb.enabled_for({"media_backend": "auto"}, "image") == ["local", "imagine"]
    assert mb.enabled_for(Agent("n", "N"), "image") == ["local", "imagine"]


def test_an_explicit_imagine_first_choice_is_kept():
    row = {"media_backends": BOTH_OLD, "media_backends_v": 2}
    assert mb.enabled_for(row, "image") == ["imagine", "local"]
    saved = agent_from_dict({"id": "a", "name": "A", "kind": "media", **row}).to_dict()
    assert [i["id"] for i in saved["media_backends"]] == ["imagine", "local"]
    assert mb.enabled_for({"media_backends": [{"id": "imagine", "enabled": True}, {"id": "local", "enabled": False}]}, "image") == ["imagine"]


def test_an_xai_key_does_not_move_imagine_ahead_of_local(tmp_path):
    from waerhouse.providers.localgen import LocalMediaProvider
    from waerhouse.rooms import media_candidates
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store

    store = Store(tmp_path)
    store.upsert_provider({"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1", "name": "xAI"})
    secrets = Secrets()
    secrets.set_key("xai", "sk-test")
    agent = Agent("a", "A", kind="media", provider_id="xai", media_backends=BOTH_OLD)
    got = media_candidates(agent, object(), "image", store=store, secrets=secrets, session=None)
    assert [name for name, _p in got] == ["local", "imagine"]
    assert isinstance(got[0][1], LocalMediaProvider) and got[1][1].media_source == "xai-imagine"


def test_local_failure_falls_back_to_imagine_and_the_fallback_is_logged_and_announced():
    _setup()
    local = Backend("unit-a", fail=ProviderError("unload-timeout"))
    imagine = Backend("unit-b")
    info = {}
    data, _mime, _digest = mb.generate_with_fallback(
        [("local", local), ("imagine", imagine)], "a red bicycle on a hill", kind="image", adult=True,
        user_text="draw a red bicycle on a hill", checker=AllowChecker(), profile=ADULT, info=info,
    )
    assert data and info["backend"] == "imagine" and len(local.calls) == 1 and len(imagine.calls) == 1
    rows = [r for r in _audit_rows() if str(r.get("event", "")).startswith("media backend")]
    assert any(r["event"] == "media backend fallback" and r["backend"] == "local" and r["reason"] == "unload-timeout" for r in rows)
    used = [r for r in rows if r["event"] == "media backend used"][-1]
    assert used["backend"] == "imagine" and used["fallbacks"] == 1 and "local:unload-timeout" in used["after"]
    note = mb.fallback_note(info)
    assert "Local" in note and "chat model didn't leave the GPU" in note and "Used Imagine (xAI) instead" in note
    assert mb.fallback_note({"skipped": [], "backend": "local"}) == ""  # no fallback, no message


def test_the_tool_result_carries_the_fallback_line_for_the_room():
    from waerhouse.tools.builtin import tool_make_media

    _setup()
    local = Backend("unit-a", fail=ProviderError("queue-timeout"))
    imagine = Backend("unit-b")
    context = {
        "profile": ADULT, "allow_media": True, "adult": True, "user_text": "draw a red bicycle",
        "checker": AllowChecker(), "media_provider": local, "save_media": lambda d, m: "m1",
        "media_candidates": lambda kind: [("local", local), ("imagine", imagine)],
    }
    result = tool_make_media(context, {"prompt": "a red bicycle", "kind": "image"})
    assert result.ran and result.status == "ok" and not result.notice
    assert "Used Imagine (xAI) instead" in result.info and "too long" in result.info
    local_ok = Backend("unit-a")
    context["media_candidates"] = lambda kind: [("local", local_ok), ("imagine", imagine)]
    assert tool_make_media(context, {"prompt": "a red bicycle", "kind": "image"}).info == ""


@pytest.mark.parametrize("failure,reason", [
    (ProviderError("unload-timeout"), "unload-timeout"),
    (ProviderError("queue-timeout"), "queue-timeout"),
    (ProviderError("run-timeout"), "run-timeout"),
    (ProviderError("busy"), "load-timeout"),
])
def test_scheduler_waits_are_named_not_lumped_together(failure, reason):
    assert mb.classify_failure(failure) == reason
    assert mb._reason_text(reason) != "it isn't available"


@pytest.mark.parametrize("why,expected", [
    ("unload", "unload-timeout"), ("queue-timeout", "queue-timeout"), ("run-timeout", "run-timeout"), ("stopped", "busy"),
])
def test_local_provider_names_why_the_scheduler_gave_up(why, expected):
    from waerhouse.gpu_scheduler import SchedulerTimeout
    from waerhouse.providers.localgen import LocalMediaProvider

    class Engine:
        def generate_image(self, prompt, aspect="", allow_download=False):
            raise SchedulerTimeout(why)

    with pytest.raises(ProviderError) as caught:
        LocalMediaProvider(None, engine=Engine()).generate_image("a bicycle")
    assert str(caught.value) == expected


def test_a_big_chat_model_gets_a_minute_to_leave_the_gpu():
    from waerhouse.gpu_scheduler import GpuScheduler

    assert GpuScheduler().unload_timeout >= 60.0  # was 8 s: a 16 GB chat model timed out the media job
