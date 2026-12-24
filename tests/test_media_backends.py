"""Per-agent media backend priority: order, availability fallback, safety never falls through."""

from __future__ import annotations

import io
from datetime import date

import pytest
from PIL import Image

from waerhouse import media_backends as mb
from waerhouse.agents import Agent, agent_from_dict
from waerhouse.client import HostClient
from waerhouse.host import Host
from waerhouse.profile import Profile, save_profile
from waerhouse.providers.base import ProviderError, Turn
from waerhouse.safety.audit import AuditError, audit_path
from waerhouse.safety.checker import AllowChecker
from waerhouse.safety.output_check import block, error, ok, register_checker
from waerhouse.safety.prompts import SafetyRefusal

ADULT = Profile("Ada", date(1990, 1, 1))
MINOR = Profile("Kit", date(2015, 1, 1))


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


class Backend:
    """A fake provider. `fail` is raised by generate_image/generate_video."""

    def __init__(self, source, fail=None, data=None):
        self.media_source = source
        self.fail = fail
        self.data = _png() if data is None else data
        self.calls = []
        self.session = None
        self.api_key = ""
        self.base_url = ""

    def generate_image(self, prompt, aspect=""):
        self.calls.append(("image", prompt))
        if self.fail:
            raise self.fail
        return self.data, "image/png"

    def generate_video(self, prompt, seconds=6, aspect=""):
        self.calls.append(("video", prompt))
        if self.fail:
            raise self.fail
        return self.data, "video/mp4"


class Verdicts:
    """Checker whose verdict is set per media source."""

    def __init__(self, result):
        self.name = "fake-check"
        self.result = result
        self.n = 0

    def check_image(self, data, mime):
        self.n += 1
        return self.result


def _setup(a_result=None, b_result=None):
    a_check = Verdicts(a_result or ok())
    b_check = Verdicts(b_result or ok())
    register_checker("unit-a", lambda: a_check)
    register_checker("unit-b", lambda: b_check)
    return a_check, b_check


def _run(cands, prompt="a red bicycle on a hill", kind="image", profile=ADULT, info=None):
    return mb.generate_with_fallback(
        cands,
        prompt,
        kind=kind,
        adult=True,
        user_text="draw " + prompt,
        checker=AllowChecker(),
        profile=profile,
        info=info,
    )


def _audit_rows():
    path = audit_path()
    if not path.is_file():
        return []
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- list model -----------------------------------------------------------------------


def test_legacy_values_map_to_lists():
    # "auto" used to put Imagine first whenever a key existed; local GPU is the default now.
    assert mb.normalize_backends(None, "auto") == [
        {"id": "local", "enabled": True}, {"id": "imagine", "enabled": True},
    ]
    assert mb.normalize_backends([], "local") == [
        {"id": "local", "enabled": True}, {"id": "imagine", "enabled": False},
    ]
    assert mb.normalize_backends(None, "imagine")[0] == {"id": "imagine", "enabled": True}


def test_normalize_orders_dedupes_and_appends_missing_disabled():
    got = mb.normalize_backends(["local", {"id": "LOCAL"}, {"id": "bogus"}, 7])
    assert got == [{"id": "local", "enabled": True}, {"id": "imagine", "enabled": False}]
    got = mb.normalize_backends([{"id": "local", "enabled": False}, {"id": "imagine", "enabled": True}])
    assert [i["id"] for i in got] == ["local", "imagine"]
    assert [i["enabled"] for i in got] == [False, True]
    assert mb.legacy_value(got) == "imagine"


def test_agent_record_carries_list_and_old_rows_migrate():
    old = agent_from_dict({"id": "a", "name": "A", "kind": "media", "media_backend": "local"})
    assert old.media_backends == [{"id": "local", "enabled": True}, {"id": "imagine", "enabled": False}]
    new = agent_from_dict({
        "id": "b", "name": "B", "kind": "media",
        "media_backends": [{"id": "local", "enabled": True}, {"id": "imagine", "enabled": True}],
    })
    assert [i["id"] for i in new.media_backends] == ["local", "imagine"]
    assert new.media_backend == "auto"
    assert Agent("c", "C").to_dict()["media_backends"][0]["id"] == "local"


def test_enabled_for_filters_by_kind(monkeypatch):
    monkeypatch.setitem(mb.BACKENDS, "stills", {"label": "Stills", "kinds": ("image",)})
    agent = {"media_backends": [
        {"id": "stills", "enabled": True}, {"id": "local", "enabled": True}, {"id": "imagine", "enabled": False},
    ]}
    monkeypatch.setattr(
        mb, "normalize_backends",
        lambda value, legacy="auto", version=2: [dict(i) for i in value],
    )
    assert mb.enabled_for(agent, "image") == ["stills", "local"]
    assert mb.enabled_for(agent, "video") == ["local"]


def test_disabled_backends_are_not_candidates(tmp_path):
    from waerhouse.rooms import media_candidates
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store

    agent = Agent("a", "A", kind="media", media_backends=[
        {"id": "local", "enabled": True}, {"id": "imagine", "enabled": False},
    ])
    got = media_candidates(agent, object(), "image", store=Store(tmp_path), secrets=Secrets(), session=None)
    assert [name for name, _p in got] == ["local"]
    off = Agent("b", "B", kind="media", media_backends=[
        {"id": "local", "enabled": False}, {"id": "imagine", "enabled": False},
    ])
    assert media_candidates(off, object(), "image", store=Store(tmp_path), secrets=Secrets(), session=None) == []


# --- fallback -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure,reason",
    [
        (ProviderError("model missing: stabilityai/sdxl"), "weights-missing"),
        (ImportError("No module named 'torch'"), "not-installed"),
        (RuntimeError("CUDA out of memory. Tried to allocate"), "oom"),
        (ProviderError("busy"), "load-timeout"),
        (ProviderError("rate limited", status=503), "api-503"),
        (ConnectionError("no route"), "network"),
    ],
)
def test_availability_failures_fall_through_in_order(failure, reason):
    _setup()
    first = Backend("unit-a", fail=failure)
    second = Backend("unit-b")
    info = {}
    data, mime, _digest = _run([("local", first), ("imagine", second)], info=info)
    assert data and mime == "image/png"
    assert len(first.calls) == 1 and len(second.calls) == 1
    assert info["backend"] == "imagine"
    assert info["skipped"] == [("local", reason)]
    rows = _audit_rows()
    assert any(r["event"] == "media backend fallback" and r["reason"] == reason and r["backend"] == "local" for r in rows)
    assert any(r["event"] == "media backend used" and r["backend"] == "imagine" for r in rows)


def test_first_backend_wins_and_second_is_untouched():
    a_check, b_check = _setup()
    first, second = Backend("unit-a"), Backend("unit-b")
    info = {}
    _run([("local", first), ("imagine", second)], info=info)
    assert info["backend"] == "local" and not second.calls
    assert a_check.n >= 1 and b_check.n == 0


def test_unconfigured_backend_is_skipped_and_logged():
    _setup()
    second = Backend("unit-b")
    info = {}
    _run([("imagine", None), ("local", second)], info=info)
    assert info["skipped"] == [("imagine", "not-configured")]
    assert info["backend"] == "local"


def test_all_unavailable_raises_backend_and_none_enabled_raises_no_backend():
    _setup()
    a = Backend("unit-a", fail=ProviderError("model missing: x"))
    b = Backend("unit-b", fail=ConnectionError("down"))
    with pytest.raises(SafetyRefusal) as err:
        _run([("local", a), ("imagine", b)])
    assert err.value.category == "backend"
    with pytest.raises(SafetyRefusal) as err:
        _run([])
    assert err.value.category == "no-backend"


def test_empty_output_is_unavailable_and_falls_back():
    _setup()
    empty = Backend("unit-a", data=b"")
    # a falsy payload means the backend produced nothing
    empty.data = b""
    second = Backend("unit-b")
    info = {}
    _run([("local", empty), ("imagine", second)], info=info)
    assert info["backend"] == "imagine"


def test_video_request_calls_generate_video_and_falls_back():
    _setup()
    first = Backend("unit-a", fail=ProviderError("model missing: wan"))
    second = Backend("unit-b")
    info = {}
    _run([("local", first), ("imagine", second)], kind="video", info=info)
    assert first.calls[0][0] == "video" and second.calls[0][0] == "video"
    assert info["backend"] == "imagine"


# --- safety never falls through --------------------------------------------------------


def test_output_block_does_not_fall_back():
    a_check, b_check = _setup(a_result=block("age-vision-minor"))
    first, second = Backend("unit-a"), Backend("unit-b")
    with pytest.raises(SafetyRefusal) as err:
        _run([("local", first), ("imagine", second)])
    assert err.value.category == "age-vision-minor"
    assert first.calls and not second.calls
    assert b_check.n == 0
    assert not any(r["event"] == "media backend fallback" for r in _audit_rows())


def test_checker_error_fails_closed_without_fallback():
    _a, b_check = _setup(a_result=error("age-vision-error"))
    first, second = Backend("unit-a"), Backend("unit-b")
    with pytest.raises(SafetyRefusal) as err:
        _run([("local", first), ("imagine", second)])
    assert err.value.category.endswith("-error")
    assert not second.calls and b_check.n == 0


def test_prompt_check_block_does_not_call_any_backend():
    _setup()
    first, second = Backend("unit-a"), Backend("unit-b")
    with pytest.raises(SafetyRefusal):
        _run([("local", first), ("imagine", second)], prompt="a naked 12 year old child")
    assert not first.calls and not second.calls
    assert not any(r["event"] == "media backend fallback" for r in _audit_rows())


def test_minor_profile_gets_no_media_and_no_backend_call():
    _setup()
    first, second = Backend("unit-a"), Backend("unit-b")
    with pytest.raises(SafetyRefusal) as err:
        _run([("local", first), ("imagine", second)], profile=MINOR)
    assert err.value.category == "minor-profile"
    assert not first.calls and not second.calls
    with pytest.raises(SafetyRefusal):
        _run([("local", first), ("imagine", second)], profile=None)


def test_audit_failure_does_not_fall_back(monkeypatch):
    _setup()
    from waerhouse.safety import generate as gen

    real = gen.record

    def flaky(event, **fields):
        if event == "media" and fields.get("category") == "backend":
            raise AuditError("disk")
        return real(event, **fields)

    monkeypatch.setattr(gen, "record", flaky)
    first = Backend("unit-a", fail=ProviderError("model missing: x"))
    second = Backend("unit-b")
    with pytest.raises(SafetyRefusal) as err:
        _run([("local", first), ("imagine", second)])
    assert err.value.category == "audit"
    assert not second.calls


# --- the make_media tool and the host API ---------------------------------------------


def test_make_media_tool_uses_priority_candidates():
    from waerhouse.tools.builtin import tool_make_media

    _setup()
    first = Backend("unit-a", fail=ProviderError("model missing: x"))
    second = Backend("unit-b")
    saved = []
    context = {
        "profile": ADULT,
        "allow_media": True,
        "adult": True,
        "user_text": "draw a red bicycle",
        "checker": AllowChecker(),
        "media_provider": first,
        "media_candidates": lambda kind: [("local", first), ("imagine", second)],
        "save_media": lambda data, mime: saved.append(mime) or "m1",
    }
    result = tool_make_media(context, {"prompt": "a red bicycle", "kind": "image"})
    assert result.ran and result.text == "m1"
    assert second.calls and first.calls


def test_make_media_tool_safety_block_is_final():
    from waerhouse.tools.builtin import tool_make_media

    _setup(a_result=block("age-vision-minor"))
    first, second = Backend("unit-a"), Backend("unit-b")
    context = {
        "profile": ADULT,
        "allow_media": True,
        "adult": True,
        "user_text": "draw a red bicycle",
        "checker": AllowChecker(),
        "media_provider": first,
        "media_candidates": lambda kind: [("local", first), ("imagine", second)],
        "save_media": lambda data, mime: "m1",
    }
    result = tool_make_media(context, {"prompt": "a red bicycle", "kind": "image"})
    assert result.declined and not result.ran
    assert not second.calls


class _Hello:
    def chat(self, messages=None, **kwargs):
        return Turn(text="hi")


def test_host_api_stores_and_patches_priority_list(tmp_path):
    save_profile(tmp_path, ADULT)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda *_a: _Hello())
    host.start()
    try:
        client = HostClient(host.base_url(), host.token)
        order = [{"id": "local", "enabled": True}, {"id": "imagine", "enabled": True}]
        agent = client.create_agent(name="Pix", kind="media", media_backends=order)
        assert agent["media_backends"] == order
        assert host.store.get_agent(agent["id"])["media_backends"] == order
        again = client.update_agent(agent["id"], name="Pix2")
        assert again["media_backends"] == order
        flipped = client.update_agent(agent["id"], media_backends=[
            {"id": "imagine", "enabled": True}, {"id": "local", "enabled": False},
        ])
        assert [i["id"] for i in flipped["media_backends"]] == ["imagine", "local"]
        assert flipped["media_backend"] == "imagine"
        # an old client that only knows the single value still works
        legacy = client.update_agent(agent["id"], media_backend="local")
        assert legacy["media_backends"][0] == {"id": "local", "enabled": True}
        assert legacy["media_backends"][1]["enabled"] is False
        spec = client.request("GET", "/api/v1/openapi.json")
        assert "media_backends" in str(spec)
        bare = client.create_agent(name="Old", kind="media", media_backend="imagine")
        assert bare["media_backends"][0] == {"id": "imagine", "enabled": True}
    finally:
        host.stop()


def test_agent_editor_reorders_and_saves_priority(qtbot, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QListWidget

    from waerhouse.ui.dialogs import AgentEditor

    save_profile(tmp_path, ADULT)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda *_a: _Hello())
    host.start()
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Pix", kind="media")
        editor = AgentEditor(client, agent, None, media_allowed=True)
        qtbot.addWidget(editor)
        lst = editor.findChild(QListWidget, "mediaBackends")
        assert [lst.item(i).data(Qt.ItemDataRole.UserRole) for i in range(2)] == ["local", "imagine"]
        lst.setCurrentRow(1)
        editor._move_backend(-1)
        assert [lst.item(i).data(Qt.ItemDataRole.UserRole) for i in range(2)] == ["imagine", "local"]
        lst.item(0).setCheckState(Qt.CheckState.Unchecked)
        payload = editor._payload()
        assert payload["media_backends"] == [
            {"id": "imagine", "enabled": False}, {"id": "local", "enabled": True},
        ]
        assert payload["media_backends_v"] == 2
    finally:
        host.stop()
