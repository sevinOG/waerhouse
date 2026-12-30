"""Version check, token redaction, banner state, updater swap/rollback, and endpoint auth.

No network. GitHub lookups and downloads are fakes. Temp dirs stand in for the install.
"""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from pathlib import Path

import pytest
import requests

from waerhouse.client import HostClient
from waerhouse.host import Host
from waerhouse.safety.checker import AllowChecker
from waerhouse.update.apply import (
    UpdateError,
    apply_tree,
    extract_app,
    recover_if_unhealthy,
    rollback,
    snapshot_live,
    stage_and_swap,
)
from waerhouse.update.channel import channel, repo_for
from waerhouse.update.check import check_for_update, compare_versions, is_app_tag, reset_for_tests
from waerhouse.update.redact import redact
from waerhouse.update.service import banner_state, dismiss, reset_for_tests as reset_service
from waerhouse.update.watch import watch
from tests.test_mobile import _base, _json, _run, _session, _token, phone  # noqa: F401


SHA_OLD = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
SHA_NEW = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
TOKEN = "ghp_THISISASECRETTOKENVALUE123456"


@pytest.fixture(autouse=True)
def _reset_update_state(monkeypatch):
    reset_for_tests()
    reset_service()
    monkeypatch.delenv("WAERHOUSE_UPDATE_CHANNEL", raising=False)
    monkeypatch.delenv("WAERHOUSE_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    yield
    reset_for_tests()
    reset_service()


def _zip_for(commit: str, files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.comment = commit.encode("ascii")
        root = f"waerhouse-{commit}"
        for rel, data in files.items():
            archive.writestr(f"{root}/{rel}", data)
    return buf.getvalue()


APP_FILES = {
    "waerhouse/__init__.py": b'__version__ = "1.0.1"\n',
    "waerhouse/__main__.py": b"print('ok')\n",
    "requirements.txt": b"PySide6-Essentials==6.12.1\n",
    "mobile_web/index.html": b"<html></html>\n",
    "models/secret.gguf": b"MODEL-WEIGHTS",
    "ai_picker_settings.json": b'{"keep": true}',
}


def test_compare_versions_semver_and_sha():
    assert compare_versions("1.0.0", "1.0.1") < 0
    assert compare_versions("1.2.0", "1.2.0") == 0
    assert compare_versions("2.0.0", "1.9.9") > 0
    assert compare_versions("v1.0.0", "1.0.0") == 0
    assert compare_versions(SHA_OLD, SHA_OLD) == 0
    assert compare_versions(SHA_OLD, SHA_NEW) != 0
    assert is_app_tag("v1.2.3")
    assert is_app_tag("1.2.3")
    assert not is_app_tag("mobile-v0.3.2")
    assert not is_app_tag("desktop-v0.1.0")


def test_default_channel_is_public_without_auth(monkeypatch):
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
    assert channel() == "public"
    assert repo_for() == "sevinOG/waerhouse"
    monkeypatch.setenv("WAERHOUSE_UPDATE_CHANNEL", "dev")
    assert channel() == "dev"
    assert repo_for() == "sevinOG/waerhouse-dev"


def test_redact_hides_tokens_and_bearer():
    raw = f"Authorization: Bearer {TOKEN} failed for {TOKEN}"
    cleaned = redact(raw, TOKEN)
    assert TOKEN not in cleaned
    assert "[redacted]" in cleaned
    assert "ghp_" not in cleaned


def test_public_check_prefers_release_then_falls_back_to_main(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.update.check.local_identity", lambda root=None: {
        "version": "1.0.0", "commit": SHA_OLD, "label": "1.0.0", "root": str(tmp_path),
    })

    def fetch_release(url):
        if url.endswith("/releases?per_page=20"):
            return json.dumps([
                {"tag_name": "mobile-v0.3.2", "draft": False, "prerelease": True},
                {"tag_name": "v1.2.0", "draft": False, "prerelease": False, "target_commitish": SHA_NEW},
            ])
        raise AssertionError(url)

    got = check_for_update(fetch=fetch_release, home=tmp_path, now=1000, refresh=True)
    assert got["available"] is True
    assert got["show"] is True
    assert got["latest"] == "1.2.0"
    assert got["source"] == "release"
    assert got["channel"] == "public"
    assert got["repo"] == "sevinOG/waerhouse"
    assert TOKEN not in json.dumps(got)

    reset_for_tests()

    def fetch_main(url):
        if "/releases" in url or url.endswith("/tags?per_page=30"):
            return json.dumps([])
        if url.endswith("/commits/main"):
            return json.dumps({"sha": SHA_NEW})
        raise AssertionError(url)

    got = check_for_update(fetch=fetch_main, home=tmp_path, now=2000, refresh=True)
    assert got["source"] == "main"
    assert got["available"] is True
    assert got["latest_commit"] == SHA_NEW


def test_check_fails_quietly_offline_and_unauthenticated(tmp_path, monkeypatch):
    def boom(url):
        raise RuntimeError(f"offline {TOKEN}")

    got = check_for_update(fetch=boom, home=tmp_path, now=1, refresh=True)
    assert got["available"] is False
    assert got["show"] is False
    assert TOKEN not in json.dumps(got)

    monkeypatch.setenv("WAERHOUSE_UPDATE_CHANNEL", "dev")
    reset_for_tests()
    got = check_for_update(home=tmp_path, now=2, refresh=True, token="")
    assert got["available"] is False
    assert got["show"] is False
    assert got["reason"] == "unauthenticated"


def test_check_uses_cache(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fetch(url):
        calls["n"] += 1
        if "/releases" in url or "/tags" in url:
            return json.dumps([])
        return json.dumps({"sha": SHA_NEW})

    monkeypatch.setattr("waerhouse.update.check.local_identity", lambda root=None: {
        "version": "1.0.0", "commit": SHA_OLD, "label": "1.0.0", "root": "",
    })
    first = check_for_update(fetch=fetch, home=tmp_path, now=10, refresh=True, ttl=100)
    second = check_for_update(fetch=fetch, home=tmp_path, now=20, ttl=100)
    assert first["latest_commit"] == SHA_NEW
    assert second["latest_commit"] == SHA_NEW
    assert calls["n"] >= 1
    before = calls["n"]
    check_for_update(fetch=fetch, home=tmp_path, now=20, ttl=100)
    assert calls["n"] == before


def test_banner_state_and_dismiss(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.update.check.local_identity", lambda root=None: {
        "version": "1.0.0", "commit": SHA_OLD, "label": "1.0.0", "root": "",
    })

    def fetch(url):
        if "/releases" in url or "/tags" in url:
            return json.dumps([])
        return json.dumps({"sha": SHA_NEW})

    monkeypatch.setattr("waerhouse.update.service.check_for_update",
                        lambda **kwargs: check_for_update(fetch=fetch, home=tmp_path, refresh=True, now=5))
    state = banner_state(None, home=tmp_path)
    assert state["show"] is True
    assert "Update available" in state["message"]
    hidden = dismiss(None, home=tmp_path)
    assert hidden["show"] is False


def test_updater_stage_swap_rollback_preserves_user_data(tmp_path):
    home = tmp_path / "home"
    live = tmp_path / "live"
    home.mkdir()
    live.mkdir()
    (live / "waerhouse").mkdir()
    (live / "waerhouse" / "__init__.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (live / "waerhouse" / "__main__.py").write_text("old\n", encoding="utf-8")
    (live / "requirements.txt").write_text("old\n", encoding="utf-8")
    (live / "models").mkdir()
    (live / "models" / "keep.gguf").write_bytes(b"WEIGHTS")
    (live / "ai_picker_settings.json").write_text('{"keep": true}', encoding="utf-8")
    (live / ".venv").mkdir()
    (live / ".venv" / "marker").write_text("venv", encoding="utf-8")
    settings = home / "settings.json"
    settings.write_text("{}", encoding="utf-8")

    blob = _zip_for(SHA_NEW, {
        **APP_FILES,
        "waerhouse/__init__.py": b'__version__ = "1.0.1"\n',
        "waerhouse/__main__.py": b"new\n",
    })
    restarted = {"n": 0}

    result = stage_and_swap(
        home, live, SHA_NEW,
        download=lambda url: blob,
        pip=lambda req: None,
        restarter=lambda: restarted.__setitem__("n", restarted["n"] + 1),
        restart=True,
    )
    assert result["to"] == SHA_NEW[:12]
    assert (live / "waerhouse" / "__main__.py").read_text(encoding="utf-8") == "new\n"
    assert (live / "models" / "keep.gguf").read_bytes() == b"WEIGHTS"
    assert (live / "ai_picker_settings.json").read_text(encoding="utf-8") == '{"keep": true}'
    assert (live / ".venv" / "marker").read_text(encoding="utf-8") == "venv"
    assert settings.read_text(encoding="utf-8") == "{}"
    assert not (live / "models" / "secret.gguf").exists()
    assert restarted["n"] == 1
    assert (home / "app_update" / "current.txt").read_text(encoding="utf-8").strip() == SHA_NEW[:12]

    rolled = rollback(home, live, restarter=lambda: None, restart=False)
    assert rolled["to"]
    assert (live / "waerhouse" / "__main__.py").read_text(encoding="utf-8") == "old\n"
    assert (live / "models" / "keep.gguf").read_bytes() == b"WEIGHTS"
    assert (live / "ai_picker_settings.json").read_text(encoding="utf-8") == '{"keep": true}'


def test_extract_rejects_mismatch_and_skips_models(tmp_path):
    blob = _zip_for(SHA_NEW, APP_FILES)
    dest = tmp_path / "stage"
    extract_app(blob, dest, SHA_NEW)
    assert (dest / "waerhouse" / "__init__.py").is_file()
    assert not (dest / "models").exists()
    assert not (dest / "ai_picker_settings.json").exists()
    with pytest.raises(UpdateError):
        extract_app(blob, tmp_path / "bad", SHA_OLD)


def test_health_watch_rolls_back_when_new_version_never_starts(tmp_path):
    home = tmp_path / "home"
    live = tmp_path / "live"
    home.mkdir()
    live.mkdir()
    (live / "waerhouse").mkdir()
    (live / "waerhouse" / "__init__.py").write_text("new\n", encoding="utf-8")
    (live / "waerhouse" / "__main__.py").write_text("new\n", encoding="utf-8")
    (live / "requirements.txt").write_text("new\n", encoding="utf-8")
    snap = home / "app_update" / "versions" / "oldlocal"
    snap.mkdir(parents=True)
    (snap / "waerhouse").mkdir()
    (snap / "waerhouse" / "__init__.py").write_text("old\n", encoding="utf-8")
    (snap / "waerhouse" / "__main__.py").write_text("old\n", encoding="utf-8")
    (snap / "requirements.txt").write_text("old\n", encoding="utf-8")
    (home / "app_update" / "previous.txt").write_text("oldlocal\n", encoding="utf-8")
    (home / "app_update" / "current.txt").write_text("newlocal\n", encoding="utf-8")
    (home / "app_update" / "pending.json").write_text("{}", encoding="utf-8")
    code = watch(home, live, timeout=0.6)
    assert code == 2
    assert (live / "waerhouse" / "__main__.py").read_text(encoding="utf-8") == "old\n"


def test_recover_if_unhealthy(tmp_path):
    home = tmp_path / "home"
    live = tmp_path / "live"
    home.mkdir()
    live.mkdir()
    (live / "waerhouse").mkdir()
    (live / "waerhouse" / "__main__.py").write_text("new\n", encoding="utf-8")
    (live / "requirements.txt").write_text("x\n", encoding="utf-8")
    snapshot_live(live, home / "snap")
    prev = home / "app_update" / "versions" / "prevprevprev"
    (live / "waerhouse" / "__main__.py").write_text("old\n", encoding="utf-8")
    snapshot_live(live, prev)
    (live / "waerhouse" / "__main__.py").write_text("new\n", encoding="utf-8")
    (home / "app_update").mkdir(exist_ok=True)
    (home / "app_update" / "previous.txt").write_text("prevprevprev\n", encoding="utf-8")
    (home / "app_update" / "current.txt").write_text("newnewnewnew\n", encoding="utf-8")
    (home / "app_update" / "pending.json").write_text("{}", encoding="utf-8")
    recover_if_unhealthy(home, live, restart=False)
    assert (live / "waerhouse" / "__main__.py").read_text(encoding="utf-8") == "old\n"


def _write_profile(home):
    from datetime import date

    from waerhouse.profile import Profile, save_profile

    save_profile(home, Profile("Ada", date(1990, 1, 1)))


class Hello:
    def chat(self, messages=None, **kwargs):
        from waerhouse.providers.base import Turn

        return Turn(text="Hello.")

    def list_models(self):
        return ["grok-4"]

    def test_connection(self):
        return True, "connected"


def test_host_update_endpoint_requires_auth(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.update.service.banner_state", lambda host=None, **k: {
        "available": True, "show": True, "latest": "1.2.0", "message": "Update available: 1.2.0",
        "job": {"phase": "idle"}, "busy": False, "can_rollback": False, "channel": "public",
    })
    _write_profile(tmp_path)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda profile, key, session: Hello())
    host.start()
    try:
        bare = requests.get(host.base_url() + "/api/v1/update", timeout=3)
        assert bare.status_code == 401
        client = HostClient(host.base_url(), host.token)
        state = client.app_update()
        assert state["show"] is True
        denied = requests.post(host.base_url() + "/api/v1/update", json={"confirm": True}, timeout=3)
        assert denied.status_code == 401
    finally:
        host.stop()


def test_desktop_banner_idle_and_updating(qtbot):
    from waerhouse.ui.update_banner import UpdateBanner

    banner = UpdateBanner()
    qtbot.addWidget(banner)
    banner.apply_state({
        "show": True, "available": True, "latest": "1.2.0",
        "message": "Update available: 1.2.0", "busy": False,
        "job": {"phase": "idle"}, "can_rollback": False,
    })
    assert banner.isVisible()
    assert banner.update_btn.text() == "Update"
    banner.apply_state({
        "show": True, "available": True, "latest": "1.2.0",
        "message": "Updating Waerhouse…", "busy": False,
        "job": {"phase": "running", "line": "Updating Waerhouse…"}, "can_rollback": False,
    })
    assert banner.update_btn.text() == "Updating…"
    assert not banner.update_btn.isEnabled()
    banner.apply_state({"show": False, "job": {"phase": "idle"}})
    assert not banner.isVisible()


def test_start_update_refuses_without_confirm_and_when_busy(tmp_path):
    from waerhouse.update.service import start_update

    class BusyHost:
        runs = {"r": type("R", (), {"finished": threading.Event()})()}
        store = type("S", (), {"home": tmp_path})()

    with pytest.raises(UpdateError) as missing:
        start_update(BusyHost(), confirm=False)
    assert missing.value.code == "confirm_required"
    with pytest.raises(UpdateError) as busy:
        start_update(BusyHost(), confirm=True)
    assert busy.value.code == "busy"


def test_mobile_update_endpoint_requires_pairing_token(phone, monkeypatch):
    monkeypatch.setattr("waerhouse.update.service.banner_state", lambda host=None, **k: {
        "available": True, "show": True, "latest": "1.2.0", "message": "Update available: 1.2.0",
        "job": {"phase": "idle"}, "busy": False, "can_rollback": False, "channel": "public",
    })
    _host, runtime, port = phone
    base = _base(port)

    async def go():
        async with _session() as session:
            denied = await _json(session, "GET", base + "/api/v1/update", expect=401)
            assert denied["error"] == "unauthorized"
            denied = await _json(session, "POST", base + "/api/v1/update", body={"confirm": True}, expect=401)
            assert denied["error"] == "unauthorized"
            token = await _token(session, runtime, port)
            state = await _json(session, "GET", base + "/api/v1/update", token=token)
            assert state["show"] is True
            refused = await _json(
                session, "POST", base + "/api/v1/update", token=token, body={}, expect=400,
            )
            assert refused["error"] == "confirm_required"

    _run(go())
