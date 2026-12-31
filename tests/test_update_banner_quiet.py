"""The update banner stays hidden when there is nothing newer, and dismiss sticks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from waerhouse.update import service

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "mobile_web"


@pytest.fixture(autouse=True)
def _reset():
    service.reset_for_tests()
    yield
    service.reset_for_tests()


def _no_update(**kwargs):
    return {"available": False, "show": False, "latest": "abc123", "latest_commit": "abc123", "channel": "public"}


def test_up_to_date_failure_does_not_pin_the_banner(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "check_for_update", _no_update)
    service._set_job(None, phase="failed", error="Waerhouse is already up to date.", line="Waerhouse is already up to date.")
    state = service.banner_state(None, home=tmp_path)
    assert state["show"] is False
    assert state["failed"] is False
    assert state["job"]["phase"] == "idle"
    assert state["message"] == ""


def test_real_failure_shows_until_dismissed_and_stays_dismissed(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "check_for_update", _no_update)
    service._set_job(None, phase="failed", error="The update failed.", line="The update failed.")
    state = service.banner_state(None, home=tmp_path)
    assert state["show"] is True and state["failed"] is True
    after = service.dismiss(None, home=tmp_path)
    assert after["show"] is False
    # Same failure reported again later stays dismissed.
    service._set_job(None, phase="failed", error="The update failed.", line="The update failed.")
    assert service.banner_state(None, home=tmp_path)["show"] is False


def test_rollback_only_after_an_update_installed_by_the_app(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "check_for_update", _no_update)
    versions = service.versions_dir(tmp_path)
    (versions / "old123").mkdir(parents=True)
    (tmp_path / "app_update").mkdir(parents=True, exist_ok=True)
    (tmp_path / "app_update" / "previous").write_text("old123\n", encoding="utf-8")
    monkeypatch.setattr(service, "previous_id", lambda home: "old123")
    monkeypatch.setattr(service, "current_id", lambda home: "")
    assert service.banner_state(None, home=tmp_path)["can_rollback"] is False
    monkeypatch.setattr(service, "current_id", lambda home: "new456")
    assert service.banner_state(None, home=tmp_path)["can_rollback"] is True


def test_desktop_banner_hides_when_up_to_date_even_if_job_failed(qtbot):
    from waerhouse.ui.update_banner import UpdateBanner

    banner = UpdateBanner()
    qtbot.addWidget(banner)
    banner.apply_state({
        "show": False, "available": False, "failed": False, "can_rollback": True,
        "message": "", "job": {"phase": "failed", "error": "Waerhouse is already up to date."},
    })
    assert not banner.isVisible()
    banner.apply_state({
        "show": False, "available": False, "can_rollback": True,
        "job": {"phase": "failed", "error": "Waerhouse is already up to date."},
    })
    assert not banner.isVisible()
    banner.apply_state({
        "show": True, "available": True, "message": "Update available: v1.0.1",
        "job": {"phase": "idle"}, "can_rollback": False,
    })
    assert banner.isVisible()
    assert not banner.update_btn.isHidden()


def test_phone_banner_and_icon_sources():
    main_js = (WEB / "js" / "main.js").read_text(encoding="utf-8")
    assert "waerhouse.updateBanner.dismissed" in main_js
    assert "function extensionIcon(" in main_js
    css = (WEB / "css" / "app.css").read_text(encoding="utf-8")
    assert ".tabs a > .tab-icon" in css
    assert 'CACHE = "waerhouse-shell-v26"' in (WEB / "sw.js").read_text(encoding="utf-8")
