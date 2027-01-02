"""Eche tab install progress UI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from waerhouse.ui.eche_panel import EchePanel


class _Win:
    def __init__(self, client):
        self.client = client
        self.app_host = None

    def _run(self, fn, cb, failed=None):
        try:
            cb(fn())
        except Exception as exc:
            if failed:
                failed(str(exc))


class _Client:
    def __init__(self):
        self.starts = 0
        self.status = {"phase": "running", "line": "Downloading… 40%", "percent": 40, "outcome": ""}

    def eche_install(self):
        self.starts += 1
        return {"phase": "running", "line": "Checking latest version…", "percent": None}

    def eche_install_status(self):
        return dict(self.status)

    def eche_status(self):
        return {}


def _panel(qtbot, monkeypatch, client):
    monkeypatch.delenv("WAERHOUSE_ECHE_SOURCE_DIR", raising=False)
    win = _Win(client)
    panel = EchePanel()
    qtbot.addWidget(panel)
    panel._window = lambda: win
    return panel


def test_placeholder_shows_progress_and_blocks_double_click(qtbot, monkeypatch):
    client = _Client()
    panel = _panel(qtbot, monkeypatch, client)
    panel._eche_install()
    assert client.starts == 1
    assert not panel.install_placeholder_btn.isEnabled()
    assert not panel.install_progress.isHidden()
    panel._eche_install()
    assert client.starts == 1
    panel._poll_install()
    assert panel.install_status.text() == "Downloading… 40%"
    assert panel.install_progress.value() == 40
    client.status = {"phase": "failed", "line": "", "error": "Stop Eche before updating.", "outcome": "failed"}
    panel._poll_install()
    assert panel.install_placeholder_btn.isEnabled()
    assert panel.install_status.text() == "Stop Eche before updating."
    assert panel.install_progress.isHidden()


def test_already_up_to_date_result_is_shown(qtbot, monkeypatch):
    client = _Client()
    panel = _panel(qtbot, monkeypatch, client)
    panel._eche_install()
    client.status = {"phase": "finished", "line": "Eche is already up to date (81bff26).", "ok": True,
                     "outcome": "current", "percent": 100}
    panel._poll_install()
    assert panel.install_status.text() == "Eche is already up to date (81bff26)."
    assert panel.install_placeholder_btn.isEnabled()
    panel._eche_install()
    assert client.starts == 2
