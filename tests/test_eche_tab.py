"""Tests for Waerhouse's Eche tab hosting the embedded standalone Eche GUI."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from waerhouse.eche.settings_client import RESTART_KEYS, RESTART_NOTICE
from waerhouse.ui.eche_panel import EchePanel, _RESTART_KEYS, _scan_cog_modules


def test_restart_keys_match_settings_client():
    assert set(_RESTART_KEYS) == set(RESTART_KEYS)


def test_scan_cog_modules_skips_flash_relay_and_launcher(tmp_path):
    cogs = tmp_path / "cogs"
    (cogs / "music").mkdir(parents=True)
    (cogs / "__init__.py").write_text("", encoding="utf-8")
    (cogs / "asset.py").write_text("", encoding="utf-8")
    (cogs / "flash.py").write_text("", encoding="utf-8")
    (cogs / "waerhouse_eche_relay.py").write_text("", encoding="utf-8")
    (cogs / "waerhouse_eche_launcher.py").write_text("", encoding="utf-8")
    (cogs / "music" / "music.py").write_text("", encoding="utf-8")
    assert _scan_cog_modules(tmp_path) == ["cogs.asset", "cogs.music.music"]


def test_eche_panel_shows_install_placeholder_when_not_installed(qtbot, monkeypatch):
    monkeypatch.delenv("WAERHOUSE_ECHE_SOURCE_DIR", raising=False)
    panel = EchePanel()
    qtbot.addWidget(panel)
    assert panel._embedded is None
    assert panel._placeholder is not None
    assert panel.install_placeholder_btn.text() == "Install Eche"


def test_eche_panel_embeds_standalone_gui_when_present(qtbot, monkeypatch):
    eche_src = os.environ.get("WAERHOUSE_ECHE_SOURCE_DIR") or "/workspace/eche_vol/eche_source"
    if not (Path(eche_src) / "gui" / "hosted.py").is_file():
        pytest.skip("Standalone eche_source with gui/hosted.py not present")
    monkeypatch.setenv("WAERHOUSE_ECHE_SOURCE_DIR", eche_src)
    orig_path = list(sys.path)
    try:

        calls = []
        saved = []

        class _Client:
            def eche_start(self):
                calls.append("start")

            def eche_stop(self):
                calls.append("stop")

            def eche_command(self, cmd):
                calls.append(("cmd", cmd))

            def eche_settings_read(self):
                return {
                    "values": {
                        "provider_backend": "llamacpp",
                        "llamacpp_model": "atomic_qwen4",
                        "bot_name": "Dave",
                        "bot_extra_names": "bot, robot",
                    },
                    "secrets_set": {"discord_token": True},
                }

            def eche_settings(self, changes):
                saved.append(dict(changes))
                return {"ok": True, "notice": RESTART_NOTICE}

            def get_settings(self):
                return {"eche_use_runtime": False, "eche_runtime_previous": {}}

            def save_settings(self, patch):
                return patch

        host = SimpleNamespace(client=_Client(), open_eche_dm=lambda: calls.append("dm"))
        panel = EchePanel(host)
        qtbot.addWidget(panel)
        assert panel._embedded is not None
        assert panel.settings_form is not None

        panel.run_btn.click()
        panel.stop_btn.click()
        panel.dm_btn.click()
        assert calls == ["start", "stop", "dm"]

        panel.take_event({"event": "ready", "data": {"guilds": 2, "latency_ms": 33}})
        assert panel._tab_ready is True

        panel._load_saved()
        assert panel.settings_form._public_edits["bot_name"].text() == "Dave"
        panel.settings_form.save()
        assert saved and saved[-1]["bot_name"] == "Dave"
        assert panel.settings_form.notice.text() == RESTART_NOTICE

    finally:
        sys.path[:] = orig_path
        for m in list(sys.modules):
            if m == "gui" or m.startswith("gui.") or m == "core" or m.startswith("core."):
                sys.modules.pop(m, None)
        from waerhouse.ui.eche_panel import _load_eche_hosted_module
        _load_eche_hosted_module._loaded_root = None
