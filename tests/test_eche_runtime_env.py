"""Eche opts into the local runtime with one URL. The four ECHE_* variables stay as they are."""

from __future__ import annotations

from waerhouse.eche.process import _child_env
from waerhouse.eche.settings_client import RESTART_NOTICE
from waerhouse.main_agent.allowlist import FORBIDDEN
from waerhouse.store import Store


def _names(env: dict) -> list[str]:
    return sorted(name for name in env if name.upper().startswith("ECHE_"))


def test_child_env_gains_the_runtime_url_only_when_asked(tmp_path):
    pointer = tmp_path / "pointer"
    off = _child_env(tmp_path, pointer)
    assert "OLLAMA_API_URL" not in off
    assert _names(off) == ["ECHE_GUI_BRIDGE", "ECHE_POINTER_FILE", "ECHE_RUNNING", "ECHE_USER_ROOT"]
    store = Store(tmp_path)
    saved = store.save_settings({"eche_use_runtime": True, "runtime_port": 9005})
    assert saved["eche_use_runtime"] is True and saved["runtime_port"] == 9005
    again = Store(tmp_path).settings()
    assert again["eche_use_runtime"] is True and again["eche_runtime_previous"] == {
        "provider_backend": "", "ollama_model": "",
    }
    on = _child_env(tmp_path, pointer)
    assert on["OLLAMA_API_URL"] == "http://127.0.0.1:9005/v1/chat/completions"
    assert _names(on) == ["ECHE_GUI_BRIDGE", "ECHE_POINTER_FILE", "ECHE_RUNNING", "ECHE_USER_ROOT"]
    home = tmp_path / "home"
    data = home / "eche" / "data"
    data.mkdir(parents=True)
    managed = _child_env(data, pointer)
    assert managed["ECHE_EXTRA_MODEL_DIRS"] == str(home / "models" / "gguf")
    assert _names(managed) == [
        "ECHE_EXTRA_MODEL_DIRS", "ECHE_GUI_BRIDGE", "ECHE_POINTER_FILE", "ECHE_RUNNING", "ECHE_USER_ROOT",
    ]
    for env in (on, managed):
        for name in env:
            upper = name.upper()
            assert "TOKEN" not in upper and "KEY" not in upper and "SECRET" not in upper and "PASSWORD" not in upper
    assert "eche_use_runtime" in FORBIDDEN
    clamped = store.save_settings({"eche_use_runtime": "off", "eche_runtime_previous": "nope"})
    assert clamped["eche_use_runtime"] is False
    assert clamped["eche_runtime_previous"]["provider_backend"] == ""


def test_runtime_toggle_applies_and_restores_through_settings_client(qtbot):
    from types import SimpleNamespace
    from waerhouse.ui.eche_panel import EchePanel

    eche_calls = []
    wh_calls = []
    state = {"provider_backend": "cloud", "ollama_model": "old-model"}
    wh_state = {"eche_use_runtime": False, "eche_runtime_previous": {}}

    class _Client:
        def eche_settings(self, changes):
            eche_calls.append(dict(changes))
            state.update(changes)
            notice = RESTART_NOTICE if any(k in {"provider_backend", "ollama_model"} for k in changes) else ""
            return {"ok": True, "notice": notice}

        def eche_settings_read(self):
            return {"values": dict(state), "secrets_set": {}}

        def get_settings(self):
            return dict(wh_state)

        def save_settings(self, patch):
            wh_calls.append(dict(patch))
            wh_state.update(patch)
            return dict(wh_state)

    host = SimpleNamespace(client=_Client())
    panel = EchePanel(host)
    qtbot.addWidget(panel)
    panel._last_values = dict(state)

    turned_on = panel._host_save_settings({}, {"enabled": True, "model": "hero", "previous": {}})
    assert eche_calls[0] == {"provider_backend": "ollama", "ollama_model": "hero"}
    assert wh_state["eche_runtime_previous"] == {"provider_backend": "cloud", "ollama_model": "old-model"}
    assert turned_on["notice"] == RESTART_NOTICE

    turned_off = panel._host_save_settings({}, {"enabled": False, "model": "hero", "previous": wh_state["eche_runtime_previous"]})
    assert eche_calls[1] == {"provider_backend": "cloud", "ollama_model": "old-model"}
    assert turned_off["notice"] == RESTART_NOTICE
