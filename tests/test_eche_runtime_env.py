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
    from waerhouse.ui.eche_settings import EcheSettings

    class _Fake:
        def __init__(self):
            self.applied = []

        def apply(self, changes, **_kw):
            self.applied.append(dict(changes))
            notice = RESTART_NOTICE if any(key in {"provider_backend", "ollama_model"} for key in changes) else ""
            return {"ok": True, "keys": list(changes), "notice": notice}

    form = EcheSettings()
    qtbot.addWidget(form)
    assert form.runtime_note.text() == "Eche's image check still uses Ollama on 11434 (or its cloud checker)."
    form.set_runtime(False, ["hero", "qwen"])
    form.use_runtime.setChecked(True)
    form.runtime_model.setCurrentIndex(form.runtime_model.findText("hero"))
    fake = _Fake()
    turned_on = form.apply_runtime(
        fake, current={"provider_backend": "cloud", "ollama_model": "old-model"}, previous={},
    )
    assert fake.applied[0] == {"provider_backend": "ollama", "ollama_model": "hero"}
    assert turned_on["previous"] == {"provider_backend": "cloud", "ollama_model": "old-model"}
    assert turned_on["notice"] == RESTART_NOTICE
    form.use_runtime.setChecked(False)
    turned_off = form.apply_runtime(fake, previous=turned_on["previous"])
    assert fake.applied[1] == {"provider_backend": "cloud", "ollama_model": "old-model"}
    assert turned_off["notice"] == RESTART_NOTICE
