"""Full Eche settings on the Eche tab. Offscreen Qt, a fake secrets module, and no live Eche."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QSpinBox, QTabWidget

from tests.test_tabbed_ui import _Quiet
from waerhouse.ui.eche_settings import EcheSettings
from waerhouse.ui.main_window import MainWindow

SETTINGS_SCRIPT = Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "runtime" / "waerhouse_eche_settings.py"
_FAKE_SECRET = "not-a-real-token"


def _grid_pos(form: EcheSettings, index: int) -> tuple[int, int]:
    grid = form._grid
    at = grid.indexOf(form._cards[index])
    row, col, _row_span, _col_span = grid.getItemPosition(at)
    return row, col


def _window(qtbot, client):
    window = MainWindow(client)
    qtbot.addWidget(window)
    window.show()
    return window


def test_helper_get_returns_publics_and_never_a_secret(tmp_path):
    core = tmp_path / "core"
    core.mkdir()
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "secrets.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "PUBLIC_KEYS = ('home_server_id', 'owner_id', 'asset_owner_only', 'default_tools',\n"
        "    'summarizer_model', 'discord_token')\n"
        "SECRET_KEYS = ('discord_token', 'xai_api_key')\n"
        "def load_all(root):\n"
        "    path = Path(root) / 'store.json'\n"
        "    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}\n"
        "def save_all(cur, root):\n"
        "    raise RuntimeError('read must not save')\n",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    store = {
        "home_server_id": "42",
        "owner_id": "999",
        "asset_owner_only": False,
        "default_tools": True,
        "summarizer_model": None,
        "discord_token": _FAKE_SECRET,
        "xai_api_key": "",
        "hidden_extra": "nope",
    }
    path = data / "store.json"
    before = json.dumps(store)
    path.write_text(before, encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if "TOKEN" not in key.upper() and "KEY" not in key.upper() and "SECRET" not in key.upper()}
    env["PYTHONPATH"] = str(tmp_path)
    env["ECHE_USER_ROOT"] = str(data)
    proc = subprocess.run(
        [sys.executable, "-u", str(SETTINGS_SCRIPT)],
        input=json.dumps({"get": True, "set": {"owner_id": ""}}).encode("utf-8"),
        capture_output=True,
        timeout=20,
        env=env,
        cwd=str(tmp_path),
    )
    text = proc.stdout.decode("utf-8")
    err = proc.stderr.decode("utf-8")
    assert proc.returncode == 0, err
    assert _FAKE_SECRET not in text and _FAKE_SECRET not in err
    assert "hidden_extra" not in text
    payload = json.loads(text)
    assert payload["ok"] is True
    assert payload["values"] == {
        "home_server_id": "42",
        "owner_id": "999",
        "asset_owner_only": "0",
        "default_tools": "1",
        "summarizer_model": "",
    }
    assert "discord_token" not in payload["values"]
    assert payload["secrets_set"] == {"discord_token": True, "xai_api_key": False}
    assert path.read_text(encoding="utf-8") == before


def _backend(home: Path, sha: str = "abc123def456") -> Path:
    """A fake installed backend whose venv python sits where `active_python` looks on this platform."""
    root = home / "eche"
    backend = root / f"backend-{sha}"
    backend.mkdir(parents=True, exist_ok=True)
    python = root / f"venv-{sha}" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (root / "current.txt").write_text(sha, encoding="utf-8")
    return backend


def test_settings_client_read_and_a_stale_helper(tmp_path):
    from waerhouse.eche.settings_client import SettingsClient

    _backend(tmp_path)
    seen = {}

    class Done:
        returncode = 0
        stdout = b'{"ok": true, "values": {"home_server_id": "42"}, "secrets_set": {"discord_token": true}}\n'
        stderr = b""

    def popen(_cmd, input=None, **_kwargs):
        seen["input"] = input
        return Done()

    client = SettingsClient(tmp_path, popen=popen)
    row = client.read()
    assert json.loads(seen["input"]) == {"get": True}
    assert row["values"]["home_server_id"] == "42"
    assert row["secrets_set"]["discord_token"] is True
    assert _FAKE_SECRET not in json.dumps(row)

    class Stale:
        returncode = 2
        stdout = b""
        stderr = b"settings input needs a set object\n"

    client = SettingsClient(tmp_path, popen=lambda *_a, **_k: Stale())
    with pytest.raises(RuntimeError, match="Update Eche to load saved values"):
        client.read()


def test_load_prefills_without_dirtying_or_showing_secrets(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.load(
        {
            "home_server_id": "42",
            "provider_backend": "ollama",
            "ollama_model": "qwen",
            "owner_id": "999",
            "search_provider": "gemini",
            "asset_owner_only": "0",
            "asset_approval_enabled": "0",
            "default_tools": "0",
            "discord_token": _FAKE_SECRET,
            "inf_api_key": _FAKE_SECRET,
            "eche_owner_uid": "000",
        },
        {"discord_token": True, "inf_api_key": True, "xai_api_key": False, "gemini_api_key": False},
        owner_uid="12345678901234567",
    )
    assert form._dirty == set()
    assert form.values() == {}
    assert form.home_server.text() == "42"
    assert form.provider.currentData() == "ollama"
    assert form.model.text() == "qwen"
    assert form.admin_ids.text() == "999"
    assert form.owner_uid.text() == "12345678901234567"
    assert form.search.currentData() == "gemini"
    assert not form.asset_owner_only.isChecked()
    assert not form.asset_approval.isChecked()
    assert not form.default_tools.isChecked()
    assert form.discord_token.text() == ""
    assert form.model_key.text() == ""
    assert form.xai_key.text() == ""
    assert form.gemini_key.text() == ""
    assert form.discord_token.placeholderText() == "Saved — type to replace"
    assert form.xai_key.placeholderText() == "Not set"
    assert form.gemini_key.placeholderText() == "Not set"
    assert _FAKE_SECRET not in form.discord_token.text()
    assert [form.search.itemData(i) for i in range(form.search.count())] == ["grok", "gemini"]


def test_flag_checks_send_one_and_zero(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.asset_owner_only.setChecked(False)
    form.asset_approval.setChecked(False)
    form.default_tools.setChecked(False)
    sent = form.values()
    assert sent["asset_owner_only"] == "0"
    assert sent["asset_approval_enabled"] == "0"
    assert sent["default_tools"] == "0"
    form.asset_owner_only.setChecked(True)
    form.asset_approval.setChecked(True)
    form.default_tools.setChecked(True)
    sent = form.values()
    assert sent["asset_owner_only"] == "1"
    assert sent["asset_approval_enabled"] == "1"
    assert sent["default_tools"] == "1"
    assert all(isinstance(value, str) for value in sent.values())

    client = _Quiet()
    client.eche_calls = []
    client.eche_settings = lambda changes: client.eche_calls.append(dict(changes)) or {"ok": True}
    window = _window(qtbot, client)
    page = window.eche_panel.settings_form
    page.asset_owner_only.setChecked(False)
    page.asset_approval.setChecked(False)
    page.default_tools.setChecked(False)
    page.save_btn.click()
    qtbot.waitUntil(lambda: len(client.eche_calls) == 1, timeout=3000)
    body = client.eche_calls[0]
    assert body["asset_owner_only"] == "0"
    assert body["asset_approval_enabled"] == "0"
    assert body["default_tools"] == "0"
    page.asset_owner_only.setChecked(True)
    page.asset_approval.setChecked(True)
    page.default_tools.setChecked(True)
    page.save_btn.click()
    qtbot.waitUntil(lambda: len(client.eche_calls) == 2, timeout=3000)
    body = client.eche_calls[-1]
    assert body["asset_owner_only"] == "1"
    assert body["asset_approval_enabled"] == "1"
    assert body["default_tools"] == "1"


def test_blank_admin_ids_stay_on_the_eche_tab(qtbot):
    client = _Quiet()
    client.eche_calls = []
    client.eche_settings = lambda changes: client.eche_calls.append(changes)
    window = _window(qtbot, client)
    form = window.eche_panel.settings_form
    form.admin_ids.setText("")
    form._dirty.add("owner_id")
    form.save_btn.click()
    assert "can't be blank" in form.notice.text()
    assert form.admin_ids.property("invalid") == "true"
    assert client.eche_calls == []
    assert "can't be blank" not in window.status_label.text()


def test_helper_refusal_and_http_400_show_on_the_save_bar(qtbot):
    from waerhouse.client import ClientError

    client = _Quiet()
    client.eche_calls = []
    client.mode = "blank"

    def eche_settings(changes):
        client.eche_calls.append(dict(changes))
        if client.mode == "blank":
            raise ValueError("Admin IDs can't be blank.")
        raise ClientError(400, "the helper said no")

    client.eche_settings = eche_settings
    window = _window(qtbot, client)
    panel = window.eche_panel
    form = panel.settings_form
    form.home_server.setText("55")
    assert "owner_id" not in form._dirty
    form.save_btn.click()
    qtbot.waitUntil(lambda: form.notice.text() == "Set Admin IDs (or Owner UID) first.", timeout=3000)
    assert form.admin_ids.property("invalid") == "true"
    assert "Set Admin IDs" not in window.status_label.text()
    assert "can't be blank" not in window.status_label.text()

    client.mode = "http"
    panel._setting("admin_tools", False)
    qtbot.waitUntil(lambda: form.notice.text() == "the helper said no", timeout=3000)
    assert "the helper said no" not in window.status_label.text()
    assert client.eche_calls[-1] == {"admin_tools": "0"}


def test_a_stale_helper_on_tab_show_asks_for_an_update(qtbot):
    client = _Quiet()
    client.reads = []

    def eche_settings_read():
        client.reads.append("read")
        raise RuntimeError("settings input needs a set object")

    client.eche_settings_read = eche_settings_read
    window = _window(qtbot, client)
    form = window.eche_panel.settings_form
    window.main_tabs.setCurrentWidget(window.eche_page)
    qtbot.waitUntil(lambda: form.notice.text() == "Update Eche to load saved values", timeout=3000)
    assert client.reads == ["read"]
    assert form.discord_token.text() == ""
    assert form.admin_ids.text() == ""
    assert form.home_server.text() == ""
    assert form.model.text() == ""
    assert "Update Eche" not in window.status_label.text()


def test_retired_caps_are_never_sent_and_chat_ctx_clamps(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    assert form.findChildren(QSpinBox, "cap_memory_prompt_chars") == []
    form.load({
        "memory_prompt_chars": "1000",
        "local_history_turns": "20",
        "ollama_num_ctx": "99999",
        "chat_ctx": "",
        "runtime_server_path": "C:/eche/server",
        "runtime_extra_dirs": "C:/extra",
    })
    assert form.values() == {}
    assert form.chat_ctx.minimum() == 2048
    assert form.chat_ctx.maximum() == 8192
    assert form.chat_ctx.singleStep() == 512
    assert form.chat_ctx.value() == 4096
    assert form.runtime_server_path.isReadOnly()
    assert not form.runtime_extra_dirs.isReadOnly()
    assert form.runtime_server_path.text() == "C:/eche/server"
    assert form.runtime_extra_dirs.text() == "C:/extra"
    form.chat_ctx.setValue(100)
    assert form.chat_ctx.value() == 2048
    form.chat_ctx.setValue(9000)
    assert form.chat_ctx.value() == 8192
    sent = form.values()
    assert sent["chat_ctx"] == "8192"
    assert "memory_prompt_chars" not in sent
    assert "local_history_turns" not in sent
    assert "ollama_num_ctx" not in sent
    assert "runtime_server_path" not in sent
    assert "runtime_extra_dirs" not in sent
    form.runtime_extra_dirs.setText("C:/Users/example/AppData/Local/Waerhouse/models/gguf")
    sent = form.values()
    assert sent["runtime_extra_dirs"] == "C:/Users/example/AppData/Local/Waerhouse/models/gguf"
    assert "runtime_server_path" not in sent
    form.gpu_vram.setText("300")
    assert "outside" in form.validate()
    form.gpu_vram.setText("")
    form.gpu_reserve.setText("nope")
    assert "number" in form.validate().lower()


def test_the_card_grid_follows_the_width(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.setFixedWidth(900)
    form.show()
    qtbot.waitUntil(lambda: form.columns() == 2, timeout=2000)
    assert _grid_pos(form, 0) == (0, 0)
    assert _grid_pos(form, 1) == (0, 1)
    form.setFixedWidth(480)
    qtbot.waitUntil(lambda: form.columns() == 1, timeout=2000)
    assert _grid_pos(form, 1) == (1, 0)
    assert form.card_titles() == [
        "Discord", "Admins", "Provider & model", "Runtime", "Reasoning", "Web search",
        "In the prompt", "Memory summarizer", "Media APIs", "Asset safety", "Backend", "Voice",
    ]


def test_pop_out_still_moves_the_feed(qtbot):
    window = _window(qtbot, _Quiet())
    panel = window.eche_panel
    assert panel.findChild(QTabWidget, "echeSettingTabs") is None
    panel.feed.setPlainText("kept")
    panel.float_btn.click()
    assert panel.feed.window() is panel._feed_pop
    assert panel.feed.toPlainText() == "kept"
    panel._feed_pop.close()
    assert panel.feed.window() is window
    assert panel.feed.toPlainText() == "kept"


def test_settings_get_is_host_only_and_a_bad_save_is_400(tmp_path):
    import requests

    from tests.test_host import _host
    from waerhouse.client import HostClient

    host = _host(tmp_path)
    try:
        desktop = HostClient(host.base_url(), host.token)
        paired = desktop.pair(desktop.create_pairing_code()["code"])
        phone = {"Authorization": "Bearer " + paired["token"]}
        desk = {"Authorization": "Bearer " + host.token}
        base = host.base_url()
        denied = requests.get(base + "/api/v1/eche/settings", headers=phone, timeout=3)
        assert denied.status_code == 403
        assert denied.json()["error"] == "forbidden"

        host.eche_read = lambda: {
            "ok": True,
            "values": {"home_server_id": "42"},
            "secrets_set": {"discord_token": True},
        }
        ok = requests.get(base + "/api/v1/eche/settings", headers=desk, timeout=3)
        assert ok.status_code == 200
        body = ok.json()
        assert body["values"]["home_server_id"] == "42"
        assert body["secrets_set"]["discord_token"] is True
        assert _FAKE_SECRET not in ok.text

        def refuse(_changes):
            raise ValueError("Admin IDs can't be blank.")

        host.eche_apply = refuse
        bad = requests.put(
            base + "/api/v1/eche/settings",
            headers=desk,
            json={"set": {"home_server_id": "9"}},
            timeout=3,
        )
        assert bad.status_code == 400
        assert "can't be blank" in bad.json()["error"]
    finally:
        host.stop()


def test_unsaved_eche_edits_survive_a_tab_switch(qtbot):
    client = _Quiet()
    client.reads = []

    def eche_settings_read():
        client.reads.append("read")
        return {"ok": True, "values": {"home_server_id": "42", "owner_id": "999"}, "secrets_set": {}}

    client.eche_settings_read = eche_settings_read
    window = _window(qtbot, client)
    form = window.eche_panel.settings_form
    window.main_tabs.setCurrentWidget(window.eche_page)
    qtbot.waitUntil(lambda: form.home_server.text() == "42", timeout=3000)
    assert client.reads == ["read"]
    form.home_server.clear()
    qtbot.keyClicks(form.home_server, "777")
    form.discord_token.setFocus()
    qtbot.keyClicks(form.discord_token, "typed-but-not-saved")
    assert form.has_unsaved()
    window.main_tabs.setCurrentWidget(window.chat_page)
    window.main_tabs.setCurrentWidget(window.eche_page)
    qtbot.wait(200)
    assert form.home_server.text() == "777"
    assert form.discord_token.text() == "typed-but-not-saved"
    assert client.reads == ["read"]  # no reload while edits are unsaved
    assert form.values()["home_server_id"] == "777"


def test_a_clean_eche_tab_still_reloads_on_show(qtbot):
    client = _Quiet()
    client.reads = []
    stored = {"home_server_id": "42"}

    def eche_settings_read():
        client.reads.append("read")
        return {"ok": True, "values": dict(stored), "secrets_set": {}}

    client.eche_settings_read = eche_settings_read
    window = _window(qtbot, client)
    form = window.eche_panel.settings_form
    window.main_tabs.setCurrentWidget(window.eche_page)
    qtbot.waitUntil(lambda: form.home_server.text() == "42", timeout=3000)
    stored["home_server_id"] = "43"
    window.main_tabs.setCurrentWidget(window.chat_page)
    window.main_tabs.setCurrentWidget(window.eche_page)
    qtbot.waitUntil(lambda: form.home_server.text() == "43", timeout=3000)
    assert client.reads == ["read", "read"]
    assert not form.has_unsaved()

def _model_core(root: Path, *, secret: str = _FAKE_SECRET) -> Path:
    """A fake Eche tree: secrets, models_for, and llama.cpp discover."""
    core = root / "core"
    core.mkdir()
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "secrets.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "PUBLIC_KEYS = ('home_server_id', 'cloud_model')\n"
        "SECRET_KEYS = ('inf_api_key', 'openrouter_api_key', 'meta_api_key', 'xai_api_key')\n"
        "def load_all(root):\n"
        "    path = Path(root) / 'store.json'\n"
        "    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}\n"
        "def save_all(cur, root):\n"
        "    raise RuntimeError('list_models must not save')\n",
        encoding="utf-8",
    )
    providers = core / "providers"
    providers.mkdir()
    (providers / "__init__.py").write_text("", encoding="utf-8")
    (providers / "registry.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[2]\n"
        "def models_for(slot, key, session, refresh=False):\n"
        "    log = ROOT / 'calls.json'\n"
        "    rows = json.loads(log.read_text(encoding='utf-8')) if log.is_file() else []\n"
        "    expected = (ROOT / 'expected_key.txt').read_text(encoding='utf-8') if (ROOT / 'expected_key.txt').is_file() else ''\n"
        "    rows.append({'slot': slot, 'refresh': bool(refresh), 'key_ok': key == expected, 'had_key': bool(key)})\n"
        "    log.write_text(json.dumps(rows), encoding='utf-8')\n"
        "    if refresh and key == 'refuse-me-please':\n"
        "        return {'models': [], 'error': '401 unauthorized bearer ' + key}\n"
        "    if refresh:\n"
        "        return {'models': ['groq/fresh-a', 'groq/fresh-b'], 'error': ''}\n"
        "    cache = ROOT / 'cache.json'\n"
        "    models = json.loads(cache.read_text(encoding='utf-8')) if cache.is_file() else []\n"
        "    return {'models': models, 'error': ''}\n",
        encoding="utf-8",
    )
    (providers / "llamacpp.py").write_text(
        "def list_models():\n    return ['local-a.gguf', 'local-b.gguf']\n",
        encoding="utf-8",
    )
    data = root / "data"
    data.mkdir()
    (data / "store.json").write_text(
        json.dumps({"home_server_id": "42", "inf_api_key": secret, "cloud_model": "kept"}),
        encoding="utf-8",
    )
    (root / "expected_key.txt").write_text(secret, encoding="utf-8")
    (root / "cache.json").write_text(json.dumps(["groq/cached"]), encoding="utf-8")
    return data


def _run_helper(tmp_path: Path, body: dict, data: Path | None = None):
    env = {key: value for key, value in os.environ.items()
           if "TOKEN" not in key.upper() and "KEY" not in key.upper() and "SECRET" not in key.upper()}
    env["PYTHONPATH"] = str(tmp_path)
    env["ECHE_USER_ROOT"] = str(data or (tmp_path / "data"))
    return subprocess.run(
        [sys.executable, "-u", str(SETTINGS_SCRIPT)],
        input=json.dumps(body).encode("utf-8"),
        capture_output=True,
        timeout=20,
        env=env,
        cwd=str(tmp_path),
    )


def test_helper_list_models_cache_refresh_and_never_a_secret(tmp_path):
    data = _model_core(tmp_path)
    before = (data / "store.json").read_text(encoding="utf-8")

    cached = _run_helper(tmp_path, {"list_models": {"slot": "cloud", "refresh": False}}, data)
    text = cached.stdout.decode("utf-8")
    err = cached.stderr.decode("utf-8")
    assert cached.returncode == 0, err
    assert _FAKE_SECRET not in text and _FAKE_SECRET not in err
    payload = json.loads(text)
    assert payload["ok"] is True
    assert payload["models"] == ["groq/cached"]
    assert payload["error"] == ""
    assert "key" not in payload

    fresh = _run_helper(tmp_path, {"list_models": {"slot": "cloud", "refresh": True}}, data)
    text = fresh.stdout.decode("utf-8")
    err = fresh.stderr.decode("utf-8")
    assert fresh.returncode == 0, err
    assert _FAKE_SECRET not in text and _FAKE_SECRET not in err
    payload = json.loads(text)
    assert payload["models"] == ["groq/fresh-a", "groq/fresh-b"]
    assert payload["error"] == ""

    typed = "typed-unsaved-key-value"
    (tmp_path / "expected_key.txt").write_text(typed, encoding="utf-8")
    custom = _run_helper(
        tmp_path,
        {"list_models": {"slot": "cloud", "refresh": True, "key": typed}},
        data,
    )
    text = custom.stdout.decode("utf-8")
    err = custom.stderr.decode("utf-8")
    assert custom.returncode == 0, err
    assert typed not in text and typed not in err
    assert _FAKE_SECRET not in text and _FAKE_SECRET not in err
    assert json.loads(text)["models"] == ["groq/fresh-a", "groq/fresh-b"]

    refused = _run_helper(
        tmp_path,
        {"list_models": {"slot": "openrouter", "refresh": True, "key": "refuse-me-please"}},
        data,
    )
    text = refused.stdout.decode("utf-8")
    err = refused.stderr.decode("utf-8")
    assert refused.returncode == 0, err
    assert "refuse-me-please" not in text and "refuse-me-please" not in err
    payload = json.loads(text)
    assert payload["models"] == []
    assert payload["error"] == "The provider refused this key."
    assert "401" not in payload["error"]
    assert "bearer" not in payload["error"].lower()

    unknown = _run_helper(tmp_path, {"list_models": {"slot": "gemini", "refresh": True}}, data)
    assert unknown.returncode == 0, unknown.stderr.decode("utf-8")
    payload = json.loads(unknown.stdout.decode("utf-8"))
    assert payload["models"] == []
    assert payload["error"] == "Unknown provider."

    local = _run_helper(tmp_path, {"list_models": {"slot": "llamacpp", "refresh": True}}, data)
    assert local.returncode == 0, local.stderr.decode("utf-8")
    payload = json.loads(local.stdout.decode("utf-8"))
    assert payload["models"] == ["local-a.gguf", "local-b.gguf"]
    assert payload["error"] == ""

    down = _run_helper(tmp_path, {"list_models": {"slot": "ollama", "refresh": True}}, data)
    assert down.returncode == 0, down.stderr.decode("utf-8")
    payload = json.loads(down.stdout.decode("utf-8"))
    assert payload["models"] == []
    assert payload["error"] == "Ollama not running"

    calls = json.loads((tmp_path / "calls.json").read_text(encoding="utf-8"))
    assert calls[0]["slot"] == "groq" and calls[0]["refresh"] is False and calls[0]["key_ok"] is True
    assert calls[1]["slot"] == "groq" and calls[1]["refresh"] is True and calls[1]["key_ok"] is True
    assert calls[2]["slot"] == "groq" and calls[2]["refresh"] is True and calls[2]["key_ok"] is True
    assert (data / "store.json").read_text(encoding="utf-8") == before


def _waerhouse_gguf_layout(tmp_path: Path) -> Path:
    """Managed Eche data root plus Waerhouse models/gguf, including a subfolder and an mmproj."""
    data = tmp_path / "home" / "eche" / "data"
    data.mkdir(parents=True)
    gguf = tmp_path / "home" / "models" / "gguf"
    inkling = gguf / "inkling2-mini-instruct"
    inkling.mkdir(parents=True)
    (inkling / "Inkling-2-Mini-Instruct-AD-Q4_K.gguf").write_bytes(b"gguf")
    (inkling / "mmproj-Inkling-2-Mini-Instruct-F16.gguf").write_bytes(b"gguf")
    (gguf / "ollama-qwen3.8-instruct-9b.gguf").write_bytes(b"gguf")
    return data


def test_helper_list_models_includes_waerhouse_gguf_folder(tmp_path):
    """llama.cpp lists GGUFs from <home>/models/gguf, including subfolders, and skips mmproj files."""
    data = _waerhouse_gguf_layout(tmp_path)
    core = tmp_path / "core"
    core.mkdir()
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "secrets.py").write_text(
        "PUBLIC_KEYS = ()\nSECRET_KEYS = ()\ndef load_all(root):\n    return {}\n"
        "def save_all(cur, root):\n    raise RuntimeError('list_models must not save')\n",
        encoding="utf-8",
    )
    providers = core / "providers"
    providers.mkdir()
    (providers / "__init__.py").write_text("", encoding="utf-8")
    (providers / "llamacpp.py").write_text(
        "def list_models():\n    return ['already-listed']\n",
        encoding="utf-8",
    )

    fallback = _run_helper(tmp_path, {"list_models": {"slot": "llamacpp", "refresh": True}}, data)
    assert fallback.returncode == 0, fallback.stderr.decode("utf-8")
    payload = json.loads(fallback.stdout.decode("utf-8"))
    assert payload["ok"] is True
    assert payload["error"] == ""
    assert payload["models"] == [
        "Inkling-2-Mini-Instruct-AD-Q4_K",
        "already-listed",
        "ollama-qwen3.8-instruct-9b",
    ]
    assert all("mmproj" not in name.lower() for name in payload["models"])

    runtime = core / "runtime"
    runtime.mkdir()
    (runtime / "__init__.py").write_text("", encoding="utf-8")
    (runtime / "gguf.py").write_text(
        "from dataclasses import dataclass\n"
        "from pathlib import Path\n"
        "@dataclass\n"
        "class GgufEntry:\n"
        "    alias: str\n"
        "def roots():\n"
        "    return [Path('/nonexistent-eche-models')]\n"
        "def discover(scan_dirs=None, **_kwargs):\n"
        "    folders = list(scan_dirs) if scan_dirs is not None else roots()\n"
        "    rows = []\n"
        "    seen = set()\n"
        "    for folder in folders:\n"
        "        path = Path(folder)\n"
        "        if not path.is_dir():\n"
        "            continue\n"
        "        for item in path.rglob('*.gguf'):\n"
        "            if item.name.lower().startswith('mmproj'):\n"
        "                continue\n"
        "            alias = item.stem\n"
        "            if alias.lower() in seen:\n"
        "                continue\n"
        "            seen.add(alias.lower())\n"
        "            rows.append(GgufEntry(alias=alias))\n"
        "    return rows\n",
        encoding="utf-8",
    )
    discovered = _run_helper(tmp_path, {"list_models": {"slot": "llamacpp", "refresh": False}}, data)
    assert discovered.returncode == 0, discovered.stderr.decode("utf-8")
    payload = json.loads(discovered.stdout.decode("utf-8"))
    assert payload["ok"] is True
    assert payload["error"] == ""
    assert payload["models"] == [
        "Inkling-2-Mini-Instruct-AD-Q4_K",
        "ollama-qwen3.8-instruct-9b",
    ]
    assert all("mmproj" not in name.lower() for name in payload["models"])


def test_settings_client_list_models_uses_packaged_helper(tmp_path):
    from waerhouse.eche.settings_client import SettingsClient

    backend = _backend(tmp_path)
    stale = backend / "waerhouse_eche_settings.py"
    stale.write_text("raise SystemExit('stale helper')\n", encoding="utf-8")
    seen = {}

    class Done:
        returncode = 0
        stdout = b'{"ok": true, "models": ["a", "b"], "error": ""}\n'
        stderr = b""

    def popen(cmd, input=None, **_kwargs):
        seen["cmd"] = list(cmd)
        seen["input"] = input
        return Done()

    client = SettingsClient(tmp_path, popen=popen)
    row = client.list_models("cloud", refresh=True, key=_FAKE_SECRET)
    assert Path(seen["cmd"][2]) == SETTINGS_SCRIPT
    body = json.loads(seen["input"])
    assert body == {"list_models": {"slot": "cloud", "refresh": True, "key": _FAKE_SECRET}}
    assert row == {"ok": True, "models": ["a", "b"], "error": ""}
    dumped = json.dumps(row)
    assert _FAKE_SECRET not in dumped
    assert "key" not in row


def test_eche_models_is_host_only_and_never_returns_a_key(tmp_path):
    import requests

    from tests.test_host import _host
    from waerhouse.client import HostClient

    host = _host(tmp_path)
    try:
        desktop = HostClient(host.base_url(), host.token)
        paired = desktop.pair(desktop.create_pairing_code()["code"])
        phone = {"Authorization": "Bearer " + paired["token"]}
        desk = {"Authorization": "Bearer " + host.token}
        base = host.base_url()
        denied = requests.post(
            base + "/api/v1/eche/models",
            headers=phone,
            json={"slot": "cloud", "refresh": True, "key": _FAKE_SECRET},
            timeout=3,
        )
        assert denied.status_code == 403
        assert denied.json()["error"] == "forbidden"
        assert _FAKE_SECRET not in denied.text

        def list_them(slot, *, refresh=False, key=""):
            seen["args"] = {"slot": slot, "refresh": refresh, "had_key": bool(key)}
            return {"ok": True, "models": ["groq/one"], "error": ""}

        seen = {}
        host.eche_models = list_them
        ok = requests.post(
            base + "/api/v1/eche/models",
            headers=desk,
            json={"slot": "cloud", "refresh": True, "key": _FAKE_SECRET},
            timeout=3,
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["models"] == ["groq/one"]
        assert body["error"] == ""
        assert seen["args"]["slot"] == "cloud"
        assert seen["args"]["refresh"] is True
        assert seen["args"]["had_key"] is True
        assert _FAKE_SECRET not in ok.text
        assert "key" not in body

        via = desktop.eche_models("cloud", refresh=False)
        assert via["models"] == ["groq/one"]
        assert _FAKE_SECRET not in json.dumps(via)
    finally:
        host.stop()


def test_model_tile_is_an_editable_combo_with_refresh(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.show()
    assert form.model_list.isEditable()
    assert form.model is form.model_list.lineEdit()
    assert form.refresh_models.text() == "Refresh"
    form.load({"provider_backend": "cloud", "cloud_model": "kept-id"}, {}, owner_uid="")
    assert form.model.text() == "kept-id"
    form.apply_model_list(["groq/one", "groq/two", "kept-id"], "")
    assert [form.model_list.itemText(i) for i in range(form.model_list.count())] == [
        "groq/one",
        "groq/two",
        "kept-id",
    ]
    assert form.model.text() == "kept-id"
    assert not form.has_unsaved()
    form.model.setText("custom-id")
    form.apply_model_list(["groq/one", "groq/two"], "ignored-until-shown")
    assert form.model.text() == "custom-id"
    assert form.model_error.isVisible()
    assert form.model_error.text() == "ignored-until-shown"
    form.apply_model_list(["groq/one"], "")
    assert not form.model_error.isVisible()
    form.model.setText("no model saved")
    sent = form.values()
    assert sent["cloud_model"] == ""
    form.model_key.setText(_FAKE_SECRET)
    assert form.typed_slot_key() == _FAKE_SECRET
    form.provider.setCurrentIndex(form.provider.findData("ollama"))
    assert form.typed_slot_key() == ""
    assert form.model_list.count() == 0
    assert form.model_error.text() == ""


def test_provider_change_fills_from_cache_and_refresh_is_off_thread(qtbot):
    client = _Quiet()
    client.calls = []

    def eche_settings_read():
        return {"ok": True, "values": {"provider_backend": "cloud", "cloud_model": "kept-id"}, "secrets_set": {}}

    def eche_models(slot, *, refresh=False, key=""):
        client.calls.append({"slot": slot, "refresh": bool(refresh), "key": key})
        if refresh:
            return {"ok": True, "models": ["groq/fresh"], "error": ""}
        return {"ok": True, "models": ["groq/cached", "kept-id"], "error": ""}

    client.eche_settings_read = eche_settings_read
    client.eche_models = eche_models
    window = _window(qtbot, client)
    form = window.eche_panel.settings_form
    window.main_tabs.setCurrentWidget(window.eche_page)
    qtbot.waitUntil(lambda: form.model.text() == "kept-id", timeout=3000)
    qtbot.waitUntil(lambda: form.model_list.count() >= 2, timeout=3000)
    assert [form.model_list.itemText(i) for i in range(form.model_list.count())] == [
        "groq/cached",
        "kept-id",
    ]
    assert form.model.text() == "kept-id"
    assert client.calls and client.calls[0]["refresh"] is False
    assert client.calls[0]["key"] == ""
    form.model_key.setText(_FAKE_SECRET)
    form.refresh_models.click()
    qtbot.waitUntil(lambda: any(row["refresh"] for row in client.calls), timeout=3000)
    qtbot.waitUntil(lambda: "groq/fresh" in [
        form.model_list.itemText(i) for i in range(form.model_list.count())
    ], timeout=3000)
    refresh_calls = [row for row in client.calls if row["refresh"]]
    assert refresh_calls[-1]["slot"] == "cloud"
    assert refresh_calls[-1]["key"] == _FAKE_SECRET
    assert form.model.text() == "kept-id"
    dumped = json.dumps({"calls": [{k: v for k, v in row.items() if k != "key"} for row in client.calls]})
    # the UI keeps the typed key in the secret box only; the error label must not show it
    assert _FAKE_SECRET not in form.model_error.text()


def test_reasoning_toggle_supports_llamacpp_and_quick_header_sync(qtbot):
    form = EcheSettings()
    qtbot.addWidget(form)
    form.load({"provider_backend": "llamacpp", "llamacpp_model": "atomic_qwen4", "reasoning_ollama": ""})
    assert form.reasoning.isHidden() is False
    assert form.reasoning.isChecked() is False

    form.reasoning.setChecked(True)
    assert form.values() == {"reasoning_ollama": "1"}

    # Switching to ollama keeps the shared reasoning_ollama value in sync
    idx_ollama = form.provider.findData("ollama")
    form.provider.setCurrentIndex(idx_ollama)
    assert form.reasoning.isChecked() is True
    assert form.values()["reasoning_ollama"] == "1"

    # Quick header toggle on EchePanel saves live through client.eche_settings
    client = _Quiet()
    client.eche_calls = []
    client.eche_settings = lambda changes: client.eche_calls.append(dict(changes)) or {"ok": True}
    window = _window(qtbot, client)
    panel = window.eche_panel
    panel.settings_form.load({"provider_backend": "llamacpp", "llamacpp_model": "atomic_qwen4", "reasoning_ollama": "0"})
    panel._refresh_backend()
    assert panel.reasoning_toggle.isChecked() is False

    panel.reasoning_toggle.setChecked(True)
    qtbot.waitUntil(lambda: bool(client.eche_calls), timeout=3000)
    assert client.eche_calls[-1] == {"reasoning_ollama": "1"}
    assert panel.settings_form.reasoning.isChecked() is True
