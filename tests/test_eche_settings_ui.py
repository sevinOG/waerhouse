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
from waerhouse.ui.main_window import MainWindow

SETTINGS_SCRIPT = Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "runtime" / "waerhouse_eche_settings.py"
_FAKE_SECRET = "not-a-real-token"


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

    unknown = _run_helper(tmp_path, {"list_models": {"slot": "nope_unknown_slot", "refresh": True}}, data)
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

