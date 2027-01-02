"""Tests for Eche install-time voice pre-warm and embedded GUI module reload."""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QLabel, QWidget

from waerhouse.eche import install as inst
from waerhouse.ui import eche_panel


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files():
    return {"requirements.txt": b"pkg==1\n", "core/__init__.py": b"", "core/app.py": b"print('ok')\n"}


def _pin(files, commit):
    return {
        "repo": "sevinOG/eche",
        "commit": commit,
        "subdir": "eche_source",
        "exclude": ["gui", "tests", "scripts", "*.bat", "build_exe.spec"],
        "files_sha256": {rel: _sha(data) for rel, data in files.items()},
    }


def _zip(commit, files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.comment = commit.encode()
        for rel, data in files.items():
            archive.writestr(f"eche-{commit}/eche_source/{rel}", data)
        archive.writestr(f"eche-{commit}/eche_source/gui/hosted.py", b"# gui\n")
    return buf.getvalue()


def _venv(path):
    folder, name = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    p = Path(path) / folder / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def _do_install(home, commit, **kw):
    files = _files()
    args = dict(
        pin=_pin(files, commit),
        download=lambda _u: _zip(commit, files),
        pip=lambda *a: None,
        pins_ok=lambda *a: "",
        make_venv=_venv,
        audit=lambda *a, **k: None,
    )
    args.update(kw)
    return inst.install(home, **args)


def test_install_runs_prewarm_at_final_venv_path_with_progress(tmp_path):
    commit = "1" * 40
    lines: list[str] = []
    prewarm_calls: list[str] = []

    def fake_prewarm(py_path: str):
        prewarm_calls.append(py_path)
        assert ".new" not in py_path
        assert f"venv-{commit[:12]}" in py_path
        assert Path(py_path).is_file()
        return {"ok": True}

    res = _do_install(
        tmp_path,
        commit,
        progress=lambda line, pct=None: lines.append(line),
        prewarm=fake_prewarm,
    )
    assert res["outcome"] == "ok"
    assert len(prewarm_calls) == 1
    assert inst._PREWARM_LINE in lines
    assert lines.index("Swapping in…") < lines.index(inst._PREWARM_LINE) < lines.index("Done")


def test_install_succeeds_when_prewarm_raises(tmp_path):
    commit = "2" * 40

    def boom(_py_path: str):
        raise RuntimeError("prewarm exploded")

    res = _do_install(tmp_path, commit, prewarm=boom)
    assert res["outcome"] == "ok"


def test_default_prewarm_runs_subprocess_and_handles_timeout(monkeypatch):
    seen = []
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        seen.append((cmd, kwargs))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy_run)
    res = inst._default_prewarm(sys.executable, timeout=30.0)
    assert res["ok"] is True
    assert seen[0][0][0] == sys.executable
    assert seen[0][0][1] == "-c"
    assert "numpy" in seen[0][0][2]

    def fake_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="python", timeout=1.0)

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    res2 = inst._default_prewarm(sys.executable, timeout=1.0)
    assert res2["ok"] is False
    assert res2["reason"] == "timeout"


def _make_fake_backend(root: Path, version_tag: str) -> None:
    (root / "gui").mkdir(parents=True, exist_ok=True)
    (root / "core").mkdir(parents=True, exist_ok=True)
    (root / "voice").mkdir(parents=True, exist_ok=True)
    (root / "gui" / "__init__.py").write_text("", encoding="utf-8")
    (root / "core" / "__init__.py").write_text("", encoding="utf-8")
    (root / "voice" / "__init__.py").write_text("", encoding="utf-8")
    (root / "core" / "client.py").write_text(f'TAG = "{version_tag}"\n', encoding="utf-8")
    (root / "voice" / "stt.py").write_text(f'TAG = "{version_tag}"\n', encoding="utf-8")
    (root / "gui" / "hosted.py").write_text(
        f"""
from dataclasses import dataclass
from PySide6.QtWidgets import QLabel, QWidget
from core import client as _client
from voice import stt as _stt

BACKEND_TAG = "{version_tag}"
CLIENT_TAG = _client.TAG
STT_TAG = _stt.TAG

@dataclass
class HostAdapter:
    start_bot: object = None
    stop_bot: object = None
    send_command: object = None
    read_settings: object = None
    save_settings: object = None
    list_models: object = None
    voice_request: object = None
    voice_runner: object = None
    install_backend: object = None
    update_backend: object = None
    stop_and_update_backend: object = None
    rollback_backend: object = None
    refresh_versions: object = None
    backend_root: object = None
    run_async: object = None

class FakeEmbedded(QWidget):
    def __init__(self, adapter, parent=None):
        super().__init__(parent)
        self.tag = BACKEND_TAG
        self.loading = QLabel("")
        self.run_button = QLabel("")
        self.stop_button = QLabel("")
        self.default_tools_box = QLabel("")
        self.admin_tools_box = QLabel("")
        self.settings_window = QWidget()
        self.settings_window_closed = False
        orig_close = self.settings_window.close
        def _close():
            self.settings_window_closed = True
            return orig_close()
        self.settings_window.close = _close
        self.settings_window.load_from_host = lambda *a, **k: None

def create_embedded_widget(adapter, parent=None):
    return FakeEmbedded(adapter, parent=parent)
""",
        encoding="utf-8",
    )


def test_load_eche_hosted_module_purges_old_modules_and_sys_path(tmp_path):
    b1 = tmp_path / "backend-aaaaaaaaaaaa"
    b2 = tmp_path / "backend-bbbbbbbbbbbb"
    _make_fake_backend(b1, "v1")
    _make_fake_backend(b2, "v2")

    orig_path = list(sys.path)
    orig_loaded = getattr(eche_panel._load_eche_hosted_module, "_loaded_root", None)
    try:
        mod1 = eche_panel._load_eche_hosted_module(b1, force=True)
        assert mod1.BACKEND_TAG == "v1"
        assert mod1.CLIENT_TAG == "v1"
        assert mod1.STT_TAG == "v1"
        assert str(b1.resolve()) in sys.path

        mod2 = eche_panel._load_eche_hosted_module(b2)
        assert mod2.BACKEND_TAG == "v2"
        assert mod2.CLIENT_TAG == "v2"
        assert mod2.STT_TAG == "v2"
        assert str(b2.resolve()) == sys.path[0]
        assert str(b1.resolve()) not in sys.path

        # force=True reloads even when backend path did not change
        (b2 / "core" / "client.py").write_text('TAG = "v2-patched"\n', encoding="utf-8")
        mod2b = eche_panel._load_eche_hosted_module(b2, force=True)
        assert mod2b.CLIENT_TAG == "v2-patched"
    finally:
        for mod_name in list(sys.modules):
            if any(mod_name == p or mod_name.startswith(f"{p}.") for p in eche_panel._ECHE_BACKEND_PACKAGES):
                sys.modules.pop(mod_name, None)
        sys.path[:] = orig_path
        eche_panel._load_eche_hosted_module._loaded_root = orig_loaded


def test_eche_panel_after_backend_change_remounts_and_closes_old_settings(qtbot, tmp_path, monkeypatch):
    home = tmp_path / "home"
    b1 = home / "eche" / "backend-aaaaaaaaaaaa"
    b2 = home / "eche" / "backend-bbbbbbbbbbbb"
    _make_fake_backend(b1, "v1")
    _make_fake_backend(b2, "v2")
    (home / "eche" / "current.txt").write_text("aaaaaaaaaaaa\n", encoding="utf-8")

    monkeypatch.delenv("WAERHOUSE_ECHE_SOURCE_DIR", raising=False)
    monkeypatch.setattr(eche_panel.EchePanel, "_eche_home", lambda self: home)

    orig_path = list(sys.path)
    orig_loaded = getattr(eche_panel._load_eche_hosted_module, "_loaded_root", None)
    try:
        panel = eche_panel.EchePanel()
        qtbot.addWidget(panel)
        assert panel._embedded is not None
        assert panel._embedded.tag == "v1"
        old_embedded = panel._embedded

        # Simulate update switching current.txt to b2
        (home / "eche" / "current.txt").write_text("bbbbbbbbbbbb\n", encoding="utf-8")
        panel._after_backend_change()

        assert old_embedded.settings_window_closed is True
        assert panel._embedded is not None
        assert panel._embedded.tag == "v2"
        assert panel._mounted_root == b2
    finally:
        for mod_name in list(sys.modules):
            if any(mod_name == p or mod_name.startswith(f"{p}.") for p in eche_panel._ECHE_BACKEND_PACKAGES):
                sys.modules.pop(mod_name, None)
        sys.path[:] = orig_path
        eche_panel._load_eche_hosted_module._loaded_root = orig_loaded
