"""Eche's own window from the managed install: gui/ files, launch command, one bot at a time."""

from __future__ import annotations

import io
import json
import os
import subprocess
import zipfile
from pathlib import Path

import pytest

from waerhouse.eche import gui_app
from waerhouse.eche import install as installer
from waerhouse.eche.paths import backend_dir, current_file, eche_root, venv_dir

SHA = "a" * 40
SHORT = SHA[:12]


def _archive(extra_gui=True) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        root = f"eche-{SHA}/eche_source/"
        z.writestr(root + "eche_app.py", "# app\n")
        z.writestr(root + "core/bot.py", "# bot\n")
        if extra_gui:
            z.writestr(root + "gui/__init__.py", "")
            z.writestr(root + "gui/main.py", "# gui\n")
            z.writestr(root + "gui/widgets/logpane.py", "# w\n")
            z.writestr(root + "gui/RUN.bat", "echo no\n")
        z.comment = SHA.encode()
    return buf.getvalue()


def _managed(home: Path, with_gui=False) -> Path:
    backend = backend_dir(home, SHORT)
    (backend / "core").mkdir(parents=True)
    (backend / "eche_app.py").write_text("# app\n", encoding="utf-8")
    if with_gui:
        (backend / "gui").mkdir()
        (backend / "gui" / "main.py").write_text("# gui\n", encoding="utf-8")
    venv = venv_dir(home, SHORT) / ("Scripts" if os.name == "nt" else "bin")
    venv.mkdir(parents=True)
    (venv / ("pythonw.exe" if os.name == "nt" else "python")).write_text("", encoding="utf-8")
    eche_root(home).mkdir(parents=True, exist_ok=True)
    current_file(home).write_text(SHORT, encoding="utf-8")
    return backend


def test_existing_install_gets_gui_from_the_same_commit(tmp_path):
    backend = _managed(tmp_path)
    assert not gui_app.gui_present(backend)
    urls = []

    def download(url):
        urls.append(url)
        return _archive()

    gui_app.ensure_gui(tmp_path, download=download)
    assert urls == [f"https://github.com/sevinOG/eche/archive/{SHORT}.zip"]
    assert (backend / "gui" / "main.py").is_file()
    assert (backend / "gui" / "widgets" / "logpane.py").is_file()
    assert not (backend / "gui" / "RUN.bat").exists()


def test_gui_from_a_different_commit_is_refused(tmp_path):
    backend = _managed(tmp_path)
    other = io.BytesIO()
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("eche-" + "b" * 40 + "/eche_source/gui/main.py", "x")
    with pytest.raises(gui_app.GuiError):
        gui_app.ensure_gui(tmp_path, download=lambda url: other.getvalue())
    assert not (backend / "gui").exists()


def test_install_unpacks_gui_after_pin_check(tmp_path):
    blob = _archive()
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "eche_app.py").write_text("# app\n", encoding="utf-8")
    gui_app.add_gui_from_archive(staging, blob, SHA)
    assert (staging / "gui" / "main.py").is_file()
    with pytest.raises(gui_app.GuiError):
        gui_app.add_gui_from_archive(staging, blob, "b" * 40)


def test_launch_uses_managed_pythonw_eche_app_and_hidden_flags(tmp_path, monkeypatch):
    backend = _managed(tmp_path, with_gui=True)
    calls = []

    class Proc:
        pid = 99

    monkeypatch.setattr(gui_app, "hidden_kwargs", lambda nt=None: {"creationflags": 0x08000000})
    monkeypatch.setenv("DISCORD_TOKEN", "should-not-be-passed")
    gui_app.launch_gui(tmp_path, popen=lambda argv, **kw: calls.append((argv, kw)) or Proc())
    argv, kw = calls[0]
    name = Path(argv[0]).name.lower()
    assert name != "python.exe"
    if os.name == "nt":
        assert name == "pythonw.exe"
    assert "venv-" + SHORT in argv[0]
    assert argv[1] == str(backend / "eche_app.py") and "--bot" not in argv
    assert kw["creationflags"] == 0x08000000
    assert kw["cwd"] == str(backend)
    env = kw["env"]
    assert env["ECHE_RUNNING"] == "GUI"
    assert Path(env["ECHE_USER_ROOT"]) == eche_root(tmp_path) / "data"
    assert "DISCORD_TOKEN" not in env
    assert "localappdata" not in env["ECHE_POINTER_FILE"].lower() or "waerhouse" in env["ECHE_POINTER_FILE"].lower()


def test_window_state_tracks_open_window(tmp_path, monkeypatch):
    _managed(tmp_path)
    assert not gui_app.window_open(tmp_path)
    gui_app.write_state(tmp_path, pid=123, resume_hosted=True)
    monkeypatch.setattr(gui_app, "_pid_alive", lambda pid: pid == 123)
    assert gui_app.window_open(tmp_path)
    assert gui_app.read_state(tmp_path)["resume_hosted"] is True
    gui_app.clear_state(tmp_path)
    assert not gui_app.window_open(tmp_path)


def test_hosted_eche_refuses_to_start_while_window_is_open(tmp_path, monkeypatch):
    from waerhouse.eche import gui_app as g

    monkeypatch.setattr(g, "window_open", lambda home: True)
    from waerhouse.host.server import Host

    host = Host.__new__(Host)

    class Store:
        home = tmp_path

    host.store = Store()
    with pytest.raises(RuntimeError, match="window is open"):
        host.start_eche()


def test_window_lock_blocks_a_second_holder(tmp_path):
    _managed(tmp_path)
    first = gui_app.WindowLock(tmp_path)
    assert first.acquire()
    from waerhouse.eche.lock import DataLock
    from waerhouse.eche.paths import user_data_root

    other = DataLock(user_data_root(tmp_path))
    assert not other.acquire()
    first.release()
    assert other.acquire()
    other.release()


def test_gui_env_creates_managed_data_folder_so_eche_does_not_use_its_program_folder(tmp_path):
    backend = _managed(tmp_path, with_gui=True)
    from waerhouse.eche.paths import pointer_file, user_data_root

    assert not user_data_root(tmp_path).exists()
    env = gui_app.gui_env(tmp_path)
    assert user_data_root(tmp_path).is_dir()
    assert pointer_file(tmp_path).read_text(encoding="utf-8") == str(user_data_root(tmp_path))
    assert env["ECHE_USER_ROOT"] == str(user_data_root(tmp_path))
    assert backend not in Path(env["ECHE_USER_ROOT"]).parents
