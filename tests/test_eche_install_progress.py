"""Eche install/update progress, logging, already-up-to-date and running checks."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from waerhouse.eche import install as inst


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files():
    return {"requirements.txt": b"pkg==1\n", "core/__init__.py": b"", "core/app.py": b"print('ok')\n"}


def _pin(files, commit):
    return {
        "repo": "sevinOG/eche", "commit": commit, "subdir": "eche_source",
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
    args = dict(pin=_pin(files, commit), download=lambda _u: _zip(commit, files), pip=lambda *a: None,
                pins_ok=lambda *a: "", make_venv=_venv, audit=lambda *a, **k: None)
    args.update(kw)
    return inst.install(home, **args)


def _mark_gui(home, commit):
    gui = home / "eche" / f"backend-{commit[:12]}" / "gui"
    gui.mkdir(parents=True, exist_ok=True)
    (gui / "hosted.py").write_text("# gui\n", encoding="utf-8")


def test_progress_steps_are_reported(tmp_path):
    lines = []
    commit = "d" * 40
    res = _do_install(tmp_path, commit, progress=lambda line, pct=None: lines.append(line))
    assert res["outcome"] == "ok"
    for step in ("Downloading…", "Installing packages…", "Swapping in…", "Done"):
        assert step in lines, (step, lines)
    assert lines.index("Downloading…") < lines.index("Installing packages…") < lines.index("Swapping in…")


def test_already_current_does_not_reinstall(tmp_path):
    commit = "e" * 40
    _do_install(tmp_path, commit)
    _mark_gui(tmp_path, commit)
    calls = []

    def download(_u):
        calls.append("download")
        raise AssertionError("should not download")

    lines = []
    res = _do_install(tmp_path, commit, download=download, progress=lambda l, p=None: lines.append(l),
                      eche_running=lambda: True)
    assert res["outcome"] == "current"
    assert res["line"] == "Eche is already up to date (eeeeeee)."
    assert calls == []


def test_current_commit_without_gui_still_installs(tmp_path):
    commit = "e" * 40
    _do_install(tmp_path, commit)
    res = _do_install(tmp_path, commit)
    assert res["outcome"] == "ok"


def test_running_eche_refuses_before_download(tmp_path):
    old = "a" * 40
    _do_install(tmp_path, old)
    calls = []
    with pytest.raises(inst.InstallError) as err:
        _do_install(tmp_path, "b" * 40, eche_running=lambda: True,
                    download=lambda _u: calls.append(1))
    assert "Stop Eche" in err.value.line
    assert calls == []


def test_running_same_commit_missing_gui_refuses_early(tmp_path):
    commit = "c" * 40
    _do_install(tmp_path, commit)
    with pytest.raises(inst.InstallError) as err:
        _do_install(tmp_path, commit, eche_running=lambda: True)
    assert "Stop Eche before updating" in err.value.line


@pytest.mark.skipif(os.name == "nt", reason="uses /proc")
def test_process_running_from_venv_is_detected(tmp_path):
    commit = "c" * 40
    _do_install(tmp_path, commit)
    venv = tmp_path / "eche" / f"venv-{commit[:12]}"
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], cwd=str(venv))
    try:
        time.sleep(0.3)
        assert inst.dirs_in_use([venv])
        with pytest.raises(inst.InstallError) as err:
            _do_install(tmp_path, commit, force=True)
        assert "Stop Eche before updating" in err.value.line
    finally:
        proc.kill()
        proc.wait()
    assert not inst.dirs_in_use([venv])


def test_failure_logs_underlying_exception_and_gives_reason(tmp_path, monkeypatch):
    logged = []
    from waerhouse import worker_log

    monkeypatch.setattr(worker_log, "log", lambda event, text="", **f: logged.append((event, text, f)))

    def download(_u):
        raise PermissionError(13, "Access is denied", "venv")

    with pytest.raises(inst.InstallError) as err:
        _do_install(tmp_path, "f" * 40, download=download)
    assert "in use" in err.value.line
    assert logged and logged[0][0] == "eche_install_failed"
    assert "PermissionError" in logged[0][1]
    assert "Traceback" in logged[0][1]


def test_failure_log_redacts_secrets(tmp_path, monkeypatch):
    logged = []
    from waerhouse import worker_log
    from waerhouse.safety import audit

    monkeypatch.setattr(worker_log, "log", lambda event, text="", **f: logged.append(text))
    audit.register_secret("supersecrettoken123")
    try:
        def download(_u):
            raise RuntimeError("bad supersecrettoken123 Bearer abc.def")

        with pytest.raises(inst.InstallError):
            _do_install(tmp_path, "f" * 40, download=download)
    finally:
        audit.forget_secret("supersecrettoken123")
    assert logged and "supersecrettoken123" not in logged[0]
    assert "abc.def" not in logged[0]


def test_concurrent_install_is_refused(tmp_path):
    gate = threading.Event()
    release = threading.Event()
    commit = "a" * 40

    def slow(_u):
        gate.set()
        release.wait(10)
        return _zip(commit, _files())

    errors = []

    def first():
        try:
            _do_install(tmp_path, commit, download=slow)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=first)
    t.start()
    assert gate.wait(5)
    assert inst.install_running()
    with pytest.raises(inst.InstallError) as err:
        _do_install(tmp_path, commit)
    assert err.value.line == inst._BUSY
    release.set()
    t.join(10)
    assert not errors
    assert not inst.install_running()


def test_job_status_has_progress_fields(tmp_path):
    job = inst.InstallJob(tmp_path, pin=_pin(_files(), "a" * 40), download=lambda _u: _zip("a" * 40, _files()),
                          pip=lambda *a: None, pins_ok=lambda *a: "", make_venv=_venv, audit=lambda *a, **k: None)
    job.start()
    job._thread.join(20)
    row = job.status()
    assert row["phase"] == "finished" and row["ok"] and row["percent"] == 100
    assert row["outcome"] == "ok"
    assert row["line"].startswith("Eche is installed")


def test_job_failure_reports_reason(tmp_path, monkeypatch):
    from waerhouse import worker_log

    monkeypatch.setattr(worker_log, "log", lambda *a, **k: None)

    def download(_u):
        raise zipfile.BadZipFile("bad")

    job = inst.InstallJob(tmp_path, pin=_pin(_files(), "a" * 40), download=download,
                          pip=lambda *a: None, pins_ok=lambda *a: "", make_venv=_venv, audit=lambda *a, **k: None)
    job.start()
    job._thread.join(20)
    row = job.status()
    assert row["phase"] == "failed"
    assert "damaged" in row["error"]
