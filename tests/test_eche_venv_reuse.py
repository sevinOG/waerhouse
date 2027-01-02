"""Eche update reuses the installed venv when the requirements are unchanged."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path

from waerhouse.eche import install as inst
from waerhouse.eche.paths import backend_dir, current_file, previous_file, venv_dir


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(req: bytes = b"pkg==1\n"):
    return {"requirements.txt": req, "core/__init__.py": b"", "core/app.py": b"print('ok')\n"}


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


def _py(venv: Path) -> Path:
    folder, name = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return venv / folder / name


def _install(home, commit, files, **kw):
    calls = kw.pop("calls")

    def fake_run(cmd, *a, **k):
        # `python -m venv <dir>`: create a stub interpreter and record the build.
        calls.append("venv")
        p = _py(Path(cmd[-1]))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

        class R:
            returncode = 0
            stderr = b""
        return R()

    real = inst.subprocess.run
    inst.subprocess.run = fake_run
    try:
        return inst.install(
            home,
            pin=_pin(files, commit),
            download=lambda _u: _zip(commit, files),
            pip=lambda *a: calls.append("pip"),
            pins_ok=lambda *a: "",
            audit=lambda *a, **k: None,
            prewarm=lambda _p: {"ok": True},
            **kw,
        )
    finally:
        inst.subprocess.run = real


def test_same_requirements_reuse_venv_and_keep_rollback(tmp_path):
    a, b = "a" * 40, "b" * 40
    calls: list[str] = []
    assert _install(tmp_path, a, _files(), calls=calls)["outcome"] == "ok"
    assert calls == ["venv", "pip"]
    old_py = _py(venv_dir(tmp_path, a[:12]))
    (old_py.parent.parent / "marker.txt").write_text("from a", encoding="utf-8")

    calls.clear()
    lines: list[str] = []
    res = _install(tmp_path, b, _files(), calls=calls, progress=lambda line, pct=None: lines.append(line))
    assert res["outcome"] == "ok"
    assert calls == []  # no new venv, no pip
    assert any("Reusing the existing environment" in line for line in lines)
    new_venv = venv_dir(tmp_path, b[:12])
    assert (new_venv / "marker.txt").read_text(encoding="utf-8") == "from a"
    assert _py(new_venv).is_file()
    # The old venv stays for rollback, and the pointers are as before.
    assert old_py.is_file()
    assert current_file(tmp_path).read_text(encoding="utf-8").strip() == b[:12]
    assert previous_file(tmp_path).read_text(encoding="utf-8").strip() == a[:12]
    assert inst.rollback(tmp_path) == a[:12]
    assert current_file(tmp_path).read_text(encoding="utf-8").strip() == a[:12]


def test_changed_requirements_build_fresh_venv(tmp_path):
    a, b = "a" * 40, "b" * 40
    calls: list[str] = []
    _install(tmp_path, a, _files(), calls=calls)
    calls.clear()
    res = _install(tmp_path, b, _files(b"pkg==2\n"), calls=calls)
    assert res["outcome"] == "ok"
    assert calls == ["venv", "pip"]
    assert _py(venv_dir(tmp_path, a[:12])).is_file()
