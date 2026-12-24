"""End-user installer (installer/). Runs on Linux and Windows; nothing touches a real install."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from installer.src.core import install as install_mod  # noqa: E402
from installer.src.core import layout, uninstall as uninstall_mod  # noqa: E402
from installer.src.core.payload import (  # noqa: E402
    build_payload,
    is_model_file,
    runtime_requirements,
    wanted,
)


def load_launcher():
    loader = SourceFileLoader("launch_waerhouse", str(ROOT / "installer" / "launch_waerhouse.pyw"))
    spec = importlib.util.spec_from_loader("launch_waerhouse", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


GIT = (ROOT / ".git").exists()


def test_payload_filter_rules():
    assert wanted("waerhouse/__main__.py")
    assert wanted("mobile_web/index.html")
    assert wanted("README.md")
    assert not wanted("tests/test_installer.py")
    assert not wanted("android/app/build.gradle")
    assert not wanted("shots/desktop_trading_ai_picker.png")
    assert not wanted("mobile_web/dev/mock_server.py")
    assert not wanted("RUN.bat") and not wanted("UPDATE.bat")
    assert not wanted("waerhouse/models/thing.bin")
    assert not wanted("waerhouse/runtime/model.gguf")
    assert is_model_file("x/y.safetensors")
    assert not is_model_file("waerhouse/localgen/lipsync/mel_filters.npz")


def test_runtime_requirements_have_no_test_packages():
    text = runtime_requirements(ROOT)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    assert any(ln.lower().startswith("pyside6") for ln in lines)
    assert not any(ln.lower().startswith("pytest") for ln in lines)


@pytest.mark.skipif(not GIT, reason="needs a git checkout")
def test_payload_contents(tmp_path):
    out = tmp_path / "payload.zip"
    meta = build_payload(ROOT, out, {"launch_waerhouse.pyw": ROOT / "installer" / "launch_waerhouse.pyw"})
    assert meta["models_included"] is False
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
    assert "waerhouse/__main__.py" in names
    assert "mobile_web/index.html" in names
    assert "launch_waerhouse.pyw" in names
    assert "requirements-runtime.txt" in names
    assert not any(is_model_file(n) for n in names)
    assert not any(n.startswith(("tests/", "android/", "shots/", "waerhouse/trading/")) for n in names)
    assert "waerhouse/ui/trading_page.py" not in names
    assert "waerhouse/ui/ai_picker_panel.py" not in names
    assert "mobile_web/js/trading.js" not in names


def test_payload_from_exported_non_git_tree(tmp_path):
    src = tmp_path / "exported"
    (src / "waerhouse").mkdir(parents=True)
    (src / "waerhouse" / "__init__.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (src / "waerhouse" / "__main__.py").write_text("print('ok')\n", encoding="utf-8")
    (src / "waerhouse" / "trading").mkdir()
    (src / "waerhouse" / "trading" / "service.py").write_text("# dropped\n", encoding="utf-8")
    (src / "mobile_web").mkdir()
    (src / "mobile_web" / "index.html").write_text("<html></html>\n", encoding="utf-8")
    (src / "requirements.txt").write_text("PySide6\npytest\n", encoding="utf-8")
    out = tmp_path / "payload.zip"
    meta = build_payload(src, out)
    assert meta["public_build"] is True
    assert meta["models_included"] is False
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
    assert "waerhouse/__main__.py" in names
    assert "mobile_web/index.html" in names
    assert not any(n.startswith("waerhouse/trading/") for n in names)


def test_default_install_dir_is_per_user(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert layout.default_install_dir() == tmp_path / "Local" / "Programs" / "Waerhouse"
    assert layout.user_data_dir.__module__
    monkeypatch.delenv("WAERHOUSE_HOME", raising=False)
    assert layout.user_data_dir() == tmp_path / "Local" / "Waerhouse"


def test_no_hardcoded_user_paths():
    bad = ("c:\\users\\", "/home/")
    for path in list((ROOT / "installer").rglob("*")):
        if path.suffix.lower() in {".py", ".pyw", ".spec", ".txt", ".md", ".bat"} and path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace").lower()
            for needle in bad:
                assert needle not in text, f"{path} contains {needle}"


def test_launcher_public_build_default_on(monkeypatch, tmp_path):
    launcher = load_launcher()
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "")
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    assert launcher.apply_public_build(tmp_path) == "1"
    (tmp_path / "waerhouse_public.json").write_text(json.dumps({"public_build": False}), encoding="utf-8")
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    assert launcher.apply_public_build(tmp_path) == "0"
    (tmp_path / "waerhouse_public.json").write_text("not json", encoding="utf-8")
    monkeypatch.delenv("WAERHOUSE_PUBLIC_BUILD", raising=False)
    assert launcher.apply_public_build(tmp_path) == "1"
    monkeypatch.setenv("WAERHOUSE_PUBLIC_BUILD", "0")
    assert launcher.apply_public_build(tmp_path) == "0"


@pytest.fixture
def fake_profile(monkeypatch, tmp_path):
    local = tmp_path / "Local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setenv("WAERHOUSE_INSTALLER_DESKTOP", str(tmp_path / "Desktop"))
    monkeypatch.setenv("WAERHOUSE_INSTALLER_STARTMENU", str(tmp_path / "StartMenu"))
    monkeypatch.delenv("WAERHOUSE_HOME", raising=False)
    monkeypatch.setenv("WAERHOUSE_INSTALLER_PYTHON", sys.executable)
    return tmp_path


def _install(target: Path, **kw) -> tuple[bool, list[str]]:
    lines: list[str] = []
    opts = install_mod.InstallOptions(install_dir=str(target), skip_packages=True, allow_python_download=False, **kw)
    ok = install_mod.Installer(lines.append, lambda p, m: None).install(opts)
    return ok, lines


@pytest.mark.skipif(not GIT, reason="needs a git checkout")
def test_install_then_uninstall_keeps_user_data(fake_profile):
    target = layout.default_install_dir()
    ok, lines = _install(target)
    assert ok, "\n".join(lines)
    assert (target / "waerhouse" / "__main__.py").is_file()
    assert (target / "mobile_web" / "index.html").is_file()
    assert (target / "launch_waerhouse.pyw").is_file()
    assert json.loads((target / "waerhouse_public.json").read_text())["public_build"] is True
    manifest = json.loads((target / install_mod.MANIFEST_NAME).read_text())
    assert manifest["public_build"] is True
    links = layout.shortcut_paths()
    for key in ("desktop", "start_menu", "uninstall"):
        assert links[key].is_file(), key
    if os.name == "nt":
        # Real .lnk: read the target back through WScript.Shell.
        ps = (
            "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('"
            + str(links["desktop"]).replace("'", "''")
            + "'); Write-Output $s.TargetPath; Write-Output $s.Arguments"
        )
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
        assert "pythonw.exe" in out.stdout.lower(), out.stdout + out.stderr
        assert "launch_waerhouse.pyw" in out.stdout
    else:
        assert "launch_waerhouse.pyw" in links["desktop"].read_text()
    env = target / ".venv"
    assert env.is_dir()
    assert not any(p.suffix.lower() == ".gguf" for p in target.rglob("*"))

    data = layout.user_data_dir()
    data.mkdir(parents=True, exist_ok=True)
    (data / "profile.json").write_text("{}", encoding="utf-8")

    assert uninstall_mod.Uninstaller().uninstall(target)
    assert not target.exists()
    assert not links["desktop"].exists()
    assert not links["start_menu"].parent.exists() or not links["start_menu"].exists()
    assert (data / "profile.json").is_file()


@pytest.mark.skipif(not GIT, reason="needs a git checkout")
def test_uninstall_can_remove_user_data(fake_profile):
    target = layout.default_install_dir()
    ok, lines = _install(target, public_build=False)
    assert ok, "\n".join(lines)
    assert json.loads((target / "waerhouse_public.json").read_text())["public_build"] is False
    data = layout.user_data_dir()
    data.mkdir(parents=True, exist_ok=True)
    (data / "x").write_text("x")
    assert uninstall_mod.Uninstaller().uninstall(target, remove_user_data=True)
    assert not target.exists()
    assert not data.exists()


def test_refuses_non_empty_foreign_folder(fake_profile, tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "mine.txt").write_text("keep")
    with pytest.raises(RuntimeError):
        install_mod.check_install_dir(foreign)
    assert not uninstall_mod.Uninstaller().uninstall(foreign)
    assert (foreign / "mine.txt").is_file()


def test_refuses_data_folder(fake_profile):
    with pytest.raises(RuntimeError):
        install_mod.check_install_dir(layout.user_data_dir())


def test_cli_version():
    out = subprocess.run(
        [sys.executable, str(ROOT / "installer" / "run_installer.py"), "--version"],
        capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0
    assert out.stdout.strip()


def test_workflow_builds_artifact_without_release():
    wf = ROOT / ".github" / "workflows" / "installer.yml"
    text = wf.read_text(encoding="utf-8")
    assert "windows-latest" in text
    assert "upload-artifact" in text
    assert "contents: read" in text
    assert "action-gh-release" not in text and "softprops" not in text and "gh release" not in text
