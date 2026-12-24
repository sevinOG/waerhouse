"""Lab extras pip into this app. WSL extras pip into the distro."""

from __future__ import annotations

import sys

from waerhouse.lab.deps import install_windows, install_wsl, windows_pip_plan, wsl_pip_plan


def _finder(present):
    def finder(name):
        return object() if name in present else None

    return finder


def test_windows_plan_uses_this_interpreter_and_skips_an_existing_torch():
    plan = windows_pip_plan(_finder({"torch"}))
    assert plan
    assert plan[0][0] == sys.executable
    assert plan[0][1:4] == ["-m", "pip", "install"]
    assert "torch" not in plan[0]
    assert "mergekit" in plan[0]


def test_windows_plan_adds_a_cpu_torch_when_it_is_missing():
    plan = windows_pip_plan(_finder(set()))
    assert plan[0][-1] == "torch"
    assert "--index-url" not in plan[0]
    assert plan[1][0] == sys.executable


class _Popen:
    def __init__(self, argv, **kwargs):
        self.argv = list(argv)
        self.kwargs = kwargs
        self.stdout = ["installed\n"]
        type(self).seen.append((list(argv), kwargs.get("shell")))

    seen: list = []

    def wait(self, timeout=None):
        return 0

    def kill(self):
        return None


def test_install_windows_popen_is_shell_false(monkeypatch):
    _Popen.seen = []
    monkeypatch.setattr("waerhouse.lab.deps.subprocess.Popen", _Popen)
    ok, notice = install_windows(finder=_finder({"torch"}))
    assert ok and "Restart" in notice
    argv, shell = _Popen.seen[0]
    assert shell is False
    assert argv[0] == sys.executable
    assert argv[1:4] == ["-m", "pip", "install"]


def test_wsl_install_does_not_pip_the_windows_venv(monkeypatch):
    _Popen.seen = []
    monkeypatch.setattr("waerhouse.lab.deps.subprocess.Popen", _Popen)
    argv = wsl_pip_plan("Ubuntu")
    assert argv[0] == "wsl.exe"
    assert sys.executable not in argv
    assert "bash" not in argv
    ok, notice = install_wsl("Ubuntu")
    assert ok and "Windows app was not changed" in notice
    ran, shell = _Popen.seen[0]
    assert shell is False
    assert ran[0] == "wsl.exe"
    assert sys.executable not in ran
    assert "-c" not in ran
