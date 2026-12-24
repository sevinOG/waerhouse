"""Optional Lab packages. They are not part of the base install.

Windows pip uses this app's interpreter. WSL pip runs inside the distro and
does not call the Windows interpreter. Torch is installed only when it is
missing, and then only as a CPU wheel. An AMD or CUDA torch already in the
venv is left alone.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys

PACKAGES = (
    "mergekit",
    "pyyaml",
    "transformers",
    "safetensors",
    "sentencepiece",
    "accelerate",
    "peft",
    "datasets",
)
_SPEC = {"pyyaml": "yaml"}
WSL_PACKAGES = (
    "torch",
    "peft",
    "transformers",
    "accelerate",
    "datasets",
    "safetensors",
    "sentencepiece",
)


def _find(name: str, finder=None):
    spec = _SPEC.get(name, name)
    if finder is not None:
        return finder(spec)
    return importlib.util.find_spec(spec)


def torch_present(finder=None) -> bool:
    """True when torch can be found. This does not import torch."""
    return _find("torch", finder) is not None


def missing_packages(finder=None) -> list[str]:
    return [name for name in PACKAGES if _find(name, finder) is None]


def extras_disk_note(finder=None) -> str:
    if torch_present(finder):
        return "About 1 GB for the Lab packages, plus 1 GB free. The torch already installed is left as it is. This is an estimate."
    return "About 3 GB for a CPU torch wheel and the Lab packages, plus 1 GB free. This is an estimate."


def windows_pip_plan(finder=None) -> list[list[str]]:
    """Pip argv lists for sys.executable. No shell."""
    commands = []
    if not torch_present(finder):
        commands.append([sys.executable, "-m", "pip", "install", "--no-cache-dir", "torch"])
    missing = missing_packages(finder)
    if missing:
        commands.append([sys.executable, "-m", "pip", "install", "--no-cache-dir", *missing])
    return commands


def wsl_pip_plan(distro: str, python: str = "python3") -> list[str]:
    """Pip inside the distro. This argv never starts with the Windows interpreter."""
    name = str(distro or "").strip()
    if not name or any(ch in name for ch in "\\/;&|$`<>\n\r"):
        raise ValueError("Pick a WSL distro from the list.")
    exe = "python3" if python != "python" else "python"
    return ["wsl.exe", "-d", name, "--", exe, "-m", "pip", "install", "--no-cache-dir", *WSL_PACKAGES]


def _stream(argv: list[str], progress, popen) -> int:
    from waerhouse.winproc import hidden_kwargs

    proc = popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        shell=False,
        **hidden_kwargs(),
    )
    try:
        stream = getattr(proc, "stdout", None)
        if stream is not None:
            for line in stream:
                if progress is not None:
                    progress(str(line).rstrip("\n"))
        code = proc.wait(timeout=3600)
        return int(code or 0)
    except Exception as exc:
        try:
            proc.kill()
        except Exception:
            pass
        if progress is not None:
            progress(type(exc).__name__)
        return 1


def install_windows(progress=None, *, popen=None, finder=None) -> tuple[bool, str]:
    """Pip Lab extras into this app's venv. Returns (ok, notice)."""
    commands = windows_pip_plan(finder)
    if not commands:
        return True, "Lab extras are already installed."
    runner = popen or subprocess.Popen
    for argv in commands:
        if progress is not None:
            progress(" ".join(argv))
        code = _stream(argv, progress, runner)
        if code != 0:
            return False, "The install failed. See the lines above and try again."
    return True, "Restart Waerhouse to use the new packages."


def install_wsl(distro: str, progress=None, *, popen=None) -> tuple[bool, str]:
    """Pip training extras inside the WSL distro. Does not pip into the Windows venv."""
    try:
        argv = wsl_pip_plan(distro)
    except ValueError as exc:
        return False, str(exc)
    if progress is not None:
        progress(" ".join(argv))
    code = _stream(argv, progress, popen or subprocess.Popen)
    if code != 0:
        return False, "The WSL install failed. See the lines above and try again."
    return True, "WSL training extras are installed in that distro. The Windows app was not changed."
