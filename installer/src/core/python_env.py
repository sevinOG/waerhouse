"""Find or provide Python, create the app environment, and install requirements.

Order:
1. A Python 3.11+ already on the PC (``py -3``, ``python``, ``python3``). A private
   ``.venv`` is created in the install folder, the same layout RUN.bat uses.
2. Otherwise the official embeddable CPython is downloaded from python.org into
   ``<install>\\python`` and pip is bootstrapped with get-pip.py.

No models or model files are downloaded here.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .layout import (
    EMBED_PYTHON_URL,
    EMBED_PYTHON_VERSION,
    GET_PIP_URL,
    MIN_PYTHON,
    RUNTIME_REQUIREMENTS,
    is_windows,
)

Log = Callable[[str], None]


def hidden_kwargs() -> dict:
    """Keep child processes from flashing a console window on Windows."""
    if os.name == "nt":
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = 0
        return {"creationflags": 0x08000000, "startupinfo": info}
    return {}


def run_logged(cmd: list[str], log: Log, cwd: Path | None = None, timeout: float | None = None) -> int:
    log("> " + " ".join(('"' + c + '"') if " " in c else c for c in cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        **hidden_kwargs(),
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            log(line)
    return proc.wait(timeout=timeout)


def _probe(cmd: list[str]) -> tuple[int, int] | None:
    try:
        out = subprocess.run(
            cmd + ["-c", "import sys; print(sys.version_info[0], sys.version_info[1], sys.executable)"],
            capture_output=True,
            text=True,
            timeout=20,
            **hidden_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    parts = out.stdout.strip().split(" ", 2)
    try:
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return None


def find_system_python(log: Log = lambda m: None) -> list[str] | None:
    """Return a command prefix for a Python 3.11+ on this PC, or None."""
    candidates: list[list[str]] = []
    if is_windows():
        candidates += [["py", "-3"], ["python"], ["python3"]]
    else:
        candidates += [["python3"], ["python"]]
    override = os.environ.get("WAERHOUSE_INSTALLER_PYTHON", "").strip()
    if override:
        candidates.insert(0, [override])
    for cmd in candidates:
        if not Path(cmd[0]).is_file() and shutil.which(cmd[0]) is None:
            continue
        ver = _probe(cmd)
        if ver is None:
            continue
        # The Microsoft Store stub answers but is not a real Python; _probe fails on it.
        if ver >= MIN_PYTHON:
            log(f"Found Python {ver[0]}.{ver[1]}: {' '.join(cmd)}")
            return cmd
        log(f"Skipping {' '.join(cmd)}: Python {ver[0]}.{ver[1]} is older than 3.11")
    return None


@dataclass
class PythonEnv:
    kind: str  # "venv" or "embed"
    python: Path  # python.exe used to run the app with a console (pip, checks)
    pythonw: Path  # windowless interpreter used by the shortcuts

    def to_dict(self) -> dict:
        return {"kind": self.kind, "python": str(self.python), "pythonw": str(self.pythonw)}


def venv_env(install_dir: Path) -> PythonEnv:
    scripts = Path(install_dir) / ".venv" / ("Scripts" if is_windows() else "bin")
    exe = ".exe" if is_windows() else ""
    return PythonEnv("venv", scripts / f"python{exe}", scripts / f"pythonw{exe}")


def embed_env(install_dir: Path) -> PythonEnv:
    root = Path(install_dir) / "python"
    if is_windows():
        return PythonEnv("embed", root / "python.exe", root / "pythonw.exe")
    return PythonEnv("embed", root / "bin" / "python3", root / "bin" / "python3")


def existing_env(install_dir: Path) -> PythonEnv | None:
    for env in (venv_env(install_dir), embed_env(install_dir)):
        if env.python.is_file():
            return env
    return None


def create_venv(install_dir: Path, base_python: list[str], log: Log) -> PythonEnv:
    env = venv_env(install_dir)
    if env.python.is_file():
        log("Reusing the existing .venv")
        return env
    code = run_logged(base_python + ["-m", "venv", str(Path(install_dir) / ".venv")], log)
    if code != 0 or not env.python.is_file():
        raise RuntimeError("Could not create the virtual environment (.venv).")
    return env


def _download(url: str, log: Log, progress: Callable[[int], None] | None = None) -> bytes:
    log(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Waerhouse-Installer"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        chunks = []
        got = 0
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
            if progress and total:
                progress(int(got * 100 / total))
    data = b"".join(chunks)
    log(f"Downloaded {len(data) // 1024} KB, sha256 {hashlib.sha256(data).hexdigest()[:16]}...")
    return data


def install_embedded_python(install_dir: Path, log: Log, url: str = EMBED_PYTHON_URL) -> PythonEnv:
    """Download the official embeddable CPython and enable pip and site-packages."""
    env = embed_env(install_dir)
    root = Path(install_dir) / "python"
    if not env.python.is_file():
        data = _download(url, log)
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(root)
    # The embeddable package ships a ._pth file that disables site. Turn it on and add
    # Lib\\site-packages so pip-installed packages import.
    pth_files = list(root.glob("python*._pth"))
    for pth in pth_files:
        lines = [ln.rstrip("\r\n") for ln in pth.read_text(encoding="utf-8").splitlines()]
        out = []
        for ln in lines:
            if ln.strip() == "#import site":
                out.append("import site")
            else:
                out.append(ln)
        if "import site" not in [x.strip() for x in out]:
            out.append("import site")
        if "Lib\\site-packages" not in out:
            out.append("Lib\\site-packages")
        if ".." not in out:
            out.append("..")  # the install folder, so `python -m waerhouse` finds the app
        pth.write_text("\n".join(out) + "\n", encoding="utf-8")
    if not env.python.is_file():
        raise RuntimeError("The embedded Python did not unpack correctly.")
    check = subprocess.run(
        [str(env.python), "-m", "pip", "--version"], capture_output=True, text=True, **hidden_kwargs()
    )
    if check.returncode != 0:
        get_pip = Path(install_dir) / "get-pip.py"
        get_pip.write_bytes(_download(GET_PIP_URL, log))
        try:
            code = run_logged([str(env.python), str(get_pip), "--no-warn-script-location"], log)
        finally:
            get_pip.unlink(missing_ok=True)
        if code != 0:
            raise RuntimeError("Could not set up pip in the embedded Python.")
    log(f"Embedded Python {EMBED_PYTHON_VERSION} is ready in {root}")
    return env


def prepare_python(install_dir: Path, log: Log, allow_download: bool = True) -> PythonEnv:
    existing = existing_env(install_dir)
    if existing is not None:
        log(f"Using the existing {existing.kind} Python: {existing.python}")
        return existing
    base = find_system_python(log)
    if base is not None:
        return create_venv(install_dir, base, log)
    if not allow_download:
        raise RuntimeError("Python 3.11 or newer was not found.")
    log("No Python 3.11 or newer found. Downloading the official embeddable Python.")
    return install_embedded_python(install_dir, log)


def install_requirements(env: PythonEnv, install_dir: Path, log: Log) -> None:
    req = Path(install_dir) / RUNTIME_REQUIREMENTS
    if not req.is_file():
        raise RuntimeError(f"Missing {RUNTIME_REQUIREMENTS} in the install folder.")
    run_logged([str(env.python), "-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check"], log)
    code = run_logged(
        [str(env.python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(req)], log
    )
    if code != 0:
        raise RuntimeError("Installing the Python packages failed. Check the internet connection and try again.")


def check_app_imports(env: PythonEnv, install_dir: Path, log: Log) -> bool:
    code = run_logged(
        [str(env.python), "-c", "import PySide6, waerhouse; print('Waerhouse imports OK')"],
        log,
        cwd=Path(install_dir),
    )
    return code == 0


def write_env_record(install_dir: Path, env: PythonEnv) -> None:
    (Path(install_dir) / "python_env.json").write_text(json.dumps(env.to_dict(), indent=2), encoding="utf-8")
