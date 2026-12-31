"""Install the Eche backend from sevinOG/eche main. The fetched tree is never modified.

Resolve main's latest commit, download that official zip, check the zip comment or
root directory SHA, hash-check against pin.json when it is that same commit (else
compute official_pins for the resolved SHA), hash-pinned pip, then copy the
Waerhouse runtime files and rename into place. A failure leaves the current install
where it is. pin.json is the offline baseline, not the update target.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from pathlib import Path

from waerhouse.eche.paths import (
    backend_dir,
    current_file,
    eche_root,
    previous_file,
    staging_dir,
    venv_dir,
)
from waerhouse.winproc import hidden_kwargs

PIN_PATH = Path(__file__).with_name("pin.json")
RUNTIME = Path(__file__).with_name("runtime")
REPO = "sevinOG/eche"
REF = "main"
SUBDIR = "eche_source"
EXCLUDE = ["gui", "tests", "scripts", "*.bat", "build_exe.spec"]
_SHA = re.compile(r"^[0-9a-f]{40}$")
_PLAIN = "Eche could not be installed. Details in logs."
_LATEST = {"sha": "", "at": 0.0}
_LATEST_TTL = 300.0


class InstallError(RuntimeError):
    def __init__(self, line: str = _PLAIN):
        super().__init__(line)
        self.line = line


def load_pin(path: Path | None = None) -> dict:
    blob = json.loads(Path(path or PIN_PATH).read_text(encoding="utf-8"))
    if not isinstance(blob, dict) or not blob.get("files_sha256"):
        raise InstallError(_PLAIN)
    return blob


def archive_url(pin: dict) -> str:
    repo = str(pin.get("repo") or "")
    commit = str(pin.get("commit") or "")
    if not repo or not commit or "://" in repo or " " in repo:
        raise InstallError(_PLAIN)
    return f"https://github.com/{repo}/archive/{commit}.zip"


def is_commit_sha(text: str) -> bool:
    return bool(_SHA.fullmatch(str(text or "").strip().lower()))


def short_sha(text: str) -> str:
    raw = str(text or "").strip().lower()
    if not raw:
        return ""
    return raw[:12]


def _parse_sha(raw) -> str:
    text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
    token = text.strip().split()[0] if text.strip() else ""
    if is_commit_sha(token):
        return token.lower()
    raise InstallError(_PLAIN)


def resolve_main_sha(*, fetch=None, run=None) -> str:
    """Latest sevinOG/eche main SHA. Raises InstallError on any mismatch or network error."""
    api_error = None
    try:
        url = f"https://api.github.com/repos/{REPO}/commits/{REF}"
        if fetch is not None:
            raw = fetch(url)
        else:
            import urllib.request

            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "waerhouse-eche-install",
                    "Accept": "application/vnd.github+json",
                },
            )
            with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310 — public SHA lookup, no credentials
                raw = response.read()
        if isinstance(raw, (bytes, bytearray)):
            payload = json.loads(raw.decode("utf-8"))
        elif isinstance(raw, str):
            payload = json.loads(raw)
        else:
            payload = raw
        sha = payload.get("sha") if isinstance(payload, dict) else ""
        return _parse_sha(sha)
    except InstallError:
        raise
    except Exception as exc:
        api_error = exc
    try:
        command = ["git", "ls-remote", f"https://github.com/{REPO}.git", f"refs/heads/{REF}"]
        if run is not None:
            raw = run(command)
            if isinstance(raw, (bytes, bytearray)):
                text = raw.decode("utf-8", "replace")
            else:
                text = str(raw or "")
        else:
            proc = subprocess.run(
                command, capture_output=True, timeout=20, **hidden_kwargs(),
            )
            if proc.returncode != 0:
                raise InstallError(_PLAIN)
            text = (proc.stdout or b"").decode("utf-8", "replace")
        return _parse_sha(text)
    except InstallError:
        raise
    except Exception:
        if api_error is not None:
            raise InstallError(_PLAIN) from api_error
        raise InstallError(_PLAIN)


def peek_latest_sha(*, fetch=None, run=None, now: float | None = None) -> str:
    """Cached main SHA for the tab. Empty when the lookup fails; never raises."""
    stamp = time.monotonic() if now is None else float(now)
    cached = str(_LATEST.get("sha") or "")
    seen = float(_LATEST.get("at") or 0.0)
    if cached and stamp - seen < _LATEST_TTL:
        return cached
    try:
        sha = resolve_main_sha(fetch=fetch, run=run)
    except Exception:
        return cached
    _LATEST["sha"] = sha
    _LATEST["at"] = stamp
    return sha


def archive_matches_commit(archive: zipfile.ZipFile, commit: str) -> bool:
    """True when the zip comment or the archive root directory is the commit SHA."""
    wanted = str(commit or "").strip().lower()
    if not is_commit_sha(wanted):
        return False
    comment = (archive.comment or b"").decode("utf-8", "replace").strip().lower()
    if comment == wanted:
        return True
    roots: set[str] = set()
    for info in archive.infolist():
        name = str(info.filename or "").replace("\\", "/").lstrip("/")
        if not name:
            continue
        first = name.split("/")[0].lower()
        if first:
            roots.add(first)
    for root in roots:
        if root == wanted or root.endswith("-" + wanted):
            return True
    return False


def _slip(rel: str) -> bool:
    """A zip member that is absolute or climbs out of the extract."""
    text = str(rel or "").replace("\\", "/")
    if not text or text.startswith("/") or text.startswith("//"):
        return True
    if Path(text).is_absolute() or (len(text) >= 2 and text[1] == ":"):
        return True
    return ".." in text.split("/")


def _move_aside(dest: Path) -> Path | None:
    """Rename dest to dest.old. None when dest is not there."""
    if not dest.exists():
        return None
    old = Path(str(dest) + ".old")
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)
    os.replace(dest, old)
    return old


def _restore_aside(dest: Path, old: Path | None) -> None:
    """Put dest.old back when the swap into dest failed."""
    if old is None or not old.exists():
        return
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    if not dest.exists():
        os.replace(old, dest)


def _excluded(rel: str, patterns: list[str]) -> bool:
    parts = rel.replace("\\", "/").split("/")
    name = parts[-1]
    for pattern in patterns:
        if pattern.startswith("*."):
            if name.endswith(pattern[1:]):
                return True
        elif pattern in parts or name == pattern:
            return True
    return False


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bytecode(rel: str) -> bool:
    """Stray bytecode is neither an extra file nor a missing one."""
    parts = rel.replace("\\", "/").split("/")
    if "__pycache__" in parts:
        return True
    name = parts[-1].lower()
    return name.endswith(".pyc") or name.endswith(".pyo")


def verify_tree(root: Path, expected: dict[str, str]) -> None:
    found: dict[str, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if _bytecode(rel):
            continue
        found[rel] = _sha(path)
    wanted = {rel: digest for rel, digest in expected.items() if not _bytecode(rel)}
    missing = sorted(set(wanted) - set(found))
    extra = sorted(set(found) - set(wanted))
    changed = sorted(rel for rel, digest in wanted.items() if found.get(rel) not in (None, digest))
    if missing or extra or changed:
        raise InstallError(_PLAIN)


def _default_download(url: str) -> bytes:
    import urllib.request

    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 — pinned archive, no credentials
        return response.read()


def _default_pip(python: str, requirements: Path) -> None:
    proc = subprocess.run(
        [python, "-m", "pip", "install", "--require-hashes", "--no-deps", "-r", str(requirements)],
        cwd=str(requirements.parent),
        capture_output=True,
        timeout=600,
        **hidden_kwargs(),
    )
    if proc.returncode != 0:
        raise InstallError(_PLAIN)


def _default_pins(python: str, root: Path) -> str:
    code = (
        "import core.media_scan, sys\n"
        "sys.stdout.write(str(core.media_scan.official_pins_ok(sys.argv[1]) or ''))\n"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [python, "-B", "-c", code, str(root)],
        cwd=str(root),
        env=env,
        capture_output=True,
        timeout=120,
        **hidden_kwargs(),
    )
    if proc.returncode != 0:
        raise InstallError(_PLAIN)
    return (proc.stdout or b"").decode("utf-8", "replace").strip()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def install(
    home: Path,
    *,
    pin: dict | None = None,
    download=None,
    pip=None,
    pins_ok=None,
    progress=None,
    make_venv=None,
    audit=None,
    resolve=None,
    activate: bool = True,
) -> dict:
    """Install or update. Returns {commit, outcome}. Raises InstallError on failure, current install untouched."""
    started = time.monotonic()
    say = progress or (lambda _line: None)
    download = download or _default_download
    pip = pip or _default_pip
    pins_ok = pins_ok or _default_pins
    if pin is None:
        say("Resolving the latest Eche commit.")
        commit = (resolve or resolve_main_sha)()
        if not is_commit_sha(commit):
            raise InstallError(_PLAIN)
        commit = str(commit).strip().lower()
        baseline = None
        try:
            baseline = load_pin()
        except Exception:
            baseline = None
        if isinstance(baseline, dict) and str(baseline.get("commit") or "").strip().lower() == commit:
            pin = baseline
        else:
            pin = {
                "repo": REPO,
                "commit": commit,
                "subdir": SUBDIR,
                "exclude": list(EXCLUDE),
                "files_sha256": {},
            }
    else:
        commit = str(pin.get("commit") or "")
        if not commit:
            raise InstallError(_PLAIN)
    home = Path(home)
    root = eche_root(home)
    root.mkdir(parents=True, exist_ok=True)
    short = commit[:12]
    staging = staging_dir(home, short)
    venv = venv_dir(home, short)
    final = backend_dir(home, short)
    previous = ""
    pointer = current_file(home)
    if pointer.is_file():
        previous = pointer.read_text(encoding="utf-8").strip()

    venv_new = Path(str(venv) + ".new")

    def fail(exc: BaseException) -> None:
        """Drop the new tree only. The live venv, backend, and current.txt stay."""
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(venv_new, ignore_errors=True)
        _audit(audit, commit, "failed", time.monotonic() - started)
        if isinstance(exc, InstallError):
            raise exc
        raise InstallError(_PLAIN) from exc

    try:
        say("Downloading the Eche backend.")
        blob = download(archive_url(pin))
        say("Checking the archive.")
        import io

        archive = zipfile.ZipFile(io.BytesIO(blob))
        if not archive_matches_commit(archive, commit):
            raise InstallError(_PLAIN)
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        sub = str(pin.get("subdir") or "eche_source")
        exclude = list(pin.get("exclude") or [])
        prefix = None
        for info in archive.infolist():
            parts = info.filename.replace("\\", "/").split("/")
            if sub in parts:
                prefix = "/".join(parts[: parts.index(sub) + 1]) + "/"
                break
        if not prefix:
            raise InstallError(_PLAIN)
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            rel = name[len(prefix):]
            if not rel or _excluded(rel, exclude):
                continue
            if _slip(rel):
                raise InstallError(_PLAIN)
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
        say("Checking files.")
        expected = dict(pin.get("files_sha256") or {})
        if expected:
            verify_tree(staging, expected)
        say("Creating the environment.")
        if venv_new.exists():
            shutil.rmtree(venv_new)
        if make_venv is None:
            proc = subprocess.run(
                [sys_executable(), "-m", "venv", str(venv_new)],
                capture_output=True, timeout=180, **hidden_kwargs(),
            )
            if proc.returncode != 0:
                raise InstallError(_PLAIN)
        else:
            make_venv(venv_new)
        python = venv_new / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
        req = staging / "requirements.txt"
        say("Installing pinned packages.")
        pip(str(python), req)
        whisper_req = staging / "requirements-whisper.txt"
        if whisper_req.is_file() and (os.environ.get("ECHE_SKIP_WHISPER") or "").strip() != "1":
            say("Installing optional speech-to-text packages.")
            try:
                pip(str(python), whisper_req)
            except Exception:
                say("Optional speech-to-text packages skipped.")
        # Optional Discord voice packages (voice receive, Kokoro speech). Same rules as whisper:
        # only when the Eche version ships the file, and a failure never fails the install.
        voice_req = staging / "requirements-voice.txt"
        if voice_req.is_file() and (os.environ.get("ECHE_SKIP_VOICE") or "").strip() != "1":
            say("Installing optional voice packages.")
            try:
                pip(str(python), voice_req)
            except Exception:
                say("Optional voice packages skipped.")
        # Eche's own window: unpack gui/ from the same archive, after the pinned files were checked,
        # so the pin's file list stays exactly as it was. A failure here never fails the install.
        try:
            from waerhouse.eche.gui_app import add_gui_from_archive

            add_gui_from_archive(staging, blob, commit)
        except Exception:
            shutil.rmtree(staging / "gui", ignore_errors=True)
            shutil.rmtree(staging / "gui.new", ignore_errors=True)
        say("Checking official pins.")
        reason = pins_ok(str(python), staging)
        if str(reason or "") != "":
            raise InstallError(_PLAIN)
        for source in RUNTIME.glob("*.py"):
            shutil.copyfile(source, staging / source.name)
        venv_old = _move_aside(venv)
        try:
            os.replace(venv_new, venv)
        except Exception:
            _restore_aside(venv, venv_old)
            raise
        backend_old = _move_aside(final)
        try:
            os.replace(staging, final)
        except Exception:
            _restore_aside(final, backend_old)
            if venv.exists():
                if venv_new.exists():
                    shutil.rmtree(venv_new, ignore_errors=True)
                os.replace(venv, venv_new)
            _restore_aside(venv, venv_old)
            raise
        if venv_old is not None and venv_old.exists():
            shutil.rmtree(venv_old, ignore_errors=True)
        if backend_old is not None and backend_old.exists():
            shutil.rmtree(backend_old, ignore_errors=True)
        # activate=False prepares the backend and venv side by side without moving current.txt
        # (the phone version switcher flips the pointer itself, after Eche is stopped).
        if activate:
            if previous and previous != short:
                _write_text(previous_file(home), previous)
            _write_text(pointer, short)
        _audit(audit, commit, "ok", time.monotonic() - started)
        say("Eche is installed.")
        return {"commit": commit, "outcome": "ok"}
    except Exception as exc:
        fail(exc)
        raise


def rollback(home: Path) -> str:
    """Point current.txt at the previous backend. Returns the restored sha."""
    home = Path(home)
    prev = previous_file(home)
    if not prev.is_file():
        raise InstallError("There is no previous Eche install. Details in logs.")
    sha = prev.read_text(encoding="utf-8").strip()
    if not backend_dir(home, sha).is_dir():
        raise InstallError("There is no previous Eche install. Details in logs.")
    current = current_file(home)
    now = current.read_text(encoding="utf-8").strip() if current.is_file() else ""
    _write_text(current, sha)
    if now:
        _write_text(prev, now)
    return sha


def _audit(fn, commit: str, outcome: str, duration: float) -> None:
    if fn is None:
        from waerhouse.safety.audit import record as fn  # type: ignore
    try:
        fn("eche_install", commit=commit, outcome=outcome, duration=round(duration, 3), required=True)
    except TypeError:
        fn("eche_install", commit=commit, outcome=outcome, duration=round(duration, 3))


def sys_executable() -> str:
    import sys

    return sys.executable


class InstallJob:
    """Worker-thread install. The UI reads status(); it never runs on the UI thread."""

    def __init__(self, home: Path, **kwargs):
        self.home = Path(home)
        self.kwargs = kwargs
        self.phase = "idle"
        self.line = ""
        self.ok = False
        self.error = ""
        self._thread: threading.Thread | None = None

    def status(self) -> dict:
        return {"phase": self.phase, "line": self.line, "ok": self.ok, "error": self.error}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        def run() -> None:
            self.phase = "running"
            self.ok = False
            self.error = ""

            def progress(line: str) -> None:
                self.line = line

            try:
                install(self.home, progress=progress, **self.kwargs)
            except InstallError as exc:
                self.phase = "failed"
                self.line = exc.line
                self.error = exc.line
                return
            except Exception:
                self.phase = "failed"
                self.line = _PLAIN
                self.error = _PLAIN
                return
            self.phase = "finished"
            self.ok = True
            self.line = "Eche is installed."

        self._thread = threading.Thread(target=run, name="waerhouse-eche-install", daemon=True)
        self._thread.start()
