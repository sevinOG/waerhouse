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
import traceback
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
    def __init__(self, line: str = _PLAIN, *, reason: str = ""):
        super().__init__(line)
        self.line = line
        # One short plain reason for the UI ("" when unknown). Never holds secrets.
        self.reason = reason


_STOP_FIRST = "Stop Eche before updating. It is running from the files this update would replace."
_BUSY = "An Eche install or update is already running."
_INSTALL_LOCK = threading.Lock()


def install_running() -> bool:
    """True while any install/update in this process holds the install lock."""
    if _INSTALL_LOCK.acquire(blocking=False):
        _INSTALL_LOCK.release()
        return False
    return True


def _short7(text: str) -> str:
    return str(text or "").strip().lower()[:7]


def _redact(text: str) -> str:
    try:
        from waerhouse.safety.audit import redact

        return redact(text)
    except Exception:
        return str(text)


def log_install_failure(exc: BaseException, *, step: str = "", commit: str = "") -> None:
    """Write the real exception chain and traceback to logs/worker.log (secrets redacted). Never raises."""
    try:
        from waerhouse import worker_log

        parts = []
        seen = set()
        cur: BaseException | None = exc
        while cur is not None and id(cur) not in seen and len(parts) < 6:
            seen.add(id(cur))
            msg = str(cur)
            parts.append(f"{type(cur).__name__}: {msg}" if msg else type(cur).__name__)
            cur = cur.__cause__ or (None if cur.__suppress_context__ else cur.__context__)
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        worker_log.log(
            "eche_install_failed",
            _redact(" <- ".join(parts) + "\\n" + tb),
            step=_redact(step)[:80],
            commit=_short7(commit),
        )
    except Exception:
        pass


def _reason_for(exc: BaseException) -> str:
    """A short plain reason for the card, from the exception chain."""
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in chain and len(chain) < 6:
        chain.append(cur)
        cur = cur.__cause__ or (None if cur.__suppress_context__ else cur.__context__)
    for item in chain:
        if isinstance(item, InstallError) and item.reason:
            return item.reason
    for item in chain:
        winerr = getattr(item, "winerror", None)
        if isinstance(item, PermissionError) or winerr in (5, 32, 33):
            return "Windows could not replace Eche's files because they are in use. Stop Eche and try again"
        if isinstance(item, subprocess.TimeoutExpired):
            return "a step took too long and was stopped"
        if isinstance(item, zipfile.BadZipFile):
            return "the downloaded archive is damaged"
    for item in chain:
        name = type(item).__name__
        if name in ("URLError", "HTTPError", "gaierror", "timeout", "TimeoutError", "ConnectionError",
                    "ConnectionResetError", "SSLError") or getattr(item, "url", None) is not None:
            return "could not reach GitHub"
        if isinstance(item, OSError) and getattr(item, "errno", None) == 28:
            return "the disk is full"
    return ""


def _with_reason(line: str, reason: str) -> str:
    if not reason or reason in line:
        return line
    base = line.replace(" Details in logs.", "").rstrip(".")
    return f"{base}: {reason}. Details in logs."


def _venv_python_path(venv: Path) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")


def _installed_ok(home: Path, short: str) -> bool:
    """The current install is short and complete, including Eche's own GUI files."""
    pointer = current_file(home)
    current = pointer.read_text(encoding="utf-8").strip().lower() if pointer.is_file() else ""
    if not current or current != short:
        return False
    backend = backend_dir(home, short)
    if not backend.is_dir() or not _venv_python_path(venv_dir(home, short)).is_file():
        return False
    return (backend / "gui" / "hosted.py").is_file()


def _norm(path) -> str:
    try:
        return os.path.normcase(os.path.realpath(str(path))).rstrip("\\/")
    except Exception:
        return os.path.normcase(str(path)).rstrip("\\/")


def _under(path: str, roots: list[str]) -> bool:
    if not path:
        return False
    p = _norm(path)
    for root in roots:
        if p == root or p.startswith(root + os.sep) or p.startswith(root + "/"):
            return True
    return False


def _windows_process_paths() -> list[tuple[int, str]]:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    if snap == -1:
        return []

    class ENTRY(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)), ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260),
        ]

    out: list[tuple[int, str]] = []
    try:
        entry = ENTRY()
        entry.dwSize = ctypes.sizeof(ENTRY)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            pid = int(entry.th32ProcessID)
            handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if handle:
                try:
                    size = wintypes.DWORD(1024)
                    buf = ctypes.create_unicode_buffer(size.value)
                    if k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                        out.append((pid, buf.value))
                finally:
                    k32.CloseHandle(handle)
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return out


def dirs_in_use(dirs: list[Path]) -> bool:
    """True when another process runs from one of dirs. Best effort; never raises."""
    roots = [_norm(d) for d in dirs if Path(d).exists()]
    if not roots:
        return False
    me = os.getpid()
    try:
        if os.name == "nt":
            return any(pid != me and _under(path, roots) for pid, path in _windows_process_paths())
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) == me:
                continue
            for link in ("exe", "cwd"):
                try:
                    target = os.readlink(entry / link)
                except OSError:
                    continue
                if _under(target, roots):
                    return True
    except Exception:
        return False
    return False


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


_REQ_FILES = ("requirements.txt", "requirements-whisper.txt", "requirements-voice.txt")
_REUSE_MARKER = ".waerhouse-requirements-sha256"


def requirements_fingerprint(root: Path) -> str:
    """Hash of the requirement files (names and bytes) plus the optional-package skip flags."""
    h = hashlib.sha256()
    for name in _REQ_FILES:
        h.update(name.encode("utf-8") + b"\0")
        path = Path(root) / name
        h.update(path.read_bytes() if path.is_file() else b"<missing>")
        h.update(b"\0")
    for flag in ("ECHE_SKIP_WHISPER", "ECHE_SKIP_VOICE"):
        h.update(flag.encode() + b"=" + (os.environ.get(flag) or "").strip().encode() + b"\0")
    return h.hexdigest()


def _venv_fingerprint(home: Path, short: str) -> str:
    """Fingerprint recorded in the venv, else computed from that backend's requirement files."""
    marker = venv_dir(home, short) / _REUSE_MARKER
    try:
        if marker.is_file():
            return marker.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    backend = backend_dir(home, short)
    if backend.is_dir() and (backend / "requirements.txt").is_file():
        return requirements_fingerprint(backend)
    return ""


def _reuse_source_venv(home: Path, short: str, previous: str, fingerprint: str) -> Path | None:
    """An existing venv whose requirements match, preferring the current install's."""
    order: list[str] = []
    if previous:
        order.append(previous)
    try:
        others = sorted(
            (p for p in eche_root(home).glob("venv-*") if p.is_dir() and not p.name.endswith((".new", ".old"))),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        others = []
    order.extend(p.name[len("venv-"):] for p in others)
    for cand in order:
        if not cand or cand == short:
            continue
        venv = venv_dir(home, cand)
        if not _venv_python_path(venv).is_file():
            continue
        if _venv_fingerprint(home, cand) == fingerprint:
            return venv
    return None


def _copy_venv(src: Path, dst: Path) -> None:
    """Copy a venv, hardlinking files when the filesystem allows (fast, same bytes)."""
    def link_or_copy(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)

    shutil.copytree(src, dst, symlinks=True, copy_function=link_or_copy)


def _write_fingerprint(venv: Path, fingerprint: str) -> None:
    try:
        (venv / _REUSE_MARKER).write_text(fingerprint + "\n", encoding="utf-8")
    except OSError:
        pass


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


def _default_download(url: str, on_bytes=None) -> bytes:
    import urllib.request

    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 — pinned archive, no credentials
        if on_bytes is None:
            return response.read()
        try:
            total = int(response.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            total = 0
        chunks: list[bytes] = []
        got = 0
        while True:
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
            try:
                on_bytes(got, total)
            except Exception:
                pass
        return b"".join(chunks)


def _default_pip(python: str, requirements: Path) -> None:
    proc = subprocess.run(
        [python, "-m", "pip", "install", "--require-hashes", "--no-deps", "-r", str(requirements)],
        cwd=str(requirements.parent),
        capture_output=True,
        timeout=600,
        **hidden_kwargs(),
    )
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip()[-1500:]
        raise InstallError(_PLAIN, reason="installing packages failed") from RuntimeError(
            f"pip exited {proc.returncode}: {tail}"
        )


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
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip()[-1500:]
        raise InstallError(_PLAIN, reason="the official pins check could not run") from RuntimeError(
            f"pins check exited {proc.returncode}: {tail}"
        )
    return (proc.stdout or b"").decode("utf-8", "replace").strip()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")



_PREWARM_MODULES = ("numpy", "onnxruntime", "kokoro_onnx", "ctranslate2", "faster_whisper")
_PREWARM_TIMEOUT_S = 600.0
_PREWARM_LINE = "Preparing voice libraries (first run after update can take a minute)…"
_PREWARM_CODE = (
    "import importlib, time\n"
    "out = []\n"
    f"for name in {_PREWARM_MODULES!r}:\n"
    "    t0 = time.monotonic()\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "        out.append(f'{name}:{time.monotonic() - t0:.2f}s')\n"
    "    except Exception:\n"
    "        pass\n"
    "print(', '.join(out))\n"
)


def _log_prewarm(message: str) -> None:
    try:
        from waerhouse import worker_log

        worker_log.record(f"eche_prewarm {_redact(message)}")
    except Exception:
        pass


def _default_prewarm(python: str, *, timeout: float = _PREWARM_TIMEOUT_S) -> dict:
    """Import heavy native voice modules in a hidden child process so AV scans happen at update time.

    Never raises: a timeout or failure is logged and does not fail the Eche update.
    """
    py = Path(python) if python else None
    if py is None or not py.is_file():
        return {"ok": False, "skipped": True, "reason": "missing python"}
    try:
        if py.stat().st_size == 0:
            return {"ok": False, "skipped": True, "reason": "stub python"}
    except OSError:
        return {"ok": False, "skipped": True, "reason": "unreadable python"}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [str(py), "-c", _PREWARM_CODE],
            capture_output=True,
            text=True,
            timeout=timeout,
            **hidden_kwargs(),
        )
        elapsed = round(time.monotonic() - t0, 2)
        detail = (proc.stdout or "").strip() or "none"
        _log_prewarm(f"exit={proc.returncode} elapsed={elapsed}s loaded={detail}")
        return {"ok": proc.returncode == 0, "elapsed": elapsed, "loaded": detail}
    except subprocess.TimeoutExpired:
        elapsed = round(time.monotonic() - t0, 2)
        _log_prewarm(f"timeout after {elapsed}s")
        return {"ok": False, "elapsed": elapsed, "reason": "timeout"}
    except Exception as exc:
        elapsed = round(time.monotonic() - t0, 2)
        _log_prewarm(f"error after {elapsed}s: {type(exc).__name__}: {exc}")
        return {"ok": False, "elapsed": elapsed, "reason": str(exc)}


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
    eche_running=None,
    force: bool = False,
    prewarm=None,
) -> dict:
    """Install or update. Returns {commit, outcome}. Raises InstallError on failure, current install untouched.

    outcome is "ok", or "current" when the target commit is already installed (nothing is changed).
    eche_running: optional callable, True while Waerhouse's own Eche process runs.
    """
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise InstallError(_BUSY, reason="already running")
    try:
        return _install_locked(
            home, pin=pin, download=download, pip=pip, pins_ok=pins_ok, progress=progress,
            make_venv=make_venv, audit=audit, resolve=resolve, activate=activate,
            eche_running=eche_running, force=force, prewarm=prewarm,
        )
    finally:
        _INSTALL_LOCK.release()


def _install_locked(
    home: Path,
    *,
    pin=None,
    download=None,
    pip=None,
    pins_ok=None,
    progress=None,
    make_venv=None,
    audit=None,
    resolve=None,
    activate: bool = True,
    eche_running=None,
    force: bool = False,
    prewarm=None,
) -> dict:
    started = time.monotonic()
    raw_say = progress or (lambda _line: None)
    state = {"step": ""}

    def say(line: str, percent=None) -> None:
        state["step"] = line
        try:
            raw_say(line, percent)
        except TypeError:
            raw_say(line)

    pip = pip or _default_pip
    pins_ok = pins_ok or _default_pins
    if pin is None:
        say("Checking latest version…")
        try:
            commit = (resolve or resolve_main_sha)()
            if not is_commit_sha(commit):
                raise InstallError(_PLAIN, reason="GitHub did not return a valid version")
        except Exception as exc:
            log_install_failure(exc, step=state["step"])
            if isinstance(exc, InstallError):
                exc.line = _with_reason(exc.line, _reason_for(exc))
                raise
            raise InstallError(_with_reason(_PLAIN, _reason_for(exc))) from exc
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
        log_install_failure(exc, step=state["step"], commit=commit)
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(venv_new, ignore_errors=True)
        _audit(audit, commit, "failed", time.monotonic() - started)
        reason = _reason_for(exc)
        if isinstance(exc, InstallError):
            exc.line = _with_reason(exc.line, reason)
            raise exc
        raise InstallError(_with_reason(_PLAIN, reason), reason=reason) from exc

    try:
        # Already installed and current: do not download, rebuild, or swap anything.
        if activate and not force and _installed_ok(home, short):
            _audit(audit, commit, "current", time.monotonic() - started)
            line = f"Eche is already up to date ({_short7(commit)})."
            say(line, 100)
            return {"commit": commit, "outcome": "current", "line": line}
        # Refuse early when Eche runs from the folders this install replaces, instead of failing at the swap.
        running = False
        if callable(eche_running):
            try:
                running = bool(eche_running())
            except Exception:
                running = False
        if (running and activate and previous == short) or dirs_in_use([venv, final]):
            raise InstallError(_STOP_FIRST, reason="Eche is running")
        if running and activate:
            raise InstallError("Stop Eche before updating. Details in logs.", reason="Eche is running")
        say("Downloading…", 0)
        if download is None:
            def on_bytes(got: int, total: int) -> None:
                if total > 0:
                    pct = min(100, int(got * 100 / total))
                    say(f"Downloading… {pct}%", pct)

            blob = _default_download(archive_url(pin), on_bytes=on_bytes)
        else:
            blob = download(archive_url(pin))
        say("Checking the archive.")
        import io

        archive = zipfile.ZipFile(io.BytesIO(blob))
        if not archive_matches_commit(archive, commit):
            raise InstallError(_PLAIN, reason="the downloaded archive is not the expected version")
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
        fingerprint = requirements_fingerprint(staging)
        reuse = None
        if make_venv is None:
            try:
                reuse = _reuse_source_venv(home, short, previous, fingerprint)
            except Exception:
                reuse = None
        if reuse is not None:
            say("Reusing the existing environment (same packages)…")
            if venv_new.exists():
                shutil.rmtree(venv_new)
            try:
                _copy_venv(reuse, venv_new)
            except Exception:
                shutil.rmtree(venv_new, ignore_errors=True)
                reuse = None
        if reuse is None:
            say("Creating the environment…")
        if reuse is None and venv_new.exists():
            shutil.rmtree(venv_new)
        if reuse is not None:
            pass  # copied from an existing venv with the same requirements
        elif make_venv is None:
            proc = subprocess.run(
                [sys_executable(), "-m", "venv", str(venv_new)],
                capture_output=True, timeout=180, **hidden_kwargs(),
            )
            if proc.returncode != 0:
                tail = (proc.stderr or b"").decode("utf-8", "replace").strip()[-1500:]
                raise InstallError(_PLAIN, reason="creating the Python environment failed") from RuntimeError(
                    f"venv exited {proc.returncode}: {tail}"
                )
        else:
            make_venv(venv_new)
        python = venv_new / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
        req = staging / "requirements.txt"
        if reuse is None:
            say("Installing packages…")
            pip(str(python), req)
        whisper_req = staging / "requirements-whisper.txt"
        if reuse is None and whisper_req.is_file() and (os.environ.get("ECHE_SKIP_WHISPER") or "").strip() != "1":
            say("Installing optional speech-to-text packages.")
            try:
                pip(str(python), whisper_req)
            except Exception:
                say("Optional speech-to-text packages skipped.")
        # Optional Discord voice packages (voice receive, Kokoro speech). Same rules as whisper:
        # only when the Eche version ships the file, and a failure never fails the install.
        voice_req = staging / "requirements-voice.txt"
        if reuse is None and voice_req.is_file() and (os.environ.get("ECHE_SKIP_VOICE") or "").strip() != "1":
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
        say("Checking official pins…")
        reason = pins_ok(str(python), staging)
        if str(reason or "") != "":
            raise InstallError(_PLAIN, reason="Eche's official pins check failed") from RuntimeError(
                f"official_pins_ok: {str(reason)[:300]}"
            )
        for source in RUNTIME.glob("*.py"):
            shutil.copyfile(source, staging / source.name)
        say("Swapping in…")
        if dirs_in_use([venv, final]):
            raise InstallError(_STOP_FIRST, reason="Eche is running")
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
        _write_fingerprint(venv, fingerprint)
        # Pre-warm native voice DLLs at the FINAL venv path so Windows Defender caches the
        # scan before the user presses Run. Never fails the install.
        say(_PREWARM_LINE)
        final_python = venv / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
        try:
            (prewarm or _default_prewarm)(str(final_python))
        except Exception as exc:
            log_install_failure(exc, step=state["step"], commit=commit)
        # activate=False prepares the backend and venv side by side without moving current.txt
        # (the phone version switcher flips the pointer itself, after Eche is stopped).
        if activate:
            if previous and previous != short:
                _write_text(previous_file(home), previous)
            _write_text(pointer, short)
        _audit(audit, commit, "ok", time.monotonic() - started)
        say("Done", 100)
        return {"commit": commit, "outcome": "ok", "line": f"Eche is installed ({_short7(commit)})."}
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
        self.percent = None
        self.outcome = ""
        self.started = 0.0
        self._thread: threading.Thread | None = None

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        elapsed = round(time.monotonic() - self.started, 1) if self.started else 0.0
        return {
            "phase": self.phase, "line": self.line, "ok": self.ok, "error": self.error,
            "percent": self.percent, "outcome": self.outcome, "elapsed": elapsed,
        }

    def start(self) -> None:
        if self.alive():
            return
        self.phase = "running"
        self.ok = False
        self.error = ""
        self.percent = None
        self.outcome = ""
        self.line = "Checking latest version…"
        self.started = time.monotonic()

        def run() -> None:
            def progress(line: str, percent=None) -> None:
                self.line = line
                self.percent = percent

            try:
                result = install(self.home, progress=progress, **self.kwargs)
            except InstallError as exc:
                self.phase = "failed"
                self.line = exc.line
                self.error = exc.line
                self.outcome = "busy" if exc.line == _BUSY else "failed"
                self.percent = None
                return
            except Exception as exc:
                log_install_failure(exc, step=self.line)
                self.phase = "failed"
                self.line = _with_reason(_PLAIN, _reason_for(exc))
                self.error = self.line
                self.outcome = "failed"
                self.percent = None
                return
            self.phase = "finished"
            self.ok = True
            self.percent = 100
            self.outcome = str((result or {}).get("outcome") or "ok")
            self.line = str((result or {}).get("line") or "Eche is installed.")

        self._thread = threading.Thread(target=run, name="waerhouse-eche-install", daemon=True)
        self._thread.start()
