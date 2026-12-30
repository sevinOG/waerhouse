"""Download, verify, stage, swap, and roll back a Waerhouse app tree.

Modeled on the Eche updater: a versioned folder, current.txt, and a previous
pointer. The live tree stays the folder Waerhouse.exe already starts. User
data, settings, logs, models, .venv, and ai_picker_settings.json are never
written. RUN.bat, UPDATE.bat, and BUILD.bat are never executed. The updater
never downloads model weights.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from waerhouse.update.channel import channel, needs_auth, repo_for
from waerhouse.update.check import local_identity
from waerhouse.update.redact import redact
from waerhouse.update.token import github_token
from waerhouse.winproc import hidden_kwargs

_SHA_LEN = 40
ALLOWED_HOSTS = frozenset({
    "github.com",
    "api.github.com",
    "codeload.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
})
# Top-level names the updater may replace. Everything else in the install
# folder ( .venv, models, user files ) stays put.
APP_TOP = frozenset({
    "waerhouse",
    "mobile_web",
    "docs",
    "scripts",
    "tools",
    "installer",
    "android",
    "tests",
    "requirements.txt",
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "MEDIA_BUTTONS.md",
    "RELEASE_NOTES_DRAFT.md",
    "progress.md",
    "INSTALL_LOCAL_MEDIA.bat",
    "RUN.bat",
    "RUN_HIDDEN.vbs",
    "UPDATE.bat",
    "COMMIT",
})
NEVER_TOUCH = frozenset({
    ".git",
    ".venv",
    "venv",
    "models",
    "logs",
    "app_update",
    "__pycache__",
    ".pytest_cache",
    "ai_picker_settings.json",
})
MODEL_SUFFIXES = frozenset({
    ".gguf", ".ggml", ".safetensors", ".ckpt", ".pt", ".pth", ".onnx",
})
FORBIDDEN_SCRIPTS = frozenset({"RUN.bat", "UPDATE.bat", "BUILD.bat"})
REQUIRED = ("waerhouse/__init__.py", "waerhouse/__main__.py", "requirements.txt")


class UpdateError(RuntimeError):
    def __init__(self, line: str, code: str = "update_failed", status: int = 409):
        super().__init__(line)
        self.line = line
        self.code = code
        self.status = status


def update_root(home: Path) -> Path:
    return Path(home) / "app_update"


def current_file(home: Path) -> Path:
    return update_root(home) / "current.txt"


def previous_file(home: Path) -> Path:
    return update_root(home) / "previous.txt"


def versions_dir(home: Path) -> Path:
    return update_root(home) / "versions"


def pending_file(home: Path) -> Path:
    return update_root(home) / "pending.json"


def health_file(home: Path) -> Path:
    return update_root(home) / "health.json"


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def current_id(home: Path) -> str:
    return _read(current_file(home))


def previous_id(home: Path) -> str:
    return _read(previous_file(home))


def is_commit_sha(text: str) -> bool:
    raw = str(text or "").strip().lower()
    return len(raw) == _SHA_LEN and all(ch in "0123456789abcdef" for ch in raw)


def short_id(text: str) -> str:
    raw = str(text or "").strip().lower()
    if is_commit_sha(raw):
        return raw[:12]
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in ".-_")
    return cleaned[:32]


def _is_model_path(rel: str) -> bool:
    path = Path(str(rel or "").replace("\\", "/"))
    if any(part.lower() == "models" for part in path.parts):
        return True
    return path.suffix.lower() in MODEL_SUFFIXES


def _protected(rel: str) -> bool:
    parts = Path(str(rel or "").replace("\\", "/")).parts
    if not parts:
        return True
    if parts[0] in NEVER_TOUCH or parts[-1] == "ai_picker_settings.json":
        return True
    return _is_model_path(rel)


def _slip(rel: str) -> bool:
    text = str(rel or "").replace("\\", "/")
    if not text or text.startswith("/") or text.startswith("//"):
        return True
    if Path(text).is_absolute() or (len(text) >= 2 and text[1] == ":"):
        return True
    return ".." in text.split("/")


def archive_url(repo: str, commit: str) -> str:
    if not repo or "/" not in repo or "://" in repo or " " in repo:
        raise UpdateError("The update source is not valid.")
    if not is_commit_sha(commit):
        raise UpdateError("The update commit is not valid.")
    return f"https://github.com/{repo}/archive/{commit}.zip"


def _host_ok(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    return host in ALLOWED_HOSTS


def download_archive(url: str, *, token: str = "", opener=None) -> bytes:
    if not _host_ok(url):
        raise UpdateError("The update download host is not allowed.")
    if opener is not None:
        blob = opener(url)
        if not isinstance(blob, (bytes, bytearray)):
            raise UpdateError("The update download failed.")
        return bytes(blob)
    import urllib.request

    headers = {"User-Agent": "waerhouse-update", "Accept": "application/zip"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            final = response.geturl()
            if not _host_ok(final):
                raise UpdateError("The update download redirected off GitHub.")
            expected = response.headers.get("Content-Length")
            blob = response.read()
    except UpdateError:
        raise
    except Exception as exc:
        raise UpdateError(redact("The update download failed.", token)) from None
    if expected:
        try:
            if int(expected) != len(blob):
                raise UpdateError("The update download size did not match.")
        except ValueError:
            pass
    if len(blob) < 64:
        raise UpdateError("The update download was empty.")
    return blob


def archive_matches_commit(archive: zipfile.ZipFile, commit: str) -> bool:
    wanted = str(commit or "").strip().lower()
    if not is_commit_sha(wanted):
        return False
    comment = (archive.comment or b"").decode("utf-8", "replace").strip().lower()
    if comment == wanted:
        return True
    roots: set[str] = set()
    for info in archive.infolist():
        name = str(info.filename or "").replace("\\", "/").lstrip("/")
        if name:
            roots.add(name.split("/")[0].lower())
    return any(root == wanted or root.endswith("-" + wanted) for root in roots)


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def extract_app(blob: bytes, dest: Path, commit: str) -> None:
    try:
        archive = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile:
        raise UpdateError("The update archive is not a zip.") from None
    if not archive_matches_commit(archive, commit):
        raise UpdateError("The update archive does not match the commit.")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    prefix = ""
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if name.endswith("/"):
            continue
        first = name.split("/")[0]
        if first:
            prefix = first + "/"
            break
    if not prefix:
        raise UpdateError("The update archive is empty.")
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if not name.startswith(prefix) or name.endswith("/"):
            continue
        rel = name[len(prefix):]
        if not rel or _slip(rel) or _protected(rel):
            if _slip(rel):
                raise UpdateError("The update archive has an unsafe path.")
            continue
        top = rel.split("/")[0]
        if top not in APP_TOP:
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(info))
    missing = [rel for rel in REQUIRED if not (dest / rel).is_file()]
    if missing:
        raise UpdateError("The update archive is missing app files.")
    (dest / "COMMIT").write_text(commit.lower() + "\n", encoding="utf-8")


def snapshot_live(live: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    live = Path(live)
    for name in APP_TOP:
        src = live / name
        if not src.exists() or _protected(name):
            continue
        target = dest / name
        if src.is_dir():
            shutil.copytree(src, target, ignore=_ignore_copy)
        elif src.is_file() and not _is_model_path(name):
            shutil.copy2(src, target)


def _ignore_copy(directory, names):
    dropped = []
    for name in names:
        rel = name
        if name in NEVER_TOUCH or name == "ai_picker_settings.json" or _is_model_path(name):
            dropped.append(name)
    return dropped


def apply_tree(staged: Path, live: Path) -> None:
    """Copy staged app files onto the live tree. Protected paths stay."""
    staged = Path(staged)
    live = Path(live)
    for name in APP_TOP:
        src = staged / name
        if not src.exists() or _protected(name):
            continue
        dest = live / name
        if src.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest, ignore=_ignore_copy)
        elif src.is_file() and not _is_model_path(name):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)


def restore_tree(snapshot: Path, live: Path) -> None:
    apply_tree(snapshot, live)


def install_requirements(live: Path, *, pip=None) -> None:
    req = Path(live) / "requirements.txt"
    if not req.is_file():
        return
    if pip is not None:
        pip(str(req))
        return
    python = sys.executable
    proc = subprocess.run(
        [python, "-m", "pip", "install", "-r", str(req)],
        capture_output=True, timeout=300, **hidden_kwargs(),
    )
    if proc.returncode != 0:
        raise UpdateError("Package install after the update failed.")


# PyInstaller 6 onefile bootloader variables. The running app is pythonw started by the onefile
# Waerhouse.exe, so it keeps the bootloader's _PYI_* values, including the _MEI temp folder that the
# bootloader deleted when it exited. A new Waerhouse.exe started with those values thinks it is a child
# of that bootloader and looks for python312.dll in the deleted folder ("Failed to load Python DLL").
_PYI_ENV_PREFIXES = ("_PYI_", "_MEIPASS")


def env_for_frozen_launch(base=None) -> dict:
    """A copy of the environment that a freshly started PyInstaller onefile exe can boot from."""
    env = dict(os.environ if base is None else base)
    for key in list(env):
        if key.upper().startswith(_PYI_ENV_PREFIXES):
            env.pop(key, None)
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def restart_app(live: Path, *, restarter=None) -> None:
    if restarter is not None:
        restarter()
        return
    live = Path(live)
    exe = live / "Waerhouse.exe"
    if exe.is_file() and os.name == "nt":
        subprocess.Popen(
            [str(exe), "--restart"],
            cwd=str(live),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env_for_frozen_launch(),
            **hidden_kwargs(),
        )
        return
    python = sys.executable
    subprocess.Popen(
        [python, "-m", "waerhouse"],
        cwd=str(live),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **hidden_kwargs(),
    )


def stage_and_swap(
    home: Path,
    live: Path,
    commit: str,
    *,
    download=None,
    pip=None,
    restarter=None,
    progress=None,
    restart: bool = True,
) -> dict:
    """Download, verify, stage, snapshot, swap. Raises UpdateError; live tree restored on failure after swap start."""
    say = progress or (lambda _line: None)
    home = Path(home)
    live = Path(live)
    commit = str(commit or "").strip().lower()
    if not is_commit_sha(commit):
        raise UpdateError("The update commit is not valid.")
    ident = short_id(commit)
    root = update_root(home)
    root.mkdir(parents=True, exist_ok=True)
    versions_dir(home).mkdir(parents=True, exist_ok=True)
    staging = root / f"staging-{ident}"
    previous = current_id(home) or short_id(local_identity(live).get("commit") or "local")
    say("Downloading the update.")
    repo = repo_for()
    token = github_token() if needs_auth() else ""
    url = archive_url(repo, commit)
    blob = download(url) if download is not None else download_archive(url, token=token)
    digest = sha256_bytes(blob)
    say("Checking the archive.")
    extract_app(blob, staging, commit)
    say("Saving the current version.")
    snap = versions_dir(home) / previous
    snapshot_live(live, snap)
    staged_copy = versions_dir(home) / ident
    if staged_copy.exists():
        shutil.rmtree(staged_copy)
    shutil.copytree(staging, staged_copy)
    say("Switching to the new version.")
    try:
        apply_tree(staging, live)
        install_requirements(live, pip=pip)
    except Exception as exc:
        restore_tree(snap, live)
        if isinstance(exc, UpdateError):
            raise
        raise UpdateError("The update could not be applied. The previous version is still in place.") from None
    if previous and previous != ident:
        _write_atomic(previous_file(home), previous)
    _write_atomic(current_file(home), ident)
    pending = {
        "from": previous,
        "to": ident,
        "commit": commit,
        "sha256": digest,
        "size": len(blob),
    }
    _write_atomic(pending_file(home), json.dumps(pending, indent=1))
    shutil.rmtree(staging, ignore_errors=True)
    say("Restarting Waerhouse.")
    if restart:
        _spawn_health_watch(home, live)
        restart_app(live, restarter=restarter)
    return {"ok": True, "from": previous, "to": ident, "commit": commit, "sha256": digest}


def _spawn_health_watch(home: Path, live: Path) -> None:
    """Child process: roll back if the new version never marks itself healthy."""
    watcher = Path(__file__).with_name("watch.py")
    if not watcher.is_file():
        return
    try:
        subprocess.Popen(
            [sys.executable, str(watcher), str(home), str(live), "45"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **hidden_kwargs(),
        )
    except Exception:
        pass


def rollback(home: Path, live: Path, *, restarter=None, restart: bool = True) -> dict:
    home = Path(home)
    live = Path(live)
    prev = previous_id(home)
    snap = versions_dir(home) / prev
    if not prev or not snap.is_dir():
        raise UpdateError("There is no previous Waerhouse version to restore.", "no_previous")
    now = current_id(home)
    restore_tree(snap, live)
    if now:
        _write_atomic(previous_file(home), now)
    _write_atomic(current_file(home), prev)
    try:
        pending_file(home).unlink()
    except OSError:
        pass
    if restart:
        restart_app(live, restarter=restarter)
    return {"ok": True, "from": now, "to": prev}


def mark_healthy(home: Path) -> None:
    path = health_file(home)
    pending = pending_file(home)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, json.dumps({"ok": True}))
        if pending.is_file():
            pending.unlink()
    except OSError:
        pass


def pending_rollback_needed(home: Path) -> bool:
    pending = pending_file(home)
    health = health_file(home)
    if not pending.is_file():
        return False
    try:
        data = json.loads(health.read_text(encoding="utf-8"))
        return not bool(data.get("ok"))
    except (OSError, ValueError):
        return True


def recover_if_unhealthy(home: Path, live: Path, *, restarter=None, restart: bool = False) -> dict | None:
    """If a swap is pending and the new version never marked healthy, restore previous."""
    if not pending_rollback_needed(home):
        if pending_file(home).is_file() and health_file(home).is_file():
            mark_healthy(home)
        return None
    return rollback(home, live, restarter=restarter, restart=restart)
