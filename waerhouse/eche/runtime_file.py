"""<backend>/waerhouse_runtime.json holds only the owner uid. Written atomically, readable only by this user."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from waerhouse.eche.paths import active_backend
from waerhouse.safety.audit import redact


def runtime_path(backend: Path) -> Path:
    return Path(backend) / "waerhouse_runtime.json"


def write_owner_uid(backend: Path, owner_uid: str) -> Path:
    """Temp file, then replace. Permissions match a per-user file (no inherit, this user only)."""
    path = runtime_path(backend)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"owner_uid": str(owner_uid or "")}, separators=(",", ":")) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".runtime-", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    before = _per_user(tmp)
    try:
        _replace(tmp_name, path)
    except OSError:
        # Fail closed: a stale file would keep the old Owner. Remove it so Eche reads "missing".
        for leftover in (tmp, path):
            try:
                os.unlink(leftover)
            except OSError:
                pass
        raise
    after = _per_user(path)
    if not before and not after:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise OSError("could not restrict the runtime file to this user")
    return path


def _replace(src, dst, *, tries: int = 10, wait: float = 0.05, sleep=None) -> None:
    """os.replace, retried briefly: on Windows a reader holding the file open makes replace fail for a moment."""
    import time

    nap = sleep or time.sleep
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            nap(wait)


def write_for_home(home: Path, owner_uid: str) -> Path | None:
    backend = active_backend(home)
    if backend is None:
        # The file still has to exist before the first start once a backend is installed.
        # Callers that have no backend yet get None.
        return None
    return write_owner_uid(backend, owner_uid)


def account_name() -> str:
    """The Windows account name getpass.getuser() would need.

    A scheduled task can start with USERNAME unset. USERPROFILE's last folder
    and GetUserNameW still name the account. Empty means we do not know, and
    the file ACL stays fail-closed.
    """
    for key in ("USERNAME", "USER", "LOGNAME", "LNAME"):
        value = (os.environ.get(key) or "").strip()
        if value:
            return value
    if os.name == "nt":
        try:
            import ctypes

            buf = ctypes.create_unicode_buffer(256)
            size = ctypes.c_ulong(256)
            if ctypes.windll.advapi32.GetUserNameW(buf, ctypes.byref(size)):
                found = str(buf.value or "").strip()
                if found:
                    return found
        except Exception:
            pass
    profile = (os.environ.get("USERPROFILE") or "").strip().replace("/", "\\").rstrip("\\")
    base = profile.rsplit("\\", 1)[-1] if profile else ""
    if base and base not in {".", ".."}:
        return base
    return ""


def publish_account_name() -> str:
    """Put the account name where getpass looks. Does not replace one that is already set."""
    name = account_name()
    if not name:
        return ""
    os.environ.setdefault("USERNAME", name)
    os.environ.setdefault("USER", name)
    os.environ.setdefault("LOGNAME", name)
    return name


def _per_user(path: Path) -> bool:
    """Restrict the file to this user. True when the restriction is in place."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    if os.name != "nt":
        return True
    try:
        import subprocess

        from waerhouse.winproc import hidden_kwargs

        user = publish_account_name()
        if not user:
            return False
        result = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(F)"],
            check=False,
            capture_output=True,
            **hidden_kwargs(),
        )
        return getattr(result, "returncode", 1) == 0
    except Exception:
        return False


def mask_uid(uid: str) -> str:
    text = str(uid or "")
    if len(text) < 4:
        return "***"
    return "***" + text[-2:]


def log_owner_change(old: str, new: str) -> str:
    line = f"owner uid {mask_uid(old)} -> {mask_uid(new)}"
    return redact(line)
