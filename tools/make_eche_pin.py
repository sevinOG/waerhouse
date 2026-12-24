"""Build waerhouse/eche/pin.json from a clean extract of the pinned GitHub zip.

Refuses a git checkout, an installed tree, a zip comment that is not the pinned
commit, and an official_pins_ok() result other than ''. Two runs on the same
extract write byte-identical JSON with sorted paths. Do not hand-edit the hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = "sevinOG/eche"
COMMIT = "4e1d580ccd31c3fff854cbb6b4c9878a0feb6756"
SUBDIR = "eche_source"
EXCLUDE = ["gui", "tests", "scripts", "*.bat", "build_exe.spec"]
PIN_PATH = Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "pin.json"


class PinError(RuntimeError):
    pass


def _excluded(rel: str) -> bool:
    parts = rel.replace("\\", "/").split("/")
    name = parts[-1]
    for pattern in EXCLUDE:
        if pattern.startswith("*."):
            if name.endswith(pattern[1:]):
                return True
        elif pattern in parts or name == pattern:
            return True
    return False


def assert_clean_extract(root: Path) -> None:
    """The pin is hashed only from a zip extract, never a checkout or an install."""
    root = Path(root)
    if (root / ".git").exists() or (root.parent / ".git").exists():
        raise PinError("refusing a git checkout")
    if (root / "waerhouse_eche_launcher.py").is_file() or (root / "waerhouse_runtime.json").exists():
        raise PinError("refusing an installed tree")
    marker = root / ".git"
    if marker.exists():
        raise PinError("refusing a git checkout")


def _bytecode(rel: str) -> bool:
    """Compiled files are not part of the pin. An import must not change the hash set."""
    parts = rel.replace("\\", "/").split("/")
    if "__pycache__" in parts:
        return True
    name = parts[-1].lower()
    return name.endswith(".pyc") or name.endswith(".pyo")


def file_hashes(root: Path) -> dict[str, str]:
    assert_clean_extract(root)
    found: dict[str, str] = {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if _excluded(rel) or _bytecode(rel):
            continue
        found[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(found.items()))


def pin_bytes(files: dict[str, str]) -> bytes:
    pin = {
        "commit": COMMIT,
        "exclude": list(EXCLUDE),
        "files_sha256": dict(sorted(files.items())),
        "repo": REPO,
        "subdir": SUBDIR,
    }
    return (json.dumps(pin, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_pin(files: dict[str, str], dest: Path = PIN_PATH) -> bytes:
    blob = pin_bytes(files)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    return blob


def zip_comment_ok(blob: bytes | str, commit: str = COMMIT) -> bool:
    text = blob.decode("utf-8", "replace") if isinstance(blob, bytes) else str(blob)
    return text.strip().lower() == str(commit).strip().lower()


def archive_matches_commit(archive: zipfile.ZipFile, commit: str = COMMIT) -> bool:
    """True when the zip comment or the archive root directory is the commit SHA."""
    wanted = str(commit or "").strip().lower()
    if zip_comment_ok(archive.comment or b"", wanted):
        return True
    for info in archive.infolist():
        name = str(info.filename or "").replace("\\", "/").lstrip("/")
        first = name.split("/")[0].lower() if name else ""
        if first == wanted or (wanted and first.endswith("-" + wanted)):
            return True
    return False


def extract_subdir(zip_path: Path, dest: Path) -> Path:
    """Extract only eche_source (minus exclude) from a GitHub archive zip."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        if not archive_matches_commit(archive, COMMIT):
            raise PinError("zip comment does not match the pinned commit")
        prefix = None
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            marker = f"/{SUBDIR}/"
            if name.endswith(f"/{SUBDIR}") or f"/{SUBDIR}/" in ("/" + name):
                if prefix is None and marker.strip("/") in name.split("/"):
                    pass
            parts = name.split("/")
            if SUBDIR in parts:
                index = parts.index(SUBDIR)
                prefix = "/".join(parts[: index + 1]) + "/"
                break
        if not prefix:
            raise PinError("the archive has no eche_source directory")
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            rel = name[len(prefix):]
            if not rel or _excluded(rel):
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
    return dest


def official_pins_reason(root: Path) -> str:
    """Run Eche's official_pins_ok in a child process. '' means the pins match.

    Importing core.media_scan here would write __pycache__ into the extract
    before the hashes are taken. -B and PYTHONDONTWRITEBYTECODE keep the tree clean.
    """
    root = Path(root)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import core.media_scan, sys\n"
        "fn = core.media_scan.official_pins_ok\n"
        "result = fn(sys.argv[1])\n"
        "sys.stdout.write(str(result or ''))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(root)],
        cwd=str(root),
        env=env,
        capture_output=True,
        timeout=120,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        tail = detail[-1] if detail else "official pins did not match"
        raise PinError(f"official pins did not match: {tail}")
    return (proc.stdout or b"").decode("utf-8", "replace").strip()


def pin_from_extract(root: Path, *, pins_ok=None, dest: Path = PIN_PATH) -> bytes:
    assert_clean_extract(root)
    files = file_hashes(root)
    reason = official_pins_reason(root) if pins_ok is None else pins_ok(root)
    if reason != "":
        raise PinError(f"official pins did not match: {reason}")
    return write_pin(files, dest)


def main(argv: list[str] | None = None) -> int:
    import tempfile
    import urllib.request

    args = list(sys.argv[1:] if argv is None else argv)
    url = f"https://github.com/{REPO}/archive/{COMMIT}.zip"
    with tempfile.TemporaryDirectory(prefix="eche-pin-") as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "eche.zip"
        if args and args[0] != "--download":
            zip_path = Path(args[0])
        else:
            urllib.request.urlretrieve(url, zip_path)  # noqa: S310 — pinned archive, no credentials
        extract = tmp_path / "extract"
        extract_subdir(zip_path, extract)
        pin_from_extract(extract)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PinError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
