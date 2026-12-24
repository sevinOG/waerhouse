"""Build and unpack the app payload that ships inside the installer.

The payload is the tracked source of the app only: the ``waerhouse`` package, the phone
web app, runtime requirements, README and license notices. No models, no model weights,
no tests, no screenshots, no Android project, no developer launchers.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

INCLUDE_PREFIXES = ("waerhouse/", "mobile_web/")
INCLUDE_FILES = (
    "README.md",
    "pyproject.toml",
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "THIRD_PARTY_NOTICES.md",
    "THIRD_PARTY_NOTICES.txt",
    "NOTICE",
    "NOTICE.md",
)
EXCLUDE_PREFIXES = ("mobile_web/dev/",)
PUBLIC_EXCLUDE_PREFIXES = (
    "waerhouse/trading/",
    "waerhouse/localgen/v2a/",
)
PUBLIC_EXCLUDE_FILES = (
    "waerhouse/ui/trading_page.py",
    "waerhouse/ui/ai_picker_panel.py",
    "mobile_web/js/trading.js",
    "waerhouse/runtime/download.py",
    "waerhouse/runtime/gguf_tool.py",
    "waerhouse/localgen/audio_run.py",
)
EXCLUDE_PARTS = ("__pycache__", "models", ".git", ".venv", "dist", "build")
# Model weights and other large binaries never ship. Users bring their own models.
MODEL_SUFFIXES = (
    ".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".h5", ".tflite",
    ".pkl", ".engine", ".msgpack",
)
PAYLOAD_META = "payload_meta.json"


def _norm(path: str) -> str:
    return path.replace("\\", "/")


def is_model_file(path: str) -> bool:
    p = PurePosixPath(_norm(path))
    if any(part.lower() == "models" for part in p.parts[:-1]):
        return True
    return p.suffix.lower() in MODEL_SUFFIXES


def wanted(path: str, *, public: bool = True) -> bool:
    path = _norm(path)
    parts = PurePosixPath(path).parts
    if any(part in EXCLUDE_PARTS for part in parts):
        return False
    if any(path.startswith(prefix) for prefix in EXCLUDE_PREFIXES):
        return False
    if public:
        if path in PUBLIC_EXCLUDE_FILES:
            return False
        if any(path.startswith(prefix) for prefix in PUBLIC_EXCLUDE_PREFIXES):
            return False
    if is_model_file(path):
        return False
    if path in INCLUDE_FILES:
        return True
    return any(path.startswith(prefix) for prefix in INCLUDE_PREFIXES)


def tracked_files(repo: Path) -> list[str]:
    repo = Path(repo)
    if (repo / ".git").exists():
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z"], check=True, capture_output=True
        ).stdout.decode("utf-8")
        return [p for p in out.split("\0") if p]
    # Exported public tree (no .git directory): walk files directly.
    found: list[str] = []
    for p in repo.rglob("*"):
        if not p.is_file():
            continue
        rel = _norm(str(p.relative_to(repo)))
        if any(part in EXCLUDE_PARTS for part in PurePosixPath(rel).parts):
            continue
        found.append(rel)
    return sorted(found)


def runtime_requirements(repo: Path) -> str:
    """What RUN.bat installs (requirements.txt) minus the test packages."""
    deps: list[str] = []
    req = Path(repo) / "requirements.txt"
    if req.is_file():
        for line in req.read_text(encoding="utf-8").splitlines():
            item = line.split("#", 1)[0].strip()
            if item and not any(fnmatch.fnmatch(item.lower(), pat) for pat in ("pytest*", "coverage*")):
                deps.append(item)
    if not deps:
        try:
            import tomllib

            data = tomllib.loads((Path(repo) / "pyproject.toml").read_text(encoding="utf-8"))
            deps = list(data.get("project", {}).get("dependencies", []))
        except Exception:
            deps = []
    header = "# Runtime packages installed by the Waerhouse installer. No models are installed.\n"
    return header + "\n".join(deps) + "\n"


def app_version(repo: Path) -> str:
    init = Path(repo) / "waerhouse" / "__init__.py"
    try:
        for line in init.read_text(encoding="utf-8").splitlines():
            if line.startswith("__version__"):
                return line.split("=", 1)[1].strip().strip("\"'")
    except OSError:
        pass
    return "0.0.0"


def git_commit(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True
        ).stdout.decode().strip()
    except Exception:
        return ""


def build_payload(
    repo: Path,
    out_zip: Path,
    extra_files: dict[str, Path] | None = None,
    *,
    public: bool = True,
) -> dict:
    repo = Path(repo)
    files = sorted(p for p in tracked_files(repo) if wanted(p, public=public) and (repo / p).is_file())
    if "waerhouse/__main__.py" not in files:
        raise RuntimeError("Payload is missing waerhouse/__main__.py")
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "app_version": app_version(repo),
        "commit": git_commit(repo),
        "files": len(files),
        "models_included": False,
        "public_build": public,
    }
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(repo / rel, rel)
        zf.writestr("requirements-runtime.txt", runtime_requirements(repo))
        for arc, src in (extra_files or {}).items():
            zf.write(src, arc)
        zf.writestr(PAYLOAD_META, json.dumps(meta, indent=2))
    meta["sha256"] = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    meta["bytes"] = out_zip.stat().st_size
    return meta


def read_meta(source) -> dict:
    with zipfile.ZipFile(source) as zf:
        try:
            return json.loads(zf.read(PAYLOAD_META).decode("utf-8"))
        except KeyError:
            return {}


def _safe_target(root: Path, name: str) -> Path:
    rel = PurePosixPath(_norm(name))
    if rel.is_absolute() or ".." in rel.parts or (len(name) > 1 and name[1] == ":"):
        raise RuntimeError(f"Unsafe path in payload: {name}")
    return root.joinpath(*rel.parts)


def extract_payload(source, dest: Path) -> list[str]:
    """Unpack the payload into dest. Returns install-relative paths written (forward slashes).

    Model files are skipped even if a payload somehow contains one.
    """
    dest = Path(dest)
    written: list[str] = []
    with zipfile.ZipFile(source) as zf:
        for name in zf.namelist():
            if name.endswith("/") or name == PAYLOAD_META or is_model_file(name):
                continue
            target = _safe_target(dest, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(name))
            written.append(_norm(name))
    return written
