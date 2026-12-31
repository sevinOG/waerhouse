"""Generic one-click installer and existing-install adopter for public GitHub standalone apps.

Safety rules:
- Public HTTPS GitHub repos only (never private repos, never tokens/credentials).
- Never executes .bat/.cmd/.ps1/.vbs files.
- Every subprocess spawn uses hidden_kwargs() (CREATE_NO_WINDOW + SW_HIDE on Windows).
- Installs into an isolated folder under <WAERHOUSE_HOME>/apps/<id>/ with its own venv.
- Registers the app via <WAERHOUSE_HOME>/extensions/<id>/extension.json (no pip into Waerhouse's venv).
- Never deletes, moves, or overwrites user data folders (trading_bots, ai_picker_settings.json, media_library, etc.).
- Detects already-installed local copies (env override, extension folder, pip entry point, ~/Trade, etc.)
  and adopts them instead of reinstalling.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from waerhouse.standalone import StandaloneSpec
from waerhouse.winproc import hidden_kwargs

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_MAX_ARCHIVE_BYTES = 200 * 1024 * 1024  # 200 MB safety cap


class StandaloneInstallError(RuntimeError):
    """Raised when a standalone app cannot be installed or adopted."""


# Built-in catalog for first-party public standalone apps so they can be installed
# even before any extension manifest exists on disk (e.g. migration prompt or fresh install).
MEDIA_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "media_list",
        "description": (
            "List available videos, audio clips, images, and contact sheets in the Media Studio library "
            "and chat attachments posted in the current room."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["all", "video", "audio", "image", "sheet"],
                    "description": "Filter by media kind (default: all).",
                },
            },
        },
    },
    {
        "name": "media_probe",
        "description": "Inspect video/audio metadata (duration, resolution, fps, codec, audio stream) via ffprobe.",
        "parameters": {
            "type": "object",
            "properties": {
                "media_id": {
                    "type": "string",
                    "description": "Library media_id, chat attachment media_id, filename, or file path.",
                },
            },
            "required": ["media_id"],
        },
    },
    {
        "name": "video_contact_sheet",
        "description": "Generate a JPEG contact sheet of timestamped frames from a video in the library or chat.",
        "parameters": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Library or chat attachment media_id, filename, or path."},
                "times": {"type": "array", "items": {"type": "number"}},
                "center": {"type": "number"},
                "n_frames": {"type": "integer", "default": 9},
                "step": {"type": "number", "default": 0.5},
            },
            "required": ["media_id"],
        },
    },
    {
        "name": "video_plan_edit",
        "description": "Detect events and draft an Edit Decision List (EDL) for a video.",
        "parameters": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Library or chat attachment media_id, filename, or path."},
                "style": {"type": "string", "default": "generic"},
                "target_len": {"type": "number", "default": 60.0},
                "title": {"type": "string"},
                "require_approval": {"type": "boolean", "default": False},
            },
            "required": ["media_id"],
        },
    },
    {
        "name": "video_edit",
        "description": (
            "Submit a background ffmpeg video/audio edit job using a list of operations "
            "(supported ops: concat/splice/transition, trim/cut, speed, layout_9x16/reframe/crop, "
            "audio/loudnorm/music, captions/text)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of library media_ids, chat attachment media_ids, filenames, or paths.",
                },
                "ops": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "Ordered edit operations, e.g. [{'op': 'concat', 'transition': 'cut'}], "
                        "{'op': 'trim', 'start': 0, 'end': 10}, {'op': 'speed', 'factor': 1.5}."
                    ),
                },
                "output_name": {"type": "string", "default": "edited.mp4"},
                "gpu": {"type": "boolean", "default": True},
            },
            "required": ["inputs", "ops"],
        },
    },
    {
        "name": "video_auto_edit",
        "description": "Automatically plan and render an edited highlight video from one or more clips.",
        "parameters": {
            "type": "object",
            "properties": {
                "clips": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of library or chat attachment media_ids, filenames, or paths.",
                },
                "title": {"type": "string", "default": "auto_edit"},
                "style": {"type": "string", "default": "generic"},
                "target_len": {"type": "number", "default": 60.0},
                "formats": {"type": "array", "items": {"type": "string"}},
                "transition": {"type": "string", "default": "auto"},
                "loudnorm": {"type": "number", "default": -14.0},
                "music_id": {"type": "string"},
                "music_gain": {"type": "number", "default": 0.4},
                "duck": {"type": "boolean", "default": True},
                "require_approval": {"type": "boolean", "default": False},
                "gpu": {"type": "boolean", "default": True},
            },
            "required": ["clips"],
        },
    },
    {
        "name": "media_job_status",
        "description": "Check progress and output of one background media job or list recent jobs.",
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Optional job_id to inspect; omit to list recent jobs."},
            },
        },
    },
    {
        "name": "video_qa_check",
        "description": "Run automated QA checks (black frames, frozen frames, silence, audio levels) on a video.",
        "parameters": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Library or chat attachment media_id, filename, or path."},
            },
            "required": ["media_id"],
        },
    },
]


def known_tool_schemas(app_id: str) -> dict[str, dict[str, Any]]:
    """Return fallback tool schemas for a known standalone app (keyed by tool name)."""
    key = str(app_id or "").strip().lower()
    entry = KNOWN_STANDALONE_APPS.get(key)
    if not isinstance(entry, dict):
        return {}
    tp = entry.get("tool_proxy")
    if not isinstance(tp, dict):
        return {}
    return {
        str(s.get("name")): s
        for s in (tp.get("schemas") or [])
        if isinstance(s, dict) and s.get("name")
    }


KNOWN_STANDALONE_APPS: dict[str, dict[str, Any]] = {
    "trade": {
        "id": "trade",
        "label": "Trade",
        "icon_svg": '<path d="M4 17l5-5 3 3 7-8"/><path d="M15 7h4v4"/>',
        "base_url": "http://127.0.0.1:18421",
        "health_path": "/api/v1/health",
        "api_prefix": "/api/v1/trading",
        "mobile_module": "trading.js",
        "mobile_css": "trading.css",
        "mobile_rel": "trade/mobile_web",
        "nav_order": 50,
        "description": "Standalone Trading monitor, research shadows, and AI picker.",
        "env_dir_var": "TRADE_APP_DIR",
        "package_name": "trade",
        "launch_script": "launch_trade.pyw",
        "local_dir_names": ("Trade", "trade"),
        "standalone": {
            "launch": ["{pythonw}", "{dir}/launch_trade.pyw"],
            "cwd": "{dir}",
            "detect": ["{dir}/launch_trade.pyw"],
            "repo": "sevinOG/trade",
            "ref": "main",
            "private": False,
            "installer": "github",
        },
    },
    "media": {
        "id": "media",
        "label": "Media",
        "icon_svg": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M10 9l5 3-5 3z"/>',
        "base_url": "http://127.0.0.1:18422",
        "health_path": "/api/v1/health",
        "api_prefix": "/api/v1/media-lib",
        "mobile_module": "media.js",
        "mobile_css": "media.css",
        "mobile_rel": "media_app/mobile_web",
        "nav_order": 45,
        "description": "Standalone Media Studio: local library, ffmpeg render jobs, EDL review, and agent tools.",
        "env_dir_var": "MEDIA_APP_DIR",
        "package_name": "media_app",
        "launch_script": "launch_media.pyw",
        "local_dir_names": ("Media", "media", "MediaStudio"),
        "tool_proxy": {
            "permission": "allow_video_edit",
            "endpoint": "/api/v1/media-lib/tools/{name}",
            "schemas_endpoint": "/api/v1/media-lib/tools",
            "names": [
                "media_list",
                "media_probe",
                "video_edit",
                "video_auto_edit",
                "media_job_status",
                "video_contact_sheet",
                "video_plan_edit",
                "video_qa_check",
            ],
            "schemas": MEDIA_TOOL_SCHEMAS,
        },
        "standalone": {
            "launch": ["{pythonw}", "{dir}/launch_media.pyw"],
            "cwd": "{dir}",
            "detect": ["{dir}/launch_media.pyw"],
            "repo": "sevinOG/media",
            "ref": "main",
            "private": False,
            "installer": "github",
        },
    },
}


def known_spec(app_id: str) -> StandaloneSpec | None:
    key = str(app_id or "").strip().lower()
    entry = KNOWN_STANDALONE_APPS.get(key)
    if not entry:
        return None
    st = entry["standalone"]
    return StandaloneSpec(
        key=key,
        label=entry["label"],
        launch=tuple(st["launch"]),
        cwd=st["cwd"],
        detect=tuple(st["detect"]),
        repo=st["repo"],
        private=bool(st.get("private", False)),
        installer=str(st.get("installer") or "github"),
        app_dir=str(apps_root() / key / "app"),
        extra={"ref": str(st.get("ref") or "main")},
    )


def _data_home(home: Path | None = None) -> Path:
    if home is not None:
        return Path(home)
    from waerhouse.paths import data_dir

    return data_dir()


def apps_root(home: Path | None = None) -> Path:
    return _data_home(home) / "apps"


def extensions_dir(home: Path | None = None) -> Path:
    return _data_home(home) / "extensions"


def validate_repo(repo: str) -> str:
    clean = str(repo or "").strip().strip("/")
    if not _REPO_RE.fullmatch(clean):
        raise StandaloneInstallError(f"Invalid GitHub repository: {repo!r}")
    parts = clean.split("/")
    if any(p in (".", "..") for p in parts):
        raise StandaloneInstallError(f"Invalid GitHub repository: {repo!r}")
    return clean


def _venv_python(venv_path: Path, *, windowless: bool = False) -> Path:
    if os.name == "nt":
        name = "pythonw.exe" if windowless else "python.exe"
        cand = venv_path / "Scripts" / name
        if cand.is_file() or windowless:
            return cand
        return venv_path / "Scripts" / "python.exe"
    return venv_path / "bin" / "python"


def _slip(rel: str) -> bool:
    text = str(rel or "").replace("\\", "/")
    if not text or text.startswith("/") or text.startswith("//"):
        return True
    if Path(text).is_absolute() or (len(text) >= 2 and text[1] == ":"):
        return True
    return ".." in text.split("/")


def archive_matches_commit(archive: zipfile.ZipFile, commit: str) -> bool:
    wanted = str(commit or "").strip().lower()
    if not _SHA_RE.fullmatch(wanted):
        return False
    comment = (archive.comment or b"").decode("utf-8", "replace").strip().lower()
    if comment == wanted:
        return True
    roots: set[str] = set()
    for info in archive.infolist():
        name = str(info.filename or "").replace("\\", "/").lstrip("/")
        if name:
            first = name.split("/")[0].lower()
            if first:
                roots.add(first)
    return any(r == wanted or r.endswith("-" + wanted) for r in roots)


def resolve_commit_sha(
    repo: str,
    ref: str = "main",
    *,
    fetch: Callable[[str], bytes | str | dict] | None = None,
    run: Callable[[list[str]], bytes | str] | None = None,
) -> str:
    """Resolve a public GitHub branch/tag/SHA to a 40-char commit SHA (no auth tokens)."""
    clean_repo = validate_repo(repo)
    clean_ref = str(ref or "main").strip() or "main"
    if _SHA_RE.fullmatch(clean_ref.lower()):
        return clean_ref.lower()

    api_url = f"https://api.github.com/repos/{clean_repo}/commits/{clean_ref}"
    api_err: Exception | None = None
    try:
        if fetch is not None:
            raw = fetch(api_url)
        else:
            req = urllib.request.Request(
                api_url,
                headers={
                    "User-Agent": "waerhouse-standalone-installer",
                    "Accept": "application/vnd.github+json",
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 — public HTTPS lookup
                raw = resp.read()
        payload = json.loads(raw.decode("utf-8")) if isinstance(raw, (bytes, bytearray)) else (
            json.loads(raw) if isinstance(raw, str) else raw
        )
        sha = str((payload or {}).get("sha") or "").strip().lower()
        if _SHA_RE.fullmatch(sha):
            return sha
    except Exception as exc:
        api_err = exc

    try:
        cmd = ["git", "ls-remote", f"https://github.com/{clean_repo}.git", f"refs/heads/{clean_ref}"]
        if run is not None:
            raw_out = run(cmd)
            text = raw_out.decode("utf-8", "replace") if isinstance(raw_out, (bytes, bytearray)) else str(raw_out or "")
        else:
            proc = subprocess.run(cmd, capture_output=True, timeout=20, **hidden_kwargs())
            if proc.returncode != 0:
                raise StandaloneInstallError(f"Could not resolve commit for {clean_repo}@{clean_ref}.")
            text = (proc.stdout or b"").decode("utf-8", "replace")
        token = text.strip().split()[0].lower() if text.strip() else ""
        if _SHA_RE.fullmatch(token):
            return token
    except StandaloneInstallError:
        raise
    except Exception as exc:
        raise StandaloneInstallError(f"Could not resolve commit for {clean_repo}@{clean_ref}.") from (api_err or exc)

    raise StandaloneInstallError(f"Could not resolve commit SHA for {clean_repo}@{clean_ref}.")


def download_archive(
    repo: str,
    commit: str,
    dest_zip: Path,
    *,
    fetch_bytes: Callable[[str], bytes] | None = None,
) -> Path:
    """Download public GitHub commit zip archive with size cap and no credentials."""
    clean_repo = validate_repo(repo)
    sha = str(commit or "").strip().lower()
    if not _SHA_RE.fullmatch(sha):
        raise StandaloneInstallError("Invalid commit SHA.")
    url = f"https://github.com/{clean_repo}/archive/{sha}.zip"
    dest_zip.parent.mkdir(parents=True, exist_ok=True)

    if fetch_bytes is not None:
        data = fetch_bytes(url)
        if len(data) > _MAX_ARCHIVE_BYTES:
            raise StandaloneInstallError("Downloaded archive exceeds maximum allowed size.")
        dest_zip.write_bytes(data)
        return dest_zip

    req = urllib.request.Request(url, headers={"User-Agent": "waerhouse-standalone-installer"})
    total = 0
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 — public GitHub archive
        with dest_zip.open("wb") as fh:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_ARCHIVE_BYTES:
                    raise StandaloneInstallError("Downloaded archive exceeds maximum allowed size.")
                fh.write(chunk)
    return dest_zip


def extract_verified_archive(zip_path: Path, commit: str, extract_root: Path) -> Path:
    """Verify commit match & zip-slip safety, extract, and return the unwrapped repo directory."""
    if extract_root.exists():
        shutil.rmtree(extract_root, ignore_errors=True)
    extract_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        if not archive_matches_commit(zf, commit):
            raise StandaloneInstallError("Downloaded archive does not match the verified commit SHA.")
        for info in zf.infolist():
            if _slip(info.filename):
                raise StandaloneInstallError(f"Unsafe path in archive: {info.filename!r}")
        zf.extractall(extract_root)

    entries = [p for p in extract_root.iterdir() if p.is_dir()]
    if len(entries) == 1:
        return entries[0]
    return extract_root


def _detect_files_for_app(app_id: str, spec: StandaloneSpec | None) -> list[str]:
    if spec is not None and spec.detect:
        names = []
        for item in spec.detect:
            clean = item.replace("{dir}/", "").replace("{dir}\\", "")
            names.append(clean)
        return names
    entry = KNOWN_STANDALONE_APPS.get(app_id)
    if entry and entry.get("launch_script"):
        return [str(entry["launch_script"])]
    return [f"launch_{app_id}.pyw"]


def _dir_matches_app(folder: Path, app_id: str, spec: StandaloneSpec | None) -> bool:
    if not folder.is_dir():
        return False
    checks = _detect_files_for_app(app_id, spec)
    for rel in checks:
        p = Path(rel)
        cand = p if p.is_absolute() else (folder / rel)
        if not cand.exists():
            return False
    return True


def detect_existing_install(
    app_id: str,
    spec: StandaloneSpec | None = None,
    *,
    home: Path | None = None,
) -> dict[str, Any] | None:
    """Detect an already-installed local copy of a standalone app to adopt instead of reinstalling.

    Checks in order:
    1. Env var override (<ID>_APP_DIR, e.g. TRADE_APP_DIR / MEDIA_APP_DIR)
    2. Existing manifest in <WAERHOUSE_HOME>/extensions/<id>/extension.json
    3. Installed Python entry point in group 'waerhouse.extensions'
    4. Managed install folder <WAERHOUSE_HOME>/apps/<id>/app
    5. Declared spec.app_dir
    6. Common local directories (~/Trade, ~/trade, ~/Media, etc.)
    """
    key = str(app_id or "").strip().lower()
    entry = KNOWN_STANDALONE_APPS.get(key, {})
    wh_home = _data_home(home)

    # 1. Env var override
    env_var = str(entry.get("env_dir_var") or f"{key.upper()}_APP_DIR")
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        p = Path(env_val).expanduser()
        if _dir_matches_app(p, key, spec):
            return {"source": f"env:{env_var}", "app_dir": str(p.resolve()), "venv_python": ""}

    # 2. Existing extension manifest folder
    ext_manifest = extensions_dir(wh_home) / key / "extension.json"
    if ext_manifest.is_file():
        try:
            raw = json.loads(ext_manifest.read_text(encoding="utf-8-sig"))
            st = raw.get("standalone") if isinstance(raw, dict) else {}
            st_dir = str((st or {}).get("dir") or "").strip()
            if st_dir:
                p = Path(st_dir).expanduser()
                if _dir_matches_app(p, key, spec):
                    return {"source": "extension_manifest", "app_dir": str(p.resolve()), "venv_python": ""}
        except Exception:
            pass

    # 3. Installed Python entry point in waerhouse.extensions
    try:
        eps = importlib.metadata.entry_points()
        group = eps.select(group="waerhouse.extensions") if hasattr(eps, "select") else eps.get("waerhouse.extensions", [])
        for ep in group:
            if ep.name.strip().lower() == key:
                pkg = str(entry.get("package_name") or key)
                mod_spec = importlib.util.find_spec(pkg)
                if mod_spec and mod_spec.origin:
                    cand = Path(mod_spec.origin).resolve().parent.parent
                    if _dir_matches_app(cand, key, spec):
                        return {"source": "entry_point", "app_dir": str(cand), "venv_python": ""}
    except Exception:
        pass

    # 4. Managed apps folder
    managed_app = apps_root(wh_home) / key / "app"
    if _dir_matches_app(managed_app, key, spec):
        vpy = _venv_python(apps_root(wh_home) / key / ".venv", windowless=True)
        return {
            "source": "managed_apps",
            "app_dir": str(managed_app.resolve()),
            "venv_python": str(vpy) if vpy.is_file() else "",
        }

    # 5. spec.app_dir
    if spec is not None and spec.app_dir:
        p = Path(spec.app_dir).expanduser()
        if _dir_matches_app(p, key, spec):
            return {"source": "spec_dir", "app_dir": str(p.resolve()), "venv_python": ""}

    # 6. Common home folders
    for folder_name in entry.get("local_dir_names", ()):
        cand = Path.home() / folder_name
        if _dir_matches_app(cand, key, spec):
            return {"source": "home_folder", "app_dir": str(cand.resolve()), "venv_python": ""}

    return None


def write_extension_manifest(
    app_id: str,
    app_dir: Path,
    *,
    spec: StandaloneSpec | None = None,
    venv_pythonw: Path | None = None,
    home: Path | None = None,
    commit: str = "",
) -> Path:
    """Write <WAERHOUSE_HOME>/extensions/<id>/extension.json so Waerhouse discovers the app
    without pip-installing anything into Waerhouse's own venv."""
    key = str(app_id or "").strip().lower()
    if not _ID_RE.fullmatch(key):
        raise StandaloneInstallError(f"Invalid app id: {app_id!r}")

    wh_home = _data_home(home)
    catalog = KNOWN_STANDALONE_APPS.get(key, {})

    # Check if the app itself ships an extension.json or extension.json.example we can merge from
    shipped: dict[str, Any] = {}
    for name in ("extension.json", "extension.json.example"):
        cand = app_dir / name
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict):
                    shipped = raw
                    break
            except Exception:
                pass

    label = (
        (spec.label if spec and spec.label else "")
        or str(shipped.get("label") or "")
        or str(catalog.get("label") or key.title())
    )
    launch_script = str(catalog.get("launch_script") or f"launch_{key}.pyw")
    py_exe = str(venv_pythonw) if (venv_pythonw is not None and venv_pythonw.is_file()) else "{pythonw}"
    default_launch = [py_exe, "{dir}/" + launch_script]

    # Resolve mobile_dir relative to app_dir if present
    mobile_dir_str = ""
    for rel in (shipped.get("mobile_dir"), catalog.get("mobile_rel"), "mobile_web"):
        if not rel:
            continue
        cand = (app_dir / str(rel)).resolve()
        if cand.is_dir():
            mobile_dir_str = str(cand)
            break

    standalone_block: dict[str, Any] = {
        "launch": list(spec.launch) if (spec and spec.launch and py_exe == "{pythonw}") else default_launch,
        "cwd": "{dir}",
        "detect": [f"{{dir}}/{launch_script}"],
        "dir": str(app_dir.resolve()),
        "repo": (spec.repo if spec and spec.repo else str((shipped.get("standalone") or {}).get("repo") or (catalog.get("standalone") or {}).get("repo") or "")),
        "private": bool(spec.private) if spec is not None else bool((catalog.get("standalone") or {}).get("private", False)),
        "installer": "github",
    }
    if commit:
        standalone_block["commit"] = commit

    manifest: dict[str, Any] = {
        "id": key,
        "label": label,
        "icon_svg": str(shipped.get("icon_svg") or catalog.get("icon_svg") or ""),
        "base_url": str(shipped.get("base_url") or catalog.get("base_url") or ""),
        "health_path": str(shipped.get("health_path") or catalog.get("health_path") or "/api/v1/health"),
        "api_prefix": str(shipped.get("api_prefix") or catalog.get("api_prefix") or ""),
        "mobile_module": str(shipped.get("mobile_module") or catalog.get("mobile_module") or ""),
        "mobile_css": str(shipped.get("mobile_css") or catalog.get("mobile_css") or ""),
        "mobile_dir": mobile_dir_str,
        "nav_order": int(shipped.get("nav_order") if shipped.get("nav_order") is not None else catalog.get("nav_order", 50)),
        "description": str(shipped.get("description") or catalog.get("description") or f"Standalone {label} app."),
        "standalone": standalone_block,
    }
    if catalog.get("tool_proxy"):
        manifest["tool_proxy"] = catalog["tool_proxy"]
    elif shipped.get("tool_proxy"):
        manifest["tool_proxy"] = shipped["tool_proxy"]

    out_dir = extensions_dir(wh_home) / key
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "extension.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


@dataclass
class InstallProgress:
    app_id: str
    label: str = ""
    phase: str = "idle"  # idle | running | completed | adopted | failed
    progress: int = 0    # 0..100
    stage: str = ""
    message: str = ""
    error: str = ""
    app_dir: str = ""
    manifest_path: str = ""
    commit: str = ""
    adopted: bool = False
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def install_standalone_app(
    spec: StandaloneSpec,
    *,
    home: Path | None = None,
    on_progress: Callable[[int, str, str], None] | None = None,
    fetch: Callable[[str], bytes | str | dict] | None = None,
    fetch_bytes: Callable[[str], bytes] | None = None,
    run_cmd: Callable[[list[str]], Any] | None = None,
    allow_adopt: bool = True,
) -> InstallProgress:
    """Adopt an existing local install or download & install a public GitHub standalone app."""
    app_id = str(spec.key or "").strip().lower()
    if not _ID_RE.fullmatch(app_id):
        raise StandaloneInstallError(f"Invalid app id: {spec.key!r}")
    label = spec.label or app_id.title()
    wh_home = _data_home(home)

    def _emit(pct: int, stage: str, msg: str) -> None:
        if on_progress is not None:
            try:
                on_progress(pct, stage, msg)
            except Exception:
                pass

    # 1. Adopt existing local install if present (never reinstall over a working copy!)
    if allow_adopt:
        _emit(5, "detect", f"Checking for an existing {label} installation…")
        existing = detect_existing_install(app_id, spec, home=wh_home)
        if existing is not None:
            found_dir = Path(existing["app_dir"])
            vpy = Path(existing["venv_python"]) if existing.get("venv_python") else None
            _emit(80, "register", f"Found existing {label} ({existing['source']}). Registering extension…")
            manifest = write_extension_manifest(app_id, found_dir, spec=spec, venv_pythonw=vpy, home=wh_home)
            try:
                from waerhouse import extensions

                extensions.discover(force=True)
            except Exception:
                pass
            _emit(100, "adopted", f"Connected existing {label} at {found_dir}.")
            return InstallProgress(
                app_id=app_id,
                label=label,
                phase="adopted",
                progress=100,
                stage="adopted",
                message=f"Adopted existing {label} installation ({existing['source']}).",
                app_dir=str(found_dir),
                manifest_path=str(manifest),
                adopted=True,
            )

    # 2. Public GitHub validation
    if spec.private:
        raise StandaloneInstallError(
            f"{label} is marked private. Open its download page with an account that has access."
        )
    repo = validate_repo(spec.repo)
    ref = str((spec.extra or {}).get("ref") or "main")

    # 3. Resolve commit SHA
    _emit(15, "resolve", f"Resolving latest commit for {repo} ({ref})…")
    sha = resolve_commit_sha(repo, ref, fetch=fetch)

    install_root = apps_root(wh_home) / app_id
    staging = install_root / ".staging"
    zip_path = staging / f"{sha}.zip"
    extract_dir = staging / "extract"
    target_app = install_root / "app"
    venv_path = install_root / ".venv"

    # 4. Download archive
    _emit(30, "download", f"Downloading {repo}@{sha[:10]}…")
    download_archive(repo, sha, zip_path, fetch_bytes=fetch_bytes)

    # 5. Verify & extract
    _emit(45, "extract", "Verifying commit archive and extracting…")
    unwrapped = extract_verified_archive(zip_path, sha, extract_dir)

    # 6. Atomic swap into <apps>/<id>/app (with rollback on error)
    _emit(55, "swap", f"Staging {label} into {target_app}…")
    old_backup: Path | None = None
    if target_app.exists():
        old_backup = install_root / "app.old"
        if old_backup.exists():
            shutil.rmtree(old_backup, ignore_errors=True)
        os.replace(target_app, old_backup)
    try:
        shutil.move(str(unwrapped), str(target_app))
    except Exception:
        if old_backup is not None and old_backup.exists() and not target_app.exists():
            os.replace(old_backup, target_app)
        raise

    # 7. Create isolated venv & pip install (hidden console only!)
    def _run_hidden(argv: list[str]) -> None:
        if run_cmd is not None:
            run_cmd(argv)
            return
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=600, **hidden_kwargs())
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise StandaloneInstallError(f"Command failed ({Path(argv[0]).name}): {err_tail}")

    try:
        _emit(65, "venv", f"Creating isolated Python environment for {label}…")
        if not _venv_python(venv_path).is_file():
            _run_hidden([sys.executable, "-m", "venv", str(venv_path)])

        _emit(78, "pip", f"Installing {label} dependencies…")
        vpy = _venv_python(venv_path, windowless=False)
        _run_hidden([
            str(vpy), "-m", "pip", "install",
            "--no-input", "--disable-pip-version-check",
            str(target_app),
        ])
    except Exception:
        # Roll back app folder if pip failed
        if old_backup is not None and old_backup.exists():
            shutil.rmtree(target_app, ignore_errors=True)
            os.replace(old_backup, target_app)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if old_backup is not None and old_backup.exists():
        shutil.rmtree(old_backup, ignore_errors=True)

    # 8. Write install_meta.json + extension.json & refresh extension registry
    _emit(92, "register", f"Registering {label} extension…")
    vpyw = _venv_python(venv_path, windowless=True)
    meta = {
        "app_id": app_id,
        "label": label,
        "repo": repo,
        "commit": sha,
        "app_dir": str(target_app.resolve()),
        "venv_python": str(_venv_python(venv_path, windowless=False)),
        "venv_pythonw": str(vpyw),
        "installed_at": time.time(),
    }
    (install_root / "install_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    manifest = write_extension_manifest(
        app_id, target_app, spec=spec, venv_pythonw=vpyw, home=wh_home, commit=sha,
    )
    try:
        from waerhouse import extensions

        extensions.discover(force=True)
    except Exception:
        pass

    _emit(100, "completed", f"{label} installed ({sha[:10]}).")
    return InstallProgress(
        app_id=app_id,
        label=label,
        phase="completed",
        progress=100,
        stage="completed",
        message=f"{label} installed ({sha[:10]}).",
        app_dir=str(target_app.resolve()),
        manifest_path=str(manifest),
        commit=sha,
        adopted=False,
    )


class StandaloneInstallManager:
    """Thread-safe background install coordinator shared by Desktop UI and Mobile API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, InstallProgress] = {}

    def status(self, app_id: str) -> dict[str, Any]:
        key = str(app_id or "").strip().lower()
        with self._lock:
            st = self._states.get(key)
            if st is not None:
                return st.to_dict()
        existing = detect_existing_install(key, known_spec(key))
        return {
            "app_id": key,
            "phase": "idle",
            "progress": 0,
            "installed": existing is not None,
            "app_dir": existing["app_dir"] if existing else "",
        }

    def start_install(
        self,
        spec: StandaloneSpec,
        *,
        home: Path | None = None,
        on_done: Callable[[InstallProgress], None] | None = None,
    ) -> dict[str, Any]:
        key = str(spec.key or "").strip().lower()
        with self._lock:
            cur = self._states.get(key)
            if cur is not None and cur.phase == "running":
                return cur.to_dict()
            prog = InstallProgress(
                app_id=key,
                label=spec.label or key.title(),
                phase="running",
                progress=5,
                stage="starting",
                message=f"Starting {spec.label or key} install…",
            )
            self._states[key] = prog

        def _update(pct: int, stage: str, msg: str) -> None:
            with self._lock:
                st = self._states.get(key)
                if st is not None:
                    st.progress = pct
                    st.stage = stage
                    st.message = msg
                    st.updated_at = time.time()

        def _worker() -> None:
            try:
                res = install_standalone_app(spec, home=home, on_progress=_update)
            except Exception as exc:
                res = InstallProgress(
                    app_id=key,
                    label=spec.label or key.title(),
                    phase="failed",
                    progress=0,
                    stage="failed",
                    error=str(exc),
                    message=f"Install failed: {exc}",
                )
            with self._lock:
                self._states[key] = res
            if on_done is not None:
                try:
                    on_done(res)
                except Exception:
                    pass

        threading.Thread(target=_worker, name=f"standalone-install-{key}", daemon=True).start()
        return prog.to_dict()


_MANAGER = StandaloneInstallManager()


def manager() -> StandaloneInstallManager:
    return _MANAGER
