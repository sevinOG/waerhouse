"""Generic extension registry for Waerhouse.

Allows external standalone apps or local plugins to register:
- Desktop tabs (PySide6 widget factory or generic standalone-app host page)
- Mobile web tabs (dynamic ES module + optional CSS served at /ext/<id>/)
- Authenticated API routes (custom aiohttp registrar or reverse proxy to a standalone HTTP server)
- Agent tools (registered into waerhouse.tools.registry)

Discovery sources (skipped when WAERHOUSE_DISABLE_EXTENSIONS=1):
1. Python entry points in group "waerhouse.extensions"
2. Local extension folders/files under <WAERHOUSE_HOME>/extensions and WAERHOUSE_EXTENSIONS_DIR:
   - <dir>/<name>/extension.json (declarative manifest for a standalone HTTP app)
   - <dir>/<name>/plugin.py or <dir>/<name>.py (defining register(registry) or get_extension())
   - <dir>/<name>.json (standalone manifest file)
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from aiohttp import ClientError, ClientSession, ClientTimeout, web

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_HOP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
})

DEFAULT_ICON_SVG = (
    '<rect x="4" y="4" width="7" height="7" rx="1.5"/>'
    '<rect x="13" y="4" width="7" height="7" rx="1.5"/>'
    '<rect x="4" y="13" width="7" height="7" rx="1.5"/>'
    '<rect x="13" y="13" width="7" height="7" rx="1.5"/>'
)


def _disabled() -> bool:
    return os.environ.get("WAERHOUSE_DISABLE_EXTENSIONS", "").strip().lower() in _TRUTHY


@dataclass
class Extension:
    """Descriptor for one Waerhouse extension."""

    id: str
    label: str
    icon_svg: str = ""
    base_url: str = ""
    health_path: str = "/api/v1/health"
    api_prefix: str = ""
    mobile_module: str = ""
    mobile_css: str = ""
    mobile_dir: Path | None = None
    desktop_widget_factory: Callable[..., Any] | None = None
    register_routes: Callable[..., None] | None = None
    tools: tuple[Any, ...] = ()
    nav_order: int = 50
    description: str = ""
    # Optional standalone app behind this tab (drag the tab out to open it). See waerhouse.standalone.
    standalone: Any = None
    source_dir: Path | None = None

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip().lower()
        if not _ID_RE.match(self.id):
            raise ValueError(f"Invalid extension id: {self.id!r}")
        self.label = str(self.label or "").strip() or self.id.title()
        self.base_url = str(self.base_url or "").strip().rstrip("/")
        self.health_path = "/" + str(self.health_path or "/api/v1/health").strip().lstrip("/")
        prefix = str(self.api_prefix or "").strip()
        if prefix:
            prefix = "/" + prefix.strip("/")
        self.api_prefix = prefix
        self.mobile_module = str(self.mobile_module or "").strip().lstrip("/")
        self.mobile_css = str(self.mobile_css or "").strip().lstrip("/")
        if self.mobile_dir is not None and not isinstance(self.mobile_dir, Path):
            self.mobile_dir = Path(self.mobile_dir)
        self.tools = tuple(self.tools or ())

    @property
    def has_desktop(self) -> bool:
        return self.desktop_widget_factory is not None or bool(self.base_url)

    @property
    def has_mobile(self) -> bool:
        return bool(self.mobile_module)

    def mobile_descriptor(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "icon_svg": self.icon_svg or DEFAULT_ICON_SVG,
            "module_url": f"/ext/{self.id}/{self.mobile_module}" if self.mobile_module else "",
            "css_url": f"/ext/{self.id}/{self.mobile_css}" if self.mobile_css else "",
            "api_prefix": self.api_prefix,
            "health_url": f"/api/v1/extensions/{self.id}/health",
            "has_mobile": self.has_mobile,
        }


def extension_from_manifest(data: dict[str, Any], *, base_dir: Path | None = None) -> Extension:
    if not isinstance(data, dict):
        raise ValueError("Extension manifest must be a JSON object.")
    mobile_dir_raw = str(data.get("mobile_dir") or "").strip()
    mobile_dir: Path | None = None
    if mobile_dir_raw:
        p = Path(mobile_dir_raw).expanduser()
        if not p.is_absolute() and base_dir is not None:
            p = (base_dir / p).resolve()
        mobile_dir = p
    elif base_dir is not None and (base_dir / "mobile_web").is_dir():
        mobile_dir = (base_dir / "mobile_web").resolve()
    return Extension(
        id=str(data.get("id") or ""),
        label=str(data.get("label") or ""),
        icon_svg=str(data.get("icon_svg") or ""),
        base_url=str(data.get("base_url") or ""),
        health_path=str(data.get("health_path") or "/api/v1/health"),
        api_prefix=str(data.get("api_prefix") or ""),
        mobile_module=str(data.get("mobile_module") or ""),
        mobile_css=str(data.get("mobile_css") or ""),
        mobile_dir=mobile_dir,
        nav_order=int(data.get("nav_order") if data.get("nav_order") is not None else 50),
        description=str(data.get("description") or ""),
        standalone=data.get("standalone"),
        source_dir=base_dir,
    )


class ExtensionRegistry:
    """In-memory registry of discovered and manually registered extensions."""

    def __init__(self) -> None:
        self._items: dict[str, Extension] = {}
        self._discovered = False
        self.errors: list[str] = []

    def register(self, ext: Extension) -> Extension:
        if not isinstance(ext, Extension):
            raise TypeError("Expected an Extension instance.")
        self._items[ext.id] = ext
        return ext

    def unregister(self, ext_id: str) -> None:
        self._items.pop(str(ext_id or "").strip().lower(), None)

    def clear(self) -> None:
        self._items.clear()
        self._discovered = False
        self.errors.clear()

    def get(self, ext_id: str) -> Extension | None:
        return self._items.get(str(ext_id or "").strip().lower())

    def all(self) -> list[Extension]:
        return sorted(self._items.values(), key=lambda e: (e.nav_order, e.label.lower(), e.id))

    def desktop_tabs(self) -> list[Extension]:
        return [e for e in self.all() if e.has_desktop]

    def mobile_tabs(self) -> list[Extension]:
        return [e for e in self.all() if e.has_mobile]

    def mobile_descriptors(self) -> list[dict[str, Any]]:
        return [e.mobile_descriptor() for e in self.mobile_tabs()]

    def _accept_loaded(self, obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, Extension):
            self.register(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                if isinstance(item, Extension):
                    self.register(item)

    def _load_python_file(self, path: Path) -> None:
        mod_name = f"waerhouse_ext_{path.parent.name}_{path.stem}_{abs(hash(str(path)))}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        if callable(getattr(mod, "register", None)):
            self._accept_loaded(mod.register(self))
        elif callable(getattr(mod, "get_extension", None)):
            self._accept_loaded(mod.get_extension())
        elif isinstance(getattr(mod, "EXTENSION", None), Extension):
            self.register(mod.EXTENSION)

    def _load_manifest_file(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        ext = extension_from_manifest(raw, base_dir=path.parent)
        self.register(ext)

    def _scan_dir(self, folder: Path) -> None:
        if not folder.is_dir():
            return
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith((".", "_")):
                continue
            try:
                if entry.is_dir():
                    plugin_py = entry / "plugin.py"
                    manifest = entry / "extension.json"
                    if plugin_py.is_file():
                        self._load_python_file(plugin_py)
                    elif manifest.is_file():
                        self._load_manifest_file(manifest)
                elif entry.is_file() and entry.suffix == ".json":
                    self._load_manifest_file(entry)
                elif entry.is_file() and entry.suffix == ".py":
                    self._load_python_file(entry)
            except Exception as exc:
                self.errors.append(f"{entry}: {type(exc).__name__}: {exc}")

    def _scan_entry_points(self) -> None:
        try:
            eps = importlib.metadata.entry_points(group="waerhouse.extensions")
        except Exception as exc:
            self.errors.append(f"entry_points: {type(exc).__name__}: {exc}")
            return
        for ep in eps:
            try:
                loaded = ep.load()
                if isinstance(loaded, Extension):
                    self.register(loaded)
                elif callable(loaded):
                    try:
                        res = loaded()
                    except TypeError:
                        res = loaded(self)
                    self._accept_loaded(res)
            except Exception as exc:
                self.errors.append(f"entry_point:{ep.name}: {type(exc).__name__}: {exc}")

    def discover(
        self,
        extra_dirs: Iterable[Path | str] | None = None,
        *,
        force: bool = False,
        include_entry_points: bool = True,
    ) -> list[Extension]:
        if self._discovered and not force:
            return self.all()
        self._discovered = True
        if _disabled():
            return self.all()
        if include_entry_points:
            self._scan_entry_points()
        dirs: list[Path] = []
        try:
            from waerhouse.paths import data_dir

            dirs.append(data_dir() / "extensions")
        except Exception:
            pass
        env_dirs = os.environ.get("WAERHOUSE_EXTENSIONS_DIR", "").strip()
        if env_dirs:
            for piece in env_dirs.split(os.pathsep):
                if piece.strip():
                    dirs.append(Path(piece.strip()).expanduser())
        for extra in extra_dirs or ():
            dirs.append(Path(extra).expanduser())
        seen: set[str] = set()
        for folder in dirs:
            key = str(folder.resolve()) if folder.exists() else str(folder)
            if key in seen:
                continue
            seen.add(key)
            self._scan_dir(folder)
        return self.all()

    def register_tools(self) -> int:
        """Register any agent tools provided by extensions into waerhouse.tools.registry."""
        from waerhouse.tools import registry as tool_registry

        count = 0
        for ext in self.all():
            for tool in ext.tools:
                tool_registry.register(tool)
                count += 1
        return count


_REGISTRY = ExtensionRegistry()


def registry() -> ExtensionRegistry:
    return _REGISTRY


def discover(*, force: bool = False) -> list[Extension]:
    return _REGISTRY.discover(force=force)


def register_tools() -> int:
    _REGISTRY.discover()
    return _REGISTRY.register_tools()


# --- aiohttp proxy & static helpers for mobile_web / standalone HTTP extensions ------------
async def check_extension_health(ext: Extension, *, timeout_s: float = 3.0) -> dict[str, Any]:
    if not ext.base_url:
        return {"id": ext.id, "label": ext.label, "online": True, "mode": "in_process"}
    url = ext.base_url + ext.health_path
    try:
        async with ClientSession(timeout=ClientTimeout(total=timeout_s), trust_env=False) as session:
            async with session.get(url) as resp:
                ok = 200 <= resp.status < 300
                body = None
                try:
                    body = await resp.json()
                except Exception:
                    body = None
                return {
                    "id": ext.id,
                    "label": ext.label,
                    "online": ok,
                    "status": resp.status,
                    "detail": body if isinstance(body, dict) else {},
                }
    except (ClientError, asyncio.TimeoutError, OSError) as exc:
        return {
            "id": ext.id,
            "label": ext.label,
            "online": False,
            "error": "extension_offline",
            "message": f"{ext.label} is offline ({type(exc).__name__}).",
        }


async def proxy_extension_request(
    request: web.Request,
    ext: Extension,
    *,
    target_path: str | None = None,
    timeout_s: float = 15.0,
) -> web.StreamResponse:
    if not ext.base_url:
        return web.json_response(
            {"error": "extension_offline", "extension": ext.id, "message": f"{ext.label} has no server configured."},
            status=503,
        )
    path_qs = target_path if target_path is not None else request.path_qs
    url = ext.base_url + path_qs
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOP_HEADERS and k.lower() != "authorization"
    }
    body = await request.read() if request.can_read_body else None
    try:
        async with ClientSession(timeout=ClientTimeout(total=timeout_s), trust_env=False) as session:
            async with session.request(request.method, url, headers=headers, data=body) as upstream:
                raw = await upstream.read()
                resp_headers = {
                    k: v for k, v in upstream.headers.items()
                    if k.lower() not in _HOP_HEADERS
                }
                return web.Response(status=upstream.status, body=raw, headers=resp_headers)
    except (ClientError, asyncio.TimeoutError, OSError):
        return web.json_response(
            {
                "error": "extension_offline",
                "extension": ext.id,
                "label": ext.label,
                "message": f"{ext.label} is offline. Start the standalone {ext.label} app and retry.",
            },
            status=503,
        )


def resolve_extension_asset(ext: Extension, tail: str) -> Path | None:
    if ext.mobile_dir is None or not ext.mobile_dir.is_dir():
        return None
    rel = (tail or "").lstrip("/")
    if not rel or ".." in Path(rel).parts:
        return None
    root = ext.mobile_dir.resolve()
    target = (root / rel).resolve()
    if root not in target.parents and target != root:
        return None
    return target if target.is_file() else None
