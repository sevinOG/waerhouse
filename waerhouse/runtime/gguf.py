"""Find GGUF weights on disk and read a few header fields. Ollama's folder is only read."""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

_SPLIT = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_FILE_CAP = 500
_HEADER_CAP = 8 * 1024 * 1024
_MAGIC = b"GGUF"
_STRING = 8
_ARRAY = 9
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_KV_BYTES = {"f16": 2.0, "q8_0": 1.0, "q4_0": 0.5}
_MODEL_TYPE = "application/vnd.ollama.image.model"
_PROJECTOR_TYPE = "application/vnd.ollama.image.projector"


@dataclass(frozen=True)
class GgufEntry:
    alias: str
    path: str
    mmproj: str
    size: int
    source: str
    read_only: bool
    stem: str = ""
    filename: str = ""
    sha256: str = ""
    ollama_name: str = ""


def roots(settings: dict | None) -> list[Path]:
    """models_dir()/gguf (created), ~/models, then runtime_extra_dirs."""
    from waerhouse.localgen.models import models_dir
    from waerhouse.providers.llamacpp import default_models_dir

    primary = Path(models_dir()) / "gguf"
    try:
        primary.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    found = [primary, Path(default_models_dir())]
    for extra in (settings or {}).get("runtime_extra_dirs") or []:
        text = str(extra or "").strip()
        if text:
            found.append(Path(text))
    unique: list[Path] = []
    seen = set()
    for path in found:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


_installed_ollama: list[str] | None = None
_installed_known = False


def invalidate_ollama_discovery() -> None:
    """Drop any cached Ollama list so the next discover() asks again."""
    global _installed_ollama, _installed_known
    _installed_ollama = None
    _installed_known = False


def installed_ollama_names(*, fetch=None) -> list[str] | None:
    """Names Ollama currently lists, or None when it could not be asked.

    An empty list means Ollama answered and has no models. Tests that set
    WAERHOUSE_NO_STRAY_SCAN do not contact Ollama.
    """
    global _installed_ollama, _installed_known
    if _installed_known:
        return _installed_ollama
    if os.environ.get("WAERHOUSE_NO_STRAY_SCAN") and fetch is None:
        return None
    runner = fetch or _fetch_ollama_tags
    try:
        payload = runner()
    except Exception:
        return None
    if payload is None:
        return None
    names: list[str] = []
    rows = payload.get("models") if isinstance(payload, dict) else payload
    for item in rows or []:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("model") or "").strip()
        else:
            name = str(item or "").strip()
        if name and name not in names:
            names.append(name)
    _installed_ollama = names
    _installed_known = True
    return names


def _fetch_ollama_tags():
    """GET /api/tags. Returns the JSON object, or None on a transport failure."""
    import requests

    url = "http://127.0.0.1:11434/api/tags"
    try:
        from waerhouse.store import Store

        for row in Store().list_providers() or []:
            if str((row or {}).get("kind") or "") == "ollama":
                base = str((row or {}).get("base_url") or "").rstrip("/")
                if base:
                    url = base[:-len("/v1")] + "/api/tags" if base.endswith("/v1") else base + "/api/tags"
                break
    except Exception:
        pass
    response = requests.get(url, timeout=(1, 2))
    if int(getattr(response, "status_code", 0) or 0) != 200:
        return None
    data = response.json()
    return data if isinstance(data, dict) else None


def _name_is_installed(ollama_name: str, installed: list[str]) -> bool:
    want = str(ollama_name or "").strip()
    if not want:
        return False
    from waerhouse.runtime.ollama_transfer import normalize_ollama_tag

    folded = normalize_ollama_tag(want)
    for name in installed:
        if normalize_ollama_tag(name) == folded:
            return True
    return False


def discover(settings: dict | None = None, *, scan_dirs: list[Path] | None = None,
             launch_dir: str | Path | None = None, include_ollama: bool | None = None,
             ollama_root: str | Path | None = None) -> list[GgufEntry]:
    """Folder entries first (launch-script alias, else the stem), then read-only Ollama refs. At most 500 files."""
    from waerhouse.providers.llamacpp import launch_aliases

    settings = dict(settings or {})
    from_settings = scan_dirs is None
    folders = list(roots(settings) if from_settings else scan_dirs)
    if include_ollama is None:
        include_ollama = from_settings and bool(settings.get("runtime_import_ollama", True))
    aliases = launch_aliases(launch_dir)
    files: list[Path] = []
    for folder in folders:
        if len(files) >= _FILE_CAP:
            break
        try:
            if not folder.is_dir():
                continue
            found = sorted(path for path in folder.rglob("*.gguf") if path.is_file())
        except OSError:
            continue
        for path in found:
            if len(files) >= _FILE_CAP:
                break
            files.append(path)
    entries: list[GgufEntry] = []
    seen_alias: set[str] = set()
    for path in files:
        low = path.name.lower()
        if low.startswith("mmproj"):
            continue
        stem = _SPLIT.sub("", path.stem)
        alias = aliases.get(low) or stem
        if not alias or alias.lower() in seen_alias:
            continue
        seen_alias.add(alias.lower())
        mmproj = _mmproj_beside(path)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        entries.append(GgufEntry(
            alias=alias, path=str(path), mmproj=mmproj, size=size, source="folder",
            read_only=False, stem=stem, filename=path.name,
        ))
    if include_ollama:
        installed = installed_ollama_names()
        refs = ollama_refs(ollama_root)
        if installed is not None:
            refs = [entry for entry in refs if _name_is_installed(entry.ollama_name, installed)]
        for entry in refs:
            if entry.alias.lower() in seen_alias:
                continue
            seen_alias.add(entry.alias.lower())
            entries.append(entry)
    return entries


def _mmproj_beside(path: Path) -> str:
    try:
        projs = sorted(item for item in path.parent.glob("*.gguf") if item.name.lower().startswith("mmproj"))
    except OSError:
        return ""
    return str(projs[0]) if projs else ""


def read_header(path: str | Path) -> dict:
    """GGUF v2/v3 metadata, at most 8 MB. A bad file returns {}."""
    try:
        with Path(path).open("rb") as handle:
            blob = handle.read(_HEADER_CAP)
    except OSError:
        return {}
    try:
        return _parse_header(blob)
    except Exception:
        return {}


def _parse_header(blob: bytes) -> dict:
    if len(blob) < 4 + 4 + 8 + 8 or blob[:4] != _MAGIC:
        return {}
    version = struct.unpack_from("<I", blob, 4)[0]
    if version not in (2, 3):
        return {}
    count = struct.unpack_from("<Q", blob, 16)[0]
    if count > 100_000:
        return {}
    buf = _Buf(blob, 24)
    out: dict = {}
    for _ in range(count):
        try:
            key = buf.string()
            kind = buf.u32()
        except EOFError:
            break
        if kind == _STRING:
            try:
                out[key] = buf.string()
            except EOFError:
                break
        elif kind in _SIZES and kind != _ARRAY:
            try:
                out[key] = buf.number(kind)
            except EOFError:
                break
        else:
            try:
                buf.skip(kind)
            except EOFError:
                break
    return out


class _Buf:
    def __init__(self, data: bytes, start: int):
        self.data = data
        self.i = start

    def _take(self, size: int) -> bytes:
        if size < 0 or self.i + size > len(self.data):
            raise EOFError
        chunk = self.data[self.i:self.i + size]
        self.i += size
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self._take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self._take(8))[0]

    def string(self) -> str:
        length = self.u64()
        if length > _HEADER_CAP:
            raise EOFError
        return self._take(length).decode("utf-8", "replace")

    def number(self, kind: int):
        size = _SIZES[kind]
        raw = self._take(size)
        if kind == 7:
            return bool(raw[0])
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}[kind]
        return struct.unpack(fmt, raw)[0]

    def skip(self, kind: int) -> None:
        if kind == _STRING:
            length = self.u64()
            if length > _HEADER_CAP:
                raise EOFError
            self._take(length)
            return
        if kind == _ARRAY:
            inner = self.u32()
            count = self.u64()
            if count > 1_000_000:
                raise EOFError
            for _ in range(count):
                self.skip(inner)
            return
        if kind in _SIZES:
            self._take(_SIZES[kind])
            return
        raise EOFError


def ollama_refs(root: str | Path | None = None) -> list[GgufEntry]:
    """Read ~/.ollama/models/manifests. Nothing under that tree is written."""
    base = Path(root) if root is not None else Path.home() / ".ollama"
    manifests = base / "models" / "manifests"
    blobs = base / "models" / "blobs"
    if not manifests.is_dir():
        return []
    entries: list[GgufEntry] = []
    seen: set[str] = set()
    try:
        files = sorted(path for path in manifests.rglob("*") if path.is_file())
    except OSError:
        return []
    for manifest in files[:_FILE_CAP]:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        model_blob, projector = "", ""
        model_size = 0
        for layer in payload.get("layers") or []:
            if not isinstance(layer, dict):
                continue
            media = str(layer.get("mediaType") or "")
            digest = str(layer.get("digest") or "")
            blob = _blob_path(blobs, digest)
            if not blob:
                continue
            if media == _MODEL_TYPE and not model_blob:
                model_blob = blob
                try:
                    model_size = int(layer.get("size") or 0)
                except (TypeError, ValueError):
                    model_size = 0
            elif media == _PROJECTOR_TYPE and not projector:
                projector = blob
        if not model_blob:
            continue
        rel = manifest.relative_to(manifests).parts
        name = rel[-2] if len(rel) >= 2 else rel[-1]
        tag = rel[-1] if len(rel) >= 2 else "latest"
        alias = _ollama_alias(name, tag)
        if alias.lower() in seen:
            continue
        seen.add(alias.lower())
        if model_size <= 0:
            try:
                model_size = Path(model_blob).stat().st_size
            except OSError:
                model_size = 0
        entries.append(GgufEntry(
            alias=alias, path=model_blob, mmproj=projector, size=model_size, source="ollama",
            read_only=True, stem=alias, filename=Path(model_blob).name,
            sha256=_digest_hex(payload, model_blob),
            ollama_name=_ollama_model_name(rel),
        ))
    return entries


def _blob_path(blobs: Path, digest: str) -> str:
    text = digest.strip()
    if not text.startswith("sha256:") or len(text) < 15:
        return ""
    path = blobs / ("sha256-" + text.split(":", 1)[1])
    try:
        if path.is_file():
            return str(path)
    except OSError:
        return ""
    return ""


def _digest_hex(payload: dict, model_blob: str) -> str:
    """The model layer's sha256, without the 'sha256:' prefix. Empty when the manifest has none."""
    want = str(Path(model_blob).name or "")
    for layer in payload.get("layers") or []:
        if not isinstance(layer, dict):
            continue
        if str(layer.get("mediaType") or "") != _MODEL_TYPE:
            continue
        digest = str(layer.get("digest") or "").strip().lower()
        if digest.startswith("sha256:"):
            digest = digest.split(":", 1)[1]
        if len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest):
            blob = _blob_path(Path(model_blob).parent, str(layer.get("digest") or ""))
            if blob and Path(blob).name == want:
                return digest
    return ""


def _ollama_model_name(parts) -> str:
    """The name `ollama rm` / `ollama list` use: library/foo/tag → foo:tag, else ns/foo:tag."""
    rel = tuple(str(part) for part in (parts or ()) if str(part))
    if not rel:
        return ""
    if len(rel) >= 2:
        name, tag = rel[-2], rel[-1]
    else:
        name, tag = rel[-1], "latest"
    if len(rel) >= 3 and rel[-3] == "library":
        return f"{name}:{tag}"
    if len(rel) >= 4:
        return f"{rel[-3]}/{name}:{tag}"
    return f"{name}:{tag}"


def _ollama_alias(name: str, tag: str) -> str:
    def clean(part: str) -> str:
        text = re.sub(r"[^A-Za-z0-9._-]+", "-", part.strip()).strip("-._")
        return text or "model"

    return f"ollama-{clean(name)}-{clean(tag)}"


def estimate_vram_gb(header: dict | None, size: int, ctx: int, kv_type: str) -> float:
    """A warning figure: file size plus a rough KV cache. Never raises."""
    try:
        header = header or {}
        weights = max(0, int(size)) / (1024 ** 3)
        arch = str(header.get("general.architecture") or "")
        blocks = _header_num(header, arch, "block_count")
        n_kv = _header_num(header, arch, "attention.head_count_kv")
        n_embd = _header_num(header, arch, "embedding_length")
        n_head = _header_num(header, arch, "attention.head_count")
        head_dim = (n_embd / n_head) if n_head else 0.0
        each = _KV_BYTES.get(str(kv_type or ""), 1.0)
        kv = 0.0
        if blocks and n_kv and head_dim and int(ctx) > 0:
            kv = 2.0 * blocks * n_kv * head_dim * int(ctx) * each / (1024 ** 3)
        return round(weights + kv, 2)
    except Exception:
        return 0.0


def _header_num(header: dict, arch: str, leaf: str) -> float:
    for key in (f"{arch}.{leaf}" if arch else "", leaf):
        if key and key in header:
            try:
                return float(header[key])
            except (TypeError, ValueError):
                return 0.0
    return 0.0
