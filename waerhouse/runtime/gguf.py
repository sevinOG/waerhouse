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

_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)
_KV_BYTES_EXACT = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
_COMPUTE_ALLOWANCE = 512 * 1024 * 1024  # 0.5 GiB, matches gpu_resident.COMPUTE_ALLOWANCE
_DEFAULT_EXPERT_SHARE = 0.85
_DEFAULT_VOCAB = 150_000


def gguf_shards(path: str | Path) -> list[Path]:
    """All shard paths for a split GGUF (name-00001-of-00002.gguf), or [path] for a single file."""
    p = Path(path)
    hit = _SHARD_RE.match(p.name)
    if not hit:
        return [p]
    count = int(hit.group("count"))
    if count < 1 or count > 999:
        return [p]
    stem = hit.group("stem")
    return [p.with_name(f"{stem}-{idx:05d}-of-{count:05d}.gguf") for idx in range(1, count + 1)]


def gguf_total_bytes(path: str | Path) -> int:
    """Total weight bytes across every shard of a GGUF. Returns 0 when unreadable."""
    shards = gguf_shards(path)
    total = 0
    for shard in shards:
        try:
            total += shard.stat().st_size
        except OSError:
            if len(shards) == 1:
                return 0
    if total > 0:
        return total
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


@dataclass(frozen=True)
class MoeInfo:
    arch: str
    expert_count: int
    expert_used_count: int
    block_count: int
    leading_dense_blocks: int
    moe_layers: int
    expert_share: float


@dataclass(frozen=True)
class MoeOffloadPlan:
    info: MoeInfo
    weights_bytes: int
    mmproj_bytes: int
    kv_bytes: int
    compute_bytes: int
    full_gpu_bytes: int
    budget_bytes: int
    n_cpu_moe: int
    all_experts_cpu: bool
    offloaded_bytes: int
    estimated_gpu_bytes: int

    @property
    def gpu_moe_layers(self) -> int:
        if self.all_experts_cpu or self.info.moe_layers <= 0:
            return 0
        return max(0, self.info.moe_layers - self.n_cpu_moe)


def _find_expert_count(header: dict, arch: str) -> int:
    val = int(_header_num(header, arch, "expert_count"))
    if val > 0:
        return val
    for key, raw in header.items():
        if isinstance(key, str) and key.endswith(".expert_count"):
            try:
                num = int(float(raw))
                if num > 0:
                    return num
            except (TypeError, ValueError):
                continue
    return 0


def _estimate_expert_share(header: dict, arch: str, *, expert_count: int, block_count: int,
                           leading_dense: int, moe_layers: int) -> float:
    """Fraction of weight bytes belonging to MoE expert FFN tensors, estimated from GGUF dimensions."""
    if moe_layers <= 0 or expert_count <= 0:
        return _DEFAULT_EXPERT_SHARE
    n_embd = _header_num(header, arch, "embedding_length")
    ffn_exp = _header_num(header, arch, "expert_feed_forward_length")
    ffn_dense = _header_num(header, arch, "feed_forward_length")
    if ffn_exp <= 0:
        ffn_exp = ffn_dense
    if n_embd <= 0 or ffn_exp <= 0:
        return _DEFAULT_EXPERT_SHARE
    n_head = _header_num(header, arch, "attention.head_count")
    n_kv = _header_num(header, arch, "attention.head_count_kv") or n_head
    key_len = _header_num(header, arch, "attention.key_length")
    head_dim = key_len if key_len > 0 else ((n_embd / n_head) if n_head > 0 else 0.0)
    attn_per_layer = 2.0 * n_embd * (n_head + n_kv) * head_dim if head_dim > 0 else 4.0 * n_embd * n_embd
    n_shared = _header_num(header, arch, "expert_shared_count")
    ffn_shared = _header_num(header, arch, "expert_shared_feed_forward_length")
    shared_per_layer = (3.0 * n_embd * ffn_shared * max(1.0, n_shared)) if ffn_shared > 0 else 0.0
    router_per_layer = n_embd * expert_count
    expert_params = moe_layers * (3.0 * n_embd * ffn_exp * expert_count)
    dense_ffn = ffn_dense if ffn_dense > 0 else ffn_exp
    non_expert_layers = (
        block_count * attn_per_layer
        + moe_layers * (shared_per_layer + router_per_layer)
        + leading_dense * (3.0 * n_embd * dense_ffn)
    )
    vocab = _header_num(header, arch, "vocab_size") or float(_DEFAULT_VOCAB)
    emb_params = 2.0 * vocab * n_embd
    total = expert_params + non_expert_layers + emb_params
    if total <= 0:
        return _DEFAULT_EXPERT_SHARE
    share = expert_params / total
    return max(0.50, min(0.95, share))


def moe_info(header: dict | None) -> MoeInfo | None:
    """Return MoE metadata from a GGUF header when *.expert_count > 0, else None (dense model)."""
    if not isinstance(header, dict) or not header:
        return None
    arch = str(header.get("general.architecture") or "")
    expert_count = _find_expert_count(header, arch)
    if expert_count <= 0:
        return None
    expert_used = int(_header_num(header, arch, "expert_used_count"))
    block_count = max(0, int(_header_num(header, arch, "block_count")))
    leading_dense = max(0, int(_header_num(header, arch, "leading_dense_block_count")))
    if block_count > 0 and leading_dense >= block_count:
        leading_dense = 0
    moe_layers = max(0, block_count - leading_dense)
    share = _estimate_expert_share(
        header, arch, expert_count=expert_count, block_count=block_count,
        leading_dense=leading_dense, moe_layers=moe_layers,
    )
    return MoeInfo(
        arch=arch,
        expert_count=expert_count,
        expert_used_count=expert_used,
        block_count=block_count,
        leading_dense_blocks=leading_dense,
        moe_layers=moe_layers,
        expert_share=share,
    )


def _estimate_kv_bytes(header: dict, weights_bytes: int, ctx: int, kv_type: str) -> int:
    arch = str(header.get("general.architecture") or "")
    blocks = _header_num(header, arch, "block_count")
    n_kv = _header_num(header, arch, "attention.head_count_kv")
    n_embd = _header_num(header, arch, "embedding_length")
    n_head = _header_num(header, arch, "attention.head_count")
    key_len = _header_num(header, arch, "attention.key_length")
    val_len = _header_num(header, arch, "attention.value_length")
    if key_len > 0 and val_len > 0:
        kv_dim = (key_len + val_len) / 2.0
    elif key_len > 0:
        kv_dim = key_len
    elif n_head > 0:
        kv_dim = n_embd / n_head
    else:
        kv_dim = 0.0
    each = _KV_BYTES_EXACT.get(str(kv_type or "").strip().lower(), 1.0)
    if blocks > 0 and n_kv > 0 and kv_dim > 0 and int(ctx) > 0:
        return int(2.0 * blocks * n_kv * kv_dim * int(ctx) * each)
    return int(weights_bytes * 0.12)


def plan_moe_offload(
    gguf: str | Path,
    *,
    mmproj: str | Path = "",
    ctx: int = 16384,
    kv_type: str = "q8_0",
    budget_bytes: int = 0,
    ngl: int = 99,
    header: dict | None = None,
    weights_bytes: int | None = None,
    mmproj_bytes: int | None = None,
) -> MoeOffloadPlan | None:
    """Compute how many MoE layers' experts to keep on CPU so attention/shared/KV fit in budget_bytes.

    Returns None for dense models, CPU-only launches (ngl <= 0), invalid budgets, or unreadable files.
    When an MoE model already fits in budget_bytes, returns a plan with n_cpu_moe == 0.
    """
    try:
        if int(ngl) <= 0 or int(budget_bytes) <= 0:
            return None
    except (TypeError, ValueError):
        return None
    hdr = header if header is not None else read_header(gguf)
    info = moe_info(hdr)
    if info is None:
        return None
    w_bytes = int(weights_bytes) if weights_bytes is not None else gguf_total_bytes(gguf)
    if w_bytes <= 0:
        return None
    if mmproj_bytes is not None:
        m_bytes = max(0, int(mmproj_bytes))
    elif mmproj:
        try:
            m_bytes = Path(mmproj).stat().st_size
        except OSError:
            m_bytes = 0
    else:
        m_bytes = 0
    kv_bytes = _estimate_kv_bytes(hdr or {}, w_bytes, int(ctx), kv_type)
    compute_bytes = _COMPUTE_ALLOWANCE
    full_gpu = w_bytes + kv_bytes + m_bytes + compute_bytes
    budget = int(budget_bytes)
    if full_gpu <= budget:
        return MoeOffloadPlan(
            info=info,
            weights_bytes=w_bytes,
            mmproj_bytes=m_bytes,
            kv_bytes=kv_bytes,
            compute_bytes=compute_bytes,
            full_gpu_bytes=full_gpu,
            budget_bytes=budget,
            n_cpu_moe=0,
            all_experts_cpu=False,
            offloaded_bytes=0,
            estimated_gpu_bytes=full_gpu,
        )
    expert_total = int(w_bytes * info.expert_share)
    if info.moe_layers > 0 and expert_total > 0:
        import math

        per_layer = expert_total / float(info.moe_layers)
        excess = full_gpu - budget
        n_cpu = min(info.moe_layers, max(1, int(math.ceil(excess / per_layer))))
        all_cpu = n_cpu >= info.moe_layers
        offloaded = expert_total if all_cpu else int(min(expert_total, round(n_cpu * per_layer)))
    else:
        # Missing block_count in header: fall back to putting all MoE experts on CPU.
        n_cpu = 999
        all_cpu = True
        offloaded = expert_total
    est_gpu = max(0, full_gpu - offloaded)
    return MoeOffloadPlan(
        info=info,
        weights_bytes=w_bytes,
        mmproj_bytes=m_bytes,
        kv_bytes=kv_bytes,
        compute_bytes=compute_bytes,
        full_gpu_bytes=full_gpu,
        budget_bytes=budget,
        n_cpu_moe=n_cpu,
        all_experts_cpu=all_cpu,
        offloaded_bytes=offloaded,
        estimated_gpu_bytes=est_gpu,
    )
