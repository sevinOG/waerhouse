"""Local Media Library under Waerhouse's data dir (<data_dir>/media_library/).

Strictly local storage: clips, renders, contact sheets, thumbnails, and EDLs.
Nothing in this module uploads media to any external service.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any
import uuid

from PIL import Image, ImageDraw

from waerhouse.media.edl import normalize_edl
from waerhouse.media.ffmpeg import FFmpegError, resolve_ffmpeg_binaries, run_ffmpeg
from waerhouse.media.ops import probe_media

ALLOWED_EXTS = frozenset({
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v",
    ".mp3", ".wav", ".flac", ".ogg", ".m4a",
    ".jpg", ".jpeg", ".png", ".webp",
})


def _safe_filename(name: str, fallback: str = "media.mp4") -> str:
    raw = Path(str(name or fallback)).name
    cleaned = "".join(ch if (ch.isalnum() or ch in "._- ") else "_" for ch in raw).strip(" .")
    return cleaned or fallback


def _infer_kind(ext: str, requested: str = "") -> str:
    if requested in ("clip", "render", "sheet", "audio", "image"):
        return requested
    e = ext.lower()
    if e in (".jpg", ".jpeg", ".png", ".webp"):
        return "image"
    if e in (".mp3", ".wav", ".flac", ".ogg", ".m4a"):
        return "audio"
    return "clip"


class MediaLibrary:
    """Thread-safe local media & EDL library."""

    def __init__(self, root: str | Path, *, ffmpeg_path: str | None = None):
        self.root = Path(root).resolve()
        self.ffmpeg_path = ffmpeg_path
        self.clips_dir = self.root / "clips"
        self.renders_dir = self.root / "renders"
        self.thumbs_dir = self.root / "thumbs"
        self.edls_dir = self.root / "edls"
        self.work_dir = self.root / "work"
        for d in (self.root, self.clips_dir, self.renders_dir, self.thumbs_dir, self.edls_dir, self.work_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"
        self._lock = threading.RLock()

    def _read_index(self) -> dict[str, Any]:
        if not self._index_path.is_file():
            return {"items": {}}
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("items"), dict):
                return data
        except Exception:
            pass
        return {"items": {}}

    def _write_index(self, data: dict[str, Any]) -> None:
        tmp = self._index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self._index_path)

    def _make_placeholder_thumb(self, out_path: Path, label: str) -> Path:
        im = Image.new("RGB", (320, 180), (27, 24, 38))
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, 319, 179], outline=(139, 92, 246), width=2)
        draw.text((16, 78), label[:36], fill=(235, 236, 245))
        im.save(out_path, format="JPEG", quality=85)
        return out_path

    def ensure_thumbnail(self, item_id: str, media_path: Path, *, kind: str = "clip") -> Path:
        thumb = self.thumbs_dir / f"{item_id}.jpg"
        if thumb.is_file():
            return thumb
        ext = media_path.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            try:
                with Image.open(media_path) as im:
                    cp = im.convert("RGB")
                    cp.thumbnail((480, 270))
                    cp.save(thumb, format="JPEG", quality=85)
                return thumb
            except Exception:
                return self._make_placeholder_thumb(thumb, media_path.name)
        if ext in (".mp3", ".wav", ".flac", ".ogg", ".m4a"):
            return self._make_placeholder_thumb(thumb, f"AUDIO: {media_path.name}")
        try:
            ffmpeg_bin, _ = resolve_ffmpeg_binaries(self.ffmpeg_path)
            run_ffmpeg([
                ffmpeg_bin, "-y", "-hide_banner", "-v", "error",
                "-ss", "0.5", "-i", str(media_path),
                "-frames:v", "1", "-vf", "scale=480:-2",
                str(thumb),
            ], timeout_s=20.0)
            if thumb.is_file():
                return thumb
        except Exception:
            pass
        return self._make_placeholder_thumb(thumb, media_path.name)

    def import_file(
        self,
        source_path: str | Path,
        *,
        name: str = "",
        kind: str = "",
        source_room_id: str = "",
        edl_id: str = "",
        qa_passed: bool | None = None,
        copy: bool = True,
    ) -> dict[str, Any]:
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source media not found: {src}")
        item_id = f"m_{uuid.uuid4().hex[:10]}"
        safe_name = _safe_filename(name or src.name)
        ext = Path(safe_name).suffix.lower() or src.suffix.lower() or ".mp4"
        resolved_kind = _infer_kind(ext, kind)
        target_dir = self.renders_dir if resolved_kind == "render" else self.clips_dir
        dest = target_dir / f"{item_id}_{safe_name}"
        if copy:
            shutil.copy2(src, dest)
        else:
            shutil.move(str(src), str(dest))

        meta: dict[str, Any] = {}
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            try:
                meta = probe_media(dest, ffmpeg_path=self.ffmpeg_path)
            except Exception:
                meta = {}
        else:
            try:
                with Image.open(dest) as im:
                    meta = {"w": im.width, "h": im.height, "duration": 0.0, "audio": False}
            except Exception:
                meta = {}

        thumb = self.ensure_thumbnail(item_id, dest, kind=resolved_kind)
        record: dict[str, Any] = {
            "id": item_id,
            "name": safe_name,
            "kind": resolved_kind,
            "path": str(dest),
            "thumb_path": str(thumb),
            "duration": float(meta.get("duration") or 0.0),
            "width": int(meta.get("w") or 0),
            "height": int(meta.get("h") or 0),
            "fps": float(meta.get("fps") or 0.0),
            "audio": bool(meta.get("audio")),
            "size_bytes": dest.stat().st_size,
            "created_at": time.time(),
            "source_room_id": str(source_room_id or ""),
            "edl_id": str(edl_id or ""),
            "qa_passed": qa_passed,
        }
        with self._lock:
            idx = self._read_index()
            idx["items"][item_id] = record
            self._write_index(idx)
        return record

    def save_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        kind: str = "",
        source_room_id: str = "",
    ) -> dict[str, Any]:
        safe_name = _safe_filename(filename, "upload.mp4")
        ext = Path(safe_name).suffix.lower() or ".mp4"
        if ext not in ALLOWED_EXTS:
            raise ValueError(f"Unsupported media file type: {ext}")
        tmp = self.work_dir / f"up_{uuid.uuid4().hex[:8]}_{safe_name}"
        tmp.write_bytes(data)
        try:
            return self.import_file(tmp, name=safe_name, kind=kind, source_room_id=source_room_id, copy=False)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def list_items(self, *, kind: str = "") -> list[dict[str, Any]]:
        with self._lock:
            idx = self._read_index()
            items = list(idx["items"].values())
        if kind and kind != "all":
            items = [it for it in items if it.get("kind") == kind]
        items.sort(key=lambda it: float(it.get("created_at") or 0.0), reverse=True)
        return items

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            idx = self._read_index()
            it = idx["items"].get(str(item_id))
            if it is not None:
                return dict(it)
            # Also allow lookup by filename
            for row in idx["items"].values():
                if row.get("name") == item_id:
                    return dict(row)
        return None

    def delete_item(self, item_id: str) -> bool:
        with self._lock:
            idx = self._read_index()
            rec = idx["items"].pop(str(item_id), None)
            if rec is None:
                return False
            self._write_index(idx)
        for key in ("path", "thumb_path"):
            p = rec.get(key)
            if p:
                try:
                    fp = Path(p).resolve()
                    if self.root in fp.parents and fp.is_file():
                        fp.unlink()
                except OSError:
                    pass
        return True

    # ---- EDL storage & approval ----

    def save_edl(self, edl: dict[str, Any], *, edl_id: str = "") -> dict[str, Any]:
        norm = normalize_edl(edl)
        eid = str(edl_id or norm.get("edl_id") or f"edl_{uuid.uuid4().hex[:10]}")
        norm["edl_id"] = eid
        norm["updated_at"] = time.time()
        fp = self.edls_dir / f"{eid}.json"
        fp.write_text(json.dumps(norm, indent=2), encoding="utf-8")
        return norm

    def get_edl(self, edl_id: str) -> dict[str, Any] | None:
        safe_id = _safe_filename(str(edl_id), "")
        if not safe_id:
            return None
        fp = self.edls_dir / f"{safe_id}.json"
        if not fp.is_file():
            return None
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            data["edl_id"] = safe_id
            return data
        except Exception:
            return None

    def list_edls(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for fp in self.edls_dir.glob("*.json"):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                data.setdefault("edl_id", fp.stem)
                out.append(data)
            except Exception:
                continue
        out.sort(key=lambda d: float(d.get("updated_at") or 0.0), reverse=True)
        return out

    def update_edl_status(self, edl_id: str, status: str, *, clips: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        edl = self.get_edl(edl_id)
        if edl is None:
            return None
        if clips is not None:
            edl["clips"] = clips
        edl["status"] = status
        return self.save_edl(edl, edl_id=edl_id)
