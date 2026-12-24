"""JSON persistence. Atomic replaces. One JSONL file per room."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

from waerhouse.paths import data_dir
from waerhouse.safety.output_check import DEFAULT_LOCAL_CHECK_MODEL, DEFAULT_XAI_CHECK_MODEL
from waerhouse.safety.audit import current_home as audit_home
from waerhouse.safety.audit import set_home


def new_id() -> str:
    return uuid.uuid4().hex[:12]


_LEGACY_GEN = {
    "local_image_preset": "sdxl-base",
    "local_image_repo": "",
    "local_video_preset": "wan-2.2-ti2v-5b",
    "local_video_repo": "",
    "local_wan_quality": True,
    "local_video_steps": 30,
    "local_video_guidance": 5.0,
    "local_video_flow_shift": 3.0,
    "local_video_frames": 33,
    "local_video_expand": True,
    "local_wan22_steps": 50,
    "local_wan22_guidance": 5.0,
    "local_wan22_flow_shift": 3.0,
    "local_wan22_frames": 121,
    "local_wan22_resolution": "480p",
    "local_chroma_steps": 40,
    "local_chroma_guidance": 3.0,
    "local_chroma_size": 1024,
    "local_zimage_steps": 9,
    "local_zimage_guidance": 0.0,
    "local_zimage_size": 1024,
    "local_video_max_seconds": 20,
    "local_video_interpolate": False,
    "local_video_chain_strength": 0.88,
    "local_edit_strength": 0.5,
    "local_audio_model": "none",
    "local_music_model": "none",
    "local_voice_model": "none",
    "local_voice": "af_heart",
    "local_lipsync_model": "none",
}


# Collaboration-mode caps that were removed (turns, reply depth, wall-clock and GPU minutes): dropped from saved
# settings on load and on save, never read.
_DEAD_COLLAB_KEYS = ("collab_max_turns", "collab_max_depth", "collab_max_minutes", "collab_max_gpu_minutes")


def _migrate_settings(data: dict) -> bool:
    """Copy retired keys onto their replacements once, then drop the old key."""
    changed = False

    def take(old: str, new: str, convert=None, keep: bool = False) -> None:
        nonlocal changed
        if old not in data:
            return
        if new not in data:
            value = data[old]
            data[new] = convert(value) if convert else value
        if not keep:
            data.pop(old, None)
        changed = True

    take("checker_model", "xai_check_model", keep=True)
    take("vision_helper_model", "local_check_model", keep=True)
    take("imagine_output_checker", "upload_style_checker",
         lambda value: "grok" if str(value or "").strip().lower() == "grok" else "local")
    take("collab_no_progress_turns", "swarm_no_progress_rounds")
    for dead in _DEAD_COLLAB_KEYS:
        if dead in data:
            data.pop(dead, None)
            changed = True
    # The close button used to hide to the tray by default, and the setting was
    # never shown, so a stored True is the old implicit default, not an opt-in.
    # X now quits unless the user turns close-to-tray on after this migration.
    if data and not data.get("window_close_v2"):
        data["window_close_v2"] = True
        data["close_to_tray"] = False
        changed = True
    return changed


# "Collaborative" was renamed "Collaboration" in the UI. The stored value stays "collab"; these spellings load as it.
COLLAB_ALIASES = {"collab", "collaborative", "collaboration", "collaborative mode", "collaboration mode"}


def _normalize_trading(current: dict) -> None:
    current["trading_enabled"] = bool(current.get("trading_enabled"))
    for key in ("trading_feed_dir", "trading_status_path", "trading_events_path", "trading_bots_dir"):
        current[key] = str(current.get(key) or "").strip()
    current["ai_picker_grokbot_bridge"] = bool(current.get("ai_picker_grokbot_bridge"))
    raw_features = current.get("features")
    feats = dict(raw_features) if isinstance(raw_features, dict) else {}
    current["features"] = {"trading": bool(feats.get("trading", False))}


def _normalize_mobile(base: dict) -> None:
    """Phone-server settings. Off, port 7488, no loopback and no TLS unless the user set them."""
    base["mobile_enabled"] = bool(base.get("mobile_enabled"))
    base["mobile_allow_loopback"] = bool(base.get("mobile_allow_loopback"))
    base["mobile_tls_cert"] = str(base.get("mobile_tls_cert") or "")
    base["mobile_tls_key"] = str(base.get("mobile_tls_key") or "")
    try:
        port = int(base.get("mobile_port") or 7488)
    except (TypeError, ValueError):
        port = 7488
    base["mobile_port"] = min(65535, max(1, port))


def _room_fields(row: dict) -> dict:
    row = _without_adult(row)
    if not isinstance(row, dict):
        return row
    row = dict(row)
    row.setdefault("workspace", "")
    if "sandbox_locked" not in row:
        row["sandbox_locked"] = True
    row.setdefault("kind", "")
    activity = str(row.get("activity") or "").strip().lower()
    row["activity"] = activity if activity in {"setup", "working"} else ""
    reply = str(row.get("default_reply") or "").strip().lower()
    if reply in COLLAB_ALIASES:
        row["default_reply"] = "collab"  # chats saved with the old "Collaborative" wording still load
    mode = str(row.get("mode") or "").strip().lower()
    if mode in COLLAB_ALIASES:
        row["mode"] = ""
        row["default_reply"] = "collab"
    return row


def _without_adult(row: dict) -> dict:
    """Drop a legacy room flag. Old files still load; the next save rewrites them."""
    if not isinstance(row, dict) or "adult" not in row:
        return row
    clean = dict(row)
    clean.pop("adult", None)
    return clean


class Store:
    def __init__(self, home: str | Path | None = None):
        self.home = Path(home) if home else data_dir()
        self.home.mkdir(parents=True, exist_ok=True)
        (self.home / "messages").mkdir(exist_ok=True)
        (self.home / "media").mkdir(exist_ok=True)
        (self.home / "workspaces").mkdir(exist_ok=True)
        (self.home / "logs").mkdir(exist_ok=True)
        self._lock = threading.RLock()
        # A Store opened on the default data folder must not move the audit log away from a Store
        # that was opened on an explicit folder (for example a Host started with its own home).
        if home or audit_home() is None:
            set_home(self.home)

    def workspace_for(self, agent_id: str) -> Path:
        path = self.home / "workspaces" / agent_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _atomic(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A temp name of this writer only: two Store objects on the same folder (the desktop and the phone host,
        # or two threads) used to share "<name>.tmp", and on Windows opening or replacing a file another writer
        # still holds fails with PermissionError.
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, text.encode("utf-8"))
            os.fsync(fd)
        except Exception:
            os.close(fd)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        os.close(fd)
        try:
            # Windows refuses to replace a file while another thread has it open for reading; retry briefly.
            for attempt in range(50):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 49:
                        raise
                    time.sleep(0.02)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _read_json(self, name: str, default):
        path = self.home / name
        if not path.is_file():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default

    def _write_json(self, name: str, payload) -> None:
        self._atomic(self.home / name, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # --- agents ---
    def list_agents(self) -> list[dict]:
        with self._lock:
            data = self._read_json("agents.json", {"agents": []})
            rows = [dict(row) for row in data.get("agents") or []]
            if any(int(row.get("toolsets_v") or 0) < 1 for row in rows):
                from waerhouse.agents import apply_kind_limits

                for row in rows:  # records from before the Kind dropdown went away: same tools as before, saved once
                    if int(row.get("toolsets_v") or 0) < 1:
                        apply_kind_limits(row)
                try:
                    self._write_json("agents.json", {"agents": rows})
                except Exception:
                    pass
            if any(int(row.get("gen_v") or 0) < 1 for row in rows):
                from waerhouse.localgen.gen_settings import GEN_VERSION, pick_global

                mine = pick_global(self.generation_snapshot())
                for row in rows:  # generation settings used to be app-wide: each agent keeps today's values, saved once
                    if int(row.get("gen_v") or 0) < 1:
                        row["gen"] = dict(mine)
                        row["gen_v"] = GEN_VERSION
                try:
                    self._write_json("agents.json", {"agents": rows})
                except Exception:
                    pass
            if any(":" in str(row.get("model") or "") or "/" in str(row.get("model") or "") for row in rows):
                try:
                    from waerhouse.runtime.ollama_transfer import migrate_llamacpp_agent_models

                    if migrate_llamacpp_agent_models(self, rows):
                        self._write_json("agents.json", {"agents": rows})
                except Exception:
                    pass
            return rows

    def save_agents(self, agents: list[dict]) -> None:
        with self._lock:
            self._write_json("agents.json", {"agents": agents})

    def get_agent(self, agent_id: str) -> dict | None:
        for row in self.list_agents():
            if row.get("id") == agent_id:
                return row
        return None

    def upsert_agent(self, row: dict) -> dict:
        with self._lock:
            rows = self.list_agents()
            found = False
            for index, item in enumerate(rows):
                if item.get("id") == row.get("id"):
                    rows[index] = row
                    found = True
                    break
            if not found:
                rows.append(row)
            self.save_agents(rows)
            return row

    def delete_agent(self, agent_id: str) -> None:
        with self._lock:
            self.save_agents([row for row in self.list_agents() if row.get("id") != agent_id])
        from waerhouse.avatars import delete_avatar

        delete_avatar(self.home, agent_id)

    # --- providers ---
    def list_providers(self) -> list[dict]:
        with self._lock:
            data = self._read_json("providers.json", {"providers": []})
            return list(data.get("providers") or [])

    def save_providers(self, rows: list[dict]) -> None:
        with self._lock:
            self._write_json("providers.json", {"providers": rows})

    def get_provider(self, provider_id: str) -> dict | None:
        for row in self.list_providers():
            if row.get("id") == provider_id:
                return row
        return None

    def upsert_provider(self, row: dict) -> dict:
        with self._lock:
            rows = self.list_providers()
            found = False
            for index, item in enumerate(rows):
                if item.get("id") == row.get("id"):
                    rows[index] = row
                    found = True
                    break
            if not found:
                rows.append(row)
            self.save_providers(rows)
            return row

    def delete_provider(self, provider_id: str) -> None:
        with self._lock:
            self.save_providers([row for row in self.list_providers() if row.get("id") != provider_id])

    # --- rooms ---
    def list_rooms(self) -> list[dict]:
        with self._lock:
            data = self._read_json("rooms.json", {"rooms": []})
            return [_room_fields(row) for row in (data.get("rooms") or [])]

    def save_rooms(self, rooms: list[dict]) -> None:
        with self._lock:
            self._write_json("rooms.json", {"rooms": [_room_fields(row) for row in rooms]})

    def get_room(self, room_id: str) -> dict | None:
        for row in self.list_rooms():
            if row.get("id") == room_id:
                return row
        return None

    def upsert_room(self, row: dict) -> dict:
        row = _room_fields(row)
        with self._lock:
            rows = self.list_rooms()
            found = False
            for index, item in enumerate(rows):
                if item.get("id") == row.get("id"):
                    rows[index] = row
                    found = True
                    break
            if not found:
                rows.append(row)
            self.save_rooms(rows)
            return row

    def delete_room(self, room_id: str) -> None:
        with self._lock:
            self.save_rooms([row for row in self.list_rooms() if row.get("id") != room_id])

    # --- messages ---
    def _message_path(self, room_id: str) -> Path:
        return self.home / "messages" / f"{room_id}.jsonl"

    def append_message(self, row: dict) -> dict:
        from waerhouse.text_repair import fix_mojibake

        if isinstance(row.get("text"), str):
            row["text"] = fix_mojibake(row["text"])  # a model that copied old mojibake from its history
        with self._lock:
            path = self._message_path(row["room_id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            fd = os.open(str(path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            return row

    def _read_messages(self, room_id: str) -> list[dict]:
        path = self._message_path(room_id)
        if not path.is_file():
            return []
        from waerhouse.text_repair import fix_mojibake

        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("text"), str):
                row["text"] = fix_mojibake(row["text"])  # repaired as read (the UI and model history); file unchanged
            rows.append(row)
        return rows

    def update_message(self, room_id: str, message_id: str, fields: dict) -> dict | None:
        """Set fields on one stored message (an eval grade or a thumb). The file is rewritten in place."""
        wanted = str(message_id or "")
        if not wanted:
            return None
        found = None
        with self._lock:
            path = self._message_path(room_id)
            if not path.is_file():
                return None
            lines = path.read_text(encoding="utf-8").splitlines()
            out = []
            for line in lines:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    out.append(line)
                    continue
                if isinstance(row, dict) and str(row.get("id") or "") == wanted:
                    row.update(fields or {})
                    found = dict(row)
                    line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                out.append(line)
            if found is not None:
                self._atomic(path, "".join(item + "\n" for item in out))
        return found

    def _exchanges_path(self, room_id: str) -> Path:
        folder = self.home / "lab" / "exchanges"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{room_id}.json"

    def save_exchange(self, room_id: str, message_id: str, entry: dict) -> None:
        """An evaluation chat's graded exchange, kept so a later thumb can move it between dataset files."""
        with self._lock:
            path = self._exchanges_path(room_id)
            try:
                data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            except (OSError, ValueError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            data[str(message_id)] = entry
            self._atomic(path, json.dumps(data, ensure_ascii=False))

    def get_exchange(self, room_id: str, message_id: str) -> dict | None:
        path = self._exchanges_path(room_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        row = data.get(str(message_id)) if isinstance(data, dict) else None
        return dict(row) if isinstance(row, dict) else None

    def context_compaction(self, room_id: str) -> dict:
        """The stored summary and the last message id it covers, or empty strings."""
        room = self.get_room(room_id) or {}
        raw = room.get("context_compaction")
        if not isinstance(raw, dict):
            return {"summary": "", "through_id": ""}
        return {
            "summary": str(raw.get("summary") or "")[:8000],
            "through_id": str(raw.get("through_id") or "")[:80],
        }

    def save_context_compaction(self, room_id: str, summary: str, through_id: str) -> dict:
        """Remember a summary so the next turn does not send or re-summarize those messages."""
        room = self.get_room(room_id)
        if room is None:
            return {"summary": "", "through_id": ""}
        record = {
            "summary": str(summary or "")[:8000],
            "through_id": str(through_id or "")[:80],
        }
        room = dict(room)
        room["context_compaction"] = record
        self.upsert_room(room)
        return record

    def all_messages(self, room_id: str) -> list[dict]:
        """Every message in the room, oldest first. The model path reads this so compaction sees the whole chat."""
        return self._annotate_messages(self._read_messages(room_id))

    def get_message(self, room_id: str, message_id: str) -> dict | None:
        """One message in this room, or None. Does not cap the read: a reply can point at an older line."""
        wanted = str(message_id or "")
        if not wanted:
            return None
        for row in self._read_messages(room_id):
            if str(row.get("id") or "") == wanted:
                return dict(row)
        return None

    def list_messages(self, room_id: str, *, limit: int = 50, before: str | None = None) -> list[dict]:
        rows = self._read_messages(room_id)
        if before:
            index = next((i for i, row in enumerate(rows) if row.get("id") == before), None)
            if index is not None:
                rows = rows[:index]
        limit = max(1, min(int(limit or 50), 200))
        return self._annotate_messages(rows[-limit:])

    def _annotate_messages(self, rows: list[dict]) -> list[dict]:
        """speaker_deleted is computed at read time and is not written back."""
        live = {str(row.get("id") or "") for row in self.list_agents()}
        out = []
        for row in rows:
            item = dict(row)
            speaker = str(item.get("speaker_id") or "")
            role = str(item.get("role") or "")
            if role == "user" or speaker in {"", "user"}:
                item["speaker_deleted"] = False
            else:
                item["speaker_deleted"] = speaker not in live
            out.append(item)
        return out

    def message_media_ids(self, room_id: str) -> list[str]:
        found = []
        for row in self._read_messages(room_id):
            media_id = str(row.get("media_id") or "").strip()
            if media_id:
                found.append(media_id)
        return found

    def room_media(self, room_id: str) -> list[dict]:
        """The media in ONE room: id, kind (from the stored MIME type), who made it and when. Oldest first."""
        out, seen = [], set()
        for row in self._read_messages(room_id):
            media_id = str(row.get("media_id") or "").strip()
            if not media_id or media_id in seen:
                continue
            seen.add(media_id)
            mime = "application/octet-stream"
            meta = self.home / "media" / f"{media_id}.json"
            try:
                mime = json.loads(meta.read_text(encoding="utf-8")).get("mime") or mime
            except Exception:
                pass
            if not (self.home / "media" / media_id).is_file():
                continue
            out.append({
                "id": media_id, "message_id": row.get("id") or "", "mime": mime,
                "kind": "video" if str(mime).startswith("video") else "image",
                "speaker_name": row.get("speaker_name") or "", "ts": row.get("ts") or row.get("created_at") or "",
                "role": row.get("role") or "",  # "user": uploaded by the user (may show real people), else app-made
                "edit_of": row.get("edit_of") or "", "audio_of": row.get("audio_of") or "",  # what it was made from
            })
        return out

    def delete_messages_file(self, room_id: str) -> None:
        path = self._message_path(room_id)
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            return

    def mark_media_deleted(self, room_id: str, media_id: str) -> int:
        """Detach a media item from this room's messages: the embed becomes 'Media deleted'."""
        with self._lock:
            path = self._message_path(room_id)
            if not path.is_file():
                return 0
            changed, lines = 0, []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    lines.append(line)
                    continue
                if str(row.get("media_id") or "") == media_id:
                    row["media_id"] = ""
                    row["media_deleted"] = True
                    changed += 1
                if str(row.get("reply_media_id") or "") == media_id:
                    row["reply_media_id"] = ""  # a message that replied to it keeps its chip, as "deleted"
                    row["reply_media_deleted"] = True
                    changed += 1
                lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            if changed:
                tmp = path.with_name(path.name + ".tmp")
                with open(tmp, "w", encoding="utf-8") as handle:
                    handle.write("\n".join(lines) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
            return changed

    def delete_media(self, media_id: str) -> bool:
        from waerhouse.safety.burn import secure_delete, secure_delete_tree

        folder = self.home / "media"
        paths = [folder / media_id, folder / f"{media_id}.json"]
        cache = self.home / "media_cache"  # playable copies the chat window made for this item
        if cache.is_dir():
            paths += [p for p in cache.iterdir() if p.name.split(".")[0] == media_id or p.name.startswith(media_id + "-")]
        clean = True
        for path in paths:
            try:
                if path.is_dir():
                    clean = secure_delete_tree(path) and clean
                elif path.exists():
                    clean = secure_delete(path) and clean
            except OSError:
                clean = False
        return clean

    # --- settings ---
    def settings(self) -> dict:
        with self._lock:
            data = self._read_json("settings.json", {})
            if not isinstance(data, dict):
                data = {}
            if _migrate_settings(data):
                self._write_json("settings.json", data)
        base = {
            "checker_model": DEFAULT_XAI_CHECK_MODEL,
            "checker_base": "https://api.x.ai/v1",
            "xai_check_model": DEFAULT_XAI_CHECK_MODEL,
            "local_check_model": DEFAULT_LOCAL_CHECK_MODEL,
            "vision_helper_model": DEFAULT_LOCAL_CHECK_MODEL,
            "imagine_output_checker": "local",
            # who scores an uploaded picture's realism before a sexual/nude edit (safety/style_check.py):
            # "auto" = Grok when an xAI key is set, else the local check model; or "grok" / "local" / "chat"
            "upload_style_checker": "auto",
            "max_hops": 2,
            "allow_remote": False,
            "models_dir": "",
            "local_image_preset": "sdxl-base",
            "local_image_repo": "",
            "local_video_preset": "wan-2.2-ti2v-5b",
            "local_video_repo": "",
            # Wan quality preset (official Wan2.1 guidance): on by default.
            "local_wan_quality": True,
            "local_video_steps": 30,
            "local_video_guidance": 5.0,
            "local_video_flow_shift": 3.0,
            "local_video_frames": 33,
            "local_video_expand": True,
            # Wan 2.2 TI2V-5B: its own quality values
            "local_wan22_steps": 50,
            "local_wan22_guidance": 5.0,
            "local_wan22_flow_shift": 3.0,
            "local_wan22_frames": 121,
            "local_wan22_resolution": "480p",
            # Chroma1-HD and Z-Image Turbo: their own recommended steps, guidance and size
            "local_chroma_steps": 40,
            "local_chroma_guidance": 3.0,
            "local_chroma_size": 1024,
            "local_zimage_steps": 9,
            "local_zimage_guidance": 0.0,
            "local_zimage_size": 1024,
            # clips longer than one run: made in parts that continue from each other
            "local_video_max_seconds": 20,
            "local_video_interpolate": False,
            "local_video_chain_strength": 0.88,
            "local_edit_strength": 0.5,
            "local_cpu_offload": None,
            "local_gpu_safe_mode": None,
            # TEMPORARY: the check model runs on the CPU (Ollama num_gpu 0) until the child-process
            # generation fix is verified on the AMD box. GPU-first is the intended default.
            "local_check_on_cpu": True,
            # Safety checks use the agent's own chat model first when it has vision (already loaded).
            "check_with_chat_model": True,
            "ollama_num_ctx": 0,
            "local_attention_slicing": False,
            "local_idle_unload_s": 300,
            # group chat: the cap on agent-to-agent replies, and the GPU scheduler's VRAM budget and batching
            "max_bot_chain": 6,
            "max_agent_turns": 3,
            "gpu_vram_total_gb": None,  # None: ask the card, else 24
            "gpu_reserve_gb": None,  # None: 4 (the desktop, the stream, the driver)
            "gpu_max_bypass": 3,
            "gpu_batch_wait": 45.0,
            "local_planning": True,
            "collab_max_tools_per_agent": 8,
            "collab_max_cloud_usd": 0.50,
            "swarm_no_progress_rounds": 3,
            "close_to_tray": False,
            "eche_owner_uid": "",
            "main_agent_id": "",
            "eche_agent_id": "",
            "eche_room_id": "",
            "eche_autostart": False,
            "tray_hint_shown": False,
            "collab_repeat_threshold": 0.9,
            "swarm_worker_model": "qwen2.5:3b",
            "swarm_max_rounds": 4,
            "swarm_max_workers": 8,
            "swarm_max_minutes": 20,
            "swarm_task_timeout_s": 120,
            "swarm_worker_round_cap": 3,
            "swarm_vram_margin_gb": 2.0,
            "swarm_ram_margin_gb": 4.0,
            "swarm_command_timeout_s": 120,
            "swarm_orchestrator_timeout_s": 300,
            "runtime_backend": "auto",
            "runtime_port": 8090,
            "runtime_ctx": 16384,
            "context_compact_threshold": 0.85,
            "runtime_flash_attn": "on",
            "runtime_kv_type": "q8_0",
            "runtime_extra_dirs": [],
            "runtime_import_ollama": True,
            "llamacpp_keep_alive_s": 300,  # Ollama-style keep_alive: -1 keep loaded, 0 unload when done
            "hero_thinking": False,
            "hero_bootstrap_done": False,
            "hero_tabs_seen": [],
            "lab_finetune_exe": "",
            "lab_wsl_distro": "",
            "eche_use_runtime": False,
            "eche_runtime_previous": {},
            "mobile_enabled": False,
            "mobile_port": 7488,
            "mobile_allow_loopback": False,
            "mobile_tls_cert": "",
            "mobile_tls_key": "",
            # Build/config feature flags. Trading is off by default for public builds.
            "features": {"trading": False},
            # Trading status tab. Off by default.
            "trading_enabled": False,
            # Default feed folder: where the PC-side feed exporter writes the merged files.
            "trading_feed_dir": str(Path.home() / "trading_feed") if os.name == "nt" else "",
            "trading_status_path": "",
            "trading_events_path": "",
            # AI picker: trading_bots root (memecoin_pilot/ai_picker_settings.json lives under it).
            "trading_bots_dir": "",
            # Route the picker prompt to a Grok Bot bridge agent when provider is grokbot. Off.
            "ai_picker_grokbot_bridge": False,
        }
        base.update({k: v for k, v in data.items() if k in base or k == "data_dir_note"})
        base["allow_remote"] = bool(base.get("allow_remote"))
        base["imagine_output_checker"] = (
            "grok" if str(base.get("imagine_output_checker") or "").strip().lower() == "grok" else "local"
        )
        choice = str(base.get("upload_style_checker") or "").strip().lower()
        base["upload_style_checker"] = choice if choice in ("auto", "grok", "local", "chat") else "auto"
        base["local_attention_slicing"] = bool(base.get("local_attention_slicing"))
        if base.get("local_cpu_offload") is not None:
            base["local_cpu_offload"] = bool(base.get("local_cpu_offload"))
        base["local_check_on_cpu"] = bool(base.get("local_check_on_cpu"))
        base["check_with_chat_model"] = bool(base.get("check_with_chat_model", True))
        base["local_planning"] = bool(base.get("local_planning", True))
        if base.get("local_gpu_safe_mode") is not None:
            base["local_gpu_safe_mode"] = bool(base.get("local_gpu_safe_mode"))
        from waerhouse.localgen.longvideo import normalize_long_settings

        base.update(normalize_long_settings(base))
        try:
            base["max_hops"] = max(0, int(base.get("max_hops") or 2))
        except (TypeError, ValueError):
            base["max_hops"] = 2
        for key, fallback in (
            ("collab_max_tools_per_agent", 8),
            ("swarm_no_progress_rounds", 3),
        ):
            try:
                base[key] = max(0, int(base.get(key) if base.get(key) is not None else fallback))
            except (TypeError, ValueError):
                base[key] = fallback
        for key, fallback in (("collab_max_cloud_usd", 0.50), ("collab_repeat_threshold", 0.9)):
            try:
                base[key] = float(base.get(key) if base.get(key) is not None else fallback)
            except (TypeError, ValueError):
                base[key] = fallback
        for key, fallback in (("swarm_max_rounds", 4), ("swarm_max_workers", 8), ("swarm_max_minutes", 20),
                              ("swarm_task_timeout_s", 120), ("swarm_worker_round_cap", 3),
                              ("swarm_command_timeout_s", 120), ("swarm_orchestrator_timeout_s", 300)):
            try:
                base[key] = max(1, int(base.get(key) if base.get(key) is not None else fallback))
            except (TypeError, ValueError):
                base[key] = fallback
        for key, fallback in (("swarm_vram_margin_gb", 2.0), ("swarm_ram_margin_gb", 4.0)):
            try:
                base[key] = max(0.0, float(base.get(key) if base.get(key) is not None else fallback))
            except (TypeError, ValueError):
                base[key] = fallback
        base["swarm_worker_model"] = str(base.get("swarm_worker_model") or "qwen2.5:3b").strip() or "qwen2.5:3b"
        if base.get("collab_repeat_threshold") is not None:
            base["collab_repeat_threshold"] = min(1.0, max(0.0, float(base["collab_repeat_threshold"])))
        from waerhouse.context_compact import clamp_threshold

        base["context_compact_threshold"] = clamp_threshold(base.get("context_compact_threshold"))
        try:
            idle = base.get("local_idle_unload_s")
            base["local_idle_unload_s"] = 300 if idle is None else max(0, int(idle))
        except (TypeError, ValueError):
            base["local_idle_unload_s"] = 300
        from waerhouse.localgen.models import normalize_video_quality

        base.update(normalize_video_quality(base))
        from waerhouse.localgen.models import normalize_image_quality

        base.update(normalize_image_quality(base))
        for key in ("models_dir", "local_image_preset", "local_image_repo", "local_video_preset", "local_video_repo"):
            base[key] = "" if base.get(key) is None else str(base.get(key))
        if not base["local_image_preset"]:
            base["local_image_preset"] = "sdxl-base"
        if not base["local_video_preset"]:
            base["local_video_preset"] = "wan-2.2-ti2v-5b"
        uid = str(base.get("eche_owner_uid") or "")
        base["eche_owner_uid"] = uid if uid.isdigit() and 17 <= len(uid) <= 20 else ""
        base["close_to_tray"] = bool(base.get("close_to_tray"))
        _normalize_mobile(base)
        base["eche_autostart"] = bool(base.get("eche_autostart"))
        base["tray_hint_shown"] = bool(base.get("tray_hint_shown"))
        base["main_agent_id"] = str(base.get("main_agent_id") or "")
        base["eche_agent_id"] = str(base.get("eche_agent_id") or "")
        base["eche_room_id"] = str(base.get("eche_room_id") or "")
        from waerhouse.runtime.config import apply_link_settings, apply_runtime_settings

        apply_runtime_settings(base)
        apply_link_settings(base)
        from waerhouse.localgen.gen_settings import GEN_KEYS

        for key in (*GEN_KEYS, *_DEAD_COLLAB_KEYS, "imagine_output_checker", "collab_no_progress_turns"):
            base.pop(key, None)
        if not str(base.get("checker_model") or "").strip():
            base["checker_model"] = str(base.get("xai_check_model") or DEFAULT_XAI_CHECK_MODEL)
        if not str(base.get("vision_helper_model") or "").strip():
            base["vision_helper_model"] = str(base.get("local_check_model") or DEFAULT_LOCAL_CHECK_MODEL)
        return base

    def generation_snapshot(self) -> dict:
        """Raw generation keys plus the legacy app-wide defaults, for the one-time agent migration."""
        from waerhouse.localgen.gen_settings import GEN_KEYS

        raw = self._read_json("settings.json", {})
        if not isinstance(raw, dict):
            raw = {}
        snap = dict(_LEGACY_GEN)
        for key in GEN_KEYS:
            if key in raw:
                snap[key] = raw[key]
        return snap

    def save_settings(self, updates: dict) -> dict:
        with self._lock:
            raw = self._read_json("settings.json", {})
            if not isinstance(raw, dict):
                raw = {}
            current = self.settings()
            from waerhouse.localgen.gen_settings import GEN_KEYS

            for key in GEN_KEYS:
                if key in raw and key not in updates:
                    current[key] = raw[key]
            if "collab_no_progress_turns" in updates and "swarm_no_progress_rounds" not in updates:
                current["swarm_no_progress_rounds"] = updates["collab_no_progress_turns"]
            if "checker_model" in updates and "xai_check_model" not in updates:
                current["xai_check_model"] = updates["checker_model"]
            if "vision_helper_model" in updates and "local_check_model" not in updates:
                current["local_check_model"] = updates["vision_helper_model"]
            if "imagine_output_checker" in updates and "upload_style_checker" not in updates:
                raw_checker = str(updates.get("imagine_output_checker") or "").strip().lower()
                current["upload_style_checker"] = "grok" if raw_checker == "grok" else "local"
            for key in (
                "checker_base",
                "checker_model",
                "xai_check_model",
                "local_check_model",
                "vision_helper_model",
                "imagine_output_checker",
                "upload_style_checker",
                "max_hops",
                "allow_remote",
                "models_dir",
                "local_image_preset",
                "local_image_repo",
                "local_video_preset",
                "local_video_repo",
                "local_wan_quality",
                "local_video_steps",
                "local_video_guidance",
                "local_video_flow_shift",
                "local_video_frames",
                "local_video_expand",
                "local_wan22_steps",
                "local_wan22_guidance",
                "local_wan22_flow_shift",
                "local_wan22_frames",
                "local_wan22_resolution",
                "local_chroma_steps",
                "local_chroma_guidance",
                "local_chroma_size",
                "local_zimage_steps",
                "local_zimage_guidance",
                "local_zimage_size",
                "local_video_max_seconds",
                "local_video_interpolate",
                "local_video_chain_strength",
                "local_edit_strength",
                "local_cpu_offload",
                "local_gpu_safe_mode",
                "local_check_on_cpu",
                "check_with_chat_model",
                "ollama_num_ctx",
                "local_attention_slicing",
                "local_idle_unload_s",
                "max_bot_chain",
                "max_agent_turns",
                "gpu_vram_total_gb",
                "gpu_reserve_gb",
                "gpu_max_bypass",
                "gpu_batch_wait",
                "local_planning",
                "collab_max_tools_per_agent",
                "collab_max_cloud_usd",
                "swarm_no_progress_rounds",
                "collab_repeat_threshold",
                "close_to_tray",
                "eche_owner_uid",
                "main_agent_id",
                "eche_agent_id",
                "eche_room_id",
                "eche_autostart",
                "tray_hint_shown",
                "swarm_worker_model",
                "swarm_max_rounds",
                "swarm_max_workers",
                "swarm_max_minutes",
                "swarm_task_timeout_s",
                "swarm_worker_round_cap",
                "swarm_vram_margin_gb",
                "swarm_ram_margin_gb",
                "swarm_command_timeout_s",
                "swarm_orchestrator_timeout_s",
                "runtime_backend",
                "runtime_port",
                "runtime_ctx",
                "context_compact_threshold",
                "runtime_flash_attn",
                "runtime_kv_type",
                "runtime_extra_dirs",
                "runtime_import_ollama",
                "llamacpp_keep_alive_s",
                "hero_thinking",
                "hero_bootstrap_done",
                "hero_tabs_seen",
                "lab_finetune_exe",
                "lab_wsl_distro",
                "eche_use_runtime",
                "eche_runtime_previous",
                "mobile_enabled",
                "mobile_port",
                "mobile_allow_loopback",
                "mobile_tls_cert",
                "mobile_tls_key",
                "features",
                "trading_enabled",
                "trading_feed_dir",
                "trading_status_path",
                "trading_events_path",
                "trading_bots_dir",
                "ai_picker_grokbot_bridge",
            ):
                if key in updates:
                    current[key] = updates[key]
            if not str(current.get("xai_check_model") or "").strip():
                current["xai_check_model"] = DEFAULT_XAI_CHECK_MODEL
            if not str(current.get("local_check_model") or "").strip():
                current["local_check_model"] = DEFAULT_LOCAL_CHECK_MODEL
            if not str(current.get("vision_helper_model") or "").strip():
                current["vision_helper_model"] = DEFAULT_LOCAL_CHECK_MODEL
            if "max_hops" in current:
                current["max_hops"] = max(0, int(current["max_hops"]))
            if "context_compact_threshold" in current:
                from waerhouse.context_compact import clamp_threshold

                current["context_compact_threshold"] = clamp_threshold(current.get("context_compact_threshold"))
            current["allow_remote"] = bool(current.get("allow_remote"))
            _normalize_mobile(current)
            _normalize_trading(current)
            if raw.get("window_close_v2"):
                current["window_close_v2"] = True
            for dead in (*_DEAD_COLLAB_KEYS, "imagine_output_checker", "collab_no_progress_turns"):
                current.pop(dead, None)
            if not str(current.get("checker_model") or "").strip():
                current["checker_model"] = str(current.get("xai_check_model") or DEFAULT_XAI_CHECK_MODEL)
            if not str(current.get("vision_helper_model") or "").strip():
                current["vision_helper_model"] = str(current.get("local_check_model") or DEFAULT_LOCAL_CHECK_MODEL)
            try:
                from waerhouse.safety.check_runtime import migrate_check_model_aliases

                migrate_check_model_aliases(current)
            except Exception:
                pass
            self._write_json("settings.json", current)
            return self.settings()

    def apply_check_model_aliases(self) -> dict:
        """Rewrite saved Ollama-style check model names to GGUF aliases. Safe to call at startup."""
        current = self.settings()
        try:
            from waerhouse.safety.check_runtime import migrate_check_model_aliases
        except Exception:
            return current
        if not migrate_check_model_aliases(current):
            return current
        return self.save_settings({
            "local_check_model": current.get("local_check_model"),
            "vision_helper_model": current.get("vision_helper_model"),
        })

    # --- devices (hashes only) ---

    def list_devices(self) -> list[dict]:
        data = self._read_json("devices.json", {"devices": []})
        return list(data.get("devices") or [])

    def save_devices(self, rows: list[dict]) -> None:
        with self._lock:
            self._write_json("devices.json", {"devices": rows})

    # --- media bytes ---
    def save_media(self, data: bytes, mime: str, *, name: str = "") -> str:
        media_id = new_id()
        folder = self.home / "media"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / media_id).write_bytes(data)
        meta = {"id": media_id, "mime": mime or "application/octet-stream", "name": name or media_id, "size": len(data)}
        (folder / f"{media_id}.json").write_text(json.dumps(meta), encoding="utf-8")
        return media_id

    def read_media(self, media_id: str) -> tuple[bytes, str]:
        folder = self.home / "media"
        meta_path = folder / f"{media_id}.json"
        blob = folder / media_id
        if not blob.is_file():
            raise FileNotFoundError(media_id)
        mime = "application/octet-stream"
        if meta_path.is_file():
            try:
                mime = json.loads(meta_path.read_text(encoding="utf-8")).get("mime") or mime
            except json.JSONDecodeError:
                pass
        return blob.read_bytes(), mime
