"""JSON Edit Decision List (EDL) schema, normalization, and validation.

Contract shared across planning, contact-sheet review, UI approval, cutting, assembly, and QA:
{
  "source": "/path/to/source.mp4",
  "clips": [
    {
      "clip": "clip_01",
      "start": 12.5,
      "end": 24.0,
      "kills": [20.1],
      "role": "hook" | "body" | "outro",
      "why": ["audio_peak"],
      "medal_end": null,
      "source": null
    }
  ],
  "deaths": [[40.0, 44.0]],
  "result": "Victory" | "Defeat" | null,
  "style": "generic" | "halo" | "bf6",
  "status": "draft" | "pending_approval" | "approved" | "rejected" | "rendered"
}
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

VALID_ROLES = frozenset({"hook", "body", "outro"})
VALID_STATUSES = frozenset({"draft", "pending_approval", "approved", "rejected", "rendered"})


@dataclass
class EDLClip:
    clip: str
    start: float
    end: float
    kills: list[float] = field(default_factory=list)
    role: str = "body"
    why: list[str] = field(default_factory=list)
    medal_end: float | None = None
    source: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end) - float(self.start))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if out.get("source") is None:
            out.pop("source", None)
        if out.get("medal_end") is None:
            out.pop("medal_end", None)
        return out


@dataclass
class EDLDocument:
    source: str
    clips: list[EDLClip] = field(default_factory=list)
    deaths: list[list[float]] = field(default_factory=list)
    result: str | None = None
    style: str = "generic"
    status: str = "draft"
    edl_id: str = ""
    title: str = ""
    contact_sheet: str = ""
    dropped: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edl_id": self.edl_id,
            "title": self.title,
            "source": self.source,
            "style": self.style,
            "status": self.status,
            "result": self.result,
            "contact_sheet": self.contact_sheet,
            "clips": [c.to_dict() for c in self.clips],
            "deaths": [[float(a), float(b)] for a, b in self.deaths],
            "dropped": list(self.dropped),
        }


def normalize_edl(raw: dict[str, Any] | EDLDocument) -> dict[str, Any]:
    """Normalize a raw dict or EDLDocument into the canonical JSON EDL dict."""
    if isinstance(raw, EDLDocument):
        return raw.to_dict()
    if not isinstance(raw, dict):
        raise ValueError("EDL must be a JSON object")

    source = str(raw.get("source") or "").strip()
    style = str(raw.get("style") or "generic").strip().lower() or "generic"
    status = str(raw.get("status") or "draft").strip().lower()
    if status not in VALID_STATUSES:
        status = "draft"
    result_val = raw.get("result")
    result = str(result_val).strip() if result_val is not None and str(result_val).strip() else None

    clips_out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw.get("clips") or [], start=1):
        if not isinstance(item, dict):
            continue
        clip_id = str(item.get("clip") or f"clip_{idx:02d}").strip() or f"clip_{idx:02d}"
        start = round(max(0.0, float(item.get("start", 0.0))), 3)
        end = round(max(start, float(item.get("end", start))), 3)
        role = str(item.get("role") or "body").strip().lower()
        if role not in VALID_ROLES:
            role = "body"
        kills = [round(float(t), 3) for t in (item.get("kills") or [])]
        why = [str(w).strip() for w in (item.get("why") or []) if str(w).strip()]
        entry: dict[str, Any] = {
            "clip": clip_id,
            "start": start,
            "end": end,
            "kills": kills,
            "role": role,
            "why": why,
        }
        if item.get("medal_end") is not None:
            entry["medal_end"] = round(float(item["medal_end"]), 3)
        if item.get("source"):
            entry["source"] = str(item["source"]).strip()
        clips_out.append(entry)

    deaths_out: list[list[float]] = []
    for pair in raw.get("deaths") or []:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            a, b = float(pair[0]), float(pair[1])
            deaths_out.append([round(min(a, b), 3), round(max(a, b), 3)])

    dropped = [d for d in (raw.get("dropped") or []) if isinstance(d, dict)]
    return {
        "edl_id": str(raw.get("edl_id") or "").strip(),
        "title": str(raw.get("title") or "").strip(),
        "source": source,
        "style": style,
        "status": status,
        "result": result,
        "contact_sheet": str(raw.get("contact_sheet") or "").strip(),
        "clips": clips_out,
        "deaths": deaths_out,
        "dropped": dropped,
    }


def validate_edl(edl: dict[str, Any]) -> list[str]:
    """Return a list of validation error strings (empty list means valid)."""
    errors: list[str] = []
    if not isinstance(edl, dict):
        return ["EDL must be a dict"]
    clips = edl.get("clips")
    if not isinstance(clips, list) or not clips:
        errors.append("EDL must contain at least one clip")
        return errors
    seen_ids: set[str] = set()
    for idx, clip in enumerate(clips):
        if not isinstance(clip, dict):
            errors.append(f"clips[{idx}] is not an object")
            continue
        cid = str(clip.get("clip") or "").strip()
        if not cid:
            errors.append(f"clips[{idx}] missing clip id")
        elif cid in seen_ids:
            errors.append(f"duplicate clip id: {cid}")
        seen_ids.add(cid)
        try:
            start = float(clip.get("start", -1))
            end = float(clip.get("end", -1))
        except (TypeError, ValueError):
            errors.append(f"{cid or idx}: non-numeric start/end")
            continue
        if start < 0:
            errors.append(f"{cid}: start < 0")
        if end <= start:
            errors.append(f"{cid}: end ({end}) must be greater than start ({start})")
        role = str(clip.get("role") or "body")
        if role not in VALID_ROLES:
            errors.append(f"{cid}: invalid role {role!r}")
        if not (clip.get("source") or edl.get("source")):
            errors.append(f"{cid}: no source path specified")
    return errors


def load_edl(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return normalize_edl(data)


def save_edl(edl: dict[str, Any] | EDLDocument, path: str | Path) -> Path:
    normalized = normalize_edl(edl)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
    return out
