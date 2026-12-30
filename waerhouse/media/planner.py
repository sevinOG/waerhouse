"""Style presets and auto-edit planner (raw clips + events + style -> JSON EDL).

Implements Splice's planning rules:
- Group candidate events into engagements (up to 8s setup lead-in, never before previous death, +1s follow-up tail).
- Never cut before medal_end.
- Cold-open hook (best play landing within 3s), then strict source chronological order (or strength-ordered for comps).
- Optional Victory/Defeat outro played out at the end.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from waerhouse.media.edl import normalize_edl

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "generic": {
        "lead_in_s": 4.0,
        "tail_s": 1.0,
        "merge_gap_s": 3.0,
        "hook_enabled": True,
        "hook_max_lead_s": 2.5,
        "chronological": True,
        "transition": "auto",
        "layout_9x16": "crop",
        "loudnorm": -14.0,
    },
    "halo": {
        "lead_in_s": 8.0,
        "tail_s": 1.0,
        "merge_gap_s": 4.0,
        "hook_enabled": True,
        "hook_max_lead_s": 2.5,
        "chronological": True,
        "transition": "auto",
        "layout_9x16": "hud",
        "loudnorm": -14.0,
    },
    "bf6": {
        "lead_in_s": 6.0,
        "tail_s": 1.2,
        "merge_gap_s": 3.5,
        "hook_enabled": True,
        "hook_max_lead_s": 2.5,
        "chronological": True,
        "transition": "auto",
        "layout_9x16": "crop",
        "loudnorm": -14.0,
    },
    "comp": {
        "lead_in_s": 4.0,
        "tail_s": 1.0,
        "merge_gap_s": 2.5,
        "hook_enabled": True,
        "hook_max_lead_s": 2.0,
        "chronological": False,
        "transition": "auto",
        "layout_9x16": "crop",
        "loudnorm": -14.0,
    },
}


def plan_edit(
    video: str | Path,
    events: list[dict[str, Any]],
    *,
    duration_s: float,
    style: str = "generic",
    target_len: float = 60.0,
    result_onset: float | None = None,
    result: str | None = None,
    deaths: list[list[float]] | None = None,
    title: str = "",
) -> dict[str, Any]:
    """Build a canonical JSON EDL from detected events and a style preset."""
    style_key = (style or "generic").strip().lower()
    preset = STYLE_PRESETS.get(style_key, STYLE_PRESETS["generic"])
    dur = max(0.5, float(duration_s))
    lead_in = float(preset["lead_in_s"])
    tail = float(preset["tail_s"])
    merge_gap = float(preset["merge_gap_s"])
    death_ranges = sorted(
        [[float(a), float(b)] for a, b in (deaths or []) if len([a, b]) == 2],
        key=lambda r: r[0],
    )

    sorted_events = sorted(
        [e for e in (events or []) if isinstance(e, dict) and "t" in e],
        key=lambda e: float(e["t"]),
    )

    engagements: list[dict[str, Any]] = []
    for ev in sorted_events:
        t = max(0.0, min(dur, float(ev["t"])))
        score = float(ev.get("score", 1.0))
        ev_type = str(ev.get("type") or "event")
        medal_end = float(ev["medal_end"]) if ev.get("medal_end") is not None else None

        if engagements and (t - engagements[-1]["last_t"]) <= merge_gap:
            eng = engagements[-1]
            eng["last_t"] = t
            eng["kills"].append(round(t, 3))
            eng["score"] += score
            if ev_type not in eng["why"]:
                eng["why"].append(ev_type)
            if medal_end is not None:
                eng["medal_end"] = max(eng["medal_end"] or 0.0, medal_end)
        else:
            engagements.append({
                "first_t": t,
                "last_t": t,
                "kills": [round(t, 3)],
                "score": score,
                "why": [ev_type],
                "medal_end": medal_end,
            })

    if not engagements:
        seg_end = min(dur, max(1.0, float(target_len)))
        engagements.append({
            "first_t": 0.0,
            "last_t": seg_end,
            "kills": [],
            "score": 1.0,
            "why": ["full_clip"],
            "medal_end": None,
        })

    candidates: list[dict[str, Any]] = []
    for eng in engagements:
        start = max(0.0, eng["first_t"] - lead_in)
        for d_start, d_end in death_ranges:
            if d_end <= eng["first_t"] and d_end > start:
                start = d_end
        end = min(dur, eng["last_t"] + tail)
        if eng["medal_end"] is not None:
            end = min(dur, max(end, float(eng["medal_end"]) + 0.25))
        if end - start < 0.8:
            end = min(dur, start + 1.5)
            start = max(0.0, end - 1.5)
        candidates.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "kills": eng["kills"],
            "score": round(eng["score"], 3),
            "why": eng["why"],
            "medal_end": eng["medal_end"],
        })

    merged: list[dict[str, Any]] = []
    for c in candidates:
        if merged and c["start"] <= merged[-1]["end"] + 0.1:
            prev = merged[-1]
            prev["end"] = max(prev["end"], c["end"])
            prev["kills"] = sorted(set(prev["kills"] + c["kills"]))
            prev["score"] = round(prev["score"] + c["score"], 3)
            for w in c["why"]:
                if w not in prev["why"]:
                    prev["why"].append(w)
            if c["medal_end"] is not None:
                prev["medal_end"] = max(prev["medal_end"] or 0.0, c["medal_end"])
        else:
            merged.append(c)

    budget = max(3.0, float(target_len))
    outro_clip: dict[str, Any] | None = None
    if result_onset is not None and 0.0 <= float(result_onset) < dur:
        o_start = round(float(result_onset), 3)
        o_end = round(min(dur, o_start + 5.0), 3)
        outro_clip = {
            "start": o_start,
            "end": o_end,
            "kills": [],
            "role": "outro",
            "why": [f"result:{result or 'end'}"],
            "score": 999.0,
        }
        budget = max(2.0, budget - (o_end - o_start))

    ranked = sorted(merged, key=lambda c: -c["score"])
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    used = 0.0
    for c in ranked:
        cdur = max(0.5, c["end"] - c["start"])
        if not kept or (used + cdur <= budget):
            kept.append(c)
            used += cdur
        else:
            dropped.append({**c, "drop_reason": "target_length_budget"})

    if preset["chronological"]:
        kept.sort(key=lambda c: c["start"])
    else:
        kept.sort(key=lambda c: -c["score"])

    clips_out: list[dict[str, Any]] = []
    idx = 1
    if preset["hook_enabled"] and len(kept) >= 2:
        best = max(kept, key=lambda c: c["score"])
        best_kill = best["kills"][0] if best["kills"] else best["start"] + 1.0
        hk_start = round(max(best["start"], best_kill - float(preset["hook_max_lead_s"])), 3)
        hk_end = round(min(best["end"], max(hk_start + 2.5, best_kill + 1.2)), 3)
        clips_out.append({
            "clip": f"clip_{idx:02d}",
            "start": hk_start,
            "end": hk_end,
            "kills": [k for k in best["kills"] if hk_start <= k <= hk_end],
            "role": "hook",
            "why": ["cold_open_hook", *best["why"]],
        })
        idx += 1

    for c in kept:
        entry: dict[str, Any] = {
            "clip": f"clip_{idx:02d}",
            "start": c["start"],
            "end": c["end"],
            "kills": c["kills"],
            "role": "body",
            "why": c["why"],
        }
        if c.get("medal_end") is not None:
            entry["medal_end"] = c["medal_end"]
        clips_out.append(entry)
        idx += 1

    if outro_clip is not None:
        clips_out.append({
            "clip": f"clip_{idx:02d}",
            "start": outro_clip["start"],
            "end": outro_clip["end"],
            "kills": [],
            "role": "outro",
            "why": outro_clip["why"],
        })

    return normalize_edl({
        "title": title or Path(video).stem,
        "source": str(video),
        "style": style_key,
        "status": "draft",
        "result": result,
        "clips": clips_out,
        "deaths": death_ranges,
        "dropped": dropped,
    })
