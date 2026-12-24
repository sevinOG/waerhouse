"""Did Windows just reset the GPU driver? Read-only, best effort, Windows only.

A TDR shows up as Application/Windows Error Reporting 1001 "LiveKernelEvent ... 0x141 ... amdkmdag"
and, sometimes, System 4101 "Display driver stopped responding and has recovered".
"""

from __future__ import annotations

import os
import subprocess

_QUERIES = (
    ("Application", "*[System[Provider[@Name='Windows Error Reporting'] and (EventID=1001) and TimeCreated[timediff(@SystemTime)<={ms}]]]"),
    ("System", "*[System[(EventID=4101) and TimeCreated[timediff(@SystemTime)<={ms}]]]"),
)
_MARKERS = ("0x141", "_tdr", "amdkmdag", "nvlddmkm", "stopped responding", "video_tdr")


def recent_tdr(seconds: float = 180.0) -> bool:
    if os.name != "nt":
        return False
    ms = int(max(1.0, seconds) * 1000)
    from waerhouse.winproc import hidden_kwargs

    hidden = hidden_kwargs()
    for log, query in _QUERIES:
        try:
            proc = subprocess.run(
                ["wevtutil", "qe", log, "/q:" + query.format(ms=ms), "/c:25", "/rd:true", "/f:text"],
                capture_output=True, text=True, timeout=6, check=False, **hidden,
            )
        except Exception:
            continue
        text = (proc.stdout or "").lower()
        if any(marker in text for marker in _MARKERS):
            return True
    return False
