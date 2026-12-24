"""The dialogs lay out inside their window at Windows display scales of 100/125/150% (and bigger fonts)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("scale", ["1", "1.25", "1.5"])
def test_dialogs_fit_their_window_at_display_scale(scale):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR=scale, PROBE_TEXT="1.15",
               QT_SCALE_FACTOR_ROUNDING_POLICY="PassThrough", PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, str(ROOT / "tests" / "_scaling_probe.py")], env=env, cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    problems = json.loads(out.stdout.strip().splitlines()[-1])
    assert problems == [], "\n".join(problems)
