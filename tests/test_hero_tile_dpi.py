"""The Hero tile does not clip at 100%, 125% or 150% display scale."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("scale", ["1.0", "1.25", "1.5"])
def test_hero_tile_fits_its_buttons_at_scale(scale):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR=scale,
               QT_SCALE_FACTOR_ROUNDING_POLICY="PassThrough", PYTHONPATH=str(ROOT),
               PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "_hero_tile_probe.py")],
        env=env, cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stdout + "\n" + out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["left"] and report["right"]
    assert report["outside"] == []
    assert report["dm"] and report["settings"]
