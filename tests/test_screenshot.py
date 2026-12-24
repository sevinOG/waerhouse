"""--screenshot writes a real PNG without talking to a provider."""

from __future__ import annotations

import os
import subprocess
import sys

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def test_screenshot_writes_png(tmp_path):
    target = tmp_path / "shot.png"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["WAERHOUSE_HOME"] = str(tmp_path / "home")
    proc = subprocess.run(
        [sys.executable, "-m", "waerhouse", "--screenshot", str(target)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert target.is_file()
    assert target.stat().st_size > 1000
    image = Image.open(target)
    image.load()
    assert image.size[0] > 100 and image.size[1] > 100
    assert image.format == "PNG"


def test_screenshot_onboarding_writes_png(tmp_path):
    target = tmp_path / "onboarding.png"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["WAERHOUSE_HOME"] = str(tmp_path / "home")
    proc = subprocess.run(
        [sys.executable, "-m", "waerhouse", "--screenshot-onboarding", str(target)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert target.is_file()
    assert target.stat().st_size > 1000
    image = Image.open(target)
    image.load()
    assert image.format == "PNG"
    assert not (tmp_path / "home" / "profile.json").exists()
