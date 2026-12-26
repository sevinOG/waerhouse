"""Resources VRAM used: on Windows the system-wide GPU Adapter Memory counter wins over torch."""

from __future__ import annotations

import os

import pytest

from waerhouse import scheduler_resources as sr
from waerhouse.localgen import vram

GIB = 1024 ** 3
COUNTER_GB = 14.6
TORCH_NEAR_ZERO = (24.0 - 149 / 1024, 24.0)  # torch mem_get_info: ~149 MB used of 24 GB


@pytest.fixture
def stubs(monkeypatch):
    monkeypatch.setattr(sr, "gpu_util_pct", lambda: 42.0)
    monkeypatch.setattr(sr, "_detect_gpu_static", lambda: ("AMD Radeon RX 7900 XTX", 24 * GIB))
    monkeypatch.setattr(vram, "vram_info", lambda: TORCH_NEAR_ZERO)
    return monkeypatch


def test_windows_counter_beats_torch_near_zero(stubs):
    stubs.setattr(sr.os, "name", "nt")
    stubs.setattr(vram, "windows_dedicated_gb", lambda: COUNTER_GB)
    gpu = sr.probe_resources()["gpu"]
    assert gpu["vram_used_bytes"] == int(round(COUNTER_GB * GIB))
    assert gpu["vram_total_bytes"] == 24 * GIB
    assert gpu["name"] == "AMD Radeon RX 7900 XTX"


def test_windows_without_counter_sample_falls_back_to_torch(stubs):
    stubs.setattr(sr.os, "name", "nt")
    stubs.setattr(vram, "windows_dedicated_gb", lambda: None)
    gpu = sr.probe_resources()["gpu"]
    assert gpu["vram_used_bytes"] == int(round((24.0 - TORCH_NEAR_ZERO[0]) * GIB))
    assert gpu["vram_total_bytes"] == 24 * GIB


def test_windows_counter_error_falls_back_to_torch(stubs):
    def boom():
        raise OSError("typeperf gone")

    stubs.setattr(sr.os, "name", "nt")
    stubs.setattr(vram, "windows_dedicated_gb", boom)
    assert sr.probe_resources()["gpu"]["vram_used_bytes"] == int(round((24.0 - TORCH_NEAR_ZERO[0]) * GIB))


def test_non_windows_unchanged_torch_first(stubs):
    stubs.setattr(sr.os, "name", "posix")
    called = []
    stubs.setattr(vram, "windows_dedicated_gb", lambda: called.append(1) or COUNTER_GB)
    stubs.setattr(vram, "vram_info", lambda: (10.0, 24.0))
    gpu = sr.probe_resources(tracked_vram_bytes=3 * GIB)["gpu"]
    assert gpu["vram_used_bytes"] == 14 * GIB
    assert not called


def test_non_windows_tracked_fallback_unchanged(stubs):
    stubs.setattr(sr.os, "name", "posix")
    stubs.setattr(vram, "vram_info", lambda: None)
    assert sr.probe_resources(tracked_vram_bytes=3 * GIB)["gpu"]["vram_used_bytes"] == 3 * GIB


def test_broker_snapshot_phone_path_uses_counter(stubs):
    from waerhouse.scheduler_broker import SchedulerBroker

    stubs.setattr(sr.os, "name", "nt")
    stubs.setattr(vram, "windows_dedicated_gb", lambda: COUNTER_GB)
    snap = SchedulerBroker().resources_snapshot()
    assert snap["gpu"]["vram_used_bytes"] == int(round(COUNTER_GB * GIB))


def test_desktop_local_source_gets_counter(stubs):
    from waerhouse import resources_view as rv

    stubs.setattr(sr.os, "name", "nt")
    stubs.setattr(vram, "windows_dedicated_gb", lambda: COUNTER_GB)
    stubs.setattr(rv, "_vram_used", lambda: 1)
    gpu = rv.LocalSource().resources()["gpu"]
    assert gpu["vram_used_bytes"] == int(round(COUNTER_GB * GIB))


def test_real_platform_counter_not_consulted_off_windows(stubs):
    if os.name == "nt":
        pytest.skip("Windows runner")
    called = []
    stubs.setattr(vram, "windows_dedicated_gb", lambda: called.append(1) or COUNTER_GB)
    sr.probe_resources()
    assert not called
