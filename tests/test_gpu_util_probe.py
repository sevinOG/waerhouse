"""Windows GPU utilization probe (PDH GPU Engine counters): pure aggregation tests, no GPU needed."""

from __future__ import annotations

from waerhouse import scheduler_resources as sr


def inst(pid, luid, eng, engtype):
    return f"pid_{pid}_luid_0x00000000_{luid}_phys_0_eng_{eng}_engtype_{engtype}"


def test_parse_engine_instance():
    assert sr.parse_engine_instance(inst(12, "0x0000C7A1", 0, "3D")) == ("0x00000000_0x0000c7a1", "3d")
    assert sr.parse_engine_instance("not an engine") is None


def test_sums_instances_of_same_engine_type():
    samples = [(inst(1, "0xA", 0, "3D"), 30.0), (inst(2, "0xA", 0, "3D"), 20.5)]
    assert sr.gpu_util_from_engines(samples) == 50.5


def test_busiest_of_3d_and_compute_wins_and_other_engines_ignored():
    samples = [
        (inst(1, "0xA", 0, "3D"), 40.0),
        (inst(2, "0xA", 1, "Compute 0"), 70.0),
        (inst(3, "0xA", 2, "Copy"), 95.0),
        (inst(4, "0xA", 3, "VideoDecode"), 99.0),
    ]
    assert sr.gpu_util_from_engines(samples) == 70.0


def test_adapters_are_separate_and_busiest_wins():
    samples = [(inst(1, "0xA", 0, "3D"), 10.0), (inst(2, "0xB", 0, "3D"), 60.0), (inst(3, "0xB", 0, "3D"), 25.0)]
    assert sr.gpu_util_from_engines(samples) == 85.0


def test_falls_back_to_all_engines_without_3d_or_compute():
    assert sr.gpu_util_from_engines([(inst(1, "0xA", 2, "Copy"), 12.0)]) == 12.0


def test_clamps_and_is_null_safe():
    assert sr.gpu_util_from_engines([(inst(1, "0xA", 0, "3D"), 80.0), (inst(2, "0xA", 0, "3D"), 70.0)]) == 100.0
    assert sr.gpu_util_from_engines([]) is None
    assert sr.gpu_util_from_engines([("junk", 5.0), (inst(1, "0xA", 0, "3D"), float("nan"))]) is None


def test_probe_reports_util_from_sampler(monkeypatch):
    monkeypatch.setattr(sr, "gpu_util_pct", lambda: 42.0)
    assert sr.probe_resources()["gpu"]["util_pct"] == 42.0
    monkeypatch.setattr(sr, "gpu_util_pct", lambda: None)
    assert sr.probe_resources()["gpu"]["util_pct"] is None


def test_sampler_is_none_off_windows():
    import os

    if os.name != "nt":
        assert sr.gpu_util_pct() is None
