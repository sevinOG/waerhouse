"""Merge presets, the edited YAML, and a CPU runner that does not touch the sources."""

from __future__ import annotations

import time

import pytest

from waerhouse.lab.jobs import lab_busy, load_job
from waerhouse.lab.merge import LabError, build_yaml, start_merge
from waerhouse.safety.audit import AuditError


def _wait(job_id, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        job = load_job(job_id)
        if job and job.get("status") in {"done", "failed", "cancelled"} and not lab_busy():
            return job
        time.sleep(0.02)
    raise AssertionError(load_job(job_id))


def _folders(tmp_path):
    first = tmp_path / "alpha"
    second = tmp_path / "beta"
    third = tmp_path / "gamma"
    for folder in (first, second, third):
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(b"weights")
    return first, second, third


def test_preset_yaml_shapes(tmp_path):
    first, second, third = _folders(tmp_path)
    linear = build_yaml("linear", [str(first), str(second)], weights=[0.25, 0.75])
    assert "merge_method: linear" in linear
    assert "weight: 0.25" in linear and "weight: 0.75" in linear
    slerp = build_yaml("slerp", [str(first), str(second)], t=0.4)
    assert "merge_method: slerp" in slerp and "t: 0.4" in slerp
    with pytest.raises(LabError, match="two"):
        build_yaml("slerp", [str(first), str(second), str(third)])
    ties = build_yaml("ties", [str(first), str(second)], density=0.6)
    dare = build_yaml("dare", [str(first), str(second), str(third)], density=0.2)
    assert "merge_method: ties" in ties and "density:" in ties and "drop:" in ties
    assert "merge_method: dare_ties" in dare and "density:" in dare and "drop:" in dare


def test_runner_is_shell_false_and_sources_stay_put(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    first, second, _third = _folders(tmp_path)
    before = {path.name: path.read_bytes() for path in first.iterdir()}
    calls = []

    def spawn(argv, shell=False):
        calls.append((list(argv), shell))
        return _Ok()

    job = start_merge([str(first), str(second)], "linear", spawn=spawn)
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    assert calls and calls[0][1] is False
    argv = calls[0][0]
    assert argv[1:3] == ["-m", "mergekit.scripts.run_yaml"]
    assert "--cuda" not in argv
    assert {path.name: path.read_bytes() for path in first.iterdir()} == before
    assert (second / "model.safetensors").read_bytes() == b"weights"


def test_edited_yaml_is_the_file_passed_to_the_runner(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    first, second, _third = _folders(tmp_path)
    edited = "merge_method: linear\n# edited by the user\n"
    calls = []

    def spawn(argv, shell=False):
        calls.append(list(argv))
        return _Ok()

    job = start_merge([str(first), str(second)], "linear", edited, spawn=spawn)
    _wait(job["id"])
    yaml_path = calls[0][3]
    assert "edited by the user" in open(yaml_path, encoding="utf-8").read()


def test_failed_audit_starts_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    first, second, _third = _folders(tmp_path)
    calls = []

    def boom(*_args, **kwargs):
        if kwargs.get("required"):
            raise AuditError("disk")

    monkeypatch.setattr("waerhouse.safety.audit.record", boom)
    with pytest.raises(Exception):
        start_merge([str(first), str(second)], "linear", spawn=lambda *a, **k: calls.append(1))
    assert calls == []


def test_low_disk_refuses_before_the_child(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 1)
    first, second, _third = _folders(tmp_path)
    calls = []
    with pytest.raises(LabError, match="disk"):
        start_merge([str(first), str(second)], "linear", spawn=lambda *a, **k: calls.append(1))
    assert calls == []


class _Ok:
    def __init__(self):
        self.stdout = "ok\n"
        self.stderr = ""
        self.returncode = 0

    def poll(self):
        return 0

    def terminate(self):
        return None

    def kill(self):
        return None

    def wait(self, timeout=None):
        return 0
