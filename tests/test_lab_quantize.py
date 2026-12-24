"""Quantize writes a new GGUF and refuses to overwrite one, including an Ollama copy."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from waerhouse.lab.jobs import lab_busy, load_job
from waerhouse.lab.quantize import LabError, locate_tools, start_quantize, suggest_name
from waerhouse.localgen.models import models_dir
from waerhouse.runtime.gguf import discover
from waerhouse.runtime.ollama_transfer import record_copy_mapping


def _wait(job_id, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        job = load_job(job_id)
        if job and job.get("status") in {"done", "failed", "cancelled"} and not lab_busy():
            return job
        time.sleep(0.02)
    raise AssertionError(load_job(job_id))


def _tools(tmp_path):
    root = tmp_path / "llama" / "build"
    root.mkdir(parents=True)
    (root / "convert_hf_to_gguf.py").write_text("# convert\n", encoding="utf-8")
    name = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    (root / name).write_bytes(b"q")
    return root


def _source(tmp_path):
    folder = tmp_path / "hf-model"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"w")
    return folder


class _Proc:
    def __init__(self, hold=False):
        self.hold = hold
        self.terminated = False
        self.stdout = ""
        self.stderr = ""
        self.returncode = None
        self._done = __import__("threading").Event()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15
        self._done.set()

    def kill(self):
        self.terminated = True
        self._done.set()

    def wait(self, timeout=None):
        if self.hold:
            self._done.wait(timeout or 5)
        return 0 if self.returncode is None else self.returncode


def test_missing_convert_script_is_a_plain_error(tmp_path):
    root = tmp_path / "empty-llama"
    root.mkdir()
    with pytest.raises(LabError, match="convert_hf_to_gguf.py") as exc:
        locate_tools(root)
    assert str(root) in str(exc.value)


def test_convert_and_quantize_argv_and_catalog_name(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    root = _tools(tmp_path)
    source = _source(tmp_path)
    calls = []

    def spawn(argv, shell=False):
        assert shell is False
        calls.append(list(argv))
        if "--outfile" in argv:
            dest = Path(argv[argv.index("--outfile") + 1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"f16")
        else:
            Path(argv[2]).write_bytes(b"quantized")
        return _Proc()

    name = "hf-model-Q4_K_M.gguf"
    job = start_quantize(source, "Q4_K_M", name, root=root, spawn=spawn)
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    assert calls[0][1].endswith("convert_hf_to_gguf.py")
    assert "--outtype" in calls[0] and "f16" in calls[0]
    assert calls[1][0].lower().endswith("llama-quantize.exe" if os.name == "nt" else "llama-quantize")
    assert calls[1][-1] == "Q4_K_M"
    final = models_dir() / "gguf" / name
    assert final.is_file() and final.read_bytes() == b"quantized"
    found = discover({}, scan_dirs=[final.parent], include_ollama=False)
    assert any(entry.alias == "hf-model-Q4_K_M" for entry in found)
    assert not (tmp_path / "ollama-copies.json").exists()


def test_overwrite_is_refused_including_a_mapped_copy(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    root = _tools(tmp_path)
    source = _source(tmp_path)
    folder = models_dir() / "gguf"
    folder.mkdir(parents=True)
    dest = folder / "ollama-qwen-latest.gguf"
    dest.write_bytes(b"keep")
    record_copy_mapping("library/qwen:latest", "ollama-qwen-latest", str(dest))
    mapping = (tmp_path / "ollama-copies.json").read_bytes()
    calls = []
    with pytest.raises(LabError, match="already"):
        start_quantize(source, "Q4_K_M", dest.name, root=root, spawn=lambda *a, **k: calls.append(1))
    assert calls == []
    assert dest.read_bytes() == b"keep"
    assert (tmp_path / "ollama-copies.json").read_bytes() == mapping
    offered = suggest_name(folder, dest.name)
    assert offered != dest.name
    assert not (folder / offered).exists()


def test_cancel_leaves_the_models_folder_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    root = _tools(tmp_path)
    source = _source(tmp_path)
    folder = models_dir() / "gguf"
    folder.mkdir(parents=True)
    holder = {}

    def spawn(argv, shell=False):
        assert shell is False
        proc = _Proc(hold=True)
        holder["proc"] = proc
        return proc

    job = start_quantize(source, "Q8_0", "fresh-Q8_0.gguf", root=root, spawn=spawn)
    end = time.time() + 5
    while time.time() < end and "proc" not in holder:
        time.sleep(0.02)
    from waerhouse.lab.jobs import cancel_job

    cancel_job(job["id"])
    saved = _wait(job["id"])
    assert saved["status"] == "cancelled"
    assert holder["proc"].terminated
    assert list(folder.glob("*.gguf")) == []
    assert list(folder.glob("*.partial")) == []
