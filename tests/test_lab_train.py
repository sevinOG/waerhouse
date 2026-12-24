"""Fine-tune: bad data starts nothing. Vulkan and WSL stay on the fake child."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from waerhouse.lab.jobs import cancel_job, lab_busy, load_job
from waerhouse.lab.train import (
    LabError,
    clear_help_cache,
    probe_finetune,
    start_train,
    resume_train,
)
from waerhouse.localgen.models import models_dir
from waerhouse.runtime.ollama_transfer import record_copy_mapping


def _wait(job_id, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        job = load_job(job_id)
        if job and job.get("status") in {"done", "failed", "cancelled"} and not lab_busy():
            return job
        time.sleep(0.02)
    raise AssertionError(load_job(job_id))


def _dataset(path: Path, text: str | None = None) -> Path:
    path.write_text(text if text is not None else (
        '{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}\n'
    ), encoding="utf-8")
    return path


class _Proc:
    def __init__(self, lines="", hold=False):
        self.stdout = lines
        self.stderr = ""
        self.hold = hold
        self.terminated = False
        self.returncode = None
        self._done = threading.Event()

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


def _disk(monkeypatch, free=200):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: free)


def _exe(tmp_path) -> Path:
    path = tmp_path / "llama-finetune-lora.exe"
    path.write_bytes(b"exe")
    return path


def test_bad_jsonl_starts_no_child(tmp_path, monkeypatch):
    _disk(monkeypatch)
    calls = []
    data = _dataset(tmp_path / "bad.jsonl", "not json\n")
    with pytest.raises(LabError, match="JSON"):
        start_train(str(tmp_path), str(data), spawn=lambda *a, **k: calls.append(1), preflight_result={"ok": True, "distro": "Ubuntu"})
    assert calls == []


def test_help_probe_is_not_cached_on_failure(tmp_path):
    clear_help_cache()
    exe = _exe(tmp_path)
    calls = []

    def run(argv):
        calls.append(list(argv))
        if len(calls) == 1:
            return type("P", (), {"stdout": "", "stderr": ""})()
        return type("P", (), {"stdout": "--assistant-loss-only\n", "stderr": ""})()

    first = probe_finetune(str(exe), run=run)
    assert first["ok"] is False
    second = probe_finetune(str(exe), run=run)
    assert second["ok"] is True and second["assistant_loss_only"] is True
    probe_finetune(str(exe), run=run)
    assert len(calls) == 2
    clear_help_cache()


def test_failed_wsl_selects_vulkan_or_a_plain_reason(tmp_path, monkeypatch):
    _disk(monkeypatch)
    data = _dataset(tmp_path / "set.jsonl")
    base = tmp_path / "hf"
    base.mkdir()
    monkeypatch.setattr("waerhouse.lab.train.find_finetune", lambda settings=None, root=None: "")
    calls = []
    with pytest.raises(LabError, match="cannot start|not found|not offered"):
        start_train(
            str(base), str(data), preference="auto",
            preflight_result={"ok": False, "reason": "Nope is not a WSL distro on this PC.", "distro": ""},
            spawn=lambda *a, **k: calls.append(1),
        )
    assert calls == []
    exe = _exe(tmp_path)
    gguf = models_dir() / "gguf"
    gguf.mkdir(parents=True)
    model = gguf / "hero.gguf"
    model.write_bytes(b"gguf")
    monkeypatch.setattr("waerhouse.lab.train.find_finetune", lambda settings=None, root=None: str(exe))
    seen = []

    def spawn(argv, shell=False):
        assert shell is False
        seen.append(list(argv))
        return _Proc("step=1 loss=0.2\n")

    job = start_train(
        "hero", str(data), preference="auto",
        preflight_result={"ok": False, "reason": "ROCm does not see a GPU.", "distro": ""},
        spawn=spawn, help_run=lambda argv: type("P", (), {"stdout": "", "stderr": ""})(),
        settings={"lab_finetune_exe": str(exe)},
    )
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    assert saved["backend"] == "vulkan"
    assert "-fa" in seen[0] and seen[0][seen[0].index("-fa") + 1] == "off"
    assert str(data) in seen[0]


def test_wsl_argv_uses_wslpath_and_cancel_does_not_shutdown(tmp_path, monkeypatch):
    _disk(monkeypatch)
    data = _dataset(tmp_path / "set.jsonl")
    base = tmp_path / "hf-base"
    base.mkdir()
    monkeypatch.setattr("waerhouse.lab.train.find_finetune", lambda settings=None, root=None: "")
    translated = []

    def translate(path, distro):
        translated.append((str(path), distro))
        return "/mnt/" + Path(path).name

    holder = {}

    def spawn(argv, shell=False):
        assert shell is False
        assert argv[0] == "wsl.exe"
        assert "bash" not in argv
        assert "--shutdown" not in argv
        assert "-c" not in argv
        holder["argv"] = list(argv)
        proc = _Proc(hold=True)
        holder["proc"] = proc
        return proc

    job = start_train(
        str(base), str(data), preference="wsl",
        preflight_result={"ok": True, "reason": "", "distro": "Ubuntu"},
        spawn=spawn, translate=translate,
        settings={"lab_wsl_distro": "Ubuntu"},
    )
    end = time.time() + 5
    while time.time() < end and "proc" not in holder:
        time.sleep(0.02)
    assert translated and all(item[1] == "Ubuntu" for item in translated)
    assert any(item.startswith("/mnt/") for item in holder["argv"])
    cancel_job(job["id"])
    saved = _wait(job["id"])
    assert saved["status"] == "cancelled"
    assert holder["proc"].terminated
    assert "--shutdown" not in holder["argv"]


def test_loss_checkpoint_and_resume(tmp_path, monkeypatch):
    _disk(monkeypatch)
    exe = _exe(tmp_path)
    data = _dataset(tmp_path / "set.jsonl")
    gguf = models_dir() / "gguf"
    gguf.mkdir(parents=True)
    (gguf / "hero.gguf").write_bytes(b"gguf")
    ckpt = tmp_path / "last-ckpt"
    ckpt.mkdir()
    monkeypatch.setattr("waerhouse.lab.train.find_finetune", lambda settings=None, root=None: str(exe))
    holder = {}

    def spawn(argv, shell=False):
        assert shell is False
        holder["argv"] = list(argv)
        return _Proc(f"step=1 loss=0.42 checkpoint={ckpt}\n", hold=True)

    job = start_train(
        "hero", str(data), preference="vulkan", spawn=spawn,
        preflight_result={"ok": False, "reason": "no wsl", "distro": ""},
        help_run=lambda argv: type("P", (), {"stdout": "assistant-loss-only\n", "stderr": ""})(),
        settings={"lab_finetune_exe": str(exe)},
    )
    end = time.time() + 5
    while time.time() < end:
        current = load_job(job["id"]) or {}
        if current.get("loss") == 0.42 and current.get("checkpoint"):
            break
        time.sleep(0.02)
    assert ckpt.is_dir()
    cancel_job(job["id"])
    saved = _wait(job["id"])
    assert saved["status"] == "cancelled"
    assert Path(saved["checkpoint"]).exists()
    resumed = []

    def again(argv, shell=False):
        assert shell is False
        resumed.append(list(argv))
        return _Proc("loss=0.1\n")

    follow = resume_train(job["id"], spawn=again, help_run=lambda argv: type("P", (), {"stdout": "", "stderr": ""})())
    done = _wait(follow["id"])
    assert done["status"] == "done"
    assert "--resume" in resumed[0]
    assert str(ckpt) in resumed[0]


def test_ollama_tag_becomes_the_copied_alias(tmp_path, monkeypatch):
    _disk(monkeypatch)
    exe = _exe(tmp_path)
    data = _dataset(tmp_path / "set.jsonl")
    gguf = models_dir() / "gguf"
    gguf.mkdir(parents=True)
    copied = gguf / "ollama-qwen-latest.gguf"
    copied.write_bytes(b"gguf")
    record_copy_mapping("library/qwen:latest", "ollama-qwen-latest", str(copied))
    monkeypatch.setattr("waerhouse.lab.train.find_finetune", lambda settings=None, root=None: str(exe))
    seen = []

    def spawn(argv, shell=False):
        seen.append(list(argv))
        return _Proc("loss=1\n")

    job = start_train(
        "library/qwen:latest", str(data), preference="vulkan", spawn=spawn,
        preflight_result={"ok": False, "reason": "no", "distro": ""},
        help_run=lambda argv: type("P", (), {"stdout": "", "stderr": ""})(),
        settings={"lab_finetune_exe": str(exe)},
    )
    saved = _wait(job["id"])
    assert saved["status"] == "done", saved.get("error")
    blob = " ".join(seen[0])
    assert "library/qwen:latest" not in blob
    assert str(copied) in seen[0]
    assert "ollama-qwen-latest" in saved["names"]
