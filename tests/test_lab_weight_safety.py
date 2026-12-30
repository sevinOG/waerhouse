"""Weight-safety regression tests for Waerhouse Lab."""

from __future__ import annotations

import errno
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from waerhouse.lab import wsl_peft
from waerhouse.lab.adapters import _is_peft, list_trained
from waerhouse.lab.jobs import LabError, lab_busy, load_job, new_job, save_job
from waerhouse.lab.merge import start_merge
from waerhouse.lab.quantize import _publish, start_quantize
from waerhouse.localgen.models import models_dir
from waerhouse.main_agent.lab_tools import _start_real, tool_lab_propose_merge
from waerhouse.paths import data_dir


def _wait(job_id: str, timeout: float = 8.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        job = load_job(job_id)
        if job and job.get("status") in {"done", "failed", "cancelled"} and not lab_busy():
            return job
        time.sleep(0.02)
    raise AssertionError(load_job(job_id))


class _FakeTokenizer:
    def __init__(self, *, chat_template: str | None = None):
        self.eos_token = "</s>"
        self.pad_token = None
        self.chat_template = chat_template

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def __call__(self, text: str, *, truncation=True, max_length=32, padding=None, add_special_tokens=True):
        ids = [ord(ch) for ch in text][:max_length]
        mask = [1] * len(ids)
        if padding == "max_length" and len(ids) < max_length:
            pad_n = max_length - len(ids)
            ids = ids + [0] * pad_n
            mask = mask + [0] * pad_n
        return {"input_ids": ids, "attention_mask": mask}


def test_wsl_peft_masks_padding_and_prompt_tokens():
    tok = _FakeTokenizer(chat_template="fake")
    row = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ]
    }
    full, prefix = wsl_peft._format_example(tok, row)
    assert full == "<user>hi</user><assistant>yo</assistant>"
    assert prefix == "<user>hi</user><assistant>"

    encoded = wsl_peft._encode_example(tok, full, prefix, max_length=64)
    labels = encoded["labels"]
    mask = encoded["attention_mask"]
    # Every padding position must be -100
    assert all(lbl == -100 for lbl, m in zip(labels, mask) if m == 0)
    # Prompt prefix must be -100
    assert all(lbl == -100 for lbl in labels[: len(prefix)])
    # Assistant completion tokens remain unmasked
    unmasked = [lbl for lbl in labels[len(prefix) : len(full)] if lbl != -100]
    assert unmasked == [ord(ch) for ch in "yo</assistant>"]


def test_wsl_peft_fallback_without_chat_template_appends_eos():
    tok = _FakeTokenizer(chat_template=None)
    row = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ]
    }
    full, prefix = wsl_peft._format_example(tok, row)
    assert full.endswith("</s>")
    assert prefix == "user: hi\nassistant:"


def test_wsl_peft_strip_script_dir_removes_lab_dir(monkeypatch):
    lab_dir = str(Path(wsl_peft.__file__).resolve().parent)
    fake_path = [lab_dir, "/usr/lib/python3/dist-packages"]
    monkeypatch.setattr(sys, "path", fake_path)
    wsl_peft._strip_script_dir()
    assert lab_dir not in sys.path
    assert "/usr/lib/python3/dist-packages" in sys.path


def test_wsl_peft_paths_overlap_guard(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    assert wsl_peft._paths_overlap(base, base)
    assert wsl_peft._paths_overlap(base, base / "sub")
    assert wsl_peft._paths_overlap(base / "sub", base)
    assert not wsl_peft._paths_overlap(base, tmp_path / "other")


def test_wsl_peft_resolve_targets_matches_architecture():
    class _Model:
        def __init__(self, names):
            self._names = names

        def named_modules(self):
            return [(n, object()) for n in self._names]

    gpt2 = _Model(["transformer.h.0.attn.c_attn", "transformer.h.0.mlp.c_fc"])
    assert wsl_peft._resolve_targets(gpt2, ["attention", "ffn"]) == ["c_attn", "c_fc"]
    llama = _Model(["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.up_proj"])
    assert wsl_peft._resolve_targets(llama, ["attention", "ffn"]) == ["q_proj", "up_proj"]
    with pytest.raises(ValueError, match="No matching LoRA target"):
        wsl_peft._resolve_targets(_Model(["linear_foo"]), ["attention"])


def test_wsl_peft_atomic_merge_preserves_tokenizer_files(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "tokenizer.json").write_text('{"exact": true}', encoding="utf-8")
    (base / "tokenizer_config.json").write_text('{"pad_token": null}', encoding="utf-8")

    class _FakeMerged:
        def save_pretrained(self, path, safe_serialization=True):
            assert safe_serialization is True
            (Path(path) / "model.safetensors").write_bytes(b"weights")

    class _BoomTok:
        def save_pretrained(self, path):
            raise AssertionError("should have copied base tokenizer files verbatim")

    dest = tmp_path / "merged"
    wsl_peft._save_merged_atomic(_FakeMerged(), base, dest, _BoomTok(), vocab_resized=False)
    assert (dest / "model.safetensors").read_bytes() == b"weights"
    assert (dest / "tokenizer.json").read_text(encoding="utf-8") == '{"exact": true}'
    assert (dest / "tokenizer_config.json").read_text(encoding="utf-8") == '{"pad_token": null}'
    assert not dest.with_name(dest.name + ".part").exists()
    # Refuses overwriting non-empty dest
    with pytest.raises(RuntimeError, match="already exists"):
        wsl_peft._save_merged_atomic(_FakeMerged(), base, dest, _BoomTok(), vocab_resized=False)


def test_adapters_is_peft_requires_config_and_weights_and_skips_failed_jobs(tmp_path):
    root = data_dir() / "lab" / "adapters"
    only_cfg = root / "half1"
    only_cfg.mkdir(parents=True)
    (only_cfg / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert not _is_peft(only_cfg)

    only_weights = root / "half2"
    only_weights.mkdir(parents=True)
    (only_weights / "adapter_model.safetensors").write_bytes(b"w")
    assert not _is_peft(only_weights)

    failed_job = new_job("train", status="failed")
    save_job(failed_job)
    failed_dir = root / failed_job["id"]
    failed_dir.mkdir(parents=True)
    (failed_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (failed_dir / "adapter_model.safetensors").write_bytes(b"w")
    assert _is_peft(failed_dir)

    good_dir = root / "good0001"
    good_dir.mkdir(parents=True)
    (good_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (good_dir / "adapter_model.safetensors").write_bytes(b"w")

    listed = [row["label"] for row in list_trained()]
    assert "good0001" in listed
    assert "half1" not in listed
    assert "half2" not in listed
    assert failed_job["id"] not in listed


def test_merge_stages_atomically_and_cleans_up_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()

    class _Fail:
        stdout = ""
        stderr = "boom"
        returncode = 1
        def poll(self): return 1
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): return 1

    def fail_spawn(argv, shell=False):
        stage_dir = Path(argv[4])
        assert stage_dir.name.endswith(".part")
        (stage_dir / "partial.safetensors").write_bytes(b"half")
        return _Fail()

    job = start_merge([str(a), str(b)], "linear", spawn=fail_spawn)
    saved = _wait(job["id"])
    assert saved["status"] == "failed"
    out = Path(saved["paths"]["output"])
    assert not out.exists()
    assert not out.with_name(out.name + ".part").exists()


def test_quantize_publish_cross_device_fallback_and_work_cleanup(tmp_path, monkeypatch):
    staged = tmp_path / "staged.gguf"
    staged.write_bytes(b"gguf-bytes")
    final = tmp_path / "models" / "out.gguf"

    real_rename = os.rename
    calls = {"n": 0}

    def exdev_first(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", exdev_first)
    _publish(staged, final)
    assert final.is_file() and final.read_bytes() == b"gguf-bytes"
    assert not staged.exists()
    assert not final.with_name(final.name + ".partial").exists()


def test_quantize_cleans_up_f16_temp_on_success(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)
    root = tmp_path / "llama"
    root.mkdir()
    (root / "convert_hf_to_gguf.py").write_text("# convert\n", encoding="utf-8")
    qname = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    (root / qname).write_bytes(b"q")
    src = tmp_path / "hf"
    src.mkdir()

    class _Ok:
        stdout = ""
        stderr = ""
        returncode = 0
        def poll(self): return 0
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): return 0

    def spawn(argv, shell=False):
        if "--outfile" in argv:
            p = Path(argv[argv.index("--outfile") + 1])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"huge-f16")
        else:
            Path(argv[2]).write_bytes(b"quantized")
        return _Ok()

    job = start_quantize(src, "Q4_K_M", "clean-Q4_K_M.gguf", root=root, spawn=spawn)
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    assert (models_dir() / "gguf" / "clean-Q4_K_M.gguf").read_bytes() == b"quantized"
    work = Path(saved["paths"]["work"])
    assert not (work / "model-f16.gguf").exists()


def test_lab_propose_merge_without_yaml_builds_preset(tmp_path, monkeypatch):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    captured = {}

    def fake_start_merge(models, preset, yaml_text=None, *, gpu=False):
        captured["models"] = models
        captured["preset"] = preset
        captured["yaml_text"] = yaml_text
        captured["gpu"] = gpu
        return {"id": "abc12345"}

    monkeypatch.setattr("waerhouse.lab.merge.start_merge", fake_start_merge)
    card = {
        "confirmed": True,
        "kind": "merge",
        "paths": {"models": [str(a), str(b)]},
        "preset": "slerp",
        "gpu": False,
        "yaml": "",
    }
    res = _start_real(card)
    assert res["id"] == "abc12345"
    assert captured["yaml_text"] is None
