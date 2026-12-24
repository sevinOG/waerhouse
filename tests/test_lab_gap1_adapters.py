"""LoRA adapters: export a PEFT folder, stack GGUF adapters, and refuse a bad stack."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from waerhouse.lab.adapters import (
    LabError,
    list_trained,
    locate_convert_lora,
    locate_export_lora,
    merge_argv,
    start_adapter,
    start_export,
    start_merge_adapters,
    validate_stack,
)
from waerhouse.lab.jobs import lab_busy, load_job, new_job, rough_estimates, save_job
from waerhouse.localgen.models import models_dir
from waerhouse.main_agent.lab_tools import tool_lab_propose_adapter
from waerhouse.paths import data_dir
from waerhouse.runtime.gguf import discover


def _wait(job_id, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        job = load_job(job_id)
        if job and job.get("status") in {"done", "failed", "cancelled"} and not lab_busy():
            return job
        time.sleep(0.02)
    raise AssertionError(load_job(job_id))


def _disk(monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 200)


def _tools(tmp_path):
    root = tmp_path / "llama"
    root.mkdir()
    (root / "convert_lora_to_gguf.py").write_text("# convert lora\n", encoding="utf-8")
    (root / "convert_hf_to_gguf.py").write_text("# convert\n", encoding="utf-8")
    name = "llama-export-lora.exe" if os.name == "nt" else "llama-export-lora"
    (root / name).write_bytes(b"export")
    quant = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    (root / quant).write_bytes(b"quantize")
    return root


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


def _spawn(calls):
    def spawn(argv, shell=False):
        assert shell is False
        calls.append(list(argv))
        if "--outfile" in argv:
            dest = Path(argv[argv.index("--outfile") + 1])
        elif "-o" in argv:
            dest = Path(argv[argv.index("-o") + 1])
        else:  # llama-quantize SRC DST TYPE
            dest = Path(argv[-2])
            assert Path(argv[-3]).is_file(), "quantize needs the merged file to exist first"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"gguf-out")
        return _Proc()

    return spawn


def _peft(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
    (folder / "adapter_model.safetensors").write_bytes(b"w")
    return folder


def _gguf(path: Path, payload: bytes = b"ad") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _base(name="hero.gguf") -> Path:
    return _gguf(models_dir() / "gguf" / name, b"base")


def test_missing_convert_script_is_a_plain_error(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    with pytest.raises(LabError, match="convert_lora_to_gguf.py"):
        locate_convert_lora(root)
    with pytest.raises(LabError, match="convert_lora_to_gguf.py"):
        start_export(str(tmp_path), str(tmp_path), "out.gguf", root=root)


def test_missing_export_tool_is_a_plain_error(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    adapter = _gguf(data_dir() / "lab" / "adapters" / "only.gguf")
    _base()
    with pytest.raises(LabError, match="llama-export-lora"):
        locate_export_lora(root)
    calls = []
    with pytest.raises(LabError, match="llama-export-lora"):
        start_merge_adapters("hero", [(str(adapter), 1.0)], "merged.gguf", root=root, spawn=_spawn(calls))
    assert calls == []


def test_export_writes_a_gguf_adapter_and_a_recipe(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    folder = _peft(data_dir() / "lab" / "adapters" / "jobpeft")
    base = tmp_path / "hf-base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"w")
    calls = []
    job = start_export(str(folder), str(base), "lora-out.gguf", quant="Q8_0", root=root, spawn=_spawn(calls))
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    assert saved["kind"] == "adapter"
    assert calls[0][1].endswith("convert_lora_to_gguf.py")
    assert "--base" in calls[0] and str(base) in calls[0]
    final = data_dir() / "lab" / "adapters" / "lora-out.gguf"
    assert final.is_file() and final.read_bytes() == b"gguf-out"
    recipe = json.loads((data_dir() / "lab" / "adapters" / "lora-out.lab.json").read_text(encoding="utf-8"))
    assert recipe["base"] == str(base)
    assert calls[0][calls[0].index("--outtype") + 1] == "q8_0"
    assert len(calls) == 1
    assert recipe["quant"] == "q8_0"
    assert recipe["job_id"] == job["id"]
    assert recipe["adapters"][0]["path"] == str(folder)
    assert "prompt" not in recipe and "dataset" not in json.dumps(recipe)


def test_merge_stacks_scales_and_publishes_a_model(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    _base()
    one = _gguf(data_dir() / "lab" / "adapters" / "a.gguf")
    two = _gguf(data_dir() / "lab" / "adapters" / "b.gguf")
    calls = []
    job = start_merge_adapters(
        "hero",
        [(str(one), 1.0), (str(two), 0.5)],
        "hero-stacked.gguf",
        quant="Q5_K_M",
        root=root,
        spawn=_spawn(calls),
    )
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    argv = calls[0]
    assert len(calls) == 2
    quant_call = calls[1]
    assert Path(quant_call[0]).name.startswith("llama-quantize")
    assert quant_call[-1] == "Q5_K_M" and quant_call[-3].endswith("merged.gguf")
    assert "--allow-requantize" in quant_call
    assert argv[argv.index("-o") + 1].endswith("merged.gguf")
    assert argv[0].lower().endswith("llama-export-lora.exe" if os.name == "nt" else "llama-export-lora")
    assert argv[argv.index("-m") + 1].endswith("hero.gguf")
    assert argv.count("--lora-scaled") == 2
    assert "0.5" in argv
    final = models_dir() / "gguf" / "hero-stacked.gguf"
    assert final.is_file() and final.read_bytes() == b"gguf-out"
    found = discover({}, scan_dirs=[final.parent], include_ollama=False)
    assert any(entry.alias == "hero-stacked" for entry in found)
    recipe = json.loads((final.parent / "hero-stacked.lab.json").read_text(encoding="utf-8"))
    assert [row["scale"] for row in recipe["adapters"]] == [1.0, 0.5]
    assert recipe["quant"] == "Q5_K_M" and recipe["requested_quant"] == "Q5_K_M"
    assert "SECRET" not in json.dumps(recipe)
    assert sorted(item.name for item in final.parent.glob("*") if "hero-stacked" in item.name) == [
        "hero-stacked.gguf", "hero-stacked.lab.json",
    ]
    assert list((data_dir() / "lab" / "adapter-work" / job["id"]).glob("*")) == []


def test_bad_scale_duplicate_and_traversal_start_nothing(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    _base()
    one = _gguf(data_dir() / "lab" / "adapters" / "a.gguf")
    calls = []
    spawn = _spawn(calls)
    with pytest.raises(LabError, match="scale"):
        start_merge_adapters("hero", [(str(one), 0)], "out.gguf", root=root, spawn=spawn)
    with pytest.raises(LabError, match="scale"):
        start_merge_adapters("hero", [(str(one), 2.1)], "out.gguf", root=root, spawn=spawn)
    with pytest.raises(LabError, match="twice"):
        start_merge_adapters("hero", [(str(one), 1), (str(one), 0.5)], "out.gguf", root=root, spawn=spawn)
    escaped = data_dir() / "lab" / ".." / "outside.gguf"
    with pytest.raises(LabError, match="outside"):
        start_merge_adapters("hero", [(str(escaped), 1)], "out.gguf", root=root, spawn=spawn)
    with pytest.raises(LabError, match="8"):
        validate_stack([(str(one), 1)] * 9)
    ok = validate_stack([(str(one), 2.0)])
    assert ok[0][1] == 2.0
    assert calls == []
    assert not (models_dir() / "gguf" / "out.gguf").exists()


def test_existing_output_is_not_overwritten(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    _base()
    one = _gguf(data_dir() / "lab" / "adapters" / "a.gguf")
    dest = _gguf(models_dir() / "gguf" / "hero-stacked.gguf", b"keep")
    calls = []
    with pytest.raises(LabError, match="already"):
        start_merge_adapters("hero", [(str(one), 1)], dest.name, root=root, spawn=_spawn(calls))
    assert calls == []
    assert dest.read_bytes() == b"keep"


def test_cancel_leaves_the_output_unwritten(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    _base()
    one = _gguf(data_dir() / "lab" / "adapters" / "a.gguf")
    holder = {}

    def spawn(argv, shell=False):
        assert shell is False
        proc = _Proc(hold=True)
        holder["proc"] = proc
        return proc

    job = start_merge_adapters("hero", [(str(one), 1)], "fresh.gguf", root=root, spawn=spawn)
    end = time.time() + 5
    while time.time() < end and "proc" not in holder:
        time.sleep(0.02)
    from waerhouse.lab.jobs import cancel_job

    cancel_job(job["id"])
    saved = _wait(job["id"])
    assert saved["status"] == "cancelled"
    assert holder["proc"].terminated
    folder = models_dir() / "gguf"
    assert not (folder / "fresh.gguf").exists()
    assert list(folder.glob("*.partial")) == []


def test_vulkan_adapters_are_listed_as_gguf_files():
    folder = data_dir() / "lab" / "adapters" / "abcd12"
    gguf = _gguf(folder / "lora.gguf", b"v")
    peft = _peft(data_dir() / "lab" / "adapters" / "peftjob")
    save_job(new_job("train", status="done", paths={"adapter": str(folder)}))
    save_job(new_job("train", status="done", paths={"adapter": str(peft)}))
    save_job(new_job("train", status="failed", paths={"adapter": str(peft)}))
    rows = list_trained()
    kinds = {row["path"]: row["kind"] for row in rows}
    assert kinds[str(gguf)] == "gguf"
    assert kinds[str(peft)] == "peft"
    assert str(folder) not in kinds


def test_adapter_estimate_and_busy_slot(monkeypatch):
    note = rough_estimates("adapter")
    assert note["disk_gb"] >= 1 and "estimate" in note["note"].lower()
    argv = merge_argv("llama-export-lora", "base.gguf", [("a.gguf", 1), ("b.gguf", 0.25)], "out.gguf")
    assert argv.count("--lora-scaled") == 2
    assert "0.25" in argv


def test_hero_propose_adapter_needs_a_confirm():
    queued = []
    args = {
        "action": "merge",
        "base": r"C:\models\hero",
        "dest_name": "stacked.gguf",
        "adapters": [{"path": r"C:\lab\a.gguf", "scale": 1}, {"path": r"C:\lab\b.gguf", "scale": 0.5}],
        "prompt": "SECRET_PROMPT_LINE",
        "dataset_text": "SECRET_DATASET_LINE",
    }
    ctx = {
        "main_room": True, "run_hop": 0, "run_origin": "owner", "run_source": "desktop",
        "owner_text": "merge the adapter", "audit": lambda *a, **k: None,
        "enqueue": lambda card: queued.append(card) or {"id": "abc123", "status": "queued"},
    }
    skipped = tool_lab_propose_adapter(ctx, args)
    assert skipped.declined and queued == []
    denied = tool_lab_propose_adapter(dict(ctx, confirm=lambda card: False), args)
    assert denied.declined and queued == []
    result = tool_lab_propose_adapter(dict(ctx, confirm=lambda card: True), args)
    assert result.status == "ok"
    assert queued[0]["kind"] == "adapter" and queued[0]["confirmed"] is True
    blob = json.dumps(queued[0])
    assert "SECRET_PROMPT_LINE" not in blob and "SECRET_DATASET_LINE" not in blob
    bad = tool_lab_propose_adapter(dict(ctx, confirm=lambda card: True), {"action": "nope"})
    assert bad.declined and len(queued) == 1


def test_confirm_warns_when_free_disk_is_under_the_estimate(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from waerhouse.ui.lab_page import _confirm_job

    seen = {}

    def question(*args, **kwargs):
        seen["text"] = args[2]
        return QMessageBox.StandardButton.No

    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", question)
    monkeypatch.setattr("shutil.disk_usage", lambda path: type("Usage", (), {"free": 1024})())
    assert _confirm_job("adapter", ["lora.gguf"], {"disk_gb": 8, "note": "This is an estimate."}, Path("C:/missing/out")) is False
    assert "Not enough free disk" in seen["text"]
    assert "#b00020" in seen["text"]
    assert "SECRET" not in seen["text"]


def test_adapter_buttons_start_only_after_yes(qtbot, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from tests.test_lab_page import _settle, _window

    started = []
    answers = {"value": QMessageBox.StandardButton.No}

    def question(*args, **kwargs):
        return answers["value"]

    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", question)
    monkeypatch.setattr(
        "waerhouse.lab.adapters.start_export",
        lambda *args, **kwargs: started.append("export") or {"id": "abc123", "kind": "adapter"},
    )
    monkeypatch.setattr(
        "waerhouse.lab.adapters.start_merge_adapters",
        lambda *args, **kwargs: started.append("merge") or {"id": "def456", "kind": "adapter"},
    )
    window = _window(qtbot)
    page = window.lab_page
    page.adapter_pick.setCurrentText(r"C:\lab\adapters\peft")
    page.adapter_base.setText(r"C:\hf\base")
    page.adapter_name.setText("out.gguf")
    page.adapter_export.click()
    page.adapter_merge.click()
    _settle(window)
    assert started == []
    assert "not confirmed" in page.hint.text().lower()
    answers["value"] = QMessageBox.StandardButton.Yes
    page.adapter_export.click()
    _settle(window)
    assert started == ["export"]
    monkeypatch.setattr("waerhouse.lab.jobs.lab_busy", lambda: True)
    page._apply_reasons()
    assert page.adapter_export.isEnabled() is False
    assert page.adapter_merge.isEnabled() is False


def test_lab_strings_do_not_name_an_uncensor_feature():
    repo = Path(__file__).resolve().parents[1]
    roots = [
        repo / "waerhouse" / "lab",
        repo / "waerhouse" / "ui" / "lab_page.py",
        repo / "waerhouse" / "main_agent" / "lab_tools.py",
    ]
    banned = ("abliterate", "decensor", "uncensor")
    for root in roots:
        files = [root] if root.is_file() else list(root.rglob("*.py"))
        for path in files:
            text = path.read_text(encoding="utf-8").lower()
            for word in banned:
                assert word not in text, f"{word} in {path}"


def _lora_header(path: Path, key: str = "general.type", value: str = "adapter") -> Path:
    import struct

    def string(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + string(key) + struct.pack("<I", 8) + string(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def test_merge_without_a_quant_runs_one_tool_and_records_as_base(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    _base()
    one = _gguf(data_dir() / "lab" / "adapters" / "a.gguf")
    calls = []
    job = start_merge_adapters("hero", [(str(one), 1.0)], "plain.gguf", quant="F16", root=root, spawn=_spawn(calls))
    assert _wait(job["id"])["status"] == "done"
    assert len(calls) == 1
    assert calls[0][calls[0].index("-o") + 1].endswith("plain.gguf")
    recipe = json.loads((models_dir() / "gguf" / "plain.lab.json").read_text(encoding="utf-8"))
    assert recipe["quant"] == "as-base" and recipe["requested_quant"] == "F16"


def test_a_failed_quantize_publishes_nothing(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    _base()
    one = _gguf(data_dir() / "lab" / "adapters" / "a.gguf")
    calls = []

    def spawn(argv, shell=False):
        calls.append(list(argv))
        if "-o" in argv:
            dest = Path(argv[argv.index("-o") + 1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"merged")
            return _Proc()
        proc = _Proc()
        proc.returncode = 1
        return proc

    job = start_merge_adapters("hero", [(str(one), 1.0)], "bad.gguf", quant="Q4_K_M", root=root, spawn=spawn)
    assert _wait(job["id"])["status"] == "failed"
    assert len(calls) == 2
    folder = models_dir() / "gguf"
    assert not (folder / "bad.gguf").exists() and not (folder / "bad.lab.json").exists()
    assert list((data_dir() / "lab" / "adapter-work" / job["id"]).glob("*")) == []


def test_a_quant_needs_llama_quantize_and_k_quants_do_not_apply_to_an_adapter(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    (root / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize")).unlink()
    _base()
    one = _gguf(data_dir() / "lab" / "adapters" / "a.gguf")
    calls = []
    with pytest.raises(LabError, match="llama-quantize"):
        start_merge_adapters("hero", [(str(one), 1.0)], "q.gguf", quant="Q4_K_M", root=root, spawn=_spawn(calls))
    with pytest.raises(LabError, match="Pick none"):
        start_merge_adapters("hero", [(str(one), 1.0)], "q.gguf", quant="Q2_K", root=root, spawn=_spawn(calls))
    folder = _peft(data_dir() / "lab" / "adapters" / "p")
    with pytest.raises(LabError, match="K-quants"):
        start_export(str(folder), str(tmp_path), "x.gguf", quant="Q4_K_M", root=root, spawn=_spawn(calls))
    assert calls == []


def test_stack_inputs_must_be_adapters(tmp_path, monkeypatch):
    _disk(monkeypatch)
    root = _tools(tmp_path)
    _base()
    calls = []
    full_model = _gguf(models_dir() / "gguf" / "fullmodel.gguf", b"not an adapter")
    with pytest.raises(LabError, match="LoRA"):
        start_merge_adapters("hero", [(str(full_model), 1.0)], "o.gguf", root=root, spawn=_spawn(calls))
    assert calls == []
    other_type = _lora_header(models_dir() / "gguf" / "notlora.gguf", "general.type", "model")
    with pytest.raises(LabError, match="LoRA"):
        validate_stack([(str(other_type), 1.0)])
    marked = _lora_header(models_dir() / "gguf" / "marked.gguf")
    assert validate_stack([(str(marked), 1.0)])[0][0] == str(marked.resolve())
    by_type = _lora_header(models_dir() / "gguf" / "bytype.gguf", "adapter.type", "lora")
    assert validate_stack([(str(by_type), 0.5)])
    inside = _gguf(data_dir() / "lab" / "adapters" / "plain.gguf")
    assert validate_stack([(str(inside), 1.0)])
