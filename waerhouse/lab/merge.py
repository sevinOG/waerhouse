"""Merge Hugging Face / safetensors folders with mergekit.

CPU is the default and does not stop llama-server. GPU merge runs only when
torch already sees a GPU, and then only as lab:merge-gpu. The YAML the user
edited is the file mergekit gets. Source folders are not written.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from waerhouse.lab.jobs import LabError, ensure_disk, is_cancelled, new_job, rough_estimates, start_job
from waerhouse.lab.proc import run
from waerhouse.paths import data_dir

PRESETS = ("linear", "slerp", "ties", "dare")


def _quote(value) -> str:
    text = str(value)
    if text == "" or any(ch in text for ch in ":#{}[]&*!|>'\"%@`,\n\r\\"):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _model_block(path: str, params: dict | None, indent: str = "") -> list[str]:
    lines = [f"{indent}- model: {_quote(path)}"]
    if params:
        lines.append(f"{indent}  parameters:")
        for key, value in params.items():
            lines.append(f"{indent}    {key}: {_quote(value)}")
    return lines


def build_yaml(preset: str, models: list[str], *, weights: list[float] | None = None, t: float = 0.5, density: float = 0.5) -> str:
    """mergekit YAML for one preset. SLERP accepts two models only."""
    kind = str(preset or "").strip().lower()
    if kind not in PRESETS:
        raise LabError("Pick linear, SLERP, TIES, or DARE.")
    folders = [str(path) for path in models or []]
    if kind == "slerp" and len(folders) != 2:
        raise LabError("SLERP merges two models. Remove one.")
    if len(folders) < 2:
        raise LabError("Add at least two model folders.")
    try:
        density = float(density)
    except (TypeError, ValueError):
        density = 0.5
    density = min(1.0, max(0.0, density))
    drop = round(1.0 - density, 4)
    lines: list[str] = []
    if kind == "linear":
        values = list(weights or [])
        if len(values) != len(folders):
            share = round(1.0 / len(folders), 4)
            values = [share] * len(folders)
        lines.append("merge_method: linear")
        lines.append("dtype: float16")
        lines.append("models:")
        for path, weight in zip(folders, values):
            lines.extend(_model_block(path, {"weight": weight}))
    elif kind == "slerp":
        lines.append("merge_method: slerp")
        lines.append("dtype: float16")
        lines.append(f"base_model: {_quote(folders[0])}")
        lines.append("parameters:")
        lines.append(f"  t: {_quote(t)}")
        lines.append("models:")
        lines.extend(_model_block(folders[0], None))
        lines.extend(_model_block(folders[1], None))
    else:
        method = "ties" if kind == "ties" else "dare_ties"
        lines.append(f"merge_method: {method}")
        lines.append("dtype: float16")
        lines.append(f"base_model: {_quote(folders[0])}")
        lines.append("parameters:")
        lines.append("  normalize: true")
        lines.append(f"  density: {_quote(density)}")
        lines.append(f"  drop: {_quote(drop)}")
        lines.append("models:")
        lines.extend(_model_block(folders[0], None))
        for path in folders[1:]:
            lines.extend(_model_block(path, {"density": density, "weight": 1.0, "drop": drop}))
    return "\n".join(lines) + "\n"


def _torch_gpu() -> bool:
    """True when torch is already installed and reports a GPU. Called off the UI thread."""
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def start_merge(models: list[str], preset: str, yaml_text: str | None = None, *, gpu: bool = False, t: float = 0.5,
                density: float = 0.5, weights: list[float] | None = None, spawn=None) -> dict:
    """Write the YAML into the job dir and run mergekit. Disk is checked before any child."""
    folders = [Path(path) for path in models or []]
    for folder in folders:
        if not folder.is_dir():
            raise LabError(f"{folder} is not a folder. Pick a Hugging Face or safetensors folder.")
    text = yaml_text if yaml_text is not None else build_yaml(preset, [str(path) for path in folders], weights=weights, t=t, density=density)
    if not str(text or "").strip():
        raise LabError("The merge file is empty.")
    if gpu and not _torch_gpu():
        raise LabError("GPU merge needs a torch install that already sees a GPU. Leave GPU off to merge on the CPU.")
    estimates = rough_estimates("merge")
    ensure_disk(data_dir(), float(estimates["disk_gb"]))
    job = new_job(
        "merge",
        names=[path.name for path in folders],
        estimates=estimates,
        backend="gpu" if gpu else "cpu",
        gpu=bool(gpu),
        params={"preset": str(preset or "linear").lower()},
    )
    out = data_dir() / "lab" / "merges" / job["id"]
    yaml_path = data_dir() / "lab" / "jobs" / job["id"] / "merge.yaml"
    job["paths"] = {"yaml": str(yaml_path), "output": str(out)}

    work = out.with_name(out.name + ".part")

    def fn(live):
        if is_cancelled(live["id"]):
            return
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.write_text(text, encoding="utf-8")
        out.parent.mkdir(parents=True, exist_ok=True)
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, "-m", "mergekit.scripts.run_yaml", str(yaml_path), str(work), "--copy-tokenizer"]
        if gpu:
            argv.append("--cuda")
        try:
            run(argv, spawn=spawn, job_id=live["id"])
            if is_cancelled(live["id"]):
                shutil.rmtree(work, ignore_errors=True)
                return
            if out.exists():
                raise LabError(f"{out.name} already exists. Nothing was overwritten.")
            os.rename(work, out)
        except Exception:
            shutil.rmtree(work, ignore_errors=True)
            raise
        finally:
            if is_cancelled(live["id"]) and work.exists():
                shutil.rmtree(work, ignore_errors=True)

    return start_job(job, fn, scheduler_key="lab:merge-gpu" if gpu else "")
