"""Use a trained LoRA: export PEFT to GGUF, or merge GGUF adapters into a base.

Vulkan-trained adapters are already GGUF and are listed as files. This module
does not start llama-server. Export and merge are CPU jobs.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from waerhouse.lab.jobs import (
    LabError,
    ensure_disk,
    is_cancelled,
    new_job,
    rough_estimates,
    start_job,
    update_job,
)
from waerhouse.lab.proc import run
from waerhouse.lab.quantize import QUANTS, _cleanup, _publish, _refuse_existing, locate_quant_tool, quantize_argv

_MAX = 8
_PEFT_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def allowed_roots() -> list[Path]:
    """Lab adapters and the models GGUF folder. A path outside these is refused."""
    from waerhouse.localgen.models import models_dir
    from waerhouse.paths import data_dir

    return [data_dir() / "lab", models_dir() / "gguf"]


def resolve_inside(path: str) -> Path:
    """The real path, or LabError when it leaves the allowed roots."""
    text = str(path or "").strip()
    if not text or "\x00" in text or any(ord(ch) < 32 for ch in text):
        raise LabError("Pick an adapter file.")
    try:
        resolved = Path(text).resolve()
    except OSError as exc:
        raise LabError("That adapter could not be read.") from exc
    for root in allowed_roots():
        try:
            base = root.resolve()
        except OSError:
            continue
        if resolved == base or base in resolved.parents:
            return resolved
    raise LabError("That adapter is outside the Lab and models folders.")


def _gguf_name(name: str) -> str:
    text = str(name or "").strip()
    if not text.lower().endswith(".gguf") or "/" in text or "\\" in text or ".." in text:
        raise LabError("The output name has to be a .gguf file name.")
    return text


def _quant(value: str) -> str:
    """"" for none or F16 (no quantize step), else one of QUANTS."""
    text = str(value or "").strip()
    if text.lower() in {"", "none", "f16"}:
        return ""
    if text not in QUANTS:
        raise LabError("Pick none, F16, Q4_K_M, Q5_K_M, Q6_K, or Q8_0.")
    return text


def _export_outtype(value: str) -> str:
    """convert_lora_to_gguf --outtype. llama-quantize cannot quantize an adapter file, so K-quants are refused."""
    text = str(value or "").strip().lower()
    if text in {"", "none"}:
        return "f32"
    if text in {"f16", "q8_0"}:
        return text
    raise LabError("An adapter export can be none, F16, or Q8_0. K-quants apply to a merged model.")


def _lora_gguf(path: Path) -> bool:
    """True when the GGUF metadata marks it as a LoRA adapter. A bad or unreadable file is False."""
    from waerhouse.runtime.gguf import read_header

    header = read_header(path)
    return str(header.get("general.type") or "").lower() == "adapter" or str(header.get("adapter.type") or "").lower() == "lora"


def _in_adapters_folder(path: Path) -> bool:
    from waerhouse.paths import data_dir

    try:
        root = (data_dir() / "lab" / "adapters").resolve()
    except OSError:
        return False
    return path == root or root in path.parents


def _scale_text(scale: float) -> str:
    text = f"{float(scale):.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _is_peft(folder: Path) -> bool:
    has_config = (folder / "adapter_config.json").is_file()
    has_weights = (folder / "adapter_model.safetensors").is_file() or (folder / "adapter_model.bin").is_file()
    return has_config and has_weights


def locate_convert_lora(root: str | Path | None = None, server_exe: str = "") -> Path:
    """convert_lora_to_gguf.py next to convert_hf_to_gguf.py. A missing script is a plain error."""
    from waerhouse.lab.quantize import llama_root

    folder = Path(root) if root else llama_root(server_exe)
    for candidate in (folder, folder.parent, folder.parent.parent):
        script = candidate / "convert_lora_to_gguf.py"
        if script.is_file():
            return script
    raise LabError(
        f"convert_lora_to_gguf.py was not found in {folder}. Add it next to convert_hf_to_gguf.py."
    )


def locate_export_lora(root: str | Path | None = None, server_exe: str = "") -> Path:
    """llama-export-lora next to the llama.cpp build. A missing tool is a plain error."""
    from waerhouse.lab.quantize import _exe, llama_root

    folder = Path(root) if root else llama_root(server_exe)
    name = _exe("llama-export-lora")
    for candidate in (folder, folder.parent, folder.parent.parent):
        tool = candidate / name
        if tool.is_file():
            return tool
    raise LabError(f"{name} was not found in {folder}. Add it next to the llama.cpp build.")


def _add_row(rows: list[dict], seen: set[str], path: Path, kind: str, job_id: str) -> None:
    try:
        key = os.path.normcase(str(path.resolve()))
    except OSError:
        return
    if key in seen:
        return
    seen.add(key)
    rows.append({"path": str(path), "kind": kind, "job_id": job_id, "label": path.name})


def list_trained() -> list[dict]:
    """Finished train jobs. A Vulkan GGUF is listed as the file. A PEFT folder is listed as a folder."""
    from waerhouse.lab.jobs import list_jobs
    from waerhouse.paths import data_dir

    rows: list[dict] = []
    seen: set[str] = set()
    incomplete_jobs: set[str] = set()
    for job in list_jobs():
        if str(job.get("kind") or "") != "train":
            continue
        if str(job.get("status") or "") != "done":
            if job.get("id"):
                incomplete_jobs.add(str(job["id"]))
            continue
        raw = str((job.get("paths") or {}).get("adapter") or "")
        if not raw:
            continue
        folder = Path(raw)
        job_id = str(job.get("id") or "")
        if folder.is_file() and folder.suffix.lower() == ".gguf":
            _add_row(rows, seen, folder, "gguf", job_id)
            continue
        if not folder.is_dir():
            continue
        ggufs = [item for item in sorted(folder.glob("*.gguf")) if item.is_file()]
        if ggufs:
            for item in ggufs:
                _add_row(rows, seen, item, "gguf", job_id)
            continue
        if _is_peft(folder):
            _add_row(rows, seen, folder, "peft", job_id)
    root = data_dir() / "lab" / "adapters"
    if root.is_dir():
        for item in sorted(root.glob("*.gguf")):
            if item.is_file():
                _add_row(rows, seen, item, "gguf", "")
        try:
            children = [child for child in root.iterdir() if child.is_dir()]
        except OSError:
            children = []
        for child in sorted(children, key=lambda item: item.name):
            if child.name in incomplete_jobs:
                continue
            found = [item for item in sorted(child.glob("*.gguf")) if item.is_file()]
            if found:
                for item in found:
                    _add_row(rows, seen, item, "gguf", child.name)
            elif _is_peft(child):
                _add_row(rows, seen, child, "peft", child.name)
    return rows


def _parse_pair(item) -> tuple[str, object]:
    if isinstance(item, dict):
        return str(item.get("path") or ""), item.get("scale")
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return str(item[0] or ""), item[1]
    raise LabError("Each adapter needs a path and a scale.")


def validate_stack(pairs) -> list[tuple[str, float]]:
    """1 to 8 GGUF adapters, each scale in (0, 2], no repeats, all inside the allowed roots."""
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, (list, tuple)):
        raise LabError("Add at least one GGUF adapter.")
    items = list(pairs)
    if not items:
        raise LabError("Add at least one GGUF adapter.")
    if len(items) > _MAX:
        raise LabError("Stack at most 8 adapters.")
    seen: set[str] = set()
    out: list[tuple[str, float]] = []
    for item in items:
        raw, scale = _parse_pair(item)
        path = resolve_inside(raw)
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise LabError("Each adapter has to be a .gguf file that is already there.")
        if not _in_adapters_folder(path) and not _lora_gguf(path):
            raise LabError("Each adapter has to be in the Lab adapters folder or a GGUF marked as a LoRA adapter.")
        if isinstance(scale, bool) or not isinstance(scale, (int, float, str)):
            raise LabError("Each scale has to be greater than 0 and at most 2.")
        try:
            number = float(scale)
        except (TypeError, ValueError) as exc:
            raise LabError("Each scale has to be greater than 0 and at most 2.") from exc
        if not (0.0 < number <= 2.0):
            raise LabError("Each scale has to be greater than 0 and at most 2.")
        key = os.path.normcase(str(path))
        if key in seen:
            raise LabError("That adapter is listed twice.")
        seen.add(key)
        out.append((str(path), number))
    return out


def merge_argv(exe: str, base: str, pairs: list[tuple[str, float]], outfile: str) -> list[str]:
    """llama-export-lora argv. Each adapter is `--lora-scaled FNAME SCALE` (the scaled form of `--lora`)."""
    argv = [str(exe), "-m", str(base), "-o", str(outfile)]
    for path, scale in pairs:
        argv += ["--lora-scaled", str(path), _scale_text(scale)]
    return argv


def _recipe_path(final: Path) -> Path:
    return final.with_name(final.stem + ".lab.json")


def _write_recipe(final: Path, recipe: dict) -> Path:
    side = _recipe_path(final)
    _refuse_existing(side)
    blob = json.dumps(recipe, ensure_ascii=False, indent=2) + "\n"
    tmp = side.with_name(side.name + ".part")
    tmp.write_text(blob, encoding="utf-8")
    try:
        os.rename(tmp, side)
    except OSError as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise LabError(f"Could not write {side.name}.") from exc
    return side


def _base_gguf(base: str) -> tuple[str, str]:
    text = str(base or "").strip()
    if not text:
        raise LabError("Pick a GGUF from the models folder.")
    path = Path(text)
    if path.suffix.lower() == ".gguf":
        resolved = resolve_inside(text)
        from waerhouse.localgen.models import models_dir

        root = (models_dir() / "gguf").resolve()
        if resolved.parent != root and root not in resolved.parents:
            raise LabError("Pick a GGUF from the models folder.")
        if not resolved.is_file():
            raise LabError("Pick a GGUF from the models folder.")
        return str(resolved), resolved.stem
    from waerhouse.lab.train import folder_model

    return folder_model(text)


def _peft_dir(path: str) -> Path:
    text = str(path or "").strip()
    if not text:
        raise LabError("Pick a PEFT adapter folder.")
    resolved = resolve_inside(text)
    if resolved.is_file() and resolved.suffix.lower() == ".gguf":
        raise LabError("That adapter is already a GGUF. Merge it into a base.")
    if not resolved.is_dir() or not _is_peft(resolved):
        raise LabError("Pick a PEFT adapter folder.")
    return resolved


def _hf_dir(path: str) -> Path:
    text = str(path or "").strip()
    if not text or "\x00" in text:
        raise LabError("PEFT export needs the Hugging Face base folder.")
    folder = Path(text)
    if not folder.is_dir():
        raise LabError("PEFT export needs the Hugging Face base folder.")
    return folder


def _run_adapter(job: dict, work: Path, staged: Path, final: Path, argv: list[str], recipe: dict, *, spawn,
                 quant_argv: list[str] | None = None) -> None:
    job_id = str(job["id"])
    try:
        if is_cancelled(job_id):
            return
        work.mkdir(parents=True, exist_ok=True)
        run(argv, spawn=spawn, job_id=job_id)
        if is_cancelled(job_id):
            _cleanup(work, final)
            return
        if quant_argv:
            run(quant_argv, spawn=spawn, job_id=job_id)
            if is_cancelled(job_id):
                _cleanup(work, final)
                return
        _refuse_existing(final)
        _publish(staged, final)
        _cleanup(work, final)
        recipe = dict(recipe)
        recipe["job_id"] = job_id
        recipe["finished"] = _stamp()
        _write_recipe(final, recipe)
        update_job(job_id, paths={"output": str(final), "recipe": str(_recipe_path(final)), "work": str(work)})
    except LabError:
        _cleanup(work, final)
        partial = _recipe_path(final).with_name(_recipe_path(final).name + ".part")
        if partial.exists() and not _recipe_path(final).exists():
            try:
                partial.unlink()
            except OSError:
                pass
        raise
    finally:
        if is_cancelled(job_id):
            _cleanup(work, final)


def start_export(adapter: str, base: str, dest_name: str, *, quant: str = "",
                 root: str | Path | None = None, server_exe: str = "", spawn=None) -> dict:
    """Convert a PEFT folder to a GGUF adapter under the Lab adapters folder."""
    script = locate_convert_lora(root, server_exe)
    folder = _peft_dir(adapter)
    base_dir = _hf_dir(base)
    name = _gguf_name(dest_name)
    outtype = _export_outtype(quant)
    from waerhouse.paths import data_dir

    out_dir = data_dir() / "lab" / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / name
    _refuse_existing(final)
    _refuse_existing(_recipe_path(final))
    estimates = rough_estimates("adapter")
    ensure_disk(out_dir, float(estimates["disk_gb"]))
    created = _stamp()
    job = new_job(
        "adapter",
        names=[folder.name, name],
        estimates=estimates,
        backend="cpu",
        gpu=False,
        params={"action": "export", "quant": outtype},
        paths={"adapter": str(folder), "base": str(base_dir), "output": str(final)},
    )
    work = data_dir() / "lab" / "adapter-work" / job["id"]
    staged = work / name
    argv = [sys.executable, str(script), str(folder), "--base", str(base_dir), "--outfile", str(staged), "--outtype", outtype]
    recipe = {
        "base": str(base_dir),
        "adapters": [{"path": str(folder), "scale": 1.0}],
        "quant": outtype,
        "job_id": job["id"],
        "created": created,
        "action": "export",
    }

    def fn(live):
        _run_adapter(live, work, staged, final, argv, recipe, spawn=spawn)

    return start_job(job, fn, scheduler_key="")


def start_merge_adapters(base: str, adapters, dest_name: str, *, quant: str = "",
                         root: str | Path | None = None, server_exe: str = "", spawn=None) -> dict:
    """Merge one or more GGUF adapters into a base and publish the result in the models folder."""
    pairs = validate_stack(adapters)
    exe = locate_export_lora(root, server_exe)
    base_path, alias = _base_gguf(base)
    name = _gguf_name(dest_name)
    kind = _quant(quant)
    from waerhouse.localgen.models import models_dir
    from waerhouse.paths import data_dir

    folder = models_dir() / "gguf"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / name
    _refuse_existing(final)
    _refuse_existing(_recipe_path(final))
    quant_exe = locate_quant_tool(root, server_exe) if kind else None
    estimates = rough_estimates("adapter", quant=kind)
    ensure_disk(folder, float(estimates["disk_gb"]))
    created = _stamp()
    job = new_job(
        "adapter",
        names=[alias, name],
        estimates=estimates,
        backend="cpu",
        gpu=False,
        params={
            "action": "merge",
            "quant": kind or "as-base",
            "adapters": [{"path": path, "scale": scale} for path, scale in pairs],
        },
        paths={"base": base_path, "output": str(final)},
    )
    work = data_dir() / "lab" / "adapter-work" / job["id"]
    staged = work / name
    merged = work / "merged.gguf" if kind else staged
    argv = merge_argv(str(exe), base_path, pairs, str(merged))
    quant_argv = quantize_argv(quant_exe, merged, staged, kind, requantize=True) if kind else None
    recipe = {
        "base": base_path,
        "adapters": [{"path": path, "scale": scale} for path, scale in pairs],
        "quant": kind or "as-base",
        "requested_quant": str(quant or "").strip(),
        "job_id": job["id"],
        "created": created,
        "action": "merge",
    }

    def fn(live):
        _run_adapter(live, work, staged, final, argv, recipe, spawn=spawn, quant_argv=quant_argv)

    return start_job(job, fn, scheduler_key="")


def start_adapter(action: str, base: str, dest_name: str, adapters=None, *, quant: str = "",
                  root: str | Path | None = None, server_exe: str = "", spawn=None) -> dict:
    """`export` writes a GGUF adapter. `merge` stacks GGUF adapters into a base model."""
    choice = str(action or "").strip().lower()
    if choice == "export":
        adapter = ""
        if isinstance(adapters, str):
            adapter = adapters
        elif isinstance(adapters, (list, tuple)) and adapters:
            first = adapters[0]
            if isinstance(first, dict):
                adapter = str(first.get("path") or "")
            elif isinstance(first, (list, tuple)) and first:
                adapter = str(first[0] or "")
            else:
                adapter = str(first or "")
        return start_export(adapter, base, dest_name, quant=quant, root=root, server_exe=server_exe, spawn=spawn)
    if choice == "merge":
        return start_merge_adapters(base, adapters, dest_name, quant=quant, root=root, server_exe=server_exe, spawn=spawn)
    raise LabError("Pick export or merge.")
