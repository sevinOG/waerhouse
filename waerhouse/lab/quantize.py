"""Convert a Hugging Face folder to GGUF and quantize it into the models folder.

The finished file is renamed into models_dir()/gguf only after quantize exits 0.
Cancel or a failed run leaves that folder unchanged. An existing name, including
an ollama- copy, is refused. This module does not write ollama-copies.json.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from waerhouse.lab.jobs import LabError, ensure_disk, is_cancelled, new_job, rough_estimates, start_job, update_job
from waerhouse.lab.proc import run

QUANTS = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")


def _exe(name: str) -> str:
    if os.name == "nt" and not name.lower().endswith(".exe"):
        return name + ".exe"
    return name


def llama_root(server_exe: str = "") -> Path:
    """The llama.cpp folder that holds the server build."""
    if server_exe:
        return Path(server_exe).resolve().parent
    from waerhouse.providers.llamacpp_server import find_server_exe

    found = find_server_exe()
    if not found:
        from waerhouse.providers.llamacpp import default_launch_dir

        return Path(default_launch_dir())
    return Path(found).resolve().parent


def locate_quant_tool(root: str | Path | None = None, server_exe: str = "") -> Path:
    """llama-quantize next to the llama.cpp build, without needing the HF converter script."""
    folder = Path(root) if root else llama_root(server_exe)
    name = _exe("llama-quantize")
    for candidate in (folder, folder.parent, folder.parent.parent):
        tool = candidate / name
        if tool.is_file():
            return tool
    raise LabError(f"{name} was not found in {folder}. Add it next to the llama.cpp build.")


def quantize_argv(exe: str | Path, source: str | Path, dest: str | Path, kind: str, *, requantize: bool = False) -> list[str]:
    """The llama-quantize argv. The same list start_quantize uses, plus --allow-requantize when the input is not F16/F32."""
    if kind not in QUANTS:
        raise LabError("Pick Q4_K_M, Q5_K_M, Q6_K, or Q8_0.")
    argv = [str(exe)]
    if requantize:
        argv.append("--allow-requantize")
    return argv + [str(source), str(dest), kind]


def locate_tools(root: str | Path | None = None, server_exe: str = "") -> tuple[Path, Path]:
    """(convert_hf_to_gguf.py, llama-quantize). A missing tool is a plain error."""
    folder = Path(root) if root else llama_root(server_exe)
    convert = None
    quant = None
    searched = [folder, folder.parent, folder.parent.parent]
    quant_name = _exe("llama-quantize")
    for candidate in searched:
        script = candidate / "convert_hf_to_gguf.py"
        if convert is None and script.is_file():
            convert = script
        tool = candidate / quant_name
        if quant is None and tool.is_file():
            quant = tool
        if convert is not None and quant is not None:
            break
    missing = []
    if convert is None:
        missing.append("convert_hf_to_gguf.py")
    if quant is None:
        missing.append(quant_name)
    if missing:
        raise LabError(
            f"{', '.join(missing)} was not found in {folder}. Add it next to the llama.cpp build."
        )
    return convert, quant


def output_name(stem: str, quant: str) -> str:
    kind = str(quant or "").strip()
    if kind not in QUANTS:
        raise LabError("Pick Q4_K_M, Q5_K_M, Q6_K, or Q8_0.")
    clean = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(stem or "").strip()).strip("-._")
    if not clean:
        clean = "model"
    return f"{clean}-{kind}.gguf"


def suggest_name(folder: Path, name: str) -> str:
    """A free file name in the models folder. The caller can offer this instead of overwriting."""
    from waerhouse.ui.runtime_page import _free_name

    return _free_name(Path(folder), name).name


def _refuse_existing(final: Path) -> None:
    if final.exists():
        raise LabError(f"{final.name} is already in the models folder. Pick another name.")


def _publish(staged: Path, final: Path) -> None:
    """Move a finished file into the models folder. Never overwrites."""
    _refuse_existing(final)
    if not staged.is_file():
        raise LabError("Quantize did not write an output file.")
    final.parent.mkdir(parents=True, exist_ok=True)
    _refuse_existing(final)
    try:
        os.rename(staged, final)
    except OSError:
        partial = final.with_name(final.name + ".partial")
        try:
            if partial.exists():
                partial.unlink()
            shutil.copy2(staged, partial)
            _refuse_existing(final)
            os.rename(partial, final)
            try:
                staged.unlink()
            except OSError:
                pass
        except Exception:
            try:
                partial.unlink()
            except OSError:
                pass
            raise LabError(f"Could not place {final.name} in the models folder.")


def _cleanup(work: Path, final: Path) -> None:
    try:
        if work.is_dir():
            for item in work.glob("*"):
                if item.is_file():
                    item.unlink()
    except OSError:
        pass
    partial = final.with_name(final.name + ".partial")
    if partial.exists() and not final.exists():
        try:
            partial.unlink()
        except OSError:
            pass


def start_quantize(source: str | Path, quant: str, dest_name: str, *, root: str | Path | None = None,
                   server_exe: str = "", spawn=None) -> dict:
    """Convert then quantize. The models folder is unchanged until the rename at the end."""
    src = Path(source)
    if not src.is_dir():
        raise LabError(f"{src} is not a folder. Pick a Hugging Face or safetensors folder.")
    kind = str(quant or "").strip()
    if kind not in QUANTS:
        raise LabError("Pick Q4_K_M, Q5_K_M, Q6_K, or Q8_0.")
    name = str(dest_name or "").strip()
    if not name.lower().endswith(".gguf") or "/" in name or "\\" in name or ".." in name:
        raise LabError("The output name has to be a .gguf file name.")
    convert, quant_exe = locate_tools(root, server_exe)
    from waerhouse.localgen.models import models_dir

    folder = models_dir() / "gguf"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / name
    _refuse_existing(final)
    estimates = rough_estimates("quantize", quant=kind)
    ensure_disk(folder, float(estimates["disk_gb"]))
    job = new_job(
        "quantize",
        names=[src.name, name],
        estimates=estimates,
        backend="cpu",
        gpu=False,
        params={"quant": kind},
        paths={"output": str(final)},
    )
    from waerhouse.paths import data_dir

    work = data_dir() / "lab" / "quantize" / job["id"]
    f16 = work / "model-f16.gguf"
    staged = work / name

    def fn(live):
        job_id = live["id"]
        try:
            if is_cancelled(job_id):
                return
            work.mkdir(parents=True, exist_ok=True)
            convert_argv = [sys.executable, str(convert), str(src), "--outfile", str(f16), "--outtype", "f16"]
            run(convert_argv, spawn=spawn, job_id=job_id)
            if is_cancelled(job_id):
                _cleanup(work, final)
                return
            quant_argv = quantize_argv(quant_exe, f16, staged, kind)
            run(quant_argv, spawn=spawn, job_id=job_id)
            if is_cancelled(job_id):
                _cleanup(work, final)
                return
            _refuse_existing(final)
            _publish(staged, final)
            _cleanup(work, final)
            update_job(job_id, paths={"output": str(final), "work": str(work)})
        except LabError:
            _cleanup(work, final)
            if final.exists() and final.stat().st_size == 0:
                try:
                    final.unlink()
                except OSError:
                    pass
            raise
        finally:
            if is_cancelled(job_id):
                _cleanup(work, final)

    return start_job(job, fn, scheduler_key="")
