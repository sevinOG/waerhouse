"""Start a Lab child. shell=False, no console window, and the program name is on a list."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from waerhouse.lab.jobs import LabError, append, attach_process, is_cancelled, stop_process
from waerhouse.lab.log import LogError

_NAMES = {
    "python",
    "python.exe",
    "pythonw.exe",
    "wsl.exe",
    "wsl",
    "llama-quantize",
    "llama-quantize.exe",
    "llama-finetune-lora",
    "llama-finetune-lora.exe",
    "llama-export-lora",
    "llama-export-lora.exe",
}


def allowed(argv) -> list[str]:
    """The argv we will run, or LabError when the program is not on the list."""
    if not isinstance(argv, (list, tuple)) or not argv:
        raise LabError("Nothing to run.")
    parts = [str(part) for part in argv]
    if any(part == "" for part in parts):
        raise LabError("The command has an empty part.")
    name = Path(parts[0]).name.lower()
    if name in {"bash", "sh", "cmd", "cmd.exe", "powershell", "powershell.exe"}:
        raise LabError("Lab does not run a shell command.")
    if name not in _NAMES:
        try:
            same = Path(parts[0]).resolve() == Path(sys.executable).resolve()
        except OSError:
            same = False
        if not same:
            raise LabError(f"{name or 'That program'} is not used by Lab.")
    return parts


def _lines(stream):
    if stream is None:
        return iter(())
    if isinstance(stream, str):
        yield stream
        return
    try:
        for line in stream:
            yield line
    except TypeError:
        return


def run(argv, *, spawn=None, job_id: str = "", on_line=None) -> int:
    """Run argv. `spawn(argv, shell=False)` replaces Popen in tests. Returns the exit code.

    A cancelled job stops the child and returns. A non-zero exit raises LabError.
    """
    parts = allowed(argv)
    if job_id:
        try:
            append(job_id, "argv " + " ".join(parts))
        except LogError as exc:
            raise LabError("The job log could not be written. Nothing was started.") from exc
    if spawn is not None:
        proc = spawn(parts, shell=False)
    else:
        from waerhouse.winproc import hidden_kwargs

        proc = subprocess.Popen(
            parts,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            **hidden_kwargs(),
        )
    if proc is None:
        raise LabError("The command did not start.")
    if job_id:
        attach_process(job_id, proc)
    err_lines: list[str] = []

    def read_err():
        for line in _lines(getattr(proc, "stderr", None)):
            text = str(line or "").strip()
            if text:
                err_lines.append(text[:180])

    reader = threading.Thread(target=read_err, name="waerhouse-lab-err", daemon=True)
    reader.start()
    for line in _lines(getattr(proc, "stdout", None)):
        text = str(line or "").strip()
        if text and on_line is not None:
            try:
                on_line(text)
            except Exception:
                pass
        if job_id and is_cancelled(job_id):
            stop_process(proc)
            break
    try:
        code = proc.wait()
    except Exception:
        code = getattr(proc, "returncode", 1)
    reader.join(timeout=1)
    try:
        code = int(code)
    except (TypeError, ValueError):
        code = 1
    if job_id:
        try:
            if err_lines:
                append(job_id, "stderr " + " | ".join(err_lines[-8:]))
            append(job_id, f"exit {code}")
        except LogError:
            pass
    if job_id and is_cancelled(job_id):
        return code
    if code != 0:
        raise LabError(f"The command exited with code {code}. See the job log.")
    return code
