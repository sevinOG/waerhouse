"""WSL2 preflight for Lab training. The distro is never installed or shut down from here.

`wsl.exe -l -v` is often UTF-16-LE. Paths are translated with `wslpath`.
The training argv is `wsl.exe -d <distro> -- <python> <script> ...` with shell off.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from waerhouse.lab.jobs import LabError


def driver_path() -> Path:
    return Path(__file__).resolve().with_name("wsl_peft.py")


def decode_output(raw) -> str:
    """UTF-16-LE (with or without a BOM) or UTF-8."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.replace("\x00", "")
    data = bytes(raw)
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16", errors="replace").replace("\x00", "")
    if b"\x00" in data[:80]:
        try:
            return data.decode("utf-16-le", errors="replace").replace("\x00", "")
        except Exception:
            pass
    return data.decode("utf-8", errors="replace").replace("\x00", "")


def parse_wsl_list(raw) -> list[dict]:
    """Rows from `wsl.exe -l -v`: name, state, version, default."""
    text = decode_output(raw)
    rows = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        lowered = clean.lower()
        if lowered.startswith("name") or lowered.startswith("windows subsystem"):
            continue
        default = clean.startswith("*")
        clean = clean.lstrip("*").strip()
        parts = [part for part in clean.split() if part]
        if len(parts) < 1:
            continue
        # NAME can be one token. STATE and VERSION are the last two when present.
        version = ""
        state = ""
        if len(parts) >= 3 and parts[-1].isdigit():
            version = parts[-1]
            state = parts[-2]
            name = " ".join(parts[:-2])
        else:
            name = parts[0]
        if not name or name.lower() in {"name", "default"}:
            continue
        rows.append({"name": name, "state": state, "version": version, "default": default})
    return rows


def _which_wsl() -> str:
    return shutil.which("wsl.exe") or shutil.which("wsl") or ""


def _run_default(argv, shell=False):
    import subprocess

    from waerhouse.winproc import hidden_kwargs

    if shell:
        raise LabError("Lab does not run a shell command.")
    return subprocess.run(
        list(argv),
        shell=False,
        capture_output=True,
        text=False,
        timeout=60,
        **hidden_kwargs(),
    )


def wslpath(windows_path: str, distro: str, run) -> str:
    """A Linux path for a Windows path. `run` sees the wslpath argv."""
    argv = ["wsl.exe", "-d", distro, "--", "wslpath", "-a", str(windows_path)]
    proc = run(argv, shell=False)
    text = decode_output(getattr(proc, "stdout", b"")).strip()
    line = text.splitlines()[0].strip() if text else ""
    if not line.startswith("/"):
        raise LabError("wslpath could not translate that Windows path.")
    return line


def preflight(distro: str = "", *, run=None, which: str | None = None) -> dict:
    """Check wsl.exe, the distro, a GPU, and that peft and transformers import.

    `run(argv, shell=False)` returns an object with stdout bytes. Tests pass a fake.
    Nothing here installs a distro or calls `wsl --shutdown`.
    """
    found = _which_wsl() if which is None else which
    if not found:
        return {"ok": False, "reason": "wsl.exe was not found. Install WSL2, or use Vulkan.", "distro": "", "rows": []}
    runner = run or _run_default
    try:
        listed = runner(["wsl.exe", "-l", "-v"], shell=False)
    except Exception:
        return {"ok": False, "reason": "wsl.exe -l -v failed. Check WSL, or use Vulkan.", "distro": "", "rows": []}
    rows = parse_wsl_list(getattr(listed, "stdout", b""))
    if not rows:
        return {
            "ok": False,
            "reason": "WSL has no distro. Install one yourself. Waerhouse will not install a distro.",
            "distro": "",
            "rows": [],
        }
    names = [row["name"] for row in rows]
    wanted = str(distro or "").strip()
    if wanted and wanted not in names:
        return {
            "ok": False,
            "reason": f"{wanted} is not a WSL distro on this PC. Pick one from the list.",
            "distro": "",
            "rows": rows,
        }
    chosen = wanted or next((row["name"] for row in rows if row.get("default")), names[0])
    try:
        script = wslpath(str(driver_path()), chosen, runner)
    except LabError as exc:
        return {"ok": False, "reason": str(exc), "distro": chosen, "rows": rows}
    try:
        probe = runner(["wsl.exe", "-d", chosen, "--", "python3", script, "--probe"], shell=False)
    except Exception:
        return {
            "ok": False,
            "reason": "The WSL probe did not run. Check that distro's Python, or use Vulkan.",
            "distro": chosen,
            "rows": rows,
        }
    text = decode_output(getattr(probe, "stdout", b"")) + "\n" + decode_output(getattr(probe, "stderr", b""))
    if "gpu=1" not in text:
        return {
            "ok": False,
            "reason": "ROCm/PyTorch in that distro does not see a GPU, or peft and transformers are not installed.",
            "distro": chosen,
            "rows": rows,
        }
    return {"ok": True, "reason": "", "distro": chosen, "rows": rows}


def train_argv(distro: str, script_linux: str, *, base: str, dataset: str, out: str, checkpoint: str = "",
               hparams: dict | None = None, merge_out: str = "") -> list[str]:
    """The wsl.exe argv for one training run. No bash and no user string as the command."""
    name = str(distro or "").strip()
    if not name:
        raise LabError("Pick a WSL distro.")
    hp = dict(hparams or {})
    argv = [
        "wsl.exe", "-d", name, "--", "python3", script_linux,
        "--base", base,
        "--data", dataset,
        "--out", out,
        "--epochs", str(int(hp.get("epochs") or 1)),
        "--lr", str(hp.get("lr") if hp.get("lr") is not None else "1e-5"),
        "--batch", str(int(hp.get("batch") or 1)),
        "--ubatch", str(int(hp.get("ubatch") or 1)),
        "--ctx", str(int(hp.get("ctx") or 256)),
        "--rank", str(int(hp.get("rank") or 8)),
        "--warmup", str(int(hp.get("warmup") or 0)),
        "--modules", ",".join(hp.get("modules") or ["attention", "ffn"]),
    ]
    if checkpoint:
        argv += ["--resume", checkpoint]
    if merge_out:
        argv += ["--merge-out", merge_out]
    return argv
