"""Create and remove Windows .lnk shortcuts through WScript.Shell (PowerShell, no pywin32)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .python_env import hidden_kwargs


def _ps_quote(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def create_shortcut(
    shortcut: Path,
    target: Path,
    arguments: str = "",
    working_dir: Path | None = None,
    description: str = "Waerhouse",
    icon: Path | None = None,
) -> bool:
    shortcut = Path(shortcut)
    shortcut.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        # Tests on Linux record the shortcut as a small text file.
        shortcut.write_text(
            f"target={target}\narguments={arguments}\nworking_dir={working_dir or ''}\nicon={icon or ''}\n",
            encoding="utf-8",
        )
        return True
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + _ps_quote(shortcut) + ")",
        "$s.TargetPath = " + _ps_quote(target),
        "$s.Arguments = " + _ps_quote(arguments),
        "$s.WorkingDirectory = " + _ps_quote(working_dir or Path(target).parent),
        "$s.Description = " + _ps_quote(description),
    ]
    if icon and Path(icon).is_file():
        lines.append("$s.IconLocation = " + _ps_quote(f"{icon},0"))
    lines.append("$s.Save()")
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", "\n".join(lines)],
            capture_output=True,
            text=True,
            timeout=60,
            **hidden_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 and shortcut.is_file()


def remove_shortcut(shortcut: Path) -> bool:
    try:
        p = Path(shortcut)
        if p.is_file():
            p.unlink()
            return True
    except OSError:
        pass
    return False


def quote_arg(path) -> str:
    return '"' + str(path) + '"'
