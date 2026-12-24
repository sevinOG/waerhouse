"""Build Waerhouse.exe: a small windowless launcher, not a bundled copy of the app.

The exe is frozen with PyInstaller ``--noconsole`` so double-clicking it opens no
console. It does not contain Python, PySide6, torch, or the models. Placed in the
Waerhouse folder (next to ``RUN.bat`` and ``.venv``), it starts
``.venv\\Scripts\\pythonw.exe -m waerhouse``. That keeps the heavy install you already
have, and a rebuild of the exe does not touch it.

PyInstaller is GPL with a bootloader exception that allows shipping the frozen exe
under Waerhouse's license. It is a build tool only. It is not a runtime dependency.

Usage (on Windows, from the repo root):

    py -3 -m pip install pyinstaller pillow
    py -3 tools/build_windows_exe.py

The exe is written to ``dist/Waerhouse.exe``. Copy that file into the Waerhouse folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "waerhouse" / "desktop_boot.py"
ICON_PNG = ROOT / "waerhouse" / "assets" / "icon.png"


def pyinstaller_argv(python: str, entry: Path, icon: Path, dist: Path, work: Path) -> list[str]:
    """The PyInstaller command. ``--noconsole`` is what keeps the exe windowless."""
    return [
        python, "-m", "PyInstaller",
        "--noconsole",
        "--onefile",
        "--clean",
        "--name", "Waerhouse",
        "--icon", str(icon),
        "--distpath", str(dist),
        "--workpath", str(work),
        "--specpath", str(work),
        "--paths", str(entry.parents[1]),
        "--exclude-module", "PySide6",
        "--exclude-module", "torch",
        "--exclude-module", "PIL",
        "--exclude-module", "numpy",
        "--exclude-module", "aiohttp",
        str(entry),
    ]


def write_icon(png: Path, ico: Path) -> None:
    from PIL import Image

    image = Image.open(png).convert("RGBA")
    ico.parent.mkdir(parents=True, exist_ok=True)
    image.save(ico, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (256, 256)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the windowless Waerhouse.exe launcher.")
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        print("Waerhouse.exe is built on Windows. This script does not cross-compile.", file=sys.stderr)
        return 2
    if not ENTRY.is_file():
        print(f"Missing {ENTRY}", file=sys.stderr)
        return 1
    if not ICON_PNG.is_file():
        print(f"Missing {ICON_PNG}", file=sys.stderr)
        return 1
    work = ROOT / "build" / "waerhouse-exe"
    icon = work / "waerhouse.ico"
    write_icon(ICON_PNG, icon)
    import subprocess

    command = pyinstaller_argv(sys.executable, ENTRY, icon, args.dist, work)
    subprocess.check_call(command)
    built = args.dist / "Waerhouse.exe"
    if not built.is_file():
        print("PyInstaller finished without writing Waerhouse.exe.", file=sys.stderr)
        return 1
    print(built)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
