"""Build Waerhouse-Installer.exe.

  python installer/build_installer.py            build the payload and the exe
  python installer/build_installer.py --payload-only

PyInstaller makes a Windows exe only on Windows (the CI workflow uses windows-latest).
On Linux this builds a Linux binary of the same spec, which is only a compile check.
Always run `python -m PyInstaller`, never the pyinstaller launcher stub.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from installer.src.core.payload import build_payload  # noqa: E402


def write_icon(png: Path, ico: Path) -> None:
    from PIL import Image

    ico.parent.mkdir(parents=True, exist_ok=True)
    Image.open(png).convert("RGBA").save(ico, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (256, 256)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-only", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT, help="Repo or exported public tree to package")
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    args = parser.parse_args(argv)

    source = args.source.resolve()
    build = HERE / "build"
    build.mkdir(parents=True, exist_ok=True)
    icon = HERE / "assets" / "waerhouse.ico"
    png = source / "waerhouse" / "assets" / "icon.png"
    if png.is_file():
        try:
            write_icon(png, icon)
        except ImportError:
            print("Pillow is not installed; building without a custom icon.")
    extra = {"launch_waerhouse.pyw": HERE / "launch_waerhouse.pyw"}
    if icon.is_file():
        extra["waerhouse.ico"] = icon
    meta = build_payload(source, build / "waerhouse_payload.zip", extra, public=True)
    print("Payload:", json.dumps(meta))
    if args.payload_only:
        return 0

    for folder in (HERE / "build" / "pyinstaller", args.dist):
        if folder.name == "pyinstaller" and folder.exists():
            shutil.rmtree(folder)
    cmd = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
        "--distpath", str(args.dist),
        "--workpath", str(HERE / "build" / "pyinstaller"),
        str(HERE / "installer.spec"),
    ]
    subprocess.check_call(cmd, cwd=str(HERE))
    name = "Waerhouse-Installer.exe" if sys.platform == "win32" else "Waerhouse-Installer"
    out = args.dist / name
    if not out.is_file():
        print(f"Expected {out} was not built.", file=sys.stderr)
        return 1
    print(f"Built {out} ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
