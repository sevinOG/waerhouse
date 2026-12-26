#!/usr/bin/env python3
"""Export a clean public Waerhouse source tree.

Copies tracked files from the repository while dropping:
  - Everything listed in docs/PUBLIC_EXPORT.md (trading package, UI, mobile JS, tests, fixtures)
  - Trading screenshots under shots/
  - Personal / dev-only launchers and progress logs (RUN.bat, UPDATE.bat, RUN_HIDDEN.vbs, progress.md)
  - Any model weights or files under models/

Usage:
  python3 scripts/export_public.py /workspace/wh_public_export --clean
"""

from __future__ import annotations

import argparse
import fnmatch
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

# Paths listed in docs/PUBLIC_EXPORT.md
DROP_PREFIXES = (
    "waerhouse/trading/",
    "tests/fixtures/trading/",
    "waerhouse/localgen/v2a/",
)

DROP_FILES = {
    # docs/PUBLIC_EXPORT.md
    "waerhouse/ui/trading_page.py",
    "waerhouse/ui/ai_picker_panel.py",
    "mobile_web/js/trading.js",
    "tests/test_trading.py",
    "tests/test_ai_picker.py",
    "tests/test_research_shadows.py",
    # Hero GGUF downloader (excluded from public build)
    "waerhouse/runtime/download.py",
    "waerhouse/runtime/gguf_tool.py",
    "tests/test_runtime_download.py",
    "tests/test_hero_download_gguf.py",
    # Video-to-audio (excluded from public build)
    "waerhouse/localgen/audio_run.py",
    "tests/test_v2a_audio.py",
    "tests/test_v2a_layering.py",
    # Personal / dev-only files replaced by the installer or pointing at private branches
    "RUN.bat",
    "UPDATE.bat",
    "RUN_HIDDEN.vbs",
    "progress.md",
    "MEDIA_BUTTONS.md",
}

DROP_GLOBS = (
    "shots/*trading*",
)

MODEL_SUFFIXES = (
    ".gguf",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".h5",
    ".tflite",
    ".pkl",
    ".engine",
    ".msgpack",
)


def _norm(path: str) -> str:
    return path.replace("\\", "/")


def is_model_file(rel: str) -> bool:
    p = PurePosixPath(_norm(rel))
    if any(part.lower() == "models" for part in p.parts[:-1]):
        return True
    return p.suffix.lower() in MODEL_SUFFIXES


def should_drop(rel: str) -> bool:
    rel = _norm(rel)
    if rel in DROP_FILES:
        return True
    if any(rel.startswith(prefix) for prefix in DROP_PREFIXES):
        return True
    if any(fnmatch.fnmatch(rel, pat) for pat in DROP_GLOBS):
        return True
    if is_model_file(rel):
        return True
    return False


def list_source_files(src: Path) -> list[str]:
    if (src / ".git").exists():
        out = subprocess.run(
            ["git", "-C", str(src), "ls-files", "-z"],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
        return sorted(p for p in out.split("\0") if p)
    skip = {".git", ".venv", "__pycache__", "dist", "build"}
    found: list[str] = []
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        rel = _norm(str(p.relative_to(src)))
        if any(part in skip for part in PurePosixPath(rel).parts):
            continue
        found.append(rel)
    return sorted(found)


def export_public(src: Path, dest: Path, *, clean: bool = False) -> tuple[int, int]:
    src = src.resolve()
    dest = dest.resolve()
    if dest == src:
        raise ValueError("Destination must differ from source repository.")
    if dest.exists():
        if not clean:
            raise FileExistsError(f"Destination {dest} already exists; pass --clean to replace it.")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    copied = 0
    dropped = 0
    for rel in list_source_files(src):
        if should_drop(rel):
            dropped += 1
            continue
        src_file = src / rel
        if not src_file.is_file():
            continue
        dst_file = dest / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        copied += 1
    return copied, dropped


def main(argv: list[str] | None = None) -> int:
    default_src = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="Output directory for the clean public tree")
    parser.add_argument("--src", type=Path, default=default_src, help="Source repository root")
    parser.add_argument("--clean", action="store_true", help="Remove destination directory first if it exists")
    args = parser.parse_args(argv)

    copied, dropped = export_public(args.src, args.dest, clean=args.clean)
    print(f"Exported {copied} files to {args.dest.resolve()} (dropped {dropped} files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
