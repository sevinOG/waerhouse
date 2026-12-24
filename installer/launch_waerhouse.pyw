"""Start the installed Waerhouse with no console window.

The Start menu and desktop shortcuts run:
    <install>\\.venv\\Scripts\\pythonw.exe "<install>\\launch_waerhouse.pyw"
(or <install>\\python\\pythonw.exe when the embedded Python was installed).

Before the app loads, this reads waerhouse_public.json next to this file and sets
WAERHOUSE_PUBLIC_BUILD for the app process: 1 for the public build (trading off),
0 otherwise. An existing WAERHOUSE_PUBLIC_BUILD in the environment wins.
Standard library only.
"""

import json
import os
import runpy
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC_BUILD_ENV = "WAERHOUSE_PUBLIC_BUILD"
PUBLIC_BUILD_FILE = "waerhouse_public.json"


def public_build_enabled(root: Path = ROOT) -> bool:
    """Default is the public build. Only an explicit "public_build": false turns it off."""
    try:
        data = json.loads((root / PUBLIC_BUILD_FILE).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return True
    if isinstance(data, dict) and data.get("public_build") is False:
        return False
    return True


def apply_public_build(root: Path = ROOT) -> str:
    current = os.environ.get(PUBLIC_BUILD_ENV)
    if current is None or not current.strip():
        os.environ[PUBLIC_BUILD_ENV] = "1" if public_build_enabled(root) else "0"
    return os.environ[PUBLIC_BUILD_ENV]


def _data_dir() -> Path:
    override = os.environ.get("WAERHOUSE_HOME", "").strip()
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA", "").strip()
    if base:
        return Path(base) / "Waerhouse"
    return Path.home() / ".local" / "share" / "waerhouse"


def _report_failure(text: str) -> None:
    try:
        logs = _data_dir() / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "launcher.log", "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    except OSError:
        pass
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None,
                "Waerhouse could not start.\n\nDetails were written to the launcher.log file in the "
                "Waerhouse data folder. Reinstalling Waerhouse usually fixes this.",
                "Waerhouse",
                0x10,
            )
        except Exception:
            pass


def main() -> int:
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    apply_public_build(ROOT)
    sys.argv = ["waerhouse"] + sys.argv[1:]
    try:
        runpy.run_module("waerhouse", run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        return int(exc.code or 0) if isinstance(exc.code, int) or exc.code is None else 1
    except BaseException:
        _report_failure(traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
