"""Render waerhouse/assets/icon.png from logo.svg."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SVG = HERE / "logo.svg"
PNG = HERE / "icon.png"
CHROME = "google-chrome"


def main() -> None:
    html = Path("/tmp/waerhouse-icon.html")
    svg = SVG.read_text(encoding="utf-8")
    html.write_text(
        "<!doctype html><html><head><style>"
        "html,body{margin:0;width:256px;height:256px;background:#0b0d13;overflow:hidden}"
        "svg{display:block;width:256px;height:256px}"
        "</style></head><body>" + svg + "</body></html>",
        encoding="utf-8",
    )
    subprocess.run(
        [
            CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
            "--hide-scrollbars", "--force-device-scale-factor=1",
            "--window-size=256,256", f"--screenshot={PNG}", html.as_uri(),
        ],
        check=True,
        **hidden_kwargs(),
    )


def hidden_kwargs() -> dict:
    """creationflags + a SW_HIDE startupinfo on Windows; nothing elsewhere.

    Same as waerhouse.winproc.hidden_kwargs, inlined so this script also runs
    directly from the assets folder without the package on sys.path.
    """
    if os.name != "nt":
        return {}
    kwargs: dict = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    try:
        info = subprocess.STARTUPINFO()
        info.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 1)
        info.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = info
    except Exception:
        pass
    return kwargs


if __name__ == "__main__":
    main()
