"""Waerhouse Installer entry point.

  Waerhouse-Installer.exe                         GUI install
  Waerhouse-Installer.exe --silent [options]      install with no window (logs to stdout or --log)
  "Uninstall Waerhouse.exe" --uninstall           GUI uninstall
  "Uninstall Waerhouse.exe" --uninstall --silent  uninstall with no window
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "installer.src"

from .core.layout import APP_NAME, INSTALL_LOG, default_install_dir  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="Waerhouse-Installer", description=f"{APP_NAME} installer")
    parser.add_argument("--silent", action="store_true", help="No window.")
    parser.add_argument("--uninstall", action="store_true", help="Uninstall instead of install.")
    parser.add_argument("--install-dir", default=None, help="Install folder (default: per-user Programs folder).")
    parser.add_argument("--no-desktop-shortcut", action="store_true")
    parser.add_argument("--no-start-menu-shortcut", action="store_true")
    parser.add_argument(
        "--no-public-build", action="store_true", help=f"Set WAERHOUSE_PUBLIC_BUILD=0 for this install."
    )
    parser.add_argument("--remove-user-data", action="store_true", help="Uninstall: also delete Waerhouse data.")
    parser.add_argument("--skip-packages", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-python-download", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--launch", action="store_true", help="Start Waerhouse after a silent install.")
    parser.add_argument("--log", default=None, help="Silent mode: also write the log to this file.")
    parser.add_argument("--version", action="store_true")
    return parser.parse_args(argv)


class _Log:
    def __init__(self, path: str | None):
        self.lines: list[str] = []
        self.path = Path(path) if path else None

    def __call__(self, msg: str) -> None:
        self.lines.append(msg)
        try:
            if sys.stdout is not None:
                print(msg, flush=True)
        except Exception:
            pass
        if self.path:
            try:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")
            except OSError:
                pass


def run_silent(args) -> int:
    if args.uninstall and not args.log:
        try:
            logs = Path(os.environ.get("TEMP") or ".")
            args.log = str(logs / "waerhouse_uninstall.log")
        except Exception:
            pass
    log = _Log(args.log)
    if args.uninstall:
        from .core.uninstall import Uninstaller, detect_install_dir

        target = detect_install_dir(args.install_dir)
        if target is None:
            log("No Waerhouse install found.")
            return 2
        ok = Uninstaller(log, lambda p, m: None).uninstall(target, remove_user_data=args.remove_user_data)
        return 0 if ok else 1
    from .core.install import InstallOptions, Installer

    opts = InstallOptions(
        install_dir=args.install_dir or str(default_install_dir()),
        desktop_shortcut=not args.no_desktop_shortcut,
        start_menu_shortcut=not args.no_start_menu_shortcut,
        public_build=not args.no_public_build,
        launch_after=args.launch,
        skip_packages=args.skip_packages,
        allow_python_download=not args.no_python_download,
    )
    ok = Installer(log, lambda p, m: log(f"[{p:3d}%] {m}") if m else None).install(opts)
    if not args.log:
        try:
            folder = Path(opts.install_dir)
            if folder.is_dir():
                (folder / INSTALL_LOG).write_text("\n".join(log.lines) + "\n", encoding="utf-8")
        except OSError:
            pass
    return 0 if ok else 1


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.version:
        from .core.layout import INSTALLER_VERSION

        print(INSTALLER_VERSION)
        return 0
    if args.silent:
        return run_silent(args)

    from PySide6.QtWidgets import QApplication

    from .ui.theme import STYLESHEET
    from .ui.window import InstallerWindow, brand_icon

    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Waerhouse.Installer.1")
        except Exception:
            pass
    app = QApplication(sys.argv[:1])
    app.setApplicationName(f"{APP_NAME} Installer")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    icon = brand_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    window = InstallerWindow(uninstall_mode=args.uninstall, install_dir=args.install_dir)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
