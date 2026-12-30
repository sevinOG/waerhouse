"""python -m waerhouse. Optional --screenshot PATH, --screenshot-onboarding PATH, and --smoke."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time


def _save_png(widget, path: str) -> int:
    from PySide6.QtGui import QImage

    image = widget.grab().toImage()
    if image.isNull():
        image = QImage(widget.size(), QImage.Format.Format_ARGB32)
        widget.render(image)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    if not image.save(path, "PNG"):
        print("Could not save the screenshot.", file=sys.stderr)
        return 1
    return 0


def _screenshot_onboarding(path: str) -> int:
    """Empty first-run dialog. No host and no profile file."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from waerhouse.ui.onboarding import OnboardingDialog
    from waerhouse.ui.theme import apply_theme

    app = QApplication(sys.argv[:1] or ["waerhouse"])
    apply_theme(app)
    dialog = OnboardingDialog(None)
    dialog.resize(480, 280)
    dialog.show()
    app.processEvents()
    code = _save_png(dialog, path)
    dialog.close()
    app.processEvents()
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="waerhouse")
    parser.add_argument("--screenshot", metavar="PATH", help="Render the main window with demo data and save a PNG.")
    parser.add_argument(
        "--screenshot-onboarding",
        metavar="PATH",
        help="Render the first-run dialog with empty fields and save a PNG.",
    )
    parser.add_argument("--smoke", action="store_true", help="Construct the window, process events, and exit.")
    parser.add_argument(
        "--console",
        action="store_true",
        help="Attach a console window for debugging. RUN.bat already has one.",
    )
    args = parser.parse_args(argv)
    from waerhouse.winproc import install_hidden_defaults, install_venv_site_hook

    install_hidden_defaults()  # pythonw has no console: keep every child program's window hidden
    from waerhouse.desktop_boot import claim_instance, prepare_stdio, release_instance

    prepare_stdio(bool(args.console))

    if args.screenshot_onboarding:
        return _screenshot_onboarding(args.screenshot_onboarding)

    headless = bool(args.screenshot or args.smoke)
    if headless:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        if not os.environ.get("WAERHOUSE_HOME"):
            os.environ["WAERHOUSE_HOME"] = tempfile.mkdtemp(prefix="waerhouse-")
    elif not claim_instance():
        return 0
    else:
        install_venv_site_hook()

    from PySide6.QtWidgets import QApplication

    from waerhouse.demo import ensure_demo_profile, seed_demo
    from waerhouse.host import Host
    from waerhouse.client import HostClient
    from waerhouse.ui.confirm import ConfirmBridge
    from waerhouse.ui.main_window import MainWindow
    from waerhouse.ui.theme import apply_theme, icon_path

    app = QApplication(sys.argv[:1] or ["waerhouse"])
    app.setQuitOnLastWindowClosed(False)
    apply_theme(app)
    bridge = None if (args.screenshot or args.smoke) else ConfirmBridge()
    host = Host(confirm=bridge if bridge is not None else (lambda _command: False))
    host.start(0)
    if args.screenshot or args.smoke or not host.store.list_rooms():
        seed_demo(host.store)
    if args.screenshot or args.smoke:
        ensure_demo_profile(host.store)
    client = HostClient(host.base_url(), host.token)
    window = MainWindow(client)
    from waerhouse.mobile.service import MobileService

    mobile = MobileService(host)
    window.attach_mobile(mobile)
    if not (args.screenshot or args.smoke):
        mobile.restore()
    icon = icon_path()
    if icon:
        from PySide6.QtGui import QIcon

        window.setWindowIcon(QIcon(icon))
    window.show()
    if not (args.screenshot or args.smoke):
        # After the demo seed, and never on the screenshot path: that path must still find Bram and Studio.
        host.ensure_main_agent()
        window.app_host = host
        window._persist_ui = True
        try:
            from waerhouse.update.service import boot_health

            boot_health()
        except Exception:
            pass
        window.start_update_checks()
        from waerhouse.ui.tray import install_window_tray

        install_window_tray(window)
        from PySide6.QtCore import QObject, Signal

        from waerhouse.desktop_boot import attach_show

        class _ShowPing(QObject):
            show = Signal()

        ping = _ShowPing()
        ping.show.connect(window.bring_to_front)
        attach_show(ping.show.emit)
        window._show_ping = ping  # keep the QObject alive for the life of the window
        window.restore_dock()
        try:  # Register any agent tools provided by installed Waerhouse extensions.
            from waerhouse import extensions

            extensions.register_tools()
        except Exception:
            pass
        if host.store.settings().get("eche_autostart"):
            try:
                host.start_eche()
            except Exception:
                pass

    def shutdown() -> None:
        try:
            mobile.stop()
        except Exception:
            pass
        host.stop()
        if not headless:
            release_instance()

    app.aboutToQuit.connect(shutdown)

    if args.screenshot or args.smoke:
        deadline = time.time() + 8
        while time.time() < deadline:
            app.processEvents()
            if "Bram used" in window.visible_text() or "Studio" in window.visible_text():
                if not args.screenshot or "Bram used" in window.visible_text():
                    break
            time.sleep(0.02)
        for _ in range(5):
            app.processEvents()
        code = _save_png(window, args.screenshot) if args.screenshot else 0
        window.close()
        try:
            mobile.stop()
        except Exception:
            pass
        host.stop()
        app.processEvents()
        return code

    code = app.exec()
    host.stop()
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
