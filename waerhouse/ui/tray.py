"""System tray: Open, Restart, logs, Quit, plus Eche. Hiding the window does not stop Eche."""

from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

def install_window_tray(window) -> bool:
    """Show a tray icon when the OS has one. Close-to-tray stays off unless the user turns it on."""
    if not QSystemTrayIcon.isSystemTrayAvailable():
        window._tray_installed = False
        return False
    window._tray = build_tray(window, window.windowIcon())
    window._tray_installed = window._tray is not None
    return bool(window._tray_installed)


def build_tray(window, icon) -> QSystemTrayIcon:
    tray = QSystemTrayIcon(icon, window)
    tray.setObjectName("waerhouseTray")
    menu = QMenu(window)
    apply_theme_menu(menu)
    show = QAction("Open Waerhouse", window)
    restart = QAction("Restart", window)
    logs = QAction("Open logs folder", window)
    login = QAction("Start at login", window)
    login.setCheckable(True)
    show_eche = QAction("Show Eche", window)
    dm_eche = QAction("DM Eche", window)
    hide = QAction("Hide", window)
    eche = QAction("Eche: Run", window)
    quit_action = QAction("Quit", window)
    for action, tip in (
        (show, "Show the Waerhouse window."),
        (restart, "Stop Waerhouse, llama-server, and Eche, then start again with no console."),
        (logs, "Open the logs folder."),
        (login, "Start Waerhouse at login. Off until you turn it on."),
        (show_eche, "Show the Eche tab."),
        (dm_eche, "Open a direct message with Eche."),
        (hide, "Hide the window. Waerhouse keeps running."),
        (eche, "Start or stop Eche."),
        (quit_action, "Quit Waerhouse and stop llama-server and Eche."),
    ):
        action.setToolTip(tip)
    menu.addAction(show)
    menu.addAction(restart)
    menu.addAction(logs)
    menu.addAction(login)
    menu.addSeparator()
    menu.addAction(show_eche)
    menu.addAction(dm_eche)
    menu.addAction(hide)
    menu.addAction(eche)
    menu.addSeparator()
    menu.addAction(quit_action)
    show.triggered.connect(window.bring_to_front)
    restart.triggered.connect(window.restart_from_tray)
    logs.triggered.connect(window.open_logs_folder)
    login.triggered.connect(lambda: window.set_start_at_login(login.isChecked()))
    show_eche.triggered.connect(window.show_eche_tab)
    dm_eche.triggered.connect(window.open_eche_dm)
    hide.triggered.connect(window.hide_to_tray)
    eche.triggered.connect(lambda: window.toggle_eche_from_tray(eche))
    quit_action.triggered.connect(window.quit_from_tray)
    window._tray_show_eche = show_eche
    window._tray_login_action = login
    try:
        from waerhouse.desktop_boot import autostart_enabled

        login.setChecked(bool(autostart_enabled()))
    except Exception:
        login.setChecked(False)
    tray.setContextMenu(menu)
    tray.activated.connect(lambda reason: _activated(window, reason))
    window._tray_eche_action = eche
    tray.show()
    return tray


def apply_theme_menu(menu: QMenu) -> None:
    from waerhouse.ui.theme import BG_ELEVATED, BORDER, TEXT

    menu.setStyleSheet(
        f"QMenu {{ background: {BG_ELEVATED}; color: {TEXT}; border: 1px solid {BORDER}; }}"
        f"QMenu::item {{ padding: 6px 16px; }}"
    )


def _activated(window, reason) -> None:
    if reason == QSystemTrayIcon.ActivationReason.Trigger:
        window.bring_to_front()


def set_eche_action(action: QAction, running: bool) -> None:
    action.setText("Eche: Stop" if running else "Eche: Run")
