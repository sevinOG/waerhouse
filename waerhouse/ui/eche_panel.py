"""Eche tab: thin mount of the standalone Eche GUI inside Waerhouse."""

from __future__ import annotations

import dataclasses
import importlib
import os
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from waerhouse.eche.process import COG_MODULE
from waerhouse.eche.settings_client import RESTART_KEYS, RESTART_NOTICE
from waerhouse.safety.audit import redact
from waerhouse.ui.theme import DANGER_TEXT, SUCCESS_TEXT

_BACKEND_NAMES = {
    "cloud": "Groq",
    "openrouter": "OpenRouter",
    "ollama": "Ollama",
    "xai": "xAI",
    "meta": "Meta",
    "gemini": "Gemini",
    "llamacpp": "llama.cpp",
}
_RESTART_KEYS = tuple(sorted(RESTART_KEYS))


def _runtime_state(settings: dict, ollama_model: str) -> dict:
    """Aliases for the runtime dropdown. Tests skip the disk scan."""
    aliases = []
    if not os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):
        try:
            from waerhouse.runtime.api import RuntimeClient

            aliases = [entry.alias for entry in RuntimeClient().models()]
        except Exception:
            aliases = []
    enabled = bool(settings.get("eche_use_runtime"))
    return {
        "enabled": enabled,
        "aliases": aliases,
        "previous": dict(settings.get("eche_runtime_previous") or {}),
        "selected": str(ollama_model or "") if enabled else "",
    }


def _offer_cog(name: str) -> bool:
    """Filename-level filter. The bridge still refuses media modules and the log line is shown."""
    text = str(name or "")
    if not COG_MODULE.fullmatch(text):
        return False
    lowered = text.lower()
    if text == "cogs.flash" or text.endswith(".flash"):
        return False
    if "relay" in lowered or "launcher" in lowered:
        return False
    return True


def _scan_cog_modules(root: Path) -> list[str]:
    """Read cog filenames only. Never import or execute them."""
    folder = Path(root) / "cogs"
    if not folder.is_dir():
        return []
    found = []
    for path in sorted(folder.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        parts = path.relative_to(folder).with_suffix("").parts
        module = "cogs." + ".".join(parts)
        if _offer_cog(module):
            found.append(module)
    return found


_ECHE_BACKEND_PACKAGES = ("gui", "core", "voice", "cogs", "config")


def _load_eche_hosted_module(backend_root: Path, *, force: bool = False):
    """Import gui.hosted from the given Eche backend root, purging old backend modules on change."""
    root_str = str(Path(backend_root).resolve())
    loaded_root = getattr(_load_eche_hosted_module, "_loaded_root", None)
    if force or loaded_root != root_str:
        for mod_name in list(sys.modules):
            if any(mod_name == pkg or mod_name.startswith(f"{pkg}.") for pkg in _ECHE_BACKEND_PACKAGES):
                sys.modules.pop(mod_name, None)
        if loaded_root and loaded_root != root_str and loaded_root in sys.path:
            sys.path.remove(loaded_root)
        if root_str in sys.path:
            sys.path.remove(root_str)
        sys.path.insert(0, root_str)
        importlib.invalidate_caches()
        _load_eche_hosted_module._loaded_root = root_str
    import gui.hosted as hosted_mod

    return hosted_mod


class EchePanel(QWidget):
    """Waerhouse Eche tab that embeds standalone Eche's QWidget in place."""

    def __init__(self, parent=None):
        super().__init__(parent if isinstance(parent, QWidget) else None)
        self._host = parent
        self.setObjectName("echePanel")
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(0, 0, 0, 0)
        self._root_layout.setSpacing(0)

        self._embedded = None
        self._placeholder = None
        self._mounted_root: Path | None = None
        self._status: dict = {}
        self._tab_ready = False
        self._tab_error = False
        self._loaded_once = False
        self._last_values: dict = {}

        # Placeholder / fallback attributes when embedded GUI is not yet mounted
        self.dot: QLabel | None = None
        self.title_dot: QLabel | None = None
        self.gpu_holder_label = QLabel("GPU: —")
        self.gpu_holder_label.setObjectName("echeGpuHolder")
        self.run_btn = None
        self.stop_btn = None
        self.default_tools = None
        self.admin_tools = None

        self._mount_embedded_gui()

        self._timer = QTimer(self)
        self._timer.setInterval(10_000)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._paint_dot(False)
        self._refresh_gpu_holder()

    @property
    def settings_form(self):
        if self._embedded is None:
            return None
        return getattr(self._embedded, "settings_window", None)

    # ---- Mounting standalone Eche GUI ---------------------------------
    def _resolve_gui_root(self) -> tuple[Path | None, str]:
        """Find a directory containing gui/hosted.py. Returns (path, reason_if_missing)."""
        override = (os.environ.get("WAERHOUSE_ECHE_SOURCE_DIR") or "").strip()
        if override:
            cand = Path(override)
            if (cand / "gui" / "hosted.py").is_file():
                return cand, ""
        home = self._eche_home()
        if home is not None:
            try:
                from waerhouse.eche.paths import active_backend

                backend = active_backend(home)
            except Exception:
                backend = None
            if backend is not None:
                if (backend / "gui" / "hosted.py").is_file():
                    return backend, ""
                return None, "update"
        return None, "install"

    def _clear_body(self) -> None:
        old_settings = self._embedded_settings()
        if old_settings is not None:
            try:
                old_settings.close()
                old_settings.deleteLater()
            except RuntimeError:
                pass
        while self._root_layout.count():
            item = self._root_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._embedded = None
        self._placeholder = None
        self._mounted_root = None
        self._embedded_bar = None
        self._embedded_label = None
        self._embedded_bar_owner = None
        self.dot = None
        self.title_dot = None
        self.run_btn = None
        self.stop_btn = None
        self.default_tools = None
        self.admin_tools = None

    def _mount_embedded_gui(self, *, force: bool = False) -> bool:
        gui_root, missing = self._resolve_gui_root()
        if not force and gui_root is not None and self._mounted_root == gui_root and self._embedded is not None:
            return True

        self._clear_body()
        if gui_root is None:
            self._build_placeholder(missing)
            return False

        home = self._eche_home()
        if home is not None:
            try:
                from waerhouse.eche.paths import pointer_file, user_data_root

                data_root = user_data_root(home)
                data_root.mkdir(parents=True, exist_ok=True)
                os.environ["ECHE_USER_ROOT"] = str(data_root)
                os.environ["ECHE_POINTER_FILE"] = str(pointer_file(home))
            except Exception:
                pass

        try:
            hosted_mod = _load_eche_hosted_module(gui_root, force=force)
            adapter_kwargs = {
                "start_bot": self._run,
                "stop_bot": self._stop,
                "send_command": self._send,
                "read_settings": self._host_read_settings,
                "save_settings": self._host_save_settings,
                "list_models": self._host_list_models,
                "voice_request": self._voice_request,
                "voice_runner": self._voice_runner(),
                "install_backend": self._eche_install,
                "update_backend": self._eche_install,
                "stop_and_update_backend": self._eche_stop_and_update,
                "rollback_backend": self._eche_rollback,
                "refresh_versions": self._host_versions,
                "backend_root": self._backend_root,
                "run_async": self._host_run_async,
            }
            if dataclasses.is_dataclass(hosted_mod.HostAdapter):
                allowed = {f.name for f in dataclasses.fields(hosted_mod.HostAdapter)}
                adapter_kwargs = {k: v for k, v in adapter_kwargs.items() if k in allowed}
            adapter = hosted_mod.HostAdapter(**adapter_kwargs)
            widget = hosted_mod.create_embedded_widget(adapter, parent=self)
        except Exception as exc:
            self._build_placeholder("error", str(exc))
            return False

        self._embedded = widget
        self._mounted_root = gui_root
        self._root_layout.addWidget(widget, 1)

        self.dot = widget.loading
        self.title_dot = widget.loading
        self.run_btn = widget.run_button
        self.stop_btn = widget.stop_button
        self.default_tools = widget.default_tools_box
        self.admin_tools = widget.admin_tools_box
        self._paint_dot(self._tab_ready, self._tab_error)
        self._refresh_versions()
        return True

    def _build_placeholder(self, reason: str, detail: str = "") -> None:
        frame = QFrame()
        frame.setObjectName("echeInstallPlaceholder")
        frame.setProperty("card", "true")
        box = QVBoxLayout(frame)
        box.setContentsMargins(24, 24, 24, 24)
        box.setSpacing(12)
        box.addStretch(1)

        head = QHBoxLayout()
        self.dot = QLabel("")
        self.dot.setObjectName("StatusDot")
        self.dot.setFixedSize(8, 8)
        self.title_dot = self.dot
        title = QLabel("Eche")
        title.setObjectName("PanelTitle")
        head.addWidget(self.dot)
        head.addWidget(title)
        head.addStretch(1)
        box.addLayout(head)

        if reason == "update":
            msg = "Update Eche to load the embedded standalone Eche GUI."
            btn_text = "Update Eche"
        elif reason == "error":
            msg = f"Could not load Eche's standalone GUI: {detail[:240]}"
            btn_text = "Update Eche"
        else:
            msg = "Eche is not installed yet. Install it to load the standalone Eche control panel here."
            btn_text = "Install Eche"

        note = QLabel(msg)
        note.setObjectName("echePlaceholderNote")
        note.setWordWrap(True)
        box.addWidget(note)

        self.gpu_holder_label = QLabel("GPU: —")
        self.gpu_holder_label.setObjectName("echeGpuHolder")
        self.gpu_holder_label.setWordWrap(True)
        box.addWidget(self.gpu_holder_label)

        btn_row = QHBoxLayout()
        self.install_placeholder_btn = QPushButton(btn_text)
        self.install_placeholder_btn.setObjectName("primary")
        self.install_placeholder_btn.setMinimumHeight(36)
        self.install_placeholder_btn.clicked.connect(self._eche_install)
        btn_row.addWidget(self.install_placeholder_btn)
        btn_row.addStretch(1)
        box.addLayout(btn_row)

        self.install_progress = QProgressBar()
        self.install_progress.setObjectName("echeInstallProgress")
        self.install_progress.setTextVisible(False)
        self.install_progress.setFixedHeight(8)
        self.install_progress.setVisible(False)
        box.addWidget(self.install_progress)
        self.install_status = QLabel("")
        self.install_status.setObjectName("echeInstallStatus")
        self.install_status.setWordWrap(True)
        self.install_status.setVisible(False)
        box.addWidget(self.install_status)
        box.addStretch(2)

        self._placeholder = frame
        self._root_layout.addWidget(frame, 1)
        last = getattr(self, "_last_install_result", None)
        if last and not getattr(self, "_install_busy", False):
            self._show_install_status(last)

    # ---- Host callbacks -----------------------------------------------
    def _window(self):
        host = self._host
        if host is not None:
            return host
        top = self.window()
        return top if top is not self else None

    def _eche_home(self) -> Path | None:
        win = self._window()
        host = getattr(win, "app_host", None)
        home = getattr(host, "home", None)
        if home is not None:
            return Path(home)
        fn = getattr(win, "_eche_home", None)
        if callable(fn):
            try:
                return Path(fn())
            except Exception:
                return None
        return None

    def _backend_root(self) -> Path | None:
        if self._mounted_root is not None:
            return self._mounted_root
        home = self._eche_home()
        if home is None:
            return None
        try:
            from waerhouse.eche.paths import active_backend

            return active_backend(home)
        except Exception:
            return None

    def _host_run_async(self, work, done) -> None:
        win = self._window()
        runner = getattr(win, "_run", None)
        if callable(runner):
            runner(work, done)
            return
        try:
            done(work())
        except Exception as exc:
            done({"ok": False, "error": str(exc)})

    def _host_read_settings(self) -> dict:
        win = self._window()
        client = getattr(win, "client", None)
        values: dict = {}
        secrets_set: dict = {}
        if client is not None and callable(getattr(client, "eche_settings_read", None)):
            row = dict(client.eche_settings_read() or {})
            values = dict(row.get("values") or {})
            secrets_set = dict(row.get("secrets_set") or {})
        wh_settings = {}
        if client is not None and callable(getattr(client, "get_settings", None)):
            try:
                wh_settings = dict(client.get_settings() or {})
            except Exception:
                wh_settings = {}
        runtime = _runtime_state(wh_settings, str(values.get("ollama_model") or ""))
        self._last_values = dict(values)
        return {"ok": True, "values": values, "secrets_set": secrets_set, "runtime": runtime}

    def _host_save_settings(self, eche_changes: dict, runtime_changes: dict) -> dict:
        win = self._window()
        client = getattr(win, "client", None)
        eche = dict(eche_changes or {})
        rt = dict(runtime_changes or {})
        notice = ""

        # Apply Waerhouse runtime toggle (eche_use_runtime / eche_runtime_previous)
        if rt and "enabled" in rt:
            enabled = bool(rt.get("enabled"))
            model = str(rt.get("model") or "").strip()
            previous = dict(rt.get("previous") or {})
            wh_patch: dict = {"eche_use_runtime": enabled}
            if enabled:
                if not previous:
                    previous = {
                        "provider_backend": str(self._last_values.get("provider_backend") or "cloud"),
                        "ollama_model": str(self._last_values.get("ollama_model") or ""),
                    }
                    wh_patch["eche_runtime_previous"] = previous
                eche["provider_backend"] = "ollama"
                if model:
                    eche["ollama_model"] = model
            elif previous:
                if previous.get("provider_backend"):
                    eche["provider_backend"] = str(previous["provider_backend"])
                if previous.get("ollama_model"):
                    eche["ollama_model"] = str(previous["ollama_model"])
                wh_patch["eche_runtime_previous"] = {}
            if client is not None and callable(getattr(client, "save_settings", None)):
                try:
                    client.save_settings(wh_patch)
                except Exception as exc:
                    return {"ok": False, "error": str(exc) or "Could not save runtime setting."}

        if eche and client is not None and callable(getattr(client, "eche_settings", None)):
            try:
                res = dict(client.eche_settings(eche) or {})
                notice = str(res.get("notice") or "")
            except Exception as exc:
                return {"ok": False, "error": str(exc) or "Could not save Eche settings."}

        if not notice and any(k in _RESTART_KEYS for k in eche):
            notice = RESTART_NOTICE

        fresh = self._host_read_settings()
        fresh["notice"] = notice or "Saved."
        return fresh

    def _host_list_models(self, slot_id: str, refresh: bool = False, typed_key: str = "") -> dict:
        win = self._window()
        client = getattr(win, "client", None)
        fn = getattr(client, "eche_models", None)
        if not callable(fn):
            return {"ok": True, "models": [], "error": ""}
        try:
            return dict(fn(slot_id, refresh=refresh, key=typed_key) or {})
        except Exception as exc:
            return {"ok": False, "models": [], "error": str(exc) or "Could not load models."}

    def _host_versions(self) -> dict:
        win = self._window()
        client = getattr(win, "client", None)
        active = ""
        rollback = ""
        installed = self._mounted_root is not None
        fn = getattr(client, "eche_versions", None)
        if callable(fn):
            try:
                row = dict(fn() or {})
                active = str(row.get("active") or row.get("commit") or "").strip()
                rollback = str(row.get("rollback") or row.get("previous") or "").strip()
                if "installed" in row:
                    installed = bool(row.get("installed"))
            except Exception:
                pass
        if not active or not rollback:
            status_fn = getattr(client, "eche_status", None)
            if callable(status_fn):
                try:
                    st = dict(status_fn() or {})
                    if not active:
                        active = str(st.get("commit") or st.get("active") or "").strip()
                    if not rollback:
                        rollback = str(st.get("previous") or st.get("rollback") or "").strip()
                    if st.get("installed"):
                        installed = True
                except Exception:
                    pass
        if not active or not rollback:
            home = self._eche_home()
            if home is not None:
                try:
                    from waerhouse.eche.paths import active_backend, current_file, previous_file

                    if not active:
                        cf = current_file(home)
                        if cf.is_file():
                            active = cf.read_text(encoding="utf-8").strip()
                    if not rollback:
                        pf = previous_file(home)
                        if pf.is_file():
                            rollback = pf.read_text(encoding="utf-8").strip()
                    if active_backend(home) is not None:
                        installed = True
                except Exception:
                    pass
        return {"active": active, "rollback": rollback, "installed": bool(active or installed)}

    def _host_gpu_holder(self) -> str:
        try:
            from waerhouse import gpu_resident, gpu_share

            if not gpu_share.enabled():
                return "GPU sharing with Eche: off"
            text = gpu_share.holder_line(own_rows=gpu_resident.collect())
            waiting = gpu_share.waiting_text()
            if waiting:
                text = (text + " · " if text else "") + waiting
            return redact(text or "GPU: —")
        except Exception:
            return "GPU: —"

    def _voice_runner(self):
        win = self._window()
        run = getattr(win, "_run", None)
        return run if callable(run) else None

    def _voice_request(self, action: str = "get", **fields) -> dict:
        win = self._window()
        client = getattr(win, "client", None)
        if action == "get":
            fn = getattr(client, "eche_voice_get", None)
            if callable(fn):
                return dict(fn() or {})
        else:
            fn = getattr(client, "eche_voice_set", None)
            if callable(fn):
                return dict(fn(action, **fields) or {})
        return {"ok": False, "error": "Voice settings aren't available here."}

    # ---- Process controls ---------------------------------------------
    def _call(self, fn, note: str) -> None:
        if not callable(fn):
            return
        win = self._window()
        runner = getattr(win, "_run", None)
        if callable(runner):
            runner(fn, lambda _row: self._poll())
        else:
            try:
                fn()
            except Exception as exc:
                if self._embedded is not None:
                    self._embedded.take_event({"event": "error", "data": {"message": f"{note}: {exc}"}})

    def _run(self) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        self._call(getattr(client, "eche_start", None), "Start failed")

    def _stop(self) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        self._call(getattr(client, "eche_stop", None), "Stop failed")

    def _send(self, command: str) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        fn = getattr(client, "eche_command", None)
        if callable(fn):
            self._call(lambda: fn(command), f"Command {command} failed")

    # ---- Install / Update / Rollback ----------------------------------
    def _refresh_versions(self) -> None:
        if self._embedded is None:
            return
        info = self._host_versions()
        setter = getattr(self._embedded, "set_hosted_version_info", None)
        if callable(setter):
            setter(info)
            return
        settings = self._embedded_settings()
        if settings is not None and hasattr(settings, "set_version_info"):
            settings.set_version_info(
                active=info.get("active", ""),
                rollback=info.get("rollback", ""),
                installed=bool(info.get("installed")),
            )

    def _eche_install(self) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        fn = getattr(client, "eche_install", None)
        if not callable(fn):
            return
        if getattr(self, "_install_busy", False):
            return  # a second click while an install runs does nothing
        self._install_busy = True
        self._show_install_status({"phase": "running", "line": "Checking latest version…", "percent": None})

        def started(row) -> None:
            row = row if isinstance(row, dict) else {}
            if str(row.get("phase") or "") in ("finished", "failed") and not row.get("already_running"):
                self._finish_install(row)
                return
            self._show_install_status(row if row.get("phase") == "running" else {"phase": "running", "line": "Checking latest version…"})
            self._start_install_poll()

        def failed(message) -> None:
            self._finish_install({"phase": "failed", "error": str(message or "") or "Eche could not be installed. Details in logs."})

        runner = getattr(win, "_run", None)
        if callable(runner):
            try:
                runner(fn, started, failed=failed)
                return
            except TypeError:
                pass
        try:
            started(fn())
        except Exception as exc:
            failed(str(exc))

    def _start_install_poll(self) -> None:
        timer = getattr(self, "_install_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(400)
            timer.timeout.connect(self._poll_install)
            self._install_timer = timer
        timer.start()

    def _poll_install(self) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        fn = getattr(client, "eche_install_status", None)
        if not callable(fn):
            return

        def got(row) -> None:
            if not isinstance(row, dict):
                return
            phase = str(row.get("phase") or "")
            if phase in ("finished", "failed"):
                self._finish_install(row)
            elif phase == "running":
                self._show_install_status(row)
            elif phase == "idle":
                self._finish_install({"phase": "finished", "line": "The install finished. Check the Eche tab.", "outcome": ""})

        self._host_run_async(fn, got)

    def _install_widgets(self):
        """(buttons, bar, label) on the placeholder, or None."""
        if self._placeholder is None or not hasattr(self, "install_progress"):
            return None
        try:
            return [self.install_placeholder_btn], self.install_progress, self.install_status
        except RuntimeError:
            return None

    def _embedded_settings(self):
        if self._embedded is None:
            return None
        return getattr(self._embedded, "settings_window", None)

    def _show_install_status(self, row: dict) -> None:
        phase = str(row.get("phase") or "")
        line = str(row.get("line") or "")
        percent = row.get("percent")
        running = phase == "running"
        widgets = self._install_widgets()
        if widgets is not None:
            buttons, bar, label = widgets
            for b in buttons:
                b.setEnabled(not running)
            bar.setVisible(running)
            if running:
                if isinstance(percent, (int, float)):
                    bar.setRange(0, 100)
                    bar.setValue(int(percent))
                else:
                    bar.setRange(0, 0)
            label.setVisible(bool(line))
            label.setText(line)
            color = ""
            if phase == "failed":
                color = DANGER_TEXT
            elif phase == "finished":
                color = SUCCESS_TEXT
            label.setStyleSheet(f"color: {color};" if color else "")
        if self._embedded is not None:
            setter = getattr(self._embedded, "set_hosted_install_status", None)
            if callable(setter):
                try:
                    setter(dict(row))
                    return
                except Exception:
                    pass
        settings = self._embedded_settings()
        setter = getattr(settings, "set_install_status", None)
        if callable(setter):
            try:
                setter(dict(row))
                return
            except Exception:
                pass
        if settings is not None:
            self._fallback_embedded_status(settings, row)

    def _fallback_embedded_status(self, settings, row: dict) -> None:
        """Older embedded Eche without set_install_status: add a bar and a line under its buttons."""
        phase = str(row.get("phase") or "")
        line = str(row.get("line") or "")
        percent = row.get("percent")
        running = phase == "running"
        buttons = [getattr(settings, n, None) for n in ("install_btn", "update_btn", "rollback_btn")]
        buttons = [b for b in buttons if b is not None]
        for b in buttons:
            b.setEnabled(not running)
        bar = getattr(self, "_embedded_bar", None)
        if bar is None or getattr(self, "_embedded_bar_owner", None) is not settings:
            if not buttons:
                return
            parent = buttons[0].parentWidget()
            layout = parent.layout() if parent is not None else None
            if layout is None:
                return
            bar = QProgressBar(parent)
            bar.setObjectName("echeInstallProgress")
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            label = QLabel("", parent)
            label.setObjectName("echeInstallStatus")
            label.setWordWrap(True)
            layout.addWidget(bar)
            layout.addWidget(label)
            self._embedded_bar = bar
            self._embedded_label = label
            self._embedded_bar_owner = settings
        label = self._embedded_label
        bar.setVisible(running)
        if running:
            if isinstance(percent, (int, float)):
                bar.setRange(0, 100)
                bar.setValue(int(percent))
            else:
                bar.setRange(0, 0)
        label.setVisible(bool(line))
        label.setText(line)
        color = DANGER_TEXT if phase == "failed" else (SUCCESS_TEXT if phase == "finished" else "")
        label.setStyleSheet(f"color: {color};" if color else "")

    def _eche_stop_and_update(self) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        stop_fn = getattr(client, "eche_stop", None)
        if not callable(stop_fn) or getattr(self, "_install_busy", False):
            return
        self._restart_after_install = True
        self._show_install_status({"phase": "running", "line": "Stopping Eche…", "percent": None})

        def _after_stop(res) -> None:
            if isinstance(res, dict) and res.get("ok") is False and res.get("error"):
                self._restart_after_install = False
                self._show_install_status({"phase": "failed", "line": f"Could not stop Eche: {res.get('error')}"})
                return
            self._eche_install()

        self._host_run_async(stop_fn, _after_stop)

    def _finish_install(self, row: dict) -> None:
        timer = getattr(self, "_install_timer", None)
        if timer is not None:
            timer.stop()
        self._install_busy = False
        restart = bool(getattr(self, "_restart_after_install", False))
        self._restart_after_install = False
        phase = str(row.get("phase") or "")
        outcome = str(row.get("outcome") or "")
        if phase == "failed":
            text = str(row.get("error") or row.get("line") or "Eche could not be installed. Details in logs.")
            self._show_install_status({"phase": "failed", "line": text})
            return
        text = str(row.get("line") or "Done")
        if outcome == "ok" and not text.startswith("Done"):
            text = "Done. " + text
        self._last_install_result = {"phase": "finished", "line": text, "outcome": outcome}
        if outcome == "current":
            self._show_install_status(self._last_install_result)
        else:
            self._after_backend_change()
            self._show_install_status(self._last_install_result)
        if restart:
            self._run()

    def _eche_rollback(self) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        fn = getattr(client, "eche_rollback", None)
        if not callable(fn):
            return
        self._host_run_async(fn, lambda _row: self._after_backend_change())

    def _after_backend_change(self) -> None:
        self._mount_embedded_gui(force=True)
        self._refresh_versions()
        self._load_saved()

    # ---- Sync & Polling -----------------------------------------------
    def _load_saved(self) -> None:
        settings = self._embedded_settings()
        if settings is None:
            return

        def _done(row):
            if not isinstance(row, dict) or self._embedded_settings() is None:
                return
            vals = dict(row.get("values") or {})
            secs = dict(row.get("secrets_set") or {})
            rt = row.get("runtime")
            self._embedded_settings().load_from_host(vals, secs, rt)

        self._host_run_async(self._host_read_settings, _done)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if not self._loaded_once:
            self._loaded_once = True
            self._load_saved()
            self._refresh_versions()
        self._poll()

    def _refresh_gpu_holder(self) -> None:
        text = self._host_gpu_holder()
        if self.gpu_holder_label is not None:
            try:
                self.gpu_holder_label.setText(text)
            except RuntimeError:
                pass

    def _poll(self) -> None:
        self._drain()
        self._refresh_gpu_holder()
        win = self._window()
        client = getattr(win, "client", None)
        fn = getattr(client, "eche_status", None)
        if callable(fn):
            try:
                status = dict(fn() or {})
                self._status = status
                ready = bool(status.get("ready") or status.get("running"))
                err = bool(status.get("error"))
                self._paint_dot(ready, err)
            except Exception:
                pass

    def _drain(self) -> None:
        win = self._window()
        host = getattr(win, "app_host", None)
        eche = getattr(host, "eche", None)
        if eche is None or not callable(getattr(eche, "events", None)):
            return
        q = eche.events()
        while True:
            try:
                event = q.get_nowait()
            except Exception:
                break
            self.take_event(event)

    def take_event(self, event: dict) -> None:
        if not isinstance(event, dict):
            return
        kind = str(event.get("event") or "")
        if kind == "ready":
            self._paint_dot(True, False)
        elif kind in ("error", "errors"):
            self._paint_dot(self._tab_ready, True)
        if self._embedded is not None:
            self._embedded.take_event(event)

    def _paint_dot(self, ready: bool, error: bool = False) -> None:
        self._tab_ready = bool(ready)
        self._tab_error = bool(error)
        color = DANGER_TEXT if error else (SUCCESS_TEXT if ready else "#6b7280")
        if isinstance(self.dot, QLabel):
            try:
                self.dot.setStyleSheet(f"background-color: {color}; border-radius: 4px;")
            except RuntimeError:
                pass
        self.sync_tab()

    def sync_tab(self) -> None:
        win = self._window()
        tabs = getattr(win, "main_tabs", None)
        page = getattr(win, "eche_page", None) or self
        if tabs is None:
            return
        idx = tabs.indexOf(page)
        if idx < 0:
            return
        if self._tab_error:
            mark = "!"
        elif self._tab_ready:
            mark = "●"
        else:
            mark = "○"
        label = f"Eche {mark}"
        if tabs.tabText(idx) != label:
            tabs.setTabText(idx, label)
        rail = getattr(win, "nav_rail", None)
        if rail is not None:
            rail.sync()
