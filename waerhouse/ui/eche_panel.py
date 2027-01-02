"""Eche tab: hosts the embedded standalone Eche GUI inside Waerhouse."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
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


def _load_eche_hosted_module(backend_root: Path):
    """Import gui.hosted from the given Eche backend root, reloading if the root changed."""
    root_str = str(Path(backend_root).resolve())
    loaded_root = getattr(_load_eche_hosted_module, "_loaded_root", None)
    if loaded_root != root_str:
        # Remove stale Eche gui/core modules when switching backend versions.
        for mod_name in list(sys.modules):
            if mod_name == "gui" or mod_name.startswith("gui.") or mod_name == "core" or mod_name.startswith("core."):
                sys.modules.pop(mod_name, None)
        if root_str in sys.path:
            sys.path.remove(root_str)
        sys.path.insert(0, root_str)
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

        # Fallback attributes when embedded GUI is not yet mounted
        self.dot = QLabel("")
        self.dot.setObjectName("StatusDot")
        self.dot.setFixedSize(8, 8)
        self.title_dot = self.dot
        self.settings_form = None
        self.gpu_holder_label = QLabel("GPU: —")
        self.gpu_holder_label.setObjectName("echeGpuHolder")
        self.gpu_label = QLabel("GPU queue: —")
        self.gpu_label.setObjectName("echeGpuQueue")
        self.dm_btn = None
        self.run_btn = None
        self.stop_btn = None
        self.reasoning_toggle = None
        self.backend_label = None
        self.default_tools = None
        self.admin_tools = None

        self._mount_embedded_gui()

        self._timer = QTimer(self)
        self._timer.setInterval(10_000)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._paint_dot(False)
        self._refresh_gpu_holder()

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
        while self._root_layout.count():
            item = self._root_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._embedded = None
        self._placeholder = None
        self._mounted_root = None

    def _mount_embedded_gui(self) -> bool:
        gui_root, missing = self._resolve_gui_root()
        if gui_root is not None and self._mounted_root == gui_root and self._embedded is not None:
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
            hosted_mod = _load_eche_hosted_module(gui_root)
            adapter = hosted_mod.HostAdapter(
                start_bot=self._run,
                stop_bot=self._stop,
                send_command=self._send,
                open_dm=self._open_dm,
                read_settings=self._host_read_settings,
                save_settings=self._host_save_settings,
                list_models=self._host_list_models,
                voice_request=self._voice_request,
                voice_runner=self._voice_runner(),
                install_backend=self._eche_install,
                update_backend=self._eche_install,
                rollback_backend=self._eche_rollback,
                refresh_versions=self._host_versions,
                refresh_gpu_holder=self._host_gpu_holder,
                backend_root=self._backend_root,
                run_async=self._host_run_async,
            )
            widget = hosted_mod.create_embedded_widget(adapter, parent=self)
        except Exception as exc:
            self._build_placeholder("error", str(exc))
            return False

        self._embedded = widget
        self._mounted_root = gui_root
        self._root_layout.addWidget(widget, 1)

        # Expose standard attributes for MainWindow, EcheDrawer, and tests
        self.dot = widget.dot
        self.title_dot = widget.dot
        self.run_btn = widget.run_button
        self.stop_btn = widget.stop_button
        self.dm_btn = widget.dm_btn
        self.reasoning_toggle = widget.reasoning_toggle
        self.backend_label = widget.backend_label
        self.settings_form = widget.settings_window
        self.default_tools = widget.default_tools_box
        self.admin_tools = widget.admin_tools_box
        if widget._hosted_status is not None:
            self.gpu_holder_label = widget._hosted_status.gpu_holder_label
            self.gpu_label = widget._hosted_status.gpu_label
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
        box.addStretch(2)

        self._placeholder = frame
        self.settings_form = None
        self._root_layout.addWidget(frame, 1)

    @property
    def _feed_pop(self):
        return getattr(self._embedded, "_feed_pop", None) if self._embedded is not None else None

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
        self._refresh_backend(fresh.get("values") or {})
        self._sync_quick_reasoning(fresh.get("values") or {})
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
        fn = getattr(client, "eche_versions", None)
        if not callable(fn):
            return {"active": "", "rollback": "", "installed": self._mounted_root is not None}
        try:
            row = dict(fn() or {})
        except Exception:
            row = {}
        active = str(row.get("active") or "")
        rollback = str(row.get("rollback") or "")
        return {"active": active, "rollback": rollback, "installed": bool(active or self._mounted_root)}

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

    def _open_dm(self) -> None:
        win = self._window()
        fn = getattr(win, "open_eche_dm", None)
        if callable(fn):
            fn()

    # ---- Install / Update / Rollback ----------------------------------
    def _refresh_versions(self) -> None:
        if self._embedded is None or self._embedded.settings_window is None:
            return
        info = self._host_versions()
        self._embedded.settings_window.set_version_info(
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
        self._host_run_async(fn, lambda _row: self._after_backend_change())

    def _eche_rollback(self) -> None:
        win = self._window()
        client = getattr(win, "client", None)
        fn = getattr(client, "eche_rollback", None)
        if not callable(fn):
            return
        self._host_run_async(fn, lambda _row: self._after_backend_change())

    def _after_backend_change(self) -> None:
        self._mount_embedded_gui()
        self._refresh_versions()
        self._load_saved()

    # ---- Sync & Polling -----------------------------------------------
    def _refresh_backend(self, values: dict | None = None) -> None:
        if self._embedded is None:
            return
        vals = values if values is not None else self._last_values
        backend = str(vals.get("provider_backend") or "cloud").strip().lower()
        label = _BACKEND_NAMES.get(backend, backend or "Groq")
        model_key = {
            "cloud": "cloud_model",
            "ollama": "ollama_model",
            "openrouter": "openrouter_model",
            "xai": "xai_model",
            "meta": "meta_model",
            "gemini": "gemini_model",
            "llamacpp": "llamacpp_model",
        }.get(backend, "cloud_model")
        model = str(vals.get(model_key) or "").strip()
        self._embedded.set_hosted_backend_label(f"{label} · {model}" if model else label)

    def _sync_quick_reasoning(self, values: dict | None = None) -> None:
        if self._embedded is None or not hasattr(self._embedded, "reasoning_toggle"):
            return
        vals = values if values is not None else self._last_values
        backend = str(vals.get("provider_backend") or "cloud").strip().lower()
        rkey = {
            "cloud": "cloud_reasoning",
            "ollama": "ollama_reasoning",
            "openrouter": "openrouter_reasoning",
            "xai": "xai_reasoning",
            "meta": "meta_reasoning",
            "gemini": "cloud_reasoning",
            "llamacpp": "ollama_reasoning",
        }.get(backend, "cloud_reasoning")
        on = str(vals.get(rkey) or "").strip().lower() in ("1", "true", "yes", "on")
        box = self._embedded.reasoning_toggle
        if box.isChecked() != on:
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)

    def _load_saved(self) -> None:
        if self._embedded is None or self._embedded.settings_window is None:
            return

        def _done(row):
            if not isinstance(row, dict) or self._embedded is None:
                return
            vals = dict(row.get("values") or {})
            secs = dict(row.get("secrets_set") or {})
            rt = row.get("runtime")
            self._embedded.settings_window.load_from_host(vals, secs, rt)
            self._refresh_backend(vals)
            self._sync_quick_reasoning(vals)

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
        if self._embedded is not None:
            self._embedded.set_hosted_gpu_holder(text)
        else:
            self.gpu_holder_label.setText(text)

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
        if self.dot is not None:
            self.dot.setStyleSheet(f"background-color: {color}; border-radius: 4px;")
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
