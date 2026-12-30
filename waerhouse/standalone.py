"""Standalone apps behind Waerhouse tabs: drag a tab out of the window to open its app.

The decision and launch-description logic lives here (no Qt) so it is easy to test.
The desktop UI (waerhouse.ui.tab_popout) calls into this module.

An extension declares its standalone app with a ``standalone`` object in its manifest::

    "standalone": {
      "launch": ["{pythonw}", "{dir}/launch_app.pyw"],
      "cwd": "{dir}",
      "detect": ["{dir}/launch_app.pyw"],
      "install_url": "https://example.com/download",
      "repo": "owner/name",
      "private": true
    }

Placeholders: ``{pythonw}`` (a windowless Python), ``{dir}`` (the app folder) and ``{home}``
(the Waerhouse data folder). ``detect`` lists paths that must all exist for the app to count
as installed; when omitted, the program or script being launched is checked instead.
Launch commands never go through a shell; .bat/.cmd files and python.exe are refused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from waerhouse.winproc import hidden_kwargs

# Drag-out outcomes
SNAP_BACK = "snap_back"          # the tab has no standalone app
LAUNCH = "launch"                # the standalone app is installed: start it
OFFER_INSTALL = "offer_install"  # the standalone app is not installed: offer to download it
ALREADY_OUT = "already_out"      # already popped out

_BLOCKED_SUFFIXES = {".bat", ".cmd", ".ps1", ".vbs"}
ECHE_INSTALLER_URL = "https://github.com/sevinOG/eche/raw/main/eche_installer/final/Eche-Installer.exe"


def pythonw_executable() -> str:
    """A windowless Python interpreter. Never python.exe on Windows."""
    exe = str(sys.executable or "python")
    if os.name == "nt":
        cut = max(exe.rfind("\\"), exe.rfind("/"))
        sibling = exe[: cut + 1] + "pythonw.exe"
        if os.path.isfile(sibling):
            return sibling
        if exe.lower().endswith("python.exe"):
            return sibling
    return exe


def _home() -> str:
    try:
        from waerhouse.paths import data_dir

        return str(data_dir())
    except Exception:
        return ""


def _expand(value: str, *, app_dir: str) -> str:
    text = str(value or "")
    text = text.replace("{pythonw}", pythonw_executable())
    text = text.replace("{dir}", app_dir)
    text = text.replace("{home}", _home())
    text = os.path.expandvars(text)
    if text.startswith("~"):
        text = os.path.expanduser(text)
    return text


def safe_install_url(url: str) -> str:
    """Only plain http(s) URLs without embedded credentials are ever opened."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return ""
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return ""
    if parts.username or parts.password or "@" in parts.netloc:
        return ""
    return raw


def _repo_url(repo: str) -> str:
    repo = str(repo or "").strip().strip("/")
    if repo.count("/") != 1:
        return ""
    if not all(p and p not in {".", ".."} for p in repo.split("/")):
        return ""
    if not all(ch.isalnum() or ch in "-_./" for ch in repo):
        return ""
    return f"https://github.com/{repo}"


@dataclass
class StandaloneSpec:
    """How to find, start and install the standalone app behind one tab."""

    key: str
    label: str
    launch: tuple[str, ...] = ()
    cwd: str = ""
    detect: tuple[str, ...] = ()
    install_url: str = ""
    repo: str = ""
    private: bool = False
    installer: str = ""   # "eche": reuse Waerhouse's own Eche installer
    app_dir: str = ""
    builtin: str = ""     # "eche": start the Waerhouse-managed Eche through the host
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_launch(self) -> list[str]:
        argv = [_expand(part, app_dir=self.app_dir) for part in self.launch]
        if argv and os.name == "nt" and Path(argv[0]).name.lower() == "python.exe":
            argv[0] = argv[0][: -len("python.exe")] + "pythonw.exe"
        return argv

    def resolved_cwd(self) -> str:
        return _expand(self.cwd, app_dir=self.app_dir) if self.cwd else self.app_dir

    def launch_problem(self) -> str:
        """'' when the launch command is acceptable, else a short reason."""
        if self.builtin:
            return ""
        argv = self.resolved_launch()
        if not argv:
            return "No launch command is configured."
        for part in argv:
            if Path(part).suffix.lower() in _BLOCKED_SUFFIXES:
                return "Standalone apps start directly, never through a .bat file."
        return ""

    def _path(self, item: str) -> Path:
        path = Path(_expand(item, app_dir=self.app_dir))
        if not path.is_absolute() and self.app_dir:
            path = Path(self.app_dir) / path
        return path

    def installed(self) -> bool:
        if self.builtin == "eche":
            return eche_managed_installed()
        checks = list(self.detect)
        if not checks:
            for part in self.resolved_launch():
                name = Path(part).name.lower()
                if name.startswith("python") or part.startswith("-") or part == "-m":
                    continue
                checks.append(part)
                break
        if not checks:
            return False
        return all(self._path(item).exists() for item in checks)

    def download_url(self) -> str:
        return safe_install_url(self.install_url) or _repo_url(self.repo)

    def can_auto_install(self) -> bool:
        if self.installer == "eche":
            return True
        if self.private:
            return False
        return bool(_repo_url(self.repo)) and self.installer in ("", "github")


def standalone_from_manifest(
    data: Any, *, key: str, label: str, base_dir: Path | str | None = None
) -> StandaloneSpec | None:
    """Parse a manifest ``standalone`` object. None when absent or unusable."""
    if data is True:
        data = {}
    if not isinstance(data, dict):
        return None

    def _list(value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return ()
        return tuple(str(p) for p in value if str(p).strip())

    launch = _list(data.get("launch"))
    detect = _list(data.get("detect"))
    if not launch and not detect:
        return None
    base = Path(base_dir) if base_dir else None
    app_dir = str(data.get("dir") or "").strip()
    if app_dir:
        p = Path(os.path.expandvars(app_dir)).expanduser()
        if not p.is_absolute() and base is not None:
            p = base / p
        app_dir = str(p)
    elif base is not None:
        app_dir = str(base)
    return StandaloneSpec(
        key=key,
        label=label,
        launch=launch,
        cwd=str(data.get("cwd") or ""),
        detect=detect,
        install_url=str(data.get("install_url") or ""),
        repo=str(data.get("repo") or ""),
        private=bool(data.get("private", False)),
        installer=str(data.get("installer") or ""),
        app_dir=app_dir,
        extra={"ref": str(data.get("ref") or "main")},
    )


# --- Built-in standalones ---------------------------------------------------------------

def eche_managed_installed() -> bool:
    try:
        from waerhouse.eche.paths import active_backend, active_python
        from waerhouse.paths import data_dir

        home = data_dir()
        return active_backend(home) is not None and active_python(home) is not None
    except Exception:
        return False


def eche_spec() -> StandaloneSpec:
    """The Eche tab.

    Popping the Eche tab out opens Eche's own window from Waerhouse's managed install
    (see waerhouse.eche.gui_app). The old standalone folder %LOCALAPPDATA%\\Eche is never used.
    """
    return StandaloneSpec(
        key="eche",
        label="Eche",
        installer="eche",
        builtin="eche",
        install_url=ECHE_INSTALLER_URL,
        repo="sevinOG/eche",
    )


def _trade_app_dir(ext: Any) -> str:
    """Find the Trade app folder (the one holding launch_trade.pyw)."""
    override = os.environ.get("TRADE_APP_DIR", "").strip()
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    source = getattr(ext, "source_dir", None)
    if source:
        candidates.append(Path(source))
    mobile_dir = getattr(ext, "mobile_dir", None)
    if mobile_dir:
        md = Path(mobile_dir)
        candidates += [md.parent.parent, md.parent]
    try:
        spec = importlib.util.find_spec("trade")
        if spec is not None and spec.origin:
            candidates.append(Path(spec.origin).resolve().parent.parent)
    except Exception:
        pass
    home = Path.home()
    candidates += [home / "Trade", home / "trade"]
    for folder in candidates:
        try:
            if (folder / "launch_trade.pyw").is_file():
                return str(folder)
        except OSError:
            continue
    return str(candidates[0]) if candidates else str(home / "Trade")


def trade_fallback_spec(ext: Any) -> StandaloneSpec:
    """Used for the Trade extension until its own manifest declares ``standalone``.

    Trade's GUI launcher is launch_trade.pyw, started with pythonw so no console opens.
    """
    return StandaloneSpec(
        key="trade",
        label=str(getattr(ext, "label", "") or "Trade"),
        launch=("{pythonw}", "{dir}/launch_trade.pyw"),
        cwd="{dir}",
        detect=("{dir}/launch_trade.pyw",),
        repo="sevinOG/trade",
        private=False,
        installer="github",
        app_dir=_trade_app_dir(ext),
    )


def spec_for_extension(ext: Any) -> StandaloneSpec | None:
    declared = getattr(ext, "standalone", None)
    if isinstance(declared, StandaloneSpec):
        return declared
    key = str(getattr(ext, "id", "") or "")
    label = str(getattr(ext, "label", "") or key.title())
    parsed = standalone_from_manifest(
        declared, key=key, label=label, base_dir=getattr(ext, "source_dir", None)
    )
    if parsed is not None:
        return parsed
    if key == "trade":
        return trade_fallback_spec(ext)
    return None


def spec_for_tab(key: str, extensions: dict[str, Any] | None = None) -> StandaloneSpec | None:
    if key == "eche":
        return eche_spec()
    ext = (extensions or {}).get(key)
    if ext is None:
        return None
    return spec_for_extension(ext)


def decide_drag_out(
    spec: StandaloneSpec | None, *, installed: bool | None = None, already_out: bool = False
) -> str:
    """What releasing a dragged tab outside the Waerhouse window should do."""
    if spec is None:
        return SNAP_BACK
    if already_out:
        return ALREADY_OUT
    is_installed = spec.installed() if installed is None else bool(installed)
    return LAUNCH if is_installed else OFFER_INSTALL


def launch_kwargs(cwd: str = "") -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if cwd and Path(cwd).is_dir():
        kwargs["cwd"] = cwd
    kwargs.update(hidden_kwargs())  # CREATE_NO_WINDOW + SW_HIDE on Windows
    if os.name != "nt":
        kwargs["start_new_session"] = True
    return kwargs


def launch_standalone(spec: StandaloneSpec, *, popen: Callable[..., Any] | None = None) -> Any:
    """Start a standalone app with no console window. Returns the process handle."""
    problem = spec.launch_problem()
    if problem:
        raise RuntimeError(problem)
    runner = popen or subprocess.Popen
    proc = runner(spec.resolved_launch(), **launch_kwargs(spec.resolved_cwd()))
    try:
        from waerhouse.proc_children import note_child

        note_child(getattr(proc, "pid", 0), f"standalone-{spec.key}")
    except Exception:
        pass
    return proc


# --- Tab order --------------------------------------------------------------------------

def order_file() -> Path:
    from waerhouse.paths import data_dir

    return data_dir() / "ui_tab_order.json"


def load_tab_order(path: Path | None = None) -> list[str]:
    try:
        raw = json.loads((path or order_file()).read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw, dict):
        raw = raw.get("order")
    if not isinstance(raw, list):
        return []
    return [str(k) for k in raw if isinstance(k, str) and k]


def save_tab_order(order: list[str], path: Path | None = None) -> None:
    target = path or order_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({"order": list(order)}, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def merge_tab_order(default_order: list[str], saved: list[str] | None) -> list[str]:
    """Saved order first (only tabs that still exist), then tabs that are new since the order
    was saved, in their default order, just above Settings (or at the end). Unknown or
    duplicate saved keys are ignored."""
    present = list(dict.fromkeys(default_order))
    result: list[str] = []
    for key in saved or ():
        key = str(key)
        if key in present and key not in result:
            result.append(key)
    if not result:
        return present
    missing = [k for k in present if k not in result]
    if not missing:
        return result
    if "settings" in result and "settings" not in missing:
        at = result.index("settings")
        result[at:at] = missing
    else:
        result.extend(missing)
    return result


def keep_absent_keys(new_visible: list[str], previous_saved: list[str] | None) -> list[str]:
    """Keep the remembered place of tabs that are missing right now (e.g. Media switched off)."""
    saved = [str(k) for k in (previous_saved or ())]
    out = list(dict.fromkeys(new_visible))
    for i, key in enumerate(saved):
        if key in out:
            continue
        anchor = None
        for prev in reversed(saved[:i]):
            if prev in out:
                anchor = prev
                break
        out.insert(out.index(anchor) + 1 if anchor is not None else 0, key)
    return out
