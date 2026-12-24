"""Install Waerhouse for the current user."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

from . import python_env, registry
from .layout import (
    APP_NAME,
    ICON_NAME,
    INSTALLER_VERSION,
    LAUNCHER_NAME,
    MANIFEST_NAME,
    PAYLOAD_NAME,
    PUBLIC_BUILD_ENV,
    PUBLIC_BUILD_FILE,
    UNINSTALLER_NAME,
    bundle_dir,
    repo_root,
    shortcut_paths,
    user_data_dir,
)
from .payload import build_payload, extract_payload, read_meta
from .shortcuts import create_shortcut, quote_arg

Log = Callable[[str], None]
Progress = Callable[[int, str], None]


@dataclass
class InstallOptions:
    install_dir: str
    desktop_shortcut: bool = True
    start_menu_shortcut: bool = True
    public_build: bool = True  # public build by default: trading off
    launch_after: bool = False
    skip_packages: bool = False  # tests only
    allow_python_download: bool = True


def find_payload() -> Path | None:
    """The payload zip bundled in the frozen installer, or one built next to the sources."""
    for candidate in (bundle_dir() / PAYLOAD_NAME, bundle_dir() / "build" / PAYLOAD_NAME):
        if candidate.is_file():
            return candidate
    return None


def payload_source(log: Log):
    found = find_payload()
    if found is not None:
        log(f"Using bundled payload {found.name}")
        return found
    # Running from a source checkout: build the payload on the fly.
    repo = repo_root()
    if (repo / "waerhouse" / "__main__.py").is_file() and (repo / ".git").exists():
        out = bundle_dir() / "build" / PAYLOAD_NAME
        build_payload(repo, out, _extra_files())
        log("Built the payload from this checkout")
        return out
    raise RuntimeError("The installer does not contain the Waerhouse files.")


def _extra_files() -> dict[str, Path]:
    here = Path(__file__).resolve().parents[2]
    extra = {LAUNCHER_NAME: here / LAUNCHER_NAME}
    ico = here / "assets" / ICON_NAME
    if ico.is_file():
        extra[ICON_NAME] = ico
    return extra


def _inside(child: Path, parent: Path) -> bool:
    c = os.path.normcase(os.path.abspath(str(child)))
    p = os.path.normcase(os.path.abspath(str(parent)))
    return c == p or c.startswith(p.rstrip("\\/") + os.sep)


def check_install_dir(install_dir: Path) -> None:
    install_dir = Path(install_dir)
    if not str(install_dir).strip():
        raise RuntimeError("Choose an install folder.")
    data = user_data_dir()
    if _inside(install_dir, data):
        raise RuntimeError(
            f"{install_dir} is inside the Waerhouse data folder ({data}). Choose another folder."
        )
    if install_dir.exists():
        if not install_dir.is_dir():
            raise RuntimeError(f"{install_dir} is a file.")
        entries = [p.name for p in install_dir.iterdir()]
        if entries and not (install_dir / MANIFEST_NAME).is_file():
            # Allow an empty-ish folder only; never install over someone's files.
            raise RuntimeError(
                f"{install_dir} is not empty and is not an existing Waerhouse install. Choose an empty folder."
            )
    if _inside(data, install_dir):
        raise RuntimeError(f"The Waerhouse data folder ({data}) is inside {install_dir}. Choose another folder.")


def write_public_build(install_dir: Path, public: bool) -> Path:
    path = Path(install_dir) / PUBLIC_BUILD_FILE
    path.write_text(
        json.dumps({"public_build": bool(public), "env": PUBLIC_BUILD_ENV}, indent=2) + "\n", encoding="utf-8"
    )
    return path


def _copy_uninstaller(install_dir: Path, log: Log) -> Path | None:
    if getattr(sys, "frozen", False):
        dest = Path(install_dir) / UNINSTALLER_NAME
        try:
            shutil.copy2(sys.executable, dest)
            return dest
        except OSError as exc:
            log(f"Could not copy the uninstaller: {exc}")
            return None
    # Source run (tests): a .cmd that calls this installer with --uninstall.
    dest = Path(install_dir) / "Uninstall Waerhouse.cmd"
    runner = Path(__file__).resolve().parents[2] / "run_installer.py"
    dest.write_text(
        f'@echo off\r\n"{sys.executable}" "{runner}" --uninstall --install-dir "%~dp0." %*\r\n', encoding="utf-8"
    )
    return dest


class Installer:
    def __init__(self, log: Log | None = None, progress: Progress | None = None):
        self.log = log or (lambda m: None)
        self.progress = progress or (lambda p, m: None)

    def install(self, opts: InstallOptions) -> bool:
        install_dir = Path(opts.install_dir).expanduser()
        try:
            self.progress(2, "Checking the install folder...")
            check_install_dir(install_dir)
            install_dir.mkdir(parents=True, exist_ok=True)
            upgrading = (install_dir / MANIFEST_NAME).is_file()
            if upgrading:
                self.log("An existing Waerhouse install was found. Updating it.")

            self.progress(6, "Copying Waerhouse files...")
            source = payload_source(self.log)
            meta = read_meta(source)
            written = extract_payload(source, install_dir)
            launcher = install_dir / LAUNCHER_NAME
            if not launcher.is_file():
                shutil.copy2(Path(__file__).resolve().parents[2] / LAUNCHER_NAME, launcher)
                written.append(LAUNCHER_NAME)
            self.log(f"Copied {len(written)} files (no models)")

            self.progress(15, "Setting the public build...")
            write_public_build(install_dir, opts.public_build)
            self.log(
                f"{PUBLIC_BUILD_ENV} will be {'1 (public build, trading off)' if opts.public_build else '0'}"
            )

            self.progress(20, "Preparing Python...")
            env = python_env.prepare_python(install_dir, self.log, allow_download=opts.allow_python_download)
            python_env.write_env_record(install_dir, env)

            if not opts.skip_packages:
                self.progress(35, "Installing Python packages. This can take a few minutes...")
                python_env.install_requirements(env, install_dir, self.log)
                self.progress(80, "Checking the install...")
                if not python_env.check_app_imports(env, install_dir, self.log):
                    raise RuntimeError("Waerhouse was installed but could not be imported. See the log.")

            self.progress(86, "Creating shortcuts...")
            icon = install_dir / ICON_NAME
            pythonw = env.pythonw if env.pythonw.is_file() else env.python
            args = quote_arg(launcher)
            links = shortcut_paths()
            created: list[str] = []
            if opts.desktop_shortcut:
                if create_shortcut(links["desktop"], pythonw, args, install_dir, APP_NAME, icon):
                    created.append(str(links["desktop"]))
                else:
                    self.log("Could not create the desktop shortcut.")
            if opts.start_menu_shortcut:
                if create_shortcut(links["start_menu"], pythonw, args, install_dir, APP_NAME, icon):
                    created.append(str(links["start_menu"]))
                else:
                    self.log("Could not create the Start menu shortcut.")

            self.progress(92, "Registering the uninstaller...")
            uninstaller = _copy_uninstaller(install_dir, self.log)
            if uninstaller and opts.start_menu_shortcut:
                if create_shortcut(
                    links["uninstall"], uninstaller, "--uninstall", install_dir, f"Uninstall {APP_NAME}", icon
                ):
                    created.append(str(links["uninstall"]))
            version = str(meta.get("app_version") or INSTALLER_VERSION)
            if uninstaller and registry.register_uninstall(install_dir, uninstaller, version, icon if icon.is_file() else None):
                self.log("Added Waerhouse to Apps & features")

            manifest = {
                "app": APP_NAME,
                "version": version,
                "installer_version": INSTALLER_VERSION,
                "commit": meta.get("commit", ""),
                "install_dir": str(install_dir),
                "installed_at": time.time(),
                "public_build": bool(opts.public_build),
                "python": env.to_dict(),
                "files": written,
                "shortcuts": created,
                "uninstaller": str(uninstaller) if uninstaller else "",
                "options": asdict(opts),
            }
            (install_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            if opts.launch_after:
                launch_installed(install_dir, env)
            self.progress(100, "Waerhouse is installed")
            self.log("[SUCCESS] Waerhouse installed to " + str(install_dir))
            return True
        except Exception as exc:
            self.log(f"[ERROR] {exc}")
            self.progress(-1, f"Install failed: {exc}")
            return False


def launch_installed(install_dir: Path, env=None) -> None:
    import subprocess

    install_dir = Path(install_dir)
    env = env or python_env.existing_env(install_dir)
    if env is None:
        return
    pythonw = env.pythonw if env.pythonw.is_file() else env.python
    subprocess.Popen(
        [str(pythonw), str(install_dir / LAUNCHER_NAME)],
        cwd=str(install_dir),
        **python_env.hidden_kwargs(),
    )
