"""Windowless start for Waerhouse.

``Waerhouse.exe`` is this module frozen with PyInstaller (``--noconsole``). It does not
bundle the app. It starts ``.venv\\Scripts\\pythonw.exe -m waerhouse`` in the folder the
exe sits in, with no console, and that process owns the window and the tray.

``pythonw -m waerhouse.desktop_boot`` does the same thing when the exe has not been built.
``--console`` starts ``python.exe`` in a new console instead. ``--restart`` and ``--stop``
kill the running tree (the app, and the llama-server / Eche / worker pids it recorded)
and, for restart, start it hidden again.

Nothing in this module prints an API key, a token, or a child command line.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from waerhouse.paths import data_dir
from waerhouse.proc_children import _image_matches, kill_recorded, kill_tree
from waerhouse.winproc import hidden_kwargs

CREATE_NEW_CONSOLE = 0x00000010
CREATE_NEW_PROCESS_GROUP = 0x00000200
_INSTANCE = "instance.json"
_SHOW = {"fn": None, "pending": False}
_STATE = {"sock": None, "mutex": None, "token": ""}


def install_root() -> Path:
    """The Waerhouse folder: the exe's directory when frozen, else the repo root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _instance_path(home: Path | None = None) -> Path:
    folder = Path(home) if home is not None else data_dir()
    run = folder / "run"
    run.mkdir(parents=True, exist_ok=True)
    return run / _INSTANCE


def read_instance(home: Path | None = None) -> dict | None:
    try:
        data = json.loads(_instance_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        pid = int(data.get("pid") or 0)
        port = int(data.get("port") or 0)
    except (TypeError, ValueError):
        return None
    token = str(data.get("token") or "")
    if pid <= 0 or not (1 <= port <= 65535) or not token:
        return None
    return {"pid": pid, "port": port, "token": token}


def _publish(pid: int, port: int, token: str, home: Path | None = None) -> None:
    path = _instance_path(home)
    payload = json.dumps({"pid": int(pid), "port": int(port), "token": token})
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def _boot_log(message: str) -> None:
    """A fixed phrase, optionally with a pid. Never a command line or a secret."""
    try:
        folder = data_dir() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(folder / "desktop.log", "a", encoding="utf-8") as handle:
            handle.write(f"{stamp} {message}\n")
    except OSError:
        pass


def pid_alive(pid: int) -> bool:
    """True when ``pid`` is still running. On Windows this does not use os.kill (that terminates)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and int(code.value) == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    else:
        return True


def wait_until_dead(pid: int, timeout: float = 45.0) -> bool:
    deadline = time.time() + float(timeout)
    while time.time() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.2)
    return not pid_alive(pid)


def focus_existing(home: Path | None = None, *, alive=None) -> bool:
    """Ask the running instance to show its window. True when that instance got the request."""
    row = read_instance(home)
    if row is None:
        return False
    check = pid_alive if alive is None else alive
    if row["pid"] == os.getpid() or not check(row["pid"]):
        return False
    try:
        with socket.create_connection(("127.0.0.1", row["port"]), timeout=1.5) as conn:
            conn.sendall(f"SHOW {row['token']}\n".encode("ascii"))
            conn.shutdown(socket.SHUT_WR)
            conn.settimeout(1.5)
            conn.recv(16)
        _boot_log(f"focused pid={row['pid']}")
        return True
    except OSError:
        return False


def _accept_loop(sock: socket.socket, token: str) -> None:
    while True:
        try:
            conn, _addr = sock.accept()
        except socket.timeout:
            continue
        except OSError:
            return
        try:
            conn.settimeout(2)
            data = b""
            while b"\n" not in data and len(data) < 80:
                chunk = conn.recv(80)
                if not chunk:
                    break
                data += chunk
            if data.decode("ascii", "replace").strip() == f"SHOW {token}":
                fn = _SHOW["fn"]
                if fn is None:
                    _SHOW["pending"] = True
                else:
                    fn()
                conn.sendall(b"OK\n")
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass


def serve_instance(pid: int | None = None, home: Path | None = None) -> bool:
    """Listen for SHOW and publish this pid. Closes a previous listener in this process."""
    release_instance(home=home, pid=pid)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        sock.listen(5)
        sock.settimeout(0.5)
    except OSError:
        sock.close()
        _boot_log("could not listen for a second launch")
        return False
    port = int(sock.getsockname()[1])
    token = secrets.token_hex(16)
    me = os.getpid() if pid is None else int(pid)
    try:
        _publish(me, port, token, home)
    except OSError:
        sock.close()
        return False
    _STATE["sock"] = sock
    _STATE["token"] = token
    thread = threading.Thread(target=_accept_loop, args=(sock, token), name="waerhouse-instance", daemon=True)
    thread.start()
    return True


def attach_show(fn) -> None:
    """GUI thread registers this. A SHOW that arrived during startup is delivered now."""
    _SHOW["fn"] = fn
    if _SHOW["pending"]:
        _SHOW["pending"] = False
        fn()


def release_instance(home: Path | None = None, pid: int | None = None) -> None:
    sock = _STATE.get("sock")
    _STATE["sock"] = None
    if sock is not None:
        try:
            sock.close()
        except OSError:
            pass
    me = os.getpid() if pid is None else int(pid)
    path = _instance_path(home)
    row = read_instance(home)
    if row is not None and row["pid"] == me:
        try:
            path.unlink()
        except OSError:
            pass


def _acquire_mutex() -> str:
    """'owner' if this process created the mutex, 'busy' if another holds it, 'skip' off Windows."""
    if os.name != "nt":
        return "skip"
    if _STATE.get("mutex"):
        return "owner"
    import ctypes

    kernel = ctypes.windll.kernel32
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel.CreateMutexW(None, False, "Local\\WaerhouseDesktopSingleton")
    error = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else kernel.GetLastError()
    if not handle:
        return "skip"
    _STATE["mutex"] = handle
    if int(error) == 183:  # ERROR_ALREADY_EXISTS
        return "busy"
    return "owner"


def claim_instance() -> bool:
    """True if this process should open the window. False if another instance was focused.

    A restart sets ``WAERHOUSE_REPLACE_PID``. This process waits until that pid is gone
    instead of focusing it, then takes the instance. If the old process never exits,
    this one exits too (no second copy).
    """
    replace = os.environ.pop("WAERHOUSE_REPLACE_PID", "").strip()
    if replace.isdigit():
        timeout = float(os.environ.get("WAERHOUSE_REPLACE_TIMEOUT") or 45)
        if not wait_until_dead(int(replace), timeout):
            _boot_log("previous process did not exit")
            return False
    held = _acquire_mutex()
    if held == "busy":
        for _ in range(25):
            if focus_existing():
                return False
            time.sleep(0.1)
        _boot_log("already running; could not focus the window")
        return False
    row = read_instance()
    if row is not None and row["pid"] != os.getpid() and pid_alive(row["pid"]):
        if focus_existing():
            return False
        _boot_log("already running; could not focus the window")
        return False
    return serve_instance()


def python_for(console: bool, root: Path | None = None) -> Path:
    """pythonw for a hidden start, python.exe for a console. Raises FileNotFoundError."""
    root = install_root() if root is None else Path(root)
    if os.name == "nt":
        folder = root / ".venv" / "Scripts"
        name = "python.exe" if console else "pythonw.exe"
        other = "pythonw.exe" if console else "python.exe"
        preferred = folder / name
        fallback = folder / other
    else:
        preferred = root / ".venv" / "bin" / "python"
        fallback = preferred
    if preferred.is_file():
        return preferred
    if not getattr(sys, "frozen", False):
        exe = Path(sys.executable)
        if os.name == "nt" and exe.suffix.lower() == ".exe":
            sibling_name = "python.exe" if console else "pythonw.exe"
            sibling = exe.with_name(sibling_name)
            if sibling.is_file():
                return sibling
        if exe.is_file() and exe.name.lower().startswith("python"):
            return exe
    if fallback.is_file() and fallback != preferred:
        return fallback
    raise FileNotFoundError(name if os.name == "nt" else "python")


def _stdio(console: bool, windows: bool):
    """Hidden starts append to logs/desktop.log. A console start inherits the new console."""
    if console or not windows:
        return None, None
    folder = data_dir() / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    handle = open(folder / "desktop.log", "ab", buffering=0)
    return handle, handle


def spawn_app(*, console: bool = False, replace_pid: int | None = None, python: Path | None = None,
              popen=None, root: Path | None = None, nt: bool | None = None) -> int:
    """Start ``-m waerhouse``. Returns the child pid. The child is not waited on.

    Hidden: CREATE_NO_WINDOW, stdout and stderr to logs/desktop.log.
    Console: CREATE_NEW_CONSOLE, stdio attached to that console.
    ``replace_pid`` tells the child to wait until that process exits before it claims the instance.
    """
    windows = os.name == "nt" if nt is None else nt
    program = Path(python) if python is not None else python_for(console, root)
    if not program.is_file():
        raise FileNotFoundError(program.name)
    argv = [str(program), "-m", "waerhouse"]
    if console:
        argv.append("--console")
    env = None
    if replace_pid:
        env = os.environ.copy()
        env["WAERHOUSE_REPLACE_PID"] = str(int(replace_pid))
        env.pop("WAERHOUSE_REPLACE_TIMEOUT", None)
    kwargs: dict = {
        "cwd": str(install_root() if root is None else root),
        "stdin": subprocess.DEVNULL,
        "env": env,
        "close_fds": True,
    }
    if windows and console:
        kwargs["creationflags"] = CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP
    elif windows:
        hidden = hidden_kwargs(True)
        kwargs["creationflags"] = int(hidden.get("creationflags") or 0) | CREATE_NEW_PROCESS_GROUP
        if hidden.get("startupinfo") is not None:
            kwargs["startupinfo"] = hidden["startupinfo"]
    out, err = _stdio(console, windows)
    if out is not None:
        kwargs["stdout"] = out
        kwargs["stderr"] = err
    try:
        proc = (popen or subprocess.Popen)(argv, **kwargs)
    except OSError as exc:
        _boot_log(f"start failed {type(exc).__name__}")
        raise
    finally:
        if out is not None and out is err:
            try:
                out.close()
            except OSError:
                pass
    _boot_log(f"started pid={getattr(proc, 'pid', 0)} console={int(bool(console))}")
    return int(getattr(proc, "pid", 0) or 0)


def stop_running_instance(*, nt: bool | None = None) -> list[int]:
    """Kill the recorded app pid and every remembered child. Does not kill this process.

    A reused pid is skipped unless it is still python (the app) or still the recorded program.
    """
    windows = os.name == "nt" if nt is None else bool(nt)
    killed: list[int] = []
    row = read_instance()
    if row is not None and row["pid"] != os.getpid() and pid_alive(row["pid"]):
        if _image_matches(row["pid"], "worker", nt=windows) and kill_tree(row["pid"], nt=nt):
            killed.append(row["pid"])
            wait_until_dead(row["pid"], timeout=15)
    killed.extend(pid for pid in kill_recorded(nt=nt, force=True) if pid not in killed)
    if row is not None and not pid_alive(row["pid"]):
        release_instance(pid=row["pid"])
    return killed


def _tell(message: str) -> None:
    _boot_log(message)
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "Waerhouse", 0x10)
    except Exception:
        pass


def autostart_command(root: Path | None = None) -> str:
    """The start-at-login command. The exe when it is installed, otherwise RUN_HIDDEN.vbs."""
    root = install_root() if root is None else Path(root)
    exe = root / "Waerhouse.exe"
    if exe.is_file():
        return f'"{exe}"'
    return f'wscript.exe //B "{root / "RUN_HIDDEN.vbs"}"'


def _registry(reg):
    if reg is not None:
        return reg
    if os.name != "nt":
        return None
    import winreg

    return winreg


def autostart_enabled(reg=None) -> bool:
    module = _registry(reg)
    if module is None:
        return False
    try:
        with module.OpenKey(module.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as key:
            module.QueryValueEx(key, "Waerhouse")
        return True
    except OSError:
        return False


def set_autostart(enabled: bool, root: Path | None = None, reg=None) -> bool:
    """Turn the HKCU Run value on or off. Off by default (the value is absent). No admin needed."""
    module = _registry(reg)
    if module is None:
        return False
    path = r"Software\Microsoft\Windows\CurrentVersion\Run"
    with module.CreateKey(module.HKEY_CURRENT_USER, path) as key:
        if enabled:
            module.SetValueEx(key, "Waerhouse", 0, module.REG_SZ, autostart_command(root))
        else:
            try:
                module.DeleteValue(key, "Waerhouse")
            except OSError:
                pass
    return True


def prepare_stdio(console: bool) -> None:
    """pythonw has no stdout. Send tracebacks to logs/desktop.log unless a console was requested."""
    if console:
        _attach_console()
        return
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        folder = data_dir() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        handle = open(folder / "desktop.log", "a", encoding="utf-8", errors="replace")
    except OSError:
        return
    if sys.stdout is None:
        sys.stdout = handle
    if sys.stderr is None:
        sys.stderr = handle


def _attach_console() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel = ctypes.windll.kernel32
        if kernel.GetConsoleWindow():
            return
        if not kernel.AllocConsole():
            kernel.AttachConsole(-1)
        sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
        sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace")
    except Exception:
        _boot_log("could not attach a console")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="Waerhouse")
    parser.add_argument("--console", action="store_true", help="Open a console window for debugging.")
    parser.add_argument("--restart", action="store_true", help="Kill the running tree and start hidden.")
    parser.add_argument("--stop", action="store_true", help="Kill the running tree and do not start again.")
    args = parser.parse_args(argv)
    if args.stop and args.restart:
        _boot_log("pass only one of --stop and --restart")
        return 2
    if args.stop:
        stop_running_instance()
        _boot_log("stopped")
        return 0
    if args.restart:
        stop_running_instance()
    elif focus_existing():
        return 0
    try:
        spawn_app(console=bool(args.console))
    except FileNotFoundError:
        _tell(
            "Could not find .venv\\Scripts\\pythonw.exe next to Waerhouse. "
            "Double-click RUN.bat once so it can create the virtual environment, then try again."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
