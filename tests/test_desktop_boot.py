"""Windowless launcher: no console flags, one instance, tree kill, no secrets in logs.

Nothing here generates an image. Child processes are fakes.
"""

from __future__ import annotations

import ast
import os
import re
import socket
import threading
from pathlib import Path

import pytest

from waerhouse import desktop_boot as boot
from waerhouse import proc_children
from waerhouse.winproc import install_venv_site_hook, venv_hook_source

SPAWN = re.compile(
    r"subprocess\.(?:Popen|run|call|check_call|check_output|getoutput|getstatusoutput)\s*\("
    r"|subprocess\.Popen\s*\)\s*\("
    r"|os\.(?:system|popen|startfile)\s*\("
)
HIDE_MARK = ("hidden_kwargs", "CREATE_NO_WINDOW", "install_hidden_defaults")
SECRET = "super-secret-api-key"


@pytest.fixture(autouse=True)
def _reset_launcher_state(isolated_home):
    boot.release_instance()
    boot._SHOW["fn"] = None
    boot._SHOW["pending"] = False
    yield
    boot.release_instance()
    boot._SHOW["fn"] = None
    boot._SHOW["pending"] = False


def _log() -> str:
    path = Path(os.environ["WAERHOUSE_HOME"]) / "logs" / "desktop.log"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def test_hidden_spawn_uses_pythonw_no_window_and_logs_without_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_API_KEY", SECRET)
    program = tmp_path / "pythonw.exe"
    program.write_text("", encoding="utf-8")
    seen = {}

    def popen(argv, **kwargs):
        seen["argv"] = list(argv)
        seen["kwargs"] = kwargs

        class Proc:
            pid = 77

        return Proc()

    pid = boot.spawn_app(console=False, python=program, popen=popen, root=tmp_path, nt=True, replace_pid=55)
    assert pid == 77
    assert seen["argv"][0].endswith("pythonw.exe")
    assert seen["argv"][1:] == ["-m", "waerhouse"]
    assert "--api-key" not in seen["argv"]
    flags = seen["kwargs"]["creationflags"]
    assert flags & 0x08000000  # CREATE_NO_WINDOW
    assert not flags & 0x00000010  # not a new console
    assert seen["kwargs"]["stdout"] is not None
    assert seen["kwargs"]["env"]["WAERHOUSE_REPLACE_PID"] == "55"
    text = _log()
    assert "started pid=77" in text
    assert SECRET not in text
    assert "--api-key" not in text
    assert str(seen["kwargs"]["env"]) not in text


def test_console_flag_opens_a_console_instead_of_hiding_it(tmp_path):
    program = tmp_path / "python.exe"
    program.write_text("", encoding="utf-8")
    seen = {}

    def popen(argv, **kwargs):
        seen["argv"] = list(argv)
        seen["kwargs"] = kwargs

        class Proc:
            pid = 8

        return Proc()

    boot.spawn_app(console=True, python=program, popen=popen, root=tmp_path, nt=True)
    assert seen["argv"][-1] == "--console"
    flags = seen["kwargs"]["creationflags"]
    assert flags & 0x00000010
    assert not flags & 0x08000000
    assert "stdout" not in seen["kwargs"]


def test_second_launch_focuses_and_does_not_start_another(monkeypatch):
    monkeypatch.setattr(boot, "spawn_app", lambda **_k: (_ for _ in ()).throw(AssertionError("spawned")))
    monkeypatch.setattr(boot, "focus_existing", lambda *a, **k: True)
    assert boot.main([]) == 0


def test_restart_kills_the_tree_before_spawning(monkeypatch):
    order = []
    monkeypatch.setattr(boot, "stop_running_instance", lambda **_k: order.append("stop") or [1])
    monkeypatch.setattr(boot, "spawn_app", lambda **k: order.append(k["console"]) or 3)
    assert boot.main(["--restart"]) == 0
    assert order == ["stop", False]


def test_stop_does_not_spawn(monkeypatch):
    monkeypatch.setattr(boot, "stop_running_instance", lambda **_k: [])
    monkeypatch.setattr(boot, "spawn_app", lambda **_k: (_ for _ in ()).throw(AssertionError("spawned")))
    assert boot.main(["--stop"]) == 0


def test_missing_venv_fails_closed_without_logging_a_key(monkeypatch):
    monkeypatch.setenv("LLAMA_API_KEY", SECRET)

    def missing(*_a, **_k):
        raise FileNotFoundError("pythonw.exe")

    monkeypatch.setattr(boot, "focus_existing", lambda *a, **k: False)
    monkeypatch.setattr(boot, "spawn_app", missing)
    assert boot.main([]) == 1
    text = _log()
    assert "pythonw" in text
    assert SECRET not in text
    assert "--api-key" not in text


def test_focus_sends_show_and_the_log_omits_the_token(tmp_path):
    token = "focus-token-not-a-secret-but-still-unlogged"
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    got = []

    def serve():
        conn, _addr = sock.accept()
        data = b""
        while b"\n" not in data:
            data += conn.recv(80)
        got.append(data.decode("ascii"))
        conn.sendall(b"OK\n")
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    boot._publish(424242, port, token, tmp_path)
    assert boot.focus_existing(tmp_path, alive=lambda _pid: True) is True
    assert got == [f"SHOW {token}\n"]
    assert token not in _log()
    assert "focused pid=424242" in _log()
    sock.close()


def test_a_live_instance_blocks_a_second_copy(tmp_path, monkeypatch):
    boot._publish(424242, 9, "tok", tmp_path)
    monkeypatch.setattr(boot, "pid_alive", lambda pid: pid == 424242)
    monkeypatch.setattr(boot, "focus_existing", lambda *a, **k: False)
    assert boot.claim_instance() is False
    assert boot._STATE["sock"] is None


def test_claim_publishes_this_process_when_nothing_is_running():
    assert boot.claim_instance() is True
    row = boot.read_instance()
    assert row is not None and row["pid"] == os.getpid()
    seen = []
    boot.attach_show(lambda: seen.append("show"))
    with socket.create_connection(("127.0.0.1", row["port"]), timeout=2) as conn:
        conn.sendall(f"SHOW {row['token']}\n".encode("ascii"))
        conn.shutdown(socket.SHUT_WR)
        assert conn.recv(16).startswith(b"OK")
    assert seen == ["show"]


def test_replace_pid_waits_for_the_old_process(monkeypatch):
    monkeypatch.setenv("WAERHOUSE_REPLACE_PID", "424242")
    monkeypatch.setenv("WAERHOUSE_REPLACE_TIMEOUT", "0.2")
    waited = []

    def alive(pid):
        waited.append(pid)
        return False

    monkeypatch.setattr(boot, "pid_alive", alive)
    assert boot.claim_instance() is True
    assert 424242 in waited
    assert "WAERHOUSE_REPLACE_PID" not in os.environ


def test_children_file_stores_pid_and_kind_only(tmp_path):
    proc_children.note_child(15, "llama-server", force=True)
    proc_children.note_child(15, "llama-server --api-key " + SECRET, force=True)
    text = (tmp_path / "run" / "children.json").read_text(encoding="utf-8")
    assert SECRET not in text and "--api-key" not in text
    assert proc_children.recorded(force=True) == [{"pid": 15, "kind": "llama-server"}]
    proc_children.forget_child(15, force=True)
    assert proc_children.recorded(force=True) == []


def test_kill_tree_skips_this_process_and_a_reused_pid(monkeypatch):
    calls = []

    def fake_run(argv, **_kwargs):
        calls.append(list(argv))

        class Done:
            returncode = 0
            stdout = "chrome.exe"
            stderr = ""

        return Done()

    monkeypatch.setattr("subprocess.run", fake_run)
    assert proc_children.kill_tree(os.getpid(), nt=True) is False
    assert calls == []
    proc_children.note_child(15, "llama-server", force=True)
    assert proc_children.kill_recorded(nt=True, force=True) == []
    assert all(cmd[0] != "taskkill" for cmd in calls)
    assert proc_children.recorded(force=True) == []


def test_stop_kills_a_live_python_and_a_live_llama_server(monkeypatch):
    dead = set()

    def alive(pid):
        return pid not in dead

    def fake_run(argv, **_kwargs):
        class Done:
            returncode = 0
            stdout = ""
            stderr = ""

        done = Done()
        if argv[0] == "tasklist":
            done.stdout = "llama-server.exe" if "5151" in argv[2] else "pythonw.exe"
            return done
        if argv[0] == "taskkill":
            dead.add(int(argv[-1]))
        return done

    monkeypatch.setattr(boot, "pid_alive", alive)
    monkeypatch.setattr("subprocess.run", fake_run)
    boot._publish(4242, 9, "tok")
    proc_children.note_child(5151, "llama-server", force=True)
    killed = boot.stop_running_instance(nt=True)
    assert 4242 in killed and 5151 in killed
    assert SECRET not in _log()
    assert "--api-key" not in _log()


def test_start_at_login_is_off_until_turned_on(tmp_path):
    class Key:
        def __init__(self, store):
            self.store = store

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class Reg:
        HKEY_CURRENT_USER = object()
        REG_SZ = 1

        def __init__(self):
            self.values = {}

        def OpenKey(self, _root, _path):
            if "Waerhouse" not in self.values:
                raise OSError("missing")
            return Key(self)

        def CreateKey(self, _root, _path):
            return Key(self)

        def QueryValueEx(self, key, name):
            if name not in key.store.values:
                raise OSError("missing")
            return key.store.values[name], 1

        def SetValueEx(self, key, name, _reserved, _kind, value):
            key.store.values[name] = value

        def DeleteValue(self, key, name):
            key.store.values.pop(name, None)

    reg = Reg()
    assert boot.autostart_enabled(reg) is False
    exe = tmp_path / "Waerhouse.exe"
    exe.write_text("", encoding="utf-8")
    assert boot.set_autostart(True, tmp_path, reg=reg) is True
    assert boot.autostart_enabled(reg) is True
    assert reg.values["Waerhouse"] == f'"{exe}"'
    assert SECRET not in reg.values["Waerhouse"]
    assert boot.set_autostart(False, tmp_path, reg=reg) is True
    assert boot.autostart_enabled(reg) is False


def test_venv_hook_hides_consoles_and_is_skipped_during_pytest(tmp_path):
    assert install_venv_site_hook(nt=False) == []
    assert install_venv_site_hook() == []  # PYTEST_CURRENT_TEST is set
    written = install_venv_site_hook([tmp_path], nt=True)
    assert written == [str(tmp_path / "waerhouse_noconsole.py")]
    text = (tmp_path / "waerhouse_noconsole.py").read_text(encoding="utf-8")
    assert text == venv_hook_source()
    assert "CREATE_NO_WINDOW" in text
    assert "api-key" not in text and "api_key" not in text
    assert (tmp_path / "waerhouse_noconsole.pth").read_text(encoding="utf-8") == "import waerhouse_noconsole\n"


def test_builder_asks_for_a_windowless_onefile_exe():
    from tools.build_windows_exe import pyinstaller_argv

    argv = pyinstaller_argv("py", Path("waerhouse/desktop_boot.py"), Path("icon.ico"), Path("dist"), Path("build"))
    assert "--noconsole" in argv
    assert "--onefile" in argv
    assert "Waerhouse" in argv
    assert "--console" not in argv


def test_stdio_redirect_when_pythonw_has_no_streams():
    saved = sys_stdio()
    try:
        import sys

        sys.stdout = None
        sys.stderr = None
        boot.prepare_stdio(False)
        sys.stdout.write("hidden-line\n")
        sys.stdout.flush()
        assert "hidden-line" in _log()
        assert SECRET not in _log()
    finally:
        restore_stdio(saved)


def sys_stdio():
    import sys

    return sys.stdout, sys.stderr


def restore_stdio(saved) -> None:
    import sys

    sys.stdout, sys.stderr = saved


def test_every_subprocess_spawn_hides_its_console():
    root = Path(__file__).resolve().parents[1] / "waerhouse"
    bad = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        lines = text.splitlines()
        ranges = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            segment = "\n".join(lines[node.lineno - 1:node.end_lineno])
            ranges.append((node.lineno, node.end_lineno))
            if SPAWN.search(segment) and not any(mark in segment for mark in HIDE_MARK):
                bad.append(f"{path.relative_to(root)}:{node.lineno} {node.name}")
        for number, line in enumerate(lines, start=1):
            if any(start <= number <= end for start, end in ranges):
                continue
            if SPAWN.search(line):
                bad.append(f"{path.relative_to(root)}:{number} module")
    assert bad == []


def test_tray_menu_has_open_restart_logs_and_quit(qtbot):
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QMainWindow

    from waerhouse.ui.tray import build_tray

    class Window(QMainWindow):
        def bring_to_front(self):
            return None

        def restart_from_tray(self):
            return None

        def open_logs_folder(self):
            return None

        def set_start_at_login(self, _on):
            return None

        def show_eche_tab(self):
            return None

        def open_eche_dm(self):
            return None

        def hide_to_tray(self):
            return None

        def toggle_eche_from_tray(self, _action):
            return None

        def quit_from_tray(self):
            return None

    window = Window()
    qtbot.addWidget(window)
    tray = build_tray(window, QIcon())
    texts = [action.text() for action in tray.contextMenu().actions()]
    assert "Open Waerhouse" in texts
    assert "Restart" in texts
    assert "Open logs folder" in texts
    assert "Quit" in texts
    assert "Show Eche" in texts
    assert window._tray_login_action.isCheckable()
    assert window._tray_login_action.isChecked() is False
    tray.hide()
