"""Waerhouse-owned launcher. Copied next to the Eche backend and kept outside the verified tree.

The first statement reads the relay key. Nothing is imported before that.
"""
key = __import__("sys").stdin.readline()


def _hide_child_consoles() -> None:
    """Eche is started with no console. Its own helpers (ffmpeg and the like) must not open one.

    This process does not import Waerhouse. The patch is the same CREATE_NO_WINDOW default.
    """
    import os

    if os.name != "nt":
        return
    try:
        import subprocess
    except Exception:
        return
    popen = subprocess.Popen
    if getattr(popen, "_waerhouse_hidden", False):
        return
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    original = popen.__init__

    def init(self, *args, **kwargs):
        flags = int(kwargs.get("creationflags", 0) or 0)
        if len(args) <= 13 and not flags & (0x00000010 | 0x00000008):
            kwargs["creationflags"] = flags | create_no_window
            if len(args) <= 12 and kwargs.get("startupinfo") is None:
                try:
                    info = subprocess.STARTUPINFO()
                    info.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 1)
                    info.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
                    kwargs["startupinfo"] = info
                except Exception:
                    pass
        original(self, *args, **kwargs)

    popen.__init__ = init
    popen._waerhouse_hidden = True
    os.system = lambda command: subprocess.call(command, shell=True)


def _account_name() -> str:
    """Same fallbacks as waerhouse.eche.runtime_file.account_name. This file runs inside Eche, not Waerhouse."""
    import os

    for name in ("USERNAME", "USER", "LOGNAME", "LNAME"):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    if os.name == "nt":
        try:
            import ctypes

            buf = ctypes.create_unicode_buffer(256)
            size = ctypes.c_ulong(256)
            if ctypes.windll.advapi32.GetUserNameW(buf, ctypes.byref(size)) and buf.value:
                return str(buf.value).strip()
        except Exception:
            pass
    profile = (os.environ.get("USERPROFILE") or "").strip().replace("/", "\\").rstrip("\\")
    base = profile.rsplit("\\", 1)[-1] if profile else ""
    if base and base not in {".", ".."}:
        return base
    return ""


def _ensure_account_name() -> None:
    """getpass.getuser() raises when USERNAME, USER, and LOGNAME are all unset."""
    import os

    name = _account_name()
    if not name:
        return
    os.environ.setdefault("USERNAME", name)
    os.environ.setdefault("USER", name)
    os.environ.setdefault("LOGNAME", name)


def _fatal(message: str) -> None:
    sys = __import__("sys")
    json = __import__("json")
    sys.stdout.write(json.dumps({"event": "fatal", "data": {"message": message, "code": "relay"}}) + "\n")
    sys.stdout.flush()
    raise SystemExit(2)


def _key_ok(line: str) -> bool:
    import re

    return re.fullmatch(r"[0-9a-f]{64}", (line or "").strip()) is not None


_BRIDGE_KEY_DOMAIN = b"waerhouse-eche-bridge-v1"


def _valid_bridge_url(url: str) -> str:
    import re

    raw = str(url or "").strip()
    if not raw or not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", raw):
        return ""
    try:
        port = int(raw.rsplit(":", 1)[1])
    except ValueError:
        return ""
    return raw if 1 <= port <= 65535 else ""


def _configure_waerhouse_bridge(held: str, url: str | None = None) -> bool:
    """Pop ECHE_WAERHOUSE_BRIDGE_URL (if url not pre-popped), derive the scoped token, and configure Eche."""
    import hashlib
    import hmac
    import os

    raw = os.environ.pop("ECHE_WAERHOUSE_BRIDGE_URL", "") if url is None else url
    valid_url = _valid_bridge_url(raw)
    if not valid_url or not _key_ok(held):
        return False
    bridge_token = hmac.new(
        held.encode("ascii"),
        _BRIDGE_KEY_DOMAIN,
        hashlib.sha256,
    ).hexdigest()
    try:
        import core.waerhouse_bridge as waerhouse_bridge

        waerhouse_bridge.configure(base_url=valid_url, token=bridge_token)
        return True
    except ImportError:
        return False


def owner_tier_file() -> str:
    """Absolute path of <backend>/waerhouse_runtime.json. The launcher sits in the backend folder."""
    import os

    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "waerhouse_runtime.json")


def load_relay(bot, held: str):
    """Screen the relay, then load it. A flagged module is not imported."""
    import os
    import sys

    from core.media_scan import module_is_blocked

    reason = module_is_blocked("waerhouse_eche_relay") or ""
    if reason:
        _fatal("relay refused")
    root = os.getcwd()
    if root not in sys.path:
        sys.path.insert(0, root)
    import waerhouse_eche_relay

    waerhouse_eche_relay.attach(bot, held)


def main() -> None:
    import json
    import os
    import sys

    _hide_child_consoles()
    held = (key or "").strip()
    if not _key_ok(key or ""):
        _fatal("relay key rejected")
    # Pop the loopback bridge URL before any child process or config loader can inherit it.
    bridge_url = os.environ.pop("ECHE_WAERHOUSE_BRIDGE_URL", "")
    # Before core is imported. A scheduled task often has no USERNAME, and the
    # child environment does not copy it. Eche's audit calls getpass.getuser().
    _ensure_account_name()
    os.environ.setdefault("ECHE_RUNNING", "BOT")
    os.environ.setdefault("ECHE_GUI_BRIDGE", "1")
    # Owner tier (core/permissions.py): hosted, with the owner file Waerhouse writes. Always set here,
    # never inherited, so nothing in the environment can point Eche at another file.
    owner_file = owner_tier_file()
    os.environ["ECHE_OWNER_TIER_FILE"] = owner_file

    # Mirror core/eche.py main(): paths, DPAPI into the environment, home server, then the bot.
    from core.paths import ensure_user_layout, find_ffmpeg, is_frozen

    try:
        ff = find_ffmpeg()
        if ff:
            ff_dir = os.path.dirname(ff)
            if ff_dir and os.path.isdir(ff_dir):
                current = os.environ.get("PATH", "")
                parts = [p for p in current.split(os.pathsep) if p and p != ff_dir]
                os.environ["PATH"] = ff_dir + os.pathsep + os.pathsep.join(parts)
    except Exception:
        pass

    project_root = ensure_user_layout()
    if not is_frozen():
        here = os.getcwd()
        if here and here not in sys.path:
            sys.path.insert(0, here)
    root = os.environ.get("ECHE_USER_ROOT") or project_root
    try:
        from core.secrets import apply_to_environ

        apply_to_environ(root, override_existing=False)
    except Exception as exc:
        sys.stdout.write(json.dumps({
            "event": "log",
            "data": {"message": f"Secure config load warning: {exc}", "channel": "bot"},
        }) + "\n")
        sys.stdout.flush()

    token = (os.getenv("DISCORD_TOKEN") or "").strip().replace("\n", "").replace("\r", "")
    if not token:
        _fatal("DISCORD_TOKEN missing")
    from core.home_id import parse_home_server_id

    home_raw = (os.getenv("HOME_SERVER_ID") or "").strip()
    if not home_raw:
        try:
            from core.secrets import load_all

            home_raw = (load_all(project_root).get("home_server_id") or "").strip()
        except Exception:
            home_raw = ""
    home_id = parse_home_server_id(home_raw)
    if not home_id:
        _fatal("HOME_SERVER_ID is not set")
    os.environ["HOME_SERVER_ID"] = str(home_id)

    from core.bot import Eche
    from core.gui_bridge import enable

    import core.bot as bot_mod

    bot_mod.HOME_SERVER_ID = int(home_id)
    enable()
    _configure_waerhouse_bridge(held, url=bridge_url)

    class WaerhouseEche(Eche):
        owner_tier_source = owner_file

        async def setup_hook(self):
            await super().setup_hook()
            load_relay(self, held)

    # Before the loop and Eche's threads: start lazy threads (audit writer), then
    # load native voice libraries on this thread, so a slow first DLL load (new
    # venv, Defender scan) never overlaps a thread start on the event loop.
    try:
        from core import native_preload

        native_preload.start_boot_threads()
        native_preload.preload_native_modules()
    except Exception as exc:
        sys.stdout.write(f">>> native preload skipped: {type(exc).__name__}\n")
        sys.stdout.flush()

    bot = WaerhouseEche()
    bot.run(token)


if __name__ == "__main__":
    main()
