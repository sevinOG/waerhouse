"""Hide console windows for child processes of the Waerhouse virtual environment.

Waerhouse copies this file into the venv. It uses the standard library only.
A failure must not stop Python. Importing Waerhouse from here would fail when
the working directory is not the repo.
"""
import os


def _install() -> None:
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
    create_new_console = 0x00000010
    detached = 0x00000008
    original = popen.__init__

    def init(self, *args, **kwargs):
        flags = int(kwargs.get("creationflags", 0) or 0)
        if len(args) <= 13 and not flags & (create_new_console | detached):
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


_install()
