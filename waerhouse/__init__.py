"""Waerhouse: a desktop host for group chats with AI agents."""

__version__ = "1.0.0"


def _install_hidden_child_processes() -> None:
    """Windows: a console program started from pythonw opens its own window unless told not to.

    Installed at import so every entry point (the app, a worker, a helper) gets it before
    the first child process. No effect on other operating systems.
    """
    try:
        from waerhouse.winproc import install_hidden_defaults

        install_hidden_defaults()
    except Exception:
        pass


_install_hidden_child_processes()
