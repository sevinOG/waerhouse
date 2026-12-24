"""Isolated data dir, in-memory keyring, offscreen Qt."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Tests fake VRAM readings; never really wait for the GPU to free up.
os.environ.setdefault("WAERHOUSE_NO_VRAM_WAIT", "1")
os.environ.setdefault("WAERHOUSE_NO_GPU_SAMPLER", "1")
os.environ.setdefault("WAERHOUSE_NO_STRAY_SCAN", "1")
# No background gpu_share watcher thread in tests (tests drive gpu_share.watch_once directly).
os.environ.setdefault("WAERHOUSE_NO_GPU_SHARE_WATCHER", "1")
# gpu.resident.waerhouse.json must never land in the real Eche lock folder (each test also gets its own, below).
import tempfile as _tempfile

os.environ["ECHE_GPU_LOCK"] = os.path.join(_tempfile.mkdtemp(prefix="wh-ecgpu-"), "gpu.lock")

import keyring
import pytest
from keyring.backend import KeyringBackend


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self):
        self.passwords: dict[tuple[str, str], str] = {}

    def get_password(self, service, username):
        return self.passwords.get((service, username))

    def set_password(self, service, username, password):
        self.passwords[(service, username)] = password

    def delete_password(self, service, username):
        self.passwords.pop((service, username), None)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    # A sibling of WAERHOUSE_HOME: a lock under a Waerhouse home is refused, as Eche refuses it.
    monkeypatch.setenv("ECHE_GPU_LOCK", str(tmp_path.parent / (tmp_path.name + "-ecgpu") / "gpu.lock"))
    from waerhouse import gpu_resident, gpu_share

    gpu_resident.reset_for_tests()
    gpu_share.reset_for_tests()
    from waerhouse.safety import audit

    audit.set_home(tmp_path)
    audit._live_secrets.clear()
    keyring.set_keyring(MemoryKeyring())
    from waerhouse.gpu_scheduler import get_scheduler, reset_scheduler
    from waerhouse.localgen.engine import reset_engine

    def _quiet_scheduler():
        reset_scheduler()
        sched = get_scheduler()
        # Tests must not probe a real GPU or a live Ollama process.
        sched.vram_free = lambda: None
        sched.ps_models = lambda: []

    _quiet_scheduler()
    reset_engine()
    # gateway._STATE is module-global: a test that made a Gateway fail to bind ("Runtime port 8090 is already in
    # use") must not leave that line behind for the next test (status_probe and the Lab page read it).
    from waerhouse.runtime import gateway as _gateway

    _gateway._STATE = {"line": "", "port": 0}
    try:
        from waerhouse.runtime.gguf import invalidate_ollama_discovery

        invalidate_ollama_discovery()
    except Exception:
        pass
    try:
        from waerhouse.tools.builtin import clear_web_caches

        clear_web_caches()
    except Exception:
        pass
    yield tmp_path
    _quiet_scheduler()
    reset_engine()
    _gateway._STATE = {"line": "", "port": 0}


@pytest.fixture(autouse=True)
def _keep_hub_env():
    """The worker entry points pin the model hub offline for their own process; a test calling one in-process must not
    leave that behind for the next test."""
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    before = {k: os.environ.get(k) for k in keys}
    yield
    for k, v in before.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
