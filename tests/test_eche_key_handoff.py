"""Eche gets the xAI provider key from Waerhouse in one environment variable, so it never keeps a stale key of its own.

Mocks only; every key here is fake. The key is cleaned, never an argument, never on stdin, never in the env of a
launch that was given no key source.
"""

from __future__ import annotations

import io
import os
import subprocess
from types import SimpleNamespace

from waerhouse.eche import process as eche_process
from waerhouse.eche.process import HOSTED_NO_KEY, HOSTED_XAI_ENV, _child_env
from waerhouse.host.server import Host

GOOD = "xai-FAKEKEY0123456789abcdef"
FOUR = ["ECHE_GUI_BRIDGE", "ECHE_POINTER_FILE", "ECHE_RUNNING", "ECHE_USER_ROOT"]


def _names(env):
    return sorted(name for name in env if name.upper().startswith("ECHE_"))


def test_no_key_source_leaves_the_environment_as_it_was(tmp_path):
    env = _child_env(tmp_path, tmp_path / "pointer")
    assert _names(env) == FOUR and HOSTED_XAI_ENV not in env


def test_a_key_is_cleaned_and_handed_over_in_one_variable(tmp_path):
    for raw in (GOOD, f'  "Bearer {GOOD}"\n', f"\ufeff{GOOD}\u200b"):
        env = _child_env(tmp_path, tmp_path / "pointer", raw)
        assert env[HOSTED_XAI_ENV] == GOOD
        assert _names(env) == sorted(FOUR + [HOSTED_XAI_ENV])


def test_no_real_key_is_the_explicit_none_marker(tmp_path):
    for raw in ("", "  ", "\u2022\u2022\u2022\u2022", "Not set"):
        env = _child_env(tmp_path, tmp_path / "pointer", raw)
        assert env[HOSTED_XAI_ENV] == HOSTED_NO_KEY


def test_an_inherited_hosted_variable_is_never_passed_through(tmp_path, monkeypatch):
    monkeypatch.setenv(HOSTED_XAI_ENV, "xai-INHERITEDFAKEKEY99999999")
    assert HOSTED_XAI_ENV not in _child_env(tmp_path, tmp_path / "pointer")
    assert _child_env(tmp_path, tmp_path / "pointer", GOOD)[HOSTED_XAI_ENV] == GOOD


def _install(home, sha="abc123def456"):
    """A fake managed install that works on any OS (the phase 1 helper only knows the Windows layout)."""
    root = home / "eche"
    (root / f"backend-{sha}").mkdir(parents=True, exist_ok=True)
    folder, name = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    python = root / f"venv-{sha}" / folder / name
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (root / "current.txt").write_text(sha, encoding="utf-8")


def _run(tmp_path, **kw):
    _install(tmp_path)
    seen = {}

    class Proc:
        def __init__(self):
            self.stdin = io.BytesIO()
            self.stdout = []

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="eche", timeout=timeout)

        def kill(self):
            pass

    proc = Proc()

    def popen(argv, **kwargs):
        seen["argv"] = argv
        seen["env"] = kwargs.get("env") or {}
        return proc

    class Job:
        def assign(self, child):
            pass

        def close(self):
            pass

    class Lock:
        def __init__(self, root):
            pass

        def acquire(self):
            return True

        def release(self):
            pass

    eche = eche_process.EcheProcess(tmp_path, popen=popen, job_factory=Job, lock_factory=Lock, **kw)
    eche.start()
    eche._reader.join(2)
    return eche, seen, proc


def test_start_hands_the_provider_key_by_environment_only(tmp_path):
    eche, seen, proc = _run(tmp_path, xai_key=lambda: f" {GOOD}\n")
    assert seen["env"][HOSTED_XAI_ENV] == GOOD
    assert all(GOOD not in str(part) for part in seen["argv"])
    stdin = proc.stdin.getvalue().decode("ascii")
    assert GOOD not in stdin and stdin == eche.key + "\n"


def test_start_without_a_key_source_adds_nothing(tmp_path):
    _eche, seen, _proc = _run(tmp_path)
    assert HOSTED_XAI_ENV not in seen["env"]


def test_a_failed_or_empty_lookup_is_the_none_marker_not_an_old_key(tmp_path):
    def boom():
        raise RuntimeError("keyring locked")

    for source in (boom, lambda: "", lambda: None):
        _eche, seen, _proc = _run(tmp_path, xai_key=source)
        assert seen["env"][HOSTED_XAI_ENV] == HOSTED_NO_KEY


def _host(rows, keys):
    store = SimpleNamespace(list_providers=lambda: rows)
    secrets = SimpleNamespace(get_key=lambda pid: keys.get(pid, ""))
    return SimpleNamespace(store=store, secrets=secrets)


def test_host_reads_the_xai_provider_key_and_ignores_other_providers():
    rows = [
        {"id": "groq", "kind": "groq"},
        {"id": "xai", "kind": "xai"},
    ]
    host = _host(rows, {"groq": "gsk-OTHERFAKEKEY123456", "xai": f'"{GOOD}"\n'})
    assert Host._eche_xai_key(host) == GOOD


def test_host_with_no_or_masked_xai_key_hands_nothing():
    rows = [{"id": "xai", "kind": "xai"}]
    assert Host._eche_xai_key(_host(rows, {})) == ""
    assert Host._eche_xai_key(_host(rows, {"xai": "\u2022\u2022\u2022\u2022"})) == ""
    assert Host._eche_xai_key(_host([], {"xai": GOOD})) == ""
