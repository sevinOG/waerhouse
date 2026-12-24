"""Owner tier contract with Eche 16eca2b: the launcher names the owner file, Waerhouse writes it atomically,
and the relay reads it with the same rules (regular file, not a link, at most 64 KB, JSON owner_uid)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from waerhouse.eche import runtime_file
from waerhouse.eche.runtime import waerhouse_eche_relay as relay

LAUNCHER = Path(relay.__file__).with_name("waerhouse_eche_launcher.py")
RELAY_KEY = "ab" * 32
UID = "123456789012345678"


def _fake_core(root: Path) -> None:
    core = root / "core"
    core.mkdir(parents=True)
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "paths.py").write_text(
        "def ensure_user_layout():\n    return 'user-root'\n"
        "def find_ffmpeg():\n    return ''\n"
        "def is_frozen():\n    return True\n",
        encoding="utf-8",
    )
    (core / "secrets.py").write_text(
        "def apply_to_environ(*_a, **_k):\n    return None\n"
        "def load_all(*_a, **_k):\n    return {}\n",
        encoding="utf-8",
    )
    (core / "home_id.py").write_text(
        "def parse_home_server_id(raw):\n"
        "    text = str(raw or '').strip()\n"
        "    return int(text) if text.isdigit() else None\n",
        encoding="utf-8",
    )
    (core / "gui_bridge.py").write_text("def enable():\n    return None\n", encoding="utf-8")
    (core / "media_scan.py").write_text("def module_is_blocked(_name):\n    return ''\n", encoding="utf-8")
    # Records what Eche's core/permissions would see: the env var at bot creation and the class attribute.
    (core / "bot.py").write_text(
        "import asyncio, os\n"
        "SEEN = {}\n"
        "class Eche:\n"
        "    owner_tier_source = None\n"
        "    def __init__(self):\n"
        "        SEEN['env'] = os.environ.get('ECHE_OWNER_TIER_FILE')\n"
        "        SEEN['source'] = getattr(self, 'owner_tier_source', None)\n"
        "    async def setup_hook(self):\n"
        "        return None\n"
        "    def run(self, token):\n"
        "        asyncio.run(self.setup_hook())\n",
        encoding="utf-8",
    )


def test_the_launcher_points_eche_at_the_backend_owner_file_and_ignores_an_inherited_path(tmp_path):
    backend = tmp_path / "backend dir"
    backend.mkdir()
    _fake_core(backend)
    shutil.copyfile(LAUNCHER, backend / "waerhouse_eche_launcher.py")
    (backend / "waerhouse_eche_relay.py").write_text("def attach(_bot, _held):\n    return None\n", encoding="utf-8")
    helper = tmp_path / "run.py"
    helper.write_text(
        "import os, sys, json, runpy\n"
        "os.environ['DISCORD_TOKEN'] = 'test-token'\n"
        "os.environ['HOME_SERVER_ID'] = '111'\n"
        "os.environ['ECHE_OWNER_TIER_FILE'] = os.path.abspath('elsewhere.json')\n"
        "sys.dont_write_bytecode = True\n"
        f"os.chdir({str(backend)!r})\n"
        f"sys.path.insert(0, {str(backend)!r})\n"
        "import waerhouse_eche_launcher as launcher\n"
        "launcher.main()\n"
        "import core.bot as bot\n"
        "sys.stdout.write('SEEN ' + json.dumps(bot.SEEN) + '\\n')\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-B", str(helper)],
        input=(RELAY_KEY + "\n").encode("ascii"),
        capture_output=True,
        timeout=20,
        cwd=str(tmp_path),
    )
    out = proc.stdout.decode("utf-8")
    err = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 0, err
    seen = json.loads(out.split("SEEN ", 1)[1])
    expected = os.path.join(os.path.realpath(backend), "waerhouse_runtime.json")
    assert os.path.isabs(seen["env"])
    assert os.path.realpath(seen["env"]) == expected
    assert seen["source"] == seen["env"]
    assert "elsewhere" not in seen["env"]
    assert RELAY_KEY not in out + err and "test-token" not in out + err


def test_the_relay_reads_the_same_file_as_eche(tmp_path, monkeypatch):
    target = tmp_path / "waerhouse_runtime.json"
    monkeypatch.setenv("ECHE_OWNER_TIER_FILE", str(target))
    assert relay.owner_file_path() == target
    monkeypatch.setenv("ECHE_OWNER_TIER_FILE", "relative.json")  # never relative to some other folder
    monkeypatch.chdir(tmp_path)
    assert relay.owner_file_path() == tmp_path / "waerhouse_runtime.json"
    monkeypatch.delenv("ECHE_OWNER_TIER_FILE")
    assert relay.owner_file_path() == tmp_path / "waerhouse_runtime.json"


def test_the_relay_owner_file_rules_match_the_contract(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"owner_uid": UID}), encoding="utf-8")
    assert relay.read_owner_uid(good) == UID
    big = tmp_path / "big.json"
    big.write_text(json.dumps({"owner_uid": UID, "pad": "x" * (64 * 1024)}), encoding="utf-8")
    assert relay.read_owner_uid(big) == ""
    folder = tmp_path / "folder.json"
    folder.mkdir()
    assert relay.read_owner_uid(folder) == ""
    assert relay.read_owner_uid(tmp_path / "missing.json") == ""
    for bad in ({"owner_uid": "12345"}, {"owner_uid": True}, ["x"], {"owner_uid": f"<@{UID}>"}):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad), encoding="utf-8")
        assert relay.read_owner_uid(path) == ""
    link = tmp_path / "link.json"
    try:
        link.symlink_to(good)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    assert relay.read_owner_uid(link) == ""


def test_waerhouse_writes_the_owner_file_atomically_as_a_small_regular_json_file(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_file, "_per_user", lambda _path: True)
    backend = tmp_path / "backend"
    path = runtime_file.write_owner_uid(backend, UID)
    assert path == backend / "waerhouse_runtime.json"
    info = os.lstat(path)
    assert path.is_file() and not path.is_symlink() and info.st_size <= 64 * 1024
    assert json.loads(path.read_text(encoding="utf-8")) == {"owner_uid": UID}
    assert relay.read_owner_uid(path) == UID
    assert [p.name for p in backend.iterdir()] == ["waerhouse_runtime.json"]  # no temp file left behind


def test_a_briefly_locked_owner_file_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_file, "_per_user", lambda _path: True)
    real = runtime_file.os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(runtime_file.os, "replace", flaky)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    path = runtime_file.write_owner_uid(tmp_path, UID)
    assert calls["n"] == 3 and relay.read_owner_uid(path) == UID


def test_a_failed_owner_change_removes_the_stale_file_so_eche_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_file, "_per_user", lambda _path: True)
    old = runtime_file.write_owner_uid(tmp_path, UID)
    assert relay.read_owner_uid(old) == UID

    def stuck(_src, _dst):
        raise PermissionError("in use")

    monkeypatch.setattr(runtime_file.os, "replace", stuck)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    with pytest.raises(OSError):
        runtime_file.write_owner_uid(tmp_path, "987654321098765432")
    assert not old.exists()
    assert relay.read_owner_uid(old) == ""
    assert list(tmp_path.iterdir()) == []
