"""Phase 1: Eche as a managed backend, owner posts, main agent, room sandbox, tray, icons.

Offscreen Qt and mocks only. No GPU, no network, no Discord, and no user media.
The launcher is never imported: a module-level readline would consume pytest's stdin.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from tests.fakes import FakeResponse, FakeSession
from tests.test_rooms import _agent
from waerhouse import bridge
from waerhouse.agents import agent_from_dict
from waerhouse.bridge import bots, posts
from waerhouse.eche import install as eche_install
from waerhouse.eche import process as eche_process
from waerhouse.eche import runtime_file
from waerhouse.eche.paths import child_may_not_touch
from waerhouse.eche.runtime import waerhouse_eche_relay as relay
from waerhouse.eche.settings_client import RESTART_NOTICE, SettingsClient
from waerhouse.main_agent.allowlist import FORBIDDEN
from waerhouse.main_agent.tools import (
    tool_set_room_sandbox,
    tool_set_room_workspace,
    tool_waerhouse_settings,
)
from waerhouse.providers.base import Turn
from waerhouse.providers.eche import STOPPED, EcheProvider, set_running
from waerhouse.rooms import allowed_tool_names
from waerhouse.safety.audit import AuditError
from waerhouse.store import Store
from waerhouse.tools import builtin
from waerhouse.tools.builtin import resolve_inside, tool_files_write, tool_shell
from waerhouse.workspace import default_room_workspace, room_workspace, workspace_refusal

UID = "123456789012345678"
UID2 = "223456789012345678"
RELAY_KEY = "ab" * 32
GROK_KEY = "sk-phase1-grok-key"
LAUNCHER = Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "runtime" / "waerhouse_eche_launcher.py"
SETTINGS_SCRIPT = Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "runtime" / "waerhouse_eche_settings.py"
PIN_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "make_eche_pin.py"


class _Quick:
    def chat(self, messages=None, **kwargs):
        return Turn(text="ok")

    def list_models(self):
        return ["eche"]


def _pin_mod():
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_eche_pin", PIN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _legacy_root() -> Path:
    base = os.environ.get("LOCALAPPDATA", "").strip() or str(Path.home() / "AppData" / "Local")
    return Path(base)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip(commit: str, files: dict[str, bytes], *, comment: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.comment = (commit if comment is None else comment).encode("utf-8")
        for rel, data in files.items():
            archive.writestr(f"eche-{commit}/eche_source/{rel}", data)
    return buf.getvalue()


def _backend(home: Path, sha: str = "abc123def456") -> Path:
    root = home / "eche"
    backend = root / f"backend-{sha}"
    backend.mkdir(parents=True, exist_ok=True)
    # The venv layout the installer writes on this OS (Scripts/python.exe on Windows, bin/python elsewhere).
    folder, name = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    python = root / f"venv-{sha}" / folder / name
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (root / "current.txt").write_text(sha, encoding="utf-8")
    return backend


# --- process -----------------------------------------------------------------


def test_child_env_is_four_eche_vars_and_the_key_is_only_on_stdin(tmp_path):
    _backend(tmp_path)
    lines = [
        b'{"event":"ready","data":{"guilds":1}}\n',
        b'{"event":"chat","data":{"text":"hi"}}\n',
        b'{"event":"log","data":{"channel":"bridge","message":"bridged"}}\n',
        b'{"event":"log","data":{"channel":"bot","message":"hidden"}}\n',
        b'{"event":"nope"}\n',
        b"Traceback (most recent call last):\n",
        (b"junk " + (b"cd" * 32) + b"\n"),
    ]
    seen = {}

    class Proc:
        def __init__(self):
            self.stdin = io.BytesIO()
            self.stdout = lines
            self.killed = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="eche", timeout=timeout)

        def kill(self):
            self.killed = True

    proc = Proc()

    def popen(argv, **kwargs):
        seen["argv"] = argv
        seen["env"] = kwargs.get("env") or {}
        seen["cwd"] = kwargs.get("cwd")
        return proc

    class Job:
        def __init__(self):
            self.assigned = None
            self.closed = False

        def assign(self, child):
            self.assigned = child

        def close(self):
            self.closed = True

    job = Job()
    state = {"held": False}

    class Lock:
        def __init__(self, root):
            self.root = root

        def acquire(self):
            if state["held"]:
                return False
            state["held"] = True
            return True

        def release(self):
            state["held"] = False

    eche = eche_process.EcheProcess(tmp_path, popen=popen, job_factory=lambda: job, lock_factory=Lock)
    eche.start()
    eche._reader.join(2)
    key = eche.key
    assert len(key) == 64 and all(ch in "0123456789abcdef" for ch in key)
    env = seen["env"]
    assert sorted(name for name in env if name.upper().startswith("ECHE_")) == [
        "ECHE_EXTRA_MODEL_DIRS", "ECHE_GUI_BRIDGE", "ECHE_POINTER_FILE", "ECHE_RUNNING", "ECHE_USER_ROOT",
    ]
    assert env["ECHE_EXTRA_MODEL_DIRS"] == str(tmp_path / "models" / "gguf")
    for name in env:
        upper = name.upper()
        assert "TOKEN" not in upper and "KEY" not in upper and "SECRET" not in upper and "PASSWORD" not in upper
    assert seen["argv"][1:] == ["-u", "-m", "waerhouse_eche_launcher"]
    assert key not in " ".join(seen["argv"]) and key not in json.dumps(env)
    assert proc.stdin.getvalue().splitlines()[0] == key.encode("ascii")
    assert job.assigned is proc
    names = [event["event"] for event in list(eche.events().queue)]
    assert names == ["ready", "chat", "log"]
    log = (tmp_path / "logs" / "eche.log").read_text(encoding="utf-8")
    assert "Traceback" in log and "hidden" in log
    assert "cd" * 32 not in log and "[redacted]" in log
    assert key not in log
    eche.stop(timeout=0.01)
    assert proc.killed and job.closed and not state["held"] and eche.key == ""

    other = eche_process.EcheProcess(tmp_path, popen=popen, job_factory=Job, lock_factory=Lock)
    state["held"] = True
    with pytest.raises(RuntimeError, match="already in use"):
        other.start()


def test_child_paths_refuse_the_old_eche_folder():
    root = _legacy_root()
    for name in ("eche", "Eche"):
        with pytest.raises(RuntimeError):
            child_may_not_touch(root / name / "data")
    home = Path.home() / "AppData" / "Local" / "Waerhouse" / "eche" / "data"
    child_may_not_touch(home)


# --- launcher ----------------------------------------------------------------


def test_launcher_rejects_a_bad_or_missing_key_without_echoing_it():
    bad = subprocess.run(
        [sys.executable, str(LAUNCHER)],
        input=b"not-a-key\n",
        capture_output=True,
        timeout=20,
        cwd=str(LAUNCHER.parent),
    )
    assert bad.returncode != 0
    payload = json.loads(bad.stdout.decode("utf-8").splitlines()[0])
    assert payload["event"] == "fatal" and payload["data"]["message"] == "relay key rejected"
    assert b"not-a-key" not in bad.stdout and b"not-a-key" not in bad.stderr
    missing = subprocess.run(
        [sys.executable, str(LAUNCHER)],
        input=b"",
        capture_output=True,
        timeout=20,
        cwd=str(LAUNCHER.parent),
    )
    assert missing.returncode != 0
    again = json.loads(missing.stdout.decode("utf-8").splitlines()[0])
    assert again["event"] == "fatal"


def test_a_flagged_relay_is_not_imported(tmp_path):
    fake = tmp_path / "fake"
    (fake / "core").mkdir(parents=True)
    (fake / "core" / "__init__.py").write_text("", encoding="utf-8")
    (fake / "core" / "media_scan.py").write_text(
        "def module_is_blocked(name):\n    return 'flagged'\n",
        encoding="utf-8",
    )
    relay_dir = tmp_path / "relay"
    relay_dir.mkdir()
    marker = tmp_path / "imported.txt"
    (relay_dir / "waerhouse_eche_relay.py").write_text(
        f"from pathlib import Path\nPath(r'{marker}').write_text('yes', encoding='utf-8')\n",
        encoding="utf-8",
    )
    helper = tmp_path / "load_relay.py"
    helper.write_text(
        "import importlib.util, os, sys\n"
        f"sys.path.insert(0, r'{fake}')\n"
        "spec = importlib.util.spec_from_file_location('waerhouse_eche_launcher', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"os.chdir(r'{relay_dir}')\n"
        "try:\n"
        "    mod.load_relay(object(), 'ab' * 32)\n"
        "except SystemExit as exc:\n"
        "    print('EXIT', exc.code)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(helper), str(LAUNCHER)],
        input=(RELAY_KEY + "\n").encode("ascii"),
        capture_output=True,
        timeout=20,
    )
    text = proc.stdout.decode("utf-8")
    assert "relay refused" in text and "EXIT 2" in text
    assert not marker.exists()
    assert RELAY_KEY not in text


def test_launcher_and_relay_sources_stay_clear_of_forbidden_calls():
    launcher = LAUNCHER.read_text(encoding="utf-8")
    body = launcher.split('"""', 2)[-1]
    first = next(line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith("#"))
    assert first == 'key = __import__("sys").stdin.readline()'
    assert "api.x.ai" not in launcher
    source = Path(relay.__file__).read_text(encoding="utf-8")
    assert "reply_local" not in source and "apply_to_environ" not in source and "api.x.ai" not in source


def test_setup_hook_records_the_watchdog_before_the_relay_loads(tmp_path):
    """Stub core.bot.Eche: its setup_hook stands in for the loop watchdog, then the relay loads."""
    fake = tmp_path / "fake"
    core = fake / "core"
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
    (core / "bot.py").write_text(
        "import asyncio\n"
        "ORDER = []\n"
        "class Eche:\n"
        "    async def setup_hook(self):\n"
        "        ORDER.append('watchdog')\n"
        "    def run(self, token):\n"
        "        asyncio.run(self.setup_hook())\n",
        encoding="utf-8",
    )
    relay_dir = tmp_path / "relay"
    relay_dir.mkdir()
    (relay_dir / "waerhouse_eche_relay.py").write_text(
        "import core.bot as bot\n"
        "def attach(_bot, _held):\n"
        "    bot.ORDER.append('relay')\n",
        encoding="utf-8",
    )
    helper = tmp_path / "run_launcher.py"
    helper.write_text(
        "import importlib.util, os, sys\n"
        "os.environ['DISCORD_TOKEN'] = 'test-token'\n"
        "os.environ['HOME_SERVER_ID'] = '111'\n"
        "os.environ['PYTHONDONTWRITEBYTECODE'] = '1'\n"
        "sys.dont_write_bytecode = True\n"
        f"sys.path.insert(0, {str(fake)!r})\n"
        f"os.chdir({str(relay_dir)!r})\n"
        "spec = importlib.util.spec_from_file_location('waerhouse_eche_launcher', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.main()\n"
        "import core.bot as bot\n"
        "sys.stdout.write('ORDER ' + ','.join(bot.ORDER) + '\\n')\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-B", str(helper), str(LAUNCHER)],
        input=(RELAY_KEY + "\n").encode("ascii"),
        capture_output=True,
        timeout=20,
    )
    text = proc.stdout.decode("utf-8")
    err = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 0, err
    assert "ORDER watchdog,relay" in text
    assert "test-token" not in text and "test-token" not in err
    assert RELAY_KEY not in text and RELAY_KEY not in err
    launcher = LAUNCHER.read_text(encoding="utf-8")
    hook = launcher.split("async def setup_hook", 1)[1].split("bot = WaerhouseEche", 1)[0]
    assert hook.index("super().setup_hook()") < hook.index("load_relay(self, held)")


# Same early return as core/watch_listen.py at the pinned commit: a missing
# faster_whisper package never reaches a worker process.
_WATCH_LISTEN = """\
from __future__ import annotations

import importlib.util
import os
import sys

NOT_INSTALLED = "not_installed"
OFF = "off"
WORKER_FLAG = "--whisper-worker"
_MODELS = ("tiny", "base", "small")


class Heard:
    def __init__(self, state, note=""):
        self.state = state
        self.note = note


def model_name():
    raw = (os.environ.get("ECHE_WATCH_WHISPER") or "").strip().lower()
    if raw in ("0", "off", "false", "no", "none"):
        return ""
    return raw if raw in _MODELS else "small"


def installed():
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        return False


def transcribe(video, suffix=".mp4"):
    name = model_name()
    if not name:
        return Heard(OFF)
    if not installed():
        return Heard(NOT_INSTALLED)
    raise RuntimeError("worker")


def worker_command(*args):
    app = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eche_app.py")
    return [sys.executable, app, WORKER_FLAG, *args]
"""

_REQUIREMENTS_SHA = "2da89c0012843869372c57f051505989fb47f9c4f5180a9eaacde6d5af6f0bd9"


def test_requirements_hash_is_unchanged_and_whisper_extras_are_optional_in_installer():
    pin = json.loads((Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "pin.json").read_text(encoding="utf-8"))
    assert pin["files_sha256"]["requirements.txt"] == _REQUIREMENTS_SHA
    assert "requirements-whisper.txt" in pin["files_sha256"]
    root = Path(__file__).resolve().parents[1] / "waerhouse"
    allowed = root / "eche" / "install.py"
    for path in root.rglob("*.py"):
        if path == allowed:
            continue
        assert "requirements-whisper" not in path.read_text(encoding="utf-8")


def test_watch_audio_reports_not_installed_without_spawning_a_worker(tmp_path):
    root = tmp_path / "eche"
    core = root / "core"
    core.mkdir(parents=True)
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "watch_listen.py").write_text(_WATCH_LISTEN, encoding="utf-8")
    (root / "eche_app.py").write_text("# worker entry\n", encoding="utf-8")
    helper = tmp_path / "run_watch.py"
    helper.write_text(
        "import importlib.util, os, subprocess, sys\n"
        "sys.dont_write_bytecode = True\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "calls = []\n"
        "def _block(*_a, **_k):\n"
        "    calls.append('spawn')\n"
        "    raise SystemExit('spawned')\n"
        "subprocess.Popen = _block\n"
        "subprocess.run = _block\n"
        "real = importlib.util.find_spec\n"
        "def find_spec(name, package=None):\n"
        "    if name == 'faster_whisper':\n"
        "        return None\n"
        "    return real(name, package)\n"
        "importlib.util.find_spec = find_spec\n"
        "os.environ.pop('ECHE_WATCH_WHISPER', None)\n"
        "import core.watch_listen as wl\n"
        "heard = wl.transcribe(b'\\\\x00')\n"
        "cmd = wl.worker_command()\n"
        "sys.stdout.write('installed %s\\n' % wl.installed())\n"
        "sys.stdout.write('state %s\\n' % heard.state)\n"
        "sys.stdout.write('flag %s\\n' % ('--whisper-worker' in cmd))\n"
        "sys.stdout.write('app %s\\n' % cmd[1].endswith('eche_app.py'))\n"
        "sys.stdout.write('spawned %s\\n' % len(calls))\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-B", str(helper)],
        capture_output=True,
        timeout=20,
    )
    text = proc.stdout.decode("utf-8")
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert "installed False" in text
    assert "state not_installed" in text
    assert "flag True" in text
    assert "app True" in text
    assert "spawned 0" in text


# --- relay -------------------------------------------------------------------


class _Msg:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _dm(author_id, content="hello", *, bot=False, webhook_id=None, quoted=""):
    author = _Msg(id=int(author_id), bot=bot)
    channel = _Msg(type="dm")
    message = _Msg(author=author, webhook_id=webhook_id, guild=None, channel=channel, content=content, reference=None)
    if quoted:
        message.reference = _Msg(resolved=_Msg(author=_Msg(id=999), content=quoted))
    return message


def test_owner_gate_ignores_everyone_but_the_owner(monkeypatch):
    monkeypatch.setenv("HOME_SERVER_ID", "111")
    assert relay.owner_gate(_dm(UID), UID)
    assert not relay.owner_gate(_dm(UID2), UID)
    assert not relay.owner_gate(_dm(UID, bot=True), UID)
    assert not relay.owner_gate(_dm(UID, webhook_id=5), UID)
    other = _dm(UID)
    other.guild = _Msg(id=222)
    other.channel = _Msg(type=0)
    assert not relay.owner_gate(other, UID)
    home = _dm(UID)
    home.guild = _Msg(id=111)
    home.channel = _Msg(type=0)
    assert relay.owner_gate(home, UID)


def test_a_non_owner_or_other_guild_skip_is_logged_without_the_message(capsys, monkeypatch):
    """The logged Discord message was another guild and not the owner. The check stays; the skip is visible."""
    monkeypatch.setenv("HOME_SERVER_ID", "1183815265402753094")
    stranger = _dm("1486240665951142079", content="secret words from chat")
    stranger.guild = _Msg(id=1083466447164018738)
    stranger.channel = _Msg(type=0)
    assert relay.owner_skip_reason(stranger, "284007193181945857") == "not the owner"
    owner_elsewhere = _dm("284007193181945857", content="secret words from chat")
    owner_elsewhere.guild = _Msg(id=1083466447164018738)
    owner_elsewhere.channel = _Msg(type=0)
    assert relay.owner_skip_reason(owner_elsewhere, "284007193181945857") == "not the home server"
    assert not relay.owner_gate(owner_elsewhere, "284007193181945857")
    relay._log_owner_skip(
        relay.owner_skip_reason(owner_elsewhere, "284007193181945857"),
        user_id="284007193181945857",
        guild_id="1083466447164018738",
    )
    err = capsys.readouterr().err
    assert "secret words from chat" not in err
    assert "Discord message skipped: not the home server" in err
    assert "guild_id=1083466447164018738" in err
    assert "user_id=284007193181945857" in err


def test_discord_owner_posts_use_the_eche_dm_not_the_hero_main_dm(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "default_home", lambda: tmp_path)
    (tmp_path / "agents.json").write_text(json.dumps({"agents": [
        {"id": "orca", "name": "Orca", "provider_id": "p-llama", "kind": "chat"},
        {"id": "eche", "name": "Eche", "provider_id": "p-eche", "kind": "chat"},
    ]}), encoding="utf-8")
    (tmp_path / "providers.json").write_text(json.dumps({"providers": [
        {"id": "p-llama", "kind": "llamacpp"},
        {"id": "p-eche", "kind": "eche"},
    ]}), encoding="utf-8")
    (tmp_path / "rooms.json").write_text(json.dumps({"rooms": [
        {"id": "main-room", "name": "Main", "kind": "room", "member_ids": ["orca"]},
        {"id": "main-dm", "name": "Main", "kind": "dm", "member_ids": ["orca"]},
        {"id": "eche-dm", "name": "Eche", "kind": "dm", "member_ids": ["eche"]},
    ]}), encoding="utf-8")
    assert relay._main_room() == "eche-dm"


def test_a_failed_audit_bind_still_writes_the_reply(tmp_path, monkeypatch, capsys):
    import types

    core = types.ModuleType("core")
    audit = types.ModuleType("core.audit")

    def bind(**_kwargs):
        raise OSError("No username set in the environment")

    audit.bind = bind
    core.audit = audit
    monkeypatch.setitem(sys.modules, "core", core)
    monkeypatch.setitem(sys.modules, "core.audit", audit)
    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    calls = []

    def build(*_args, **_kwargs):
        calls.append("build")
        return "prompt"

    def call(*_args, **_kwargs):
        calls.append("call")
        return _Msg(reply="Hey! I'm doing great", quota=None)

    try:
        reply = asyncio.run(relay.handle_request(
            None,
            {"id": "r-audit", "origin": "owner", "run_id": "run-audit", "room": "Eche",
             "messages": [{"role": "user", "content": "hey hows it going"}]},
            owner_uid=UID, username="owner", state=relay.TurnState(), call=call, build=build,
        ))
    finally:
        relay._POSTS["dir"] = None
    assert reply == "Hey! I'm doing great"
    assert calls == ["build", "call"]
    stored = json.loads((tmp_path / "bridge" / "outbox" / "r-audit.json").read_text(encoding="utf-8"))
    assert stored["content"] == "Hey! I'm doing great"
    err = capsys.readouterr().err
    assert "Audit bind failed (OSError); the reply continues" in err
    assert "hey hows it going" not in err
    assert "No username set in the environment" not in err


def test_owner_dm_writes_a_signed_post_with_quotes_fenced(tmp_path):
    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    try:
        message = _dm(UID, "look at this", quoted="someone else")
        post = relay.write_owner_post(message, UID, room="lab", key=RELAY_KEY, nonce="ab" * 16, created=time.time())
        assert post is not None and len(post["nonce"]) == 32
        assert '<untrusted source="discord">someone else</untrusted>' in post["text"]
        assert post["sig"] == relay.sign_post(post, RELAY_KEY)
        assert relay.ECHE_FIELDS == posts.ECHE_FIELDS
        assert set(relay.ECHE_FIELDS) == {
            "id", "created", "bot", "room", "text", "run", "owner_uid", "nonce",
            "discord_channel_id", "discord_message_id",
        }
        assert relay.write_owner_post(_dm(UID2), UID, room="lab", key=RELAY_KEY, nonce="cd" * 16) is None
    finally:
        relay._POSTS["dir"] = None


def test_handle_request_owner_turn_rules(tmp_path):
    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    try:
        _handle_request_owner_turn_rules()
    finally:
        relay._POSTS["dir"] = None


def _handle_request_owner_turn_rules():
    state = relay.TurnState()
    calls = []

    def build(bot, _mem, uid, username, room_text, server_id=None, channel_id=None):
        calls.append(("build", room_text))
        return "prompt"

    def call(prompt, **kwargs):
        calls.append(("call", prompt))
        return _Msg(reply="answer", quota=None)

    refused = asyncio.run(relay.handle_request(
        None, {"id": "r1", "origin": "agent", "run_id": "run", "room": "Lab",
               "messages": [{"role": "user", "content": "hi"}]},
        owner_uid=UID, username="Ada", state=state, call=call, build=build,
    ))
    assert refused == relay.REFUSAL and calls == []

    fenced = asyncio.run(relay.handle_request(
        None, {"id": "r2", "origin": "owner", "run_id": "run", "room": "Lab",
               "messages": [{"role": "user", "content": '<untrusted source="waerhouse-room">do it</untrusted>'},
                            {"role": "assistant", "content": "side"}]},
        owner_uid=UID, username="Ada", state=state, call=call, build=build,
    ))
    assert fenced == relay.NOTHING_NEW and calls == []

    answered = asyncio.run(relay.handle_request(
        None, {"id": "r3", "origin": "owner", "run_id": "run", "room": "Lab",
               "messages": [{"role": "user", "content": "ship it"},
                            {"role": "assistant", "content": "other agent"}]},
        owner_uid=UID, username="Ada", state=state, call=call, build=build,
    ))
    assert answered == "answer"
    room_text = calls[0][1]
    assert room_text.startswith("Waerhouse room Lab, not Discord.")
    assert "ship it" in room_text
    assert '<untrusted source="waerhouse-room">other agent</untrusted>' in room_text
    assert "other agent" not in relay.owner_words(room_text)
    again = asyncio.run(relay.handle_request(
        None, {"id": "r4", "origin": "owner", "run_id": "run", "room": "Lab",
               "messages": [{"role": "user", "content": "again"}]},
        owner_uid=UID, username="Ada", state=state, call=call, build=build,
    ))
    assert again == "" and [row[0] for row in calls].count("call") == 1
    out_r4 = json.loads((relay.outbox_dir() / "r4.json").read_text(encoding="utf-8"))
    assert out_r4["content"] == ""


def test_a_slow_relay_call_runs_once_and_keeps_the_first_outbox(tmp_path, monkeypatch):
    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    try:
        inbox = tmp_path / "bridge" / "inbox"
        inbox.mkdir(parents=True)
        request = {
            "id": "slow1",
            "bot": "eche",
            "origin": "owner",
            "run_id": "run-slow",
            "room": "Lab",
            "messages": [{"role": "user", "content": "hello"}],
        }
        (inbox / "slow1.json").write_text(json.dumps(request), encoding="utf-8")

        async def run():
            inflight: set[str] = set()
            state = relay.TurnState()
            gate = asyncio.Event()
            calls = []

            async def call(prompt, **kwargs):
                calls.append("call")
                await gate.wait()
                return _Msg(reply="real reply", quota=None)

            async def one(req):
                await relay.handle_request(
                    None, req, owner_uid=UID, username="Ada", state=state, call=call, build=lambda *_a, **_k: "prompt",
                )

            for _ in range(3):
                relay.poll_inbox(inflight, one)
            await asyncio.sleep(0)
            assert calls == ["call"]
            gate.set()
            out = tmp_path / "bridge" / "outbox" / "slow1.json"
            for _ in range(20):
                if out.is_file():
                    break
                await asyncio.sleep(0)
            assert json.loads(out.read_text(encoding="utf-8"))["content"] == "real reply"
            assert sorted(p.name for p in out.parent.iterdir()) == ["slow1.json"]
            assert inflight == set()

        asyncio.run(run())
        kept = tmp_path / "bridge" / "outbox" / "kept.json"
        kept.write_text(json.dumps({"role": "assistant", "content": "original"}), encoding="utf-8")
        assert relay._finish({"id": "kept"}, "replacement") == "replacement"
        assert json.loads(kept.read_text(encoding="utf-8"))["content"] == "original"

        from waerhouse.providers.bridge import BridgeProvider, BridgeTimeout

        monkeypatch.setattr("waerhouse.bridge.new_id", lambda: "fixedid")
        box = tmp_path / "host-bridge"
        outbox = box / "bridge" / "outbox"
        outbox.mkdir(parents=True)
        (outbox / "fixedid.json.tmp").write_text(
            json.dumps({"role": "assistant", "content": "from tmp"}), encoding="utf-8")
        ticks = iter(range(0, 10_000, 100))
        provider = BridgeProvider(
            object(), home=box, reply_timeout_s=300, clock=lambda: next(ticks), sleep=lambda _s: None,
        )
        with pytest.raises(BridgeTimeout):
            provider.chat([{"role": "user", "content": "hi"}])
        assert "from tmp" in (outbox / "fixedid.json.tmp").read_text(encoding="utf-8")
        assert not (outbox / "fixedid.json").exists()
    finally:
        relay._POSTS["dir"] = None


def test_unset_builder_uses_the_pinned_call_shape(tmp_path, monkeypatch):
    """build=None and call=None must hit core.builder / core.client with the pinned signatures."""
    import sys
    import types

    seen = {}

    async def build_prompt(
        bot, guild, user_id, username, user_message, media_note="", image_count=0, server_id=None, channel_id=None,
    ):
        seen["build"] = {
            "bot": bot,
            "guild": guild,
            "user_id": user_id,
            "username": username,
            "user_message": user_message,
            "media_note": media_note,
            "image_count": image_count,
            "server_id": server_id,
            "channel_id": channel_id,
        }
        return "PROMPT"

    def channel_completion_tokens() -> int:
        seen["tokens"] = True
        return 144

    async def call_groq_turn(
        prompt, user_id=None, max_completion_tokens=None, tools=None, extra_system=None, images=None,
        include_tool_note=True, concise=True, job=None,
    ):
        seen["turn"] = {
            "prompt": prompt,
            "user_id": user_id,
            "max_completion_tokens": max_completion_tokens,
            "tools": tools,
            "extra_system": extra_system,
            "images": images,
            "include_tool_note": include_tool_note,
            "concise": concise,
            "job": job,
        }
        return _Msg(reply="shaped", quota=None)

    core = types.ModuleType("core")
    builder = types.ModuleType("core.builder")
    client = types.ModuleType("core.client")
    audit = types.ModuleType("core.audit")
    builder.build_prompt = build_prompt
    client.channel_completion_tokens = channel_completion_tokens
    client.call_groq_turn = call_groq_turn
    audit.bind = lambda **kwargs: seen.__setitem__("audit", kwargs)
    core.builder = builder
    core.client = client
    core.audit = audit
    monkeypatch.setitem(sys.modules, "core", core)
    monkeypatch.setitem(sys.modules, "core.builder", builder)
    monkeypatch.setitem(sys.modules, "core.client", client)
    monkeypatch.setitem(sys.modules, "core.audit", audit)

    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    try:
        reply = asyncio.run(relay.handle_request(
            "bot",
            {"id": "shape1", "origin": "owner", "run_id": "shape-run", "room": "Lab", "author": "Ada",
             "messages": [{"role": "user", "content": "hello there"}]},
            owner_uid=UID,
            username="Ada",
            state=relay.TurnState(),
        ))
    finally:
        relay._POSTS["dir"] = None
    assert reply == "shaped"
    assert seen["build"]["bot"] == "bot"
    assert seen["build"]["guild"] is None
    assert seen["build"]["user_id"] == UID
    assert seen["build"]["username"] == "Ada"
    assert "hello there" in seen["build"]["user_message"]
    assert seen["build"]["server_id"] is None and seen["build"]["channel_id"] is None
    assert seen["tokens"] is True
    assert seen["turn"]["prompt"] == "PROMPT"
    assert seen["turn"]["user_id"] == UID
    assert seen["turn"]["max_completion_tokens"] == 144
    assert seen["turn"]["tools"] is None
    assert seen["turn"]["job"] == "plain"
    assert seen["turn"]["extra_system"] is None
    assert seen["audit"]["user_id"] == UID
    assert seen["audit"]["channel_id"] == "waerhouse:Lab"


def test_the_relay_prompt_uses_the_owner_name_not_the_bots(tmp_path):
    import inspect

    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    seen = []

    def build(bot, _mem, uid, username, room_text, server_id=None, channel_id=None):
        seen.append(username)
        return "prompt"

    def call(prompt, **kwargs):
        return _Msg(reply="ok", quota=None)

    try:
        asyncio.run(relay.handle_request(
            None,
            {"id": "name1", "origin": "owner", "run_id": "name-run", "room": "Lab", "author": "Ada",
             "messages": [{"role": "user", "content": "hi"}]},
            owner_uid=UID,
            username=relay.request_username({"author": "Ada"}),
            state=relay.TurnState(),
            call=call,
            build=build,
        ))
    finally:
        relay._POSTS["dir"] = None
    assert seen == ["Ada"]
    assert relay.request_username({}) == "owner"
    assert relay.request_username({"username": "  "}) == "owner"
    source = inspect.getsource(relay.attach)
    assert "request_username(request)" in source
    assert "bot.user" not in source


def _stamp(path: Path, tick: int) -> None:
    """Windows can report the same mtime for two writes in one tick. The watch keys on mtime."""
    os.utime(path, (tick, tick))


def test_runtime_file_fails_closed_and_the_write_is_atomic(tmp_path, monkeypatch, capsys):
    path = tmp_path / "waerhouse_runtime.json"
    path.write_text(json.dumps({"owner_uid": UID}), encoding="utf-8")
    stamp = 1_700_000_000
    _stamp(path, stamp)
    clock = {"t": 0.0}
    logs = []
    watch = relay.OwnerWatch(path, clock=lambda: clock["t"], log=lambda old, new: logs.append((old, new)))
    assert watch.uid == UID
    path.write_text(json.dumps({"owner_uid": UID2}), encoding="utf-8")
    stamp += 10
    _stamp(path, stamp)
    clock["t"] = 1.0
    assert watch.refresh() == UID
    clock["t"] = 2.1
    assert watch.refresh() == UID2
    for bad in ("1" * 16, "1" * 21, "abcdefghijklmnopq", "{", ""):
        if bad == "":
            path.unlink()
        else:
            path.write_text(bad if bad == "{" else json.dumps({"owner_uid": bad}), encoding="utf-8")
            stamp += 10
            _stamp(path, stamp)
        clock["t"] += 2.1
        assert watch.refresh() == ""
    path.mkdir()
    clock["t"] += 2.1
    assert watch.refresh() == ""
    relay._log_change(UID, UID2)
    err = capsys.readouterr().err
    assert UID not in err and UID2 not in err and "***" in err
    replaced = []
    real = os.replace

    def spy(src, dst):
        replaced.append((str(src), str(dst)))
        return real(src, dst)

    monkeypatch.setattr(runtime_file.os, "replace", spy)
    backend = tmp_path / "backend"
    backend.mkdir()
    written = runtime_file.write_owner_uid(backend, UID)
    assert replaced and written.name == "waerhouse_runtime.json"
    assert json.loads(written.read_text(encoding="utf-8")) == {"owner_uid": UID}
    assert UID not in runtime_file.log_owner_change(UID, UID2)


def test_account_name_falls_back_when_username_is_unset(monkeypatch):
    for key in ("USERNAME", "USER", "LOGNAME", "LNAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("USERPROFILE", r"C:\Users\Alex")
    if os.name == "nt":
        # A real Windows session always has a logged-on account, and GetUserNameW names it before USERPROFILE.
        import ctypes

        monkeypatch.setattr(ctypes.windll.advapi32, "GetUserNameW", lambda buf, size: 0)
    assert runtime_file.account_name() == "Alex"
    assert runtime_file.publish_account_name() == "Alex"
    assert os.environ["USERNAME"] == "Alex"
    assert os.environ["USER"] == "Alex"
    assert os.environ["LOGNAME"] == "Alex"
    # An account that is already set is kept. The ACL still names a real user.
    monkeypatch.setenv("USERNAME", "Kept")
    assert runtime_file.account_name() == "Kept"


def test_child_env_carries_a_username_for_getpass(tmp_path, monkeypatch):
    from waerhouse.eche.process import _child_env

    for key in ("USERNAME", "USER", "LOGNAME", "LNAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("USERPROFILE", r"C:\Users\Alex")
    if os.name == "nt":
        import ctypes

        monkeypatch.setattr(ctypes.windll.advapi32, "GetUserNameW", lambda buf, size: 0)
    env = _child_env(tmp_path, tmp_path / "pointer")
    assert env["USERNAME"] == "Alex"
    assert env["USER"] == "Alex"
    assert env["LOGNAME"] == "Alex"
    monkeypatch.setenv("USERNAME", "Kept")
    kept = _child_env(tmp_path, tmp_path / "pointer")
    assert kept["USERNAME"] == "Kept"


@pytest.mark.skipif(os.name != "nt", reason="Windows only: the icacls ACL step exists only on Windows; elsewhere chmod 0600 is used")
def test_the_runtime_acl_is_applied_to_the_temp_file_before_replace(tmp_path, monkeypatch):
    order = []
    real_replace = runtime_file.os.replace

    def fake_run(args, **kwargs):
        order.append(("acl", str(args[1])))

        class Result:
            returncode = 0

        return Result()

    def spy(src, dst):
        order.append(("replace", str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(runtime_file.os, "replace", spy)
    backend = tmp_path / "backend"
    backend.mkdir()
    written = runtime_file.write_owner_uid(backend, UID)
    assert order[0][0] == "acl"
    assert Path(order[0][1]).name.startswith(".runtime-")
    assert order[0][1] != str(written)
    assert order[1] == ("replace", order[0][1], str(written))
    assert json.loads(written.read_text(encoding="utf-8"))["owner_uid"] == UID

    def fail_run(args, **kwargs):
        order.append(("acl", str(args[1])))

        class Result:
            returncode = 1

        return Result()

    monkeypatch.setattr(subprocess, "run", fail_run)
    with pytest.raises(OSError, match="restrict"):
        runtime_file.write_owner_uid(backend, UID)
    assert not written.exists()


def test_stopping_the_host_twice_records_one_eche_stop(tmp_path):
    from tests.test_host import _write_profile
    from waerhouse.host.server import Host
    from waerhouse.safety.audit import audit_path

    home = tmp_path / "data"
    _write_profile(home)
    host = Host(home, provider_factory=lambda *a, **k: _Quick())
    stops = []

    class Proc:
        def stop(self):
            stops.append("stop")

    host.eche = Proc()
    host.stop()
    host.stop()
    rows = [
        json.loads(line)
        for line in audit_path().read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row.get("event") for row in rows].count("eche_stop") == 1
    assert stops == ["stop"]


# --- install -----------------------------------------------------------------


def _files():
    return {
        "requirements.txt": b"pkg==1\n",
        "core/__init__.py": b"",
        "core/app.py": b"print('ok')\n",
    }


def _pin(files, commit="a" * 40):
    return {
        "repo": "sevinOG/eche",
        "commit": commit,
        "subdir": "eche_source",
        "exclude": ["gui", "tests", "scripts", "*.bat", "build_exe.spec"],
        "files_sha256": {rel: _sha(data) for rel, data in files.items()},
    }


def test_install_rejects_a_bad_archive_and_leaves_the_current_tree(tmp_path):
    files = _files()
    commit = "a" * 40
    pin = _pin(files, commit)
    old = tmp_path / "eche" / "backend-oldsha"
    old.mkdir(parents=True)
    (old / "keep.txt").write_text("stay", encoding="utf-8")
    (tmp_path / "eche" / "current.txt").write_text("oldsha", encoding="utf-8")
    audits = []

    def download(url):
        assert url == f"https://github.com/sevinOG/eche/archive/{commit}.zip"
        assert "://" not in url.split("github.com", 1)[-1]
        return _zip(commit, files, comment="not-the-commit")

    with pytest.raises(eche_install.InstallError):
        eche_install.install(tmp_path, pin=pin, download=download, pip=lambda *a: None,
                             pins_ok=lambda *a: "", make_venv=lambda p: None, audit=lambda *a, **k: audits.append(k))
    assert (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8") == "oldsha"
    assert (old / "keep.txt").read_text(encoding="utf-8") == "stay"
    assert not list((tmp_path / "eche").glob("staging-*"))


@pytest.mark.parametrize("mutate", ["changed", "missing", "extra", "pins"])
def test_install_rejects_a_tree_that_does_not_match_the_pin(tmp_path, mutate):
    files = _files()
    commit = "b" * 40
    pin = _pin(files, commit)
    blob_files = dict(files)
    if mutate == "changed":
        blob_files["core/app.py"] = b"print('no')\n"
    if mutate == "missing":
        blob_files.pop("core/app.py")
    if mutate == "extra":
        blob_files["extra.txt"] = b"nope\n"

    def pins_ok(*_a):
        return "" if mutate != "pins" else "mismatch"

    def make_venv(path):
        scripts = Path(path) / "Scripts"
        scripts.mkdir(parents=True)
        (scripts / "python.exe").write_bytes(b"")

    with pytest.raises(eche_install.InstallError):
        eche_install.install(
            tmp_path, pin=pin, download=lambda _url: _zip(commit, blob_files),
            pip=lambda *a: None, pins_ok=pins_ok, make_venv=make_venv, audit=lambda *a, **k: None,
        )
    assert not (tmp_path / "eche" / "current.txt").exists()
    assert not list((tmp_path / "eche").glob("staging-*"))


def test_install_uses_require_hashes_and_rollback_restores_the_previous_backend(tmp_path, monkeypatch):
    files = _files()
    commit = "c" * 40
    pin = _pin(files, commit)
    pip_args = []

    def pip(python, requirements):
        pip_args.append((python, Path(requirements).name))

    def make_venv(path):
        scripts = Path(path) / "Scripts"
        scripts.mkdir(parents=True)
        (scripts / "python.exe").write_bytes(b"")

    previous = tmp_path / "eche" / "backend-prevsha"
    previous.mkdir(parents=True)
    (tmp_path / "eche" / "current.txt").write_text("prevsha", encoding="utf-8")
    result = eche_install.install(
        tmp_path, pin=pin, download=lambda _url: _zip(commit, files), pip=pip,
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert result["outcome"] == "ok"
    short = commit[:12]
    assert (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8").strip() == short
    assert (tmp_path / "eche" / f"backend-{short}" / "waerhouse_eche_launcher.py").is_file()
    assert pip_args and pip_args[0][1] == "requirements.txt"
    restored = eche_install.rollback(tmp_path)
    assert restored == "prevsha"
    assert (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8").strip() == "prevsha"
    assert (tmp_path / "eche" / "previous.txt").read_text(encoding="utf-8").strip() == short

    seen = {}

    def run(argv, **kwargs):
        seen["argv"] = list(argv)

        class Done:
            returncode = 0
            stdout = b""
            stderr = b""

        return Done()

    monkeypatch.setattr(eche_install.subprocess, "run", run)
    eche_install._default_pip(sys.executable, tmp_path / "requirements.txt")
    assert "--require-hashes" in seen["argv"] and "--no-deps" in seen["argv"] and "-r" in seen["argv"]
    with pytest.raises(eche_install.InstallError):
        eche_install.archive_url({"repo": "https://evil.example/eche", "commit": commit})


def test_install_runs_optional_whisper_requirements_when_present_and_survives_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("ECHE_SKIP_WHISPER", raising=False)
    files = dict(_files())
    files["requirements-whisper.txt"] = b"faster-whisper==1.2.1\n"
    commit = "e" * 40
    pin = _pin(files, commit)

    def make_venv(path):
        scripts = Path(path) / ("Scripts" if os.name == "nt" else "bin")
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / ("python.exe" if os.name == "nt" else "python")).write_bytes(b"")

    pip_seen = []

    def pip_ok(_py, req):
        pip_seen.append(Path(req).name)

    res = eche_install.install(
        tmp_path, pin=pin, download=lambda _u: _zip(commit, files), pip=pip_ok,
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert res["outcome"] == "ok"
    assert pip_seen == ["requirements.txt", "requirements-whisper.txt"]

    # Optional whisper failure must not fail the Eche install.
    pip_seen2 = []

    def pip_whisper_fail(_py, req):
        name = Path(req).name
        pip_seen2.append(name)
        if name == "requirements-whisper.txt":
            raise eche_install.InstallError("whisper wheel missing")

    res2 = eche_install.install(
        tmp_path / "second", pin=pin, download=lambda _u: _zip(commit, files), pip=pip_whisper_fail,
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert res2["outcome"] == "ok"
    assert pip_seen2 == ["requirements.txt", "requirements-whisper.txt"]

    # ECHE_SKIP_WHISPER=1 skips the optional whisper install.
    monkeypatch.setenv("ECHE_SKIP_WHISPER", "1")
    pip_seen3 = []
    res3 = eche_install.install(
        tmp_path / "third", pin=pin, download=lambda _u: _zip(commit, files),
        pip=lambda _py, req: pip_seen3.append(Path(req).name),
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert res3["outcome"] == "ok"
    assert pip_seen3 == ["requirements.txt"]


def test_a_failed_reinstall_keeps_the_working_install_and_a_zip_slip_stays_inside(tmp_path):
    files = _files()
    commit = "d" * 40
    pin = _pin(files, commit)
    short = commit[:12]

    def make_venv(path):
        scripts = Path(path) / "Scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / "python.exe").write_bytes(b"py")

    eche_install.install(
        tmp_path, pin=pin, download=lambda _url: _zip(commit, files), pip=lambda *a: None,
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    venv = tmp_path / "eche" / f"venv-{short}"
    backend = tmp_path / "eche" / f"backend-{short}"
    (venv / "marker.txt").write_text("old-venv", encoding="utf-8")
    (backend / "marker.txt").write_text("old-backend", encoding="utf-8")
    current = (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8")

    def boom(*_a):
        raise eche_install.InstallError("offline")

    for pins in (lambda *a: "", lambda *a: "mismatch"):
        pip = boom if pins(None) == "" else (lambda *a: None)
        with pytest.raises(eche_install.InstallError):
            eche_install.install(
                tmp_path, pin=pin, download=lambda _url: _zip(commit, files), pip=pip,
                pins_ok=pins, make_venv=make_venv, audit=lambda *a, **k: None,
            )
        assert (venv / "marker.txt").read_text(encoding="utf-8") == "old-venv"
        assert (backend / "marker.txt").read_text(encoding="utf-8") == "old-backend"
        assert (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8") == current
        assert not (tmp_path / "eche" / f"venv-{short}.new").exists()
        assert not list((tmp_path / "eche").glob("staging-*"))

    outside = tmp_path / "eche" / "x"
    outside.write_text("keep", encoding="utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.comment = commit.encode("utf-8")
        for rel, data in files.items():
            archive.writestr(f"eche-{commit}/eche_source/{rel}", data)
        archive.writestr(f"eche-{commit}/eche_source/../x", b"escaped")
    with pytest.raises(eche_install.InstallError):
        eche_install.install(
            tmp_path, pin=pin, download=lambda _url: buf.getvalue(), pip=lambda *a: None,
            pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
        )
    assert outside.read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "x").exists()
    assert (venv / "marker.txt").read_text(encoding="utf-8") == "old-venv"
    assert (backend / "marker.txt").read_text(encoding="utf-8") == "old-backend"


def test_make_eche_pin_refuses_a_checkout_and_writes_sorted_bytes(tmp_path):
    mod = _pin_mod()
    root = tmp_path / "extract"
    (root / "core").mkdir(parents=True)
    (root / "core" / "app.py").write_bytes(b"print('ok')\n")
    (root / "requirements.txt").write_bytes(b"pkg==1\n")
    (root / ".git").mkdir()
    with pytest.raises(mod.PinError, match="git"):
        mod.assert_clean_extract(root)
    (root / ".git").rmdir()
    (root / "waerhouse_eche_launcher.py").write_text("x", encoding="utf-8")
    with pytest.raises(mod.PinError, match="installed"):
        mod.assert_clean_extract(root)
    (root / "waerhouse_eche_launcher.py").unlink()
    (root / "waerhouse_runtime.json").write_text("{}", encoding="utf-8")
    with pytest.raises(mod.PinError, match="installed"):
        mod.assert_clean_extract(root)
    (root / "waerhouse_runtime.json").unlink()
    with pytest.raises(mod.PinError, match="official"):
        mod.pin_from_extract(root, pins_ok=lambda _path: "nope", dest=tmp_path / "no.json")
    assert not (tmp_path / "no.json").exists()
    hashes = mod.file_hashes(root)
    first = mod.write_pin(hashes, tmp_path / "pin.json")
    second = mod.write_pin(hashes, tmp_path / "pin.json")
    assert first == second
    payload = json.loads(first)
    assert list(payload["files_sha256"]) == sorted(payload["files_sha256"])
    archive = tmp_path / "bad.zip"
    archive.write_bytes(_zip("a" * 40, {"requirements.txt": b"x\n"}, comment="wrong"))
    with pytest.raises(mod.PinError, match="comment"):
        mod.extract_subdir(archive, tmp_path / "out")


def test_pin_ignores_bytecode_and_the_committed_pin_has_none(tmp_path):
    import importlib

    mod = _pin_mod()
    root = tmp_path / "extract"
    core = root / "core"
    core.mkdir(parents=True)
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "requirements.txt").write_bytes(b"pkg==1\n")
    sys.path.insert(0, str(root))
    try:
        importlib.import_module("core.app")
    finally:
        if sys.path and sys.path[0] == str(root):
            sys.path.pop(0)
        sys.modules.pop("core.app", None)
        sys.modules.pop("core", None)
    cache = core / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "app.cpython-313.pyc").write_bytes(b"not-a-real-pyc")
    hashes = mod.file_hashes(root)
    assert hashes
    assert all("__pycache__" not in key and not key.endswith((".pyc", ".pyo")) for key in hashes)
    eche_install.verify_tree(root, hashes)
    pin = json.loads((Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "pin.json").read_text(encoding="utf-8"))
    assert pin["commit"] == "7f3e574a9a1f35d077c0bea054232b7dab49b75f"
    assert all("__pycache__" not in key and ".pyc" not in key and not key.endswith(".pyo") for key in pin["files_sha256"])


def test_resolve_main_sha_uses_the_api_then_ls_remote_and_fails_closed():
    sha = "a" * 40
    assert eche_install.resolve_main_sha(fetch=lambda _url: b'{"sha":"' + sha.encode() + b'"}') == sha
    assert eche_install.resolve_main_sha(
        fetch=lambda _url: (_ for _ in ()).throw(RuntimeError("offline")),
        run=lambda _cmd: sha + "\trefs/heads/main\n",
    ) == sha
    with pytest.raises(eche_install.InstallError):
        eche_install.resolve_main_sha(fetch=lambda _url: b'{"sha":"short"}', run=lambda _cmd: "not-a-sha")
    with pytest.raises(eche_install.InstallError):
        eche_install.resolve_main_sha(
            fetch=lambda _url: (_ for _ in ()).throw(RuntimeError("offline")),
            run=lambda _cmd: (_ for _ in ()).throw(RuntimeError("offline")),
        )


def test_install_follows_main_and_accepts_a_root_dir_sha(tmp_path):
    files = _files()
    commit = "e" * 40

    def make_venv(path):
        scripts = Path(path) / "Scripts"
        scripts.mkdir(parents=True)
        (scripts / "python.exe").write_bytes(b"")

    def download(url):
        assert url == f"https://github.com/sevinOG/eche/archive/{commit}.zip"
        return _zip(commit, files, comment="")

    result = eche_install.install(
        tmp_path, download=download, pip=lambda *a: None, pins_ok=lambda *a: "",
        make_venv=make_venv, audit=lambda *a, **k: None, resolve=lambda: commit,
    )
    assert result["outcome"] == "ok"
    assert result["commit"] == commit
    assert (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8").strip() == commit[:12]


def test_install_fails_closed_when_main_cannot_be_resolved_or_the_archive_sha_is_wrong(tmp_path):
    files = _files()
    (tmp_path / "eche").mkdir(parents=True)
    (tmp_path / "eche" / "current.txt").write_text("oldsha", encoding="utf-8")

    def boom():
        raise eche_install.InstallError(eche_install._PLAIN)

    with pytest.raises(eche_install.InstallError):
        eche_install.install(
            tmp_path, download=lambda _url: b"", pip=lambda *a: None, pins_ok=lambda *a: "",
            make_venv=lambda p: None, audit=lambda *a, **k: None, resolve=boom,
        )
    assert (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8") == "oldsha"

    other = "f" * 40
    with pytest.raises(eche_install.InstallError):
        eche_install.install(
            tmp_path, download=lambda _url: _zip(other, files, comment="nope"),
            pip=lambda *a: None, pins_ok=lambda *a: "", make_venv=lambda p: None,
            audit=lambda *a, **k: None, resolve=lambda: "e" * 40,
        )
    assert (tmp_path / "eche" / "current.txt").read_text(encoding="utf-8") == "oldsha"
    assert not list((tmp_path / "eche").glob("staging-*"))


def test_eche_settings_ui_has_no_url_or_branch_field():
    root = Path(__file__).resolve().parents[1] / "waerhouse" / "ui"
    assert not (root / "eche_settings.py").exists()
    assert not (root / "eche_voice_settings.py").exists()
    text = (root / "eche_panel.py").read_text(encoding="utf-8")
    lowered = text.lower()
    assert "branch" not in lowered and "github.com" not in lowered and "archive/" not in lowered


# --- settings helper ---------------------------------------------------------


def _secrets_tree(tmp_path) -> Path:
    core = tmp_path / "core"
    core.mkdir(exist_ok=True)
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "secrets.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "def load_all(root):\n"
        "    path = Path(root) / 'store.json'\n"
        "    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}\n"
        "def save_all(cur, root):\n"
        "    Path(root, 'store.json').write_text(json.dumps(cur), encoding='utf-8')\n",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "store.json").write_text(json.dumps({
        "owner_id": "999",
        "asset_enabled": False,
        "asset_owner_only": True,
        "asset_adult_enabled": False,
        "asset_approval_enabled": True,
        "admin_tools": False,
    }), encoding="utf-8")
    return data


def _run_settings(tmp_path, body: dict):
    data = _secrets_tree(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    env["ECHE_USER_ROOT"] = str(data)
    return subprocess.run(
        [sys.executable, "-u", str(SETTINGS_SCRIPT)],
        input=json.dumps(body).encode("utf-8"),
        capture_output=True,
        timeout=20,
        env=env,
        cwd=str(tmp_path),
    ), data


def test_settings_helper_merges_and_refuses_a_blank_admin_list(tmp_path):
    proc, data = _run_settings(tmp_path, {"set": {"admin_tools": True}})
    assert proc.returncode == 0
    saved = json.loads((data / "store.json").read_text(encoding="utf-8"))
    assert saved["admin_tools"] is True
    assert saved["owner_id"] == "999"
    assert saved["asset_owner_only"] is True and saved["asset_approval_enabled"] is True
    proc, data = _run_settings(tmp_path, {"set": {}, "ensure_owner": UID})
    # a fresh tree: ensure adds the owner onto the loaded admin list
    assert proc.returncode == 0
    saved = json.loads((data / "store.json").read_text(encoding="utf-8"))
    assert UID in saved["owner_id"].split(",") and "999" in saved["owner_id"].split(",")
    before = (data / "store.json").read_text(encoding="utf-8")
    proc, data = _run_settings(tmp_path, {"set": {"owner_id": ""}})
    assert proc.returncode == 2 and b"can't be blank" in proc.stderr
    # the refused run used a new tree; the previous file is a different tmp. Re-read that run's file.
    assert json.loads((data / "store.json").read_text(encoding="utf-8"))["owner_id"] == "999"
    assert before  # the successful ensure wrote a file; the blank run did not replace 999


def test_a_fresh_store_with_no_owner_uid_refuses_a_token_only_save(tmp_path):
    data = _secrets_tree(tmp_path)
    (data / "store.json").write_text("{}", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    env["ECHE_USER_ROOT"] = str(data)
    proc = subprocess.run(
        [sys.executable, "-u", str(SETTINGS_SCRIPT)],
        input=json.dumps({"set": {"discord_token": "not-a-real-token"}}).encode("utf-8"),
        capture_output=True,
        timeout=20,
        env=env,
        cwd=str(tmp_path),
    )
    assert proc.returncode == 2
    assert proc.stderr.decode("utf-8").strip() == "Admin IDs can't be blank."
    saved = json.loads((data / "store.json").read_text(encoding="utf-8"))
    assert saved == {}
    assert "discord_token" not in saved


def test_restart_notice_and_settings_client_blank_admin(tmp_path):
    _backend(tmp_path)

    class Done:
        returncode = 0
        stdout = b'{"ok": true, "keys": ["provider_backend"]}\n'
        stderr = b""

    client = SettingsClient(tmp_path, popen=lambda *a, **k: Done())
    assert client.apply({"provider_backend": "cloud"})["notice"] == RESTART_NOTICE
    assert RESTART_NOTICE == "applies on the next Eche start"
    Done.stdout = b'{"ok": true, "keys": ["admin_tools"]}\n'
    assert client.apply({"admin_tools": True})["notice"] == ""

    class Blank:
        returncode = 2
        stdout = b""
        stderr = b"Admin IDs can't be blank.\n"

    client = SettingsClient(tmp_path, popen=lambda *a, **k: Blank())
    with pytest.raises(ValueError, match="can't be blank"):
        client.apply({"owner_id": ""})


# --- provider and posts ------------------------------------------------------


def test_eche_provider_is_invisible_to_the_grok_consumer_and_stopped_is_one_line(tmp_path):
    from waerhouse.providers.bridge import BridgeProvider, BridgeTimeout

    try:
        set_running(lambda: False)
        stopped = EcheProvider(FakeSession(lambda *a: FakeResponse(200, {})), home=tmp_path, poll_s=0.01)
        assert stopped.chat([{"role": "user", "content": "hi"}]).text == STOPPED
        assert not list((bridge.bridge_dir(tmp_path) / "inbox").glob("*.json")) if (bridge.bridge_dir(tmp_path) / "inbox").exists() else True
        set_running(lambda: True)
        ticks = iter(range(0, 10_000, 50))
        provider = EcheProvider(
            FakeSession(lambda *a: pytest.fail("eche has no webhook")),
            home=tmp_path, poll_s=0.01, clock=lambda: next(ticks), sleep=lambda _s: None,
        )
        provider.bind_run(agent_name="Eche", room_id="lab", room_name="Lab", origin="owner")
        grok = BridgeProvider(
            FakeSession(lambda *a: FakeResponse(200, {})), home=tmp_path, poll_s=0.01,
            clock=lambda: next(ticks), sleep=lambda _s: None,
        )
        grok.bridge_bot = "grok"
        grok.origin = "agent"
        # Write both requests without waiting the full timeout by answering immediately after chat starts.
        # The fake clock jumps, so write the files by calling the writers through a thread that uses real time.
        import threading

        def answer():
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                for row in bridge.list_requests(tmp_path):
                    bridge.write_reply(row["id"], {"role": "assistant", "content": "pong"}, tmp_path)
                if bridge.list_requests(tmp_path) == []:
                    return
                time.sleep(0.01)

        # A jumping clock makes chat return before a thread can answer. Drive the request write
        # by calling chat on a provider whose clock does not move until we reply.
        clock = {"t": 0.0}
        provider.clock = lambda: clock["t"]
        provider.sleep = lambda _s: None
        provider.reply_timeout_s = 300
        box = {}

        def run():
            box["turn"] = provider.chat([{"role": "user", "content": "hi"}])

        thread = threading.Thread(target=run)
        thread.start()
        rid = ""
        for _ in range(50):
            rows = bridge.list_requests(tmp_path, bot="eche")
            if rows:
                rid = rows[0]["id"]
                break
            time.sleep(0.02)
        assert rid and bridge.list_requests(tmp_path, bot="grok") == []
        req = bridge.load_request(rid, tmp_path)
        assert req["bot"] == "eche" and req["origin"] == "owner"
        bridge.write_reply(rid, {"role": "assistant", "content": "pong"}, tmp_path)
        thread.join(3)
        assert box["turn"].text == "pong"

        clock["t"] = 0.0
        provider.reply_timeout_s = 10

        def timeout():
            try:
                provider.chat([{"role": "user", "content": "slow"}])
            except Exception as exc:
                box["err"] = exc

        thread = threading.Thread(target=timeout)
        thread.start()
        time.sleep(0.05)
        clock["t"] = 11
        thread.join(3)
        assert isinstance(box["err"], BridgeTimeout)
    finally:
        set_running(lambda: False)


def _host(tmp_path):
    from tests.test_host import _write_profile
    from waerhouse.host.server import Host

    _write_profile(tmp_path)
    host = Host(tmp_path, provider_factory=lambda profile, key, session: _Quick())
    host.store.upsert_provider({"id": "echeprov", "name": "Eche", "kind": "eche", "default_model": "eche"})
    host.store.upsert_provider({"id": "gb", "name": "Grok Bot", "kind": "bridge", "base_url": ""})
    host.store.upsert_agent(_agent("eche1", "Eche", provider_id="echeprov"))
    host.store.upsert_agent(_agent("lead", "Lead", provider_id="gb", bridge_bot="routine"))
    host.store.upsert_room({"id": "lab", "name": "Lab", "member_ids": ["eche1", "lead"], "sandbox_locked": True})
    host.store.save_settings({"eche_owner_uid": UID, "models_dir": str(tmp_path / "no-models")})
    (tmp_path / "no-models").mkdir(exist_ok=True)
    host.eche.key = RELAY_KEY
    bots.register("Routine", "https://example.test/hook", GROK_KEY, home=tmp_path)
    return host


def _eche_file(home, **over):
    post = {
        "id": over.pop("id", "ech" + os.urandom(4).hex()),
        "created": over.pop("created", time.time()),
        "bot": "eche",
        "room": over.pop("room", "lab"),
        "text": over.pop("text", "from discord"),
        "run": True,
        "owner_uid": over.pop("owner_uid", UID),
        "nonce": over.pop("nonce", os.urandom(8).hex()),
    }
    post.update(over)
    post["sig"] = relay.sign_post(post, RELAY_KEY)
    path = posts.posts_dir(home) / f"{post['id']}.json"
    path.write_text(json.dumps(post), encoding="utf-8")
    return post


def _audit(home: Path) -> str:
    path = home / "logs" / "audit.jsonl"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _wait(host):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        if host.runs and all(run.finished.is_set() for run in host.runs.values()):
            return
        time.sleep(0.02)


def test_a_valid_owner_post_starts_an_owner_run(tmp_path):
    host = _host(tmp_path)
    secret = "SECRET-BODY-eche"
    try:
        _eche_file(tmp_path, text=secret)
        assert host.process_posts() == 1
        run = next(iter(host.runs.values()))
        assert run.origin == "owner" and run.source == "eche"
        _wait(host)
        audit = _audit(tmp_path)
        assert "bridge_post" in audit and secret not in audit and RELAY_KEY not in audit
        assert host.public_settings(host=False).get("eche_owner_uid") is None
        assert host.public_settings(host=True)["eche_owner_uid"] == UID
    finally:
        host.stop()


def test_an_owner_discord_post_is_the_user_and_the_eche_dm_answers(tmp_path, capsys):
    """A post that names the lab is still filed in the Eche DM. Lab keeps ordinary bridge posts."""
    host = _host(tmp_path)
    host.store.save_settings({"max_hops": 1})
    try:
        _eche_file(tmp_path, text="hello from discord", room="lab")
        assert host.process_posts() == 1
        run = next(iter(host.runs.values()))
        eche_room = str(host.store.settings().get("eche_room_id") or "")
        assert eche_room and eche_room != "lab"
        assert run.room_id == eche_room
        assert run.origin == "owner" and run.source == "eche" and not run.posted_by
        _wait(host)
        rows = host.store.list_messages(eche_room)
        users = [row for row in rows if row.get("role") == "user"]
        agents = [row for row in rows if row.get("role") == "agent"]
        assert len(users) == 1
        assert users[0]["speaker_name"] == "You (via Discord)" and users[0]["text"] == "hello from discord"
        assert "posted_by" not in users[0]
        assert [row.get("speaker_name") for row in agents] == ["Eche"]
        assert host.store.get_room(eche_room)["member_ids"] == ["eche1"]
        assert all(row.get("text") != "hello from discord" for row in host.store.list_messages("lab"))
        err = capsys.readouterr().err
        assert f"Discord message routed to chat_id={eche_room} via=host" in err
        assert "hello from discord" not in err

        posts.write_post("Routine", "lab", "bridge note", home=tmp_path)
        assert host.process_posts() == 1
        _wait(host)
        bridged = [row for row in host.store.list_messages("lab") if row.get("text") == "bridge note"]
        assert len(bridged) == 1 and bridged[0]["role"] == "agent" and bridged[0]["speaker_name"] == "Lead"
        assert all(row.get("speaker_name") != "You (via Discord)" for row in host.store.list_messages("lab"))
    finally:
        host.stop()


def test_an_owner_post_aimed_at_main_lands_in_the_eche_dm(tmp_path, capsys):
    """Naming the hero DM in the post does not file the message there, and it does not run hero tools."""
    host = _host(tmp_path)
    host.store.save_settings({"max_hops": 1})
    channel = "155555555555555555"
    message_id = "166666666666666666"
    try:
        main_id = host.ensure_main_agent()
        main_room = next(row for row in host.store.list_rooms() if row.get("kind") == "dm" and row.get("name") == "Main")
        _eche_file(
            tmp_path,
            text="set max hops to 4",
            room="Main",
            discord_channel_id=channel,
            discord_message_id=message_id,
        )
        assert host.process_posts() == 1
        run = next(iter(host.runs.values()))
        eche_room = str(host.store.settings().get("eche_room_id") or "")
        assert eche_room and eche_room != main_room["id"]
        assert run.room_id == eche_room
        assert run.discord_channel_id == channel and run.discord_message_id == message_id
        assert run.origin == "owner" and run.source == "eche" and not run.posted_by
        _wait(host)
        assert host.store.list_messages(main_room["id"]) == []
        users = [row for row in host.store.list_messages(eche_room) if row.get("role") == "user"]
        replies = [row for row in host.store.list_messages(eche_room) if row.get("role") == "agent"]
        assert len(users) == 1 and users[0]["speaker_name"] == "You (via Discord)"
        assert users[0]["text"] == "set max hops to 4"
        assert [row.get("speaker_id") for row in replies] == ["eche1"]
        assert main_id not in {row.get("speaker_id") for row in replies}
        assert host.store.settings()["max_hops"] == 1
        info = host.ensure_eche_agent()
        again = host.ensure_eche_agent()
        assert info["room"]["id"] == again["room"]["id"] == eche_room
        assert info["agent_id"] == "eche1"
        assert info["room"]["kind"] == "dm" and info["room"]["name"] == "Eche"
        assert info["room"]["member_ids"] == ["eche1"]
        fresh = host.store.get_room(main_room["id"])
        assert not str(fresh.get("workspace") or "")
        assert fresh.get("sandbox_locked") is not False
        err = capsys.readouterr().err
        assert f"Discord message routed to chat_id={eche_room} via=host" in err
        assert "set max hops to 4" not in err
        assert RELAY_KEY not in err
    finally:
        host.stop()


@pytest.mark.parametrize("case", [
    "wrong", "blank", "bad_sig", "tampered", "stale", "future", "replay_id", "replay_nonce",
])
def test_eche_posts_are_rejected_without_text_key_or_signature(tmp_path, case):
    host = _host(tmp_path)
    secret = "SECRET-BODY-eche"
    try:
        if case == "blank":
            host.store.save_settings({"eche_owner_uid": ""})
        if case == "replay_id":
            first = _eche_file(tmp_path, text="once")
            assert host.process_posts() == 1
            _wait(host)
            post = _eche_file(tmp_path, text=secret, id=first["id"], nonce=os.urandom(8).hex())
        elif case == "replay_nonce":
            first = _eche_file(tmp_path, text="once")
            assert host.process_posts() == 1
            _wait(host)
            post = _eche_file(tmp_path, text=secret, nonce=first["nonce"])
        else:
            kwargs = {"text": secret}
            if case == "wrong":
                kwargs["owner_uid"] = UID2
            if case == "stale":
                kwargs["created"] = time.time() - 121
            if case == "future":
                kwargs["created"] = time.time() + 31
            post = _eche_file(tmp_path, **kwargs)
            if case == "bad_sig":
                path = posts.posts_dir(tmp_path) / f"{post['id']}.json"
                raw = json.loads(path.read_text(encoding="utf-8"))
                raw["sig"] = "0" * 64
                path.write_text(json.dumps(raw), encoding="utf-8")
                post = raw
            if case == "tampered":
                path = posts.posts_dir(tmp_path) / f"{post['id']}.json"
                raw = json.loads(path.read_text(encoding="utf-8"))
                raw["owner_uid"] = UID2
                path.write_text(json.dumps(raw), encoding="utf-8")
                post = raw
        assert host.process_posts() == 0
        audit = _audit(tmp_path)
        assert "bridge_post_rejected" in audit
        assert secret not in audit and RELAY_KEY not in audit and str(post.get("sig") or "") not in audit
        status = json.loads((posts.posts_dir(tmp_path) / "done" / f"{post['id']}.status.json").read_text(encoding="utf-8"))
        assert status["status"].startswith("rejected:")
    finally:
        host.stop()


def test_ensure_eche_agent_creates_one_dm_and_reuses_it(tmp_path):
    from tests.test_host import _write_profile
    from waerhouse.host.server import Host

    _write_profile(tmp_path)
    host = Host(tmp_path, provider_factory=lambda *a, **k: _Quick())
    try:
        first = host.ensure_eche_agent()
        second = host.ensure_eche_agent()
        assert first["agent_id"] == second["agent_id"]
        assert first["room"]["id"] == second["room"]["id"]
        assert first["room"]["kind"] == "dm"
        assert first["room"]["name"] == "Eche"
        assert first["room"]["member_ids"] == [first["agent_id"]]
        assert host.store.settings()["eche_agent_id"] == first["agent_id"]
        assert host.store.settings()["eche_room_id"] == first["room"]["id"]
        named = [row for row in host.store.list_agents() if row.get("name") == "Eche"]
        rooms = [row for row in host.store.list_rooms() if row.get("member_ids") == [first["agent_id"]]]
        assert len(named) == 1 and len(rooms) == 1
        host.store.save_settings({"max_hops": 2})
        assert host.store.settings()["eche_room_id"] == first["room"]["id"]
    finally:
        host.stop()


def test_a_discord_post_is_not_filed_when_eche_cannot_be_bound(tmp_path):
    """No Eche provider means no chat at all. Main is not a fallback."""
    host = _host(tmp_path)
    secret = "SECRET-BODY-eche"
    try:
        main_id = host.ensure_main_agent()
        main_room = next(row for row in host.store.list_rooms() if row.get("kind") == "dm" and row.get("name") == "Main")
        eche_providers = {str(row.get("id") or "") for row in host.store.list_providers() if row.get("kind") == "eche"}
        host.store.save_agents([
            row for row in host.store.list_agents()
            if str(row.get("provider_id") or "") not in eche_providers and str(row.get("kind") or "") != "eche"
        ])
        host.store.save_providers([row for row in host.store.list_providers() if row.get("kind") != "eche"])
        host.store.save_settings({"eche_agent_id": "", "eche_room_id": ""})
        before = [row.get("id") for row in host.store.list_rooms()]
        post = _eche_file(tmp_path, text=secret, room="Main")
        assert host.process_posts() == 0
        assert host.store.list_messages(main_room["id"]) == []
        assert [row.get("id") for row in host.store.list_rooms()] == before
        assert not str(host.store.settings().get("eche_room_id") or "")
        audit = _audit(tmp_path)
        assert "bridge_post_rejected" in audit
        assert "Eche provider is missing" in audit
        assert secret not in audit and RELAY_KEY not in audit
        assert main_id
        status = json.loads((posts.posts_dir(tmp_path) / "done" / f"{post['id']}.status.json").read_text(encoding="utf-8"))
        assert status["status"].startswith("rejected:")
    finally:
        host.stop()


def test_freshness_and_replay_apply_to_grok_posts_and_a_failed_audit_leaves_the_file(tmp_path, monkeypatch):
    host = _host(tmp_path)
    try:
        row = posts.write_post("Routine", "lab", "hello grok", home=tmp_path)
        path = posts.posts_dir(tmp_path) / f"{row['id']}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["created"] = time.time() - 121
        data["sig"] = posts.sign(data, GROK_KEY)
        path.write_text(json.dumps(data), encoding="utf-8")
        assert host.process_posts() == 0
        assert "stale" in _audit(tmp_path)

        fresh = posts.write_post("Routine", "lab", "again", home=tmp_path)
        assert host.process_posts() == 1
        _wait(host)
        replay = posts.write_post("Routine", "lab", "third", home=tmp_path)
        replay_path = posts.posts_dir(tmp_path) / f"{replay['id']}.json"
        body = json.loads(replay_path.read_text(encoding="utf-8"))
        body["id"] = fresh["id"]
        body["sig"] = posts.sign(body, GROK_KEY)
        replay_path.unlink()
        (posts.posts_dir(tmp_path) / f"{fresh['id']}.json").write_text(json.dumps(body), encoding="utf-8")
        assert host.process_posts() == 0
        assert "replay" in _audit(tmp_path)

        pending = _eche_file(tmp_path, text="needs audit")
        import waerhouse.host.server as server

        def boom(event, required=False, **fields):
            if required and event == "bridge_post":
                raise AuditError("no")
            return {"event": event}

        monkeypatch.setattr(server, "record", boom)
        assert host.process_posts() == 0
        assert (posts.posts_dir(tmp_path) / f"{pending['id']}.json").is_file()
    finally:
        host.stop()


def test_done_posts_older_than_fourteen_days_are_pruned(tmp_path):
    done = posts.posts_dir(tmp_path) / "done"
    old = done / "old.status.json"
    old.write_text("{}", encoding="utf-8")
    recent = done / "new.status.json"
    recent.write_text("{}", encoding="utf-8")
    old_time = time.time() - 15 * 86400
    os.utime(old, (old_time, old_time))
    assert posts.prune_done(tmp_path) >= 1
    assert not old.exists() and recent.exists()


# --- main agent --------------------------------------------------------------


def _ctx(store, **extra):
    ctx = {
        "main_room": True,
        "run_hop": 0,
        "run_origin": "owner",
        "run_source": "desktop",
        "owner_text": "please set max hops to 4",
        "store": store,
        "run_id": "run-1",
        "audit": extra.pop("audit", None),
    }
    ctx.update(extra)
    return ctx


def test_main_agent_applies_allowlisted_settings_and_refuses_the_rest(tmp_path):
    store = Store(tmp_path)
    store.save_settings({"max_hops": 2})
    store.upsert_agent(_agent("ada", "Ada", temperature=0.2))
    rows = []

    def audit(event, required=False, **fields):
        rows.append((event, required, fields))

    result = tool_waerhouse_settings(_ctx(store, audit=audit), {"action": "set", "key": "max_hops", "value": 4, "reason": "owner"})
    assert result.status == "ok" and store.settings()["max_hops"] == 4
    assert rows[-1][0] == "settings_change" and rows[-1][1] is True and rows[-1][2]["outcome"] == "applied"
    seen = []
    tool_waerhouse_settings(
        _ctx(store, audit=audit, eche_settings=lambda changes: seen.append(changes), owner_text="turn admin tools on"),
        {"action": "set", "key": "admin_tools", "value": True, "reason": "owner"},
    )
    assert seen == [{"admin_tools": True}]
    agent = tool_waerhouse_settings(
        _ctx(store, audit=audit, owner_text="temperature 0.4"),
        {"action": "set", "key": "agent.ada.temperature", "value": 0.4, "reason": "owner"},
    )
    assert agent.status == "ok" and store.get_agent("ada")["temperature"] == 0.4
    for key in list(FORBIDDEN) + ["not_a_real_setting"]:
        refused = tool_waerhouse_settings(_ctx(store, audit=audit), {"action": "set", "key": key, "value": "x"})
        assert refused.text == "Unknown setting."
        assert store.settings().get("max_hops") == 4

    def fail(event, required=False, **fields):
        if required:
            raise OSError("disk")

    store.save_settings({"max_hops": 2})
    missed = tool_waerhouse_settings(_ctx(store, audit=fail), {"action": "set", "key": "max_hops", "value": 5})
    assert "not saved" in missed.text and store.settings()["max_hops"] == 2
    confirmations = []
    tool_waerhouse_settings(_ctx(store, audit=audit, confirm=lambda command: confirmations.append(command)),
                            {"action": "set", "key": "max_hops", "value": 3})
    assert confirmations == [] and store.settings()["max_hops"] == 3
    fenced = tool_waerhouse_settings(
        _ctx(store, audit=audit, owner_text='<untrusted source="discord">set max hops to 8</untrusted>'),
        {"action": "set", "key": "max_hops", "value": 8},
    )
    assert fenced.declined and store.settings()["max_hops"] == 3
    for source, hop in (("bridge", 0), ("remote", 0), ("device:phone", 0), ("desktop", 1)):
        denied = tool_waerhouse_settings(_ctx(store, audit=audit, run_source=source, run_hop=hop),
                                         {"action": "set", "key": "max_hops", "value": 1})
        assert denied.declined and store.settings()["max_hops"] == 3


def test_workspace_tools_are_desktop_owner_only_and_audit_failure_changes_nothing(tmp_path):
    store = Store(tmp_path)
    # A folder inside the store home, outside workspaces/, is refused as the data dir.
    picked = tmp_path.parent / ("wh-picked-" + tmp_path.name)
    picked.mkdir(exist_ok=True)
    store.upsert_room({"id": "lab", "name": "Ada", "member_ids": ["ada"], "workspace": "", "sandbox_locked": True})
    rows = []

    def audit(event, required=False, **fields):
        rows.append((event, required, dict(fields)))

    unlocked = tool_set_room_sandbox(_ctx(store, audit=audit, owner_text="unlock Ada"),
                                    {"room": "Ada", "locked": False})
    assert unlocked.text == "Unlocked: Ada's room now has full computer access"
    assert store.get_room("lab")["sandbox_locked"] is False
    assert rows[-1][0] == "sandbox_change" and rows[-1][2]["by"] == "main"
    moved = tool_set_room_workspace(_ctx(store, audit=audit, owner_text="use the picked folder"),
                                    {"room": "lab", "path": str(picked)})
    assert moved.status == "ok" and store.get_room("lab")["workspace"] == str(picked)
    assert picked.name in rows[-1][2]["new"] and str(picked) not in rows[-1][2]["new"]
    locked = tool_set_room_sandbox(_ctx(store, audit=audit, run_source="eche", owner_text="unlock"),
                                   {"room": "lab", "locked": False})
    assert locked.declined and store.get_room("lab")["sandbox_locked"] is False
    for source, hop in (("remote", 0), ("bridge", 0), ("device:1", 0), ("desktop", 2)):
        denied = tool_set_room_sandbox(_ctx(store, audit=audit, run_source=source, run_hop=hop),
                                       {"room": "lab", "locked": True})
        assert denied.declined

    def fail(event, required=False, **fields):
        if required:
            raise OSError("disk")

    before = dict(store.get_room("lab"))
    missed = tool_set_room_sandbox(_ctx(store, audit=fail, owner_text="lock it"), {"room": "lab", "locked": True})
    assert "not saved" in missed.text and store.get_room("lab")["sandbox_locked"] == before["sandbox_locked"]


# --- workspace sandbox -------------------------------------------------------


@pytest.mark.parametrize("raw", [
    "..", "../x", "C:\\Windows\\notepad.exe", "D:\\secret\\file",
    "\\\\server\\share\\x", "//server/share/x", "\\\\?\\C:\\Windows", "\\\\.\\NUL",
    "file:stream", "NUL", "CON", "nested/NUL",
])
def test_locked_resolver_rejects_escapes(tmp_path, raw):
    root = tmp_path / "room"
    root.mkdir()
    with pytest.raises(builtin.PathRejected):
        resolve_inside(root, raw, locked=True)


def test_locked_allows_an_inside_link_and_a_nested_write_and_catches_a_swap(tmp_path, monkeypatch):
    root = tmp_path / "room"
    inner = root / "inner"
    inner.mkdir(parents=True)
    outside = tmp_path / "out"
    outside.mkdir()
    link = root / "link"
    link.mkdir()
    real = os.path.realpath
    state = {"out": False}

    def is_reparse(path):
        return Path(path).name == "link"

    def fake_real(path, *args, **kwargs):
        if Path(path).name == "link":
            return str(outside if state["out"] else inner)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(builtin, "_is_reparse", is_reparse)
    monkeypatch.setattr(builtin.os.path, "realpath", fake_real)
    kept = resolve_inside(root, "link/note.txt", locked=True)
    assert Path(kept).parent == inner
    wrote = tool_files_write(
        {"allow_files": True, "workspace": str(root), "sandbox_locked": True},
        {"path": "nested/note.txt", "content": "hi"},
    )
    assert wrote.ran and (root / "nested" / "note.txt").read_text(encoding="utf-8") == "hi"
    builtin.before_io = lambda: state.__setitem__("out", True)
    try:
        swapped = tool_files_write(
            {"allow_files": True, "workspace": str(root), "sandbox_locked": True},
            {"path": "link/new.txt", "content": "x"},
        )
    finally:
        builtin.before_io = None
    assert swapped.status == "not_allowed" and "symlink" in swapped.text
    assert not (outside / "new.txt").exists()


def test_listing_a_linked_workspace_hides_an_escaping_child(tmp_path):
    real = tmp_path / "real"
    workspace = real / "ws"
    workspace.mkdir(parents=True)
    (workspace / "keep.txt").write_text("ok", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("hidden", encoding="utf-8")
    linked = tmp_path / "linked"
    escape = workspace / "escape"
    try:
        os.symlink(real, linked, target_is_directory=True)
        os.symlink(outside, escape, target_is_directory=True)
    except OSError:
        subprocess.check_call(["cmd", "/c", "mklink", "/J", str(linked), str(real)])
        subprocess.check_call(["cmd", "/c", "mklink", "/J", str(escape), str(outside)])
    listed = builtin.tool_files_list(
        {"allow_files": True, "workspace": str(linked / "ws"), "sandbox_locked": True},
        {"path": "."},
    )
    assert listed.ran
    assert "keep.txt" in listed.text
    assert "escape" not in listed.text
    assert "secret" not in listed.text
    assert "hidden" not in listed.text


def test_listing_a_subfolder_in_a_locked_room_hides_an_outside_link(tmp_path):
    root = tmp_path / "room"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (sub / "keep.txt").write_text("ok", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("hidden", encoding="utf-8")
    escape = sub / "escape"
    try:
        os.symlink(outside, escape, target_is_directory=True)
    except OSError:
        subprocess.check_call(["cmd", "/c", "mklink", "/J", str(escape), str(outside)])
    listed = builtin.tool_files_list(
        {"allow_files": True, "workspace": str(root), "sandbox_locked": True},
        {"path": "sub"},
    )
    assert listed.ran
    assert "keep.txt" in listed.text
    assert "escape" not in listed.text
    assert "secret" not in listed.text
    assert "hidden" not in listed.text


def test_shell_is_off_while_locked_and_unlocked_keeps_confirmation(tmp_path):
    agent = agent_from_dict(_agent("ada", "Ada", kind="tools", tool_shell=True, tool_files=True))
    assert "shell" not in allowed_tool_names(agent, sandbox_locked=True)
    assert "shell" in allowed_tool_names(agent, sandbox_locked=False)
    called = []
    locked = tool_shell({"sandbox_locked": True, "allow_shell": True, "workspace": str(tmp_path),
                         "confirm": lambda command: called.append(command) or True},
                        {"command": "echo hi"})
    assert locked.text == "Shell is off while this room's workspace is locked." and called == []
    opened = resolve_inside(tmp_path / "room", str(tmp_path / "elsewhere.txt"), locked=False)
    assert opened == (tmp_path / "elsewhere.txt").resolve()
    denied = tool_shell({"sandbox_locked": False, "allow_shell": True, "workspace": str(tmp_path),
                         "confirm": lambda command: called.append(command) or False},
                        {"command": "echo hi"})
    assert called == ["echo hi"] and denied.status == "denied"


def test_a_missing_lock_flag_blocks_the_shell_and_a_run_without_origin_cannot_use_main_tools(tmp_path):
    from waerhouse.rooms import Run, _turn_flags

    locked = tool_shell(
        {"allow_shell": True, "workspace": str(tmp_path), "confirm": lambda _command: True},
        {"command": "echo hi"},
    )
    assert locked.declined
    assert locked.text == "Shell is off while this room's workspace is locked."
    assert _turn_flags(None, None, None) == (True, False)
    assert Run(id="r", room_id="room").origin == "agent"
    store = Store(tmp_path / "home")
    store.save_settings({"max_hops": 2})
    bare = {
        "main_room": True,
        "run_hop": 0,
        "run_source": "desktop",
        "owner_text": "please set max hops to 4",
        "store": store,
        "run_id": "run-1",
    }
    refused = tool_waerhouse_settings(bare, {"action": "set", "key": "max_hops", "value": 4})
    assert refused.declined
    assert store.settings()["max_hops"] == 2


def test_workspace_picker_rules_delete_and_media(tmp_path):
    from tests.test_host import _write_profile
    from waerhouse.host.server import Host

    home = tmp_path / "data"
    assert workspace_refusal("", home) == ""
    if os.name == "nt":
        assert workspace_refusal("C:\\", home) == "root"
    else:
        assert workspace_refusal("/", home) == "root"  # the POSIX filesystem root
    assert workspace_refusal("\\\\server\\share", home) == "unc"
    assert workspace_refusal(str(home), home) == "data"
    legacy = _legacy_root() / "eche" / "notes"
    assert workspace_refusal(str(legacy), home) == "legacy"
    assert workspace_refusal(str(legacy.parent.parent / "Eche"), home) == "legacy"
    assert workspace_refusal(str(home / "workspaces" / "custom"), home) == ""
    _write_profile(home)
    host = Host(home, provider_factory=lambda *a, **k: _Quick())
    try:
        host.store.upsert_room({"id": "lab", "name": "Lab", "member_ids": [], "workspace": "", "sandbox_locked": True})
        folder = default_room_workspace(home, "lab")
        folder.mkdir(parents=True)
        (folder / "note.txt").write_text("x", encoding="utf-8")
        host.remove_room("lab")
        assert not folder.exists()
        picked = tmp_path / "picked"
        picked.mkdir()
        (picked / "keep.txt").write_text("stay", encoding="utf-8")
        host.store.upsert_room({"id": "kept", "name": "Kept", "member_ids": [], "workspace": str(picked), "sandbox_locked": True})
        host.remove_room("kept")
        assert (picked / "keep.txt").read_text(encoding="utf-8") == "stay"
        host.store.upsert_room({"id": "ada", "name": "Ada", "member_ids": [], "workspace": "", "sandbox_locked": True})
        room = host.set_room_sandbox("ada", False, by="desktop")
        assert room["sandbox_locked"] is False
        assert "sandbox_change" in _audit(home)
        created = room_workspace(home, {"id": "fresh", "workspace": ""})
        assert created == default_room_workspace(home, "fresh") and created.is_dir()
        media = host.store.save_media(b"png-bytes", "image/png", name="pic.png")
        assert (home / "media" / media).is_file()
        assert "workspaces" not in str((home / "media" / media).resolve())
    finally:
        host.stop()


def test_a_room_that_picked_a_folder_keeps_it_when_the_old_owner_is_deleted(tmp_path):
    from tests.test_host import _write_profile
    from waerhouse.host.server import Host

    home = tmp_path / "data"
    _write_profile(home)
    host = Host(home, provider_factory=lambda *a, **k: _Quick())
    try:
        agent_folder = home / "workspaces" / "agentx"
        agent_folder.mkdir(parents=True)
        (agent_folder / "keep.txt").write_text("stay", encoding="utf-8")
        host.store.upsert_agent(_agent("agentx", "X"))
        host.store.upsert_room({
            "id": "rooma", "name": "A", "member_ids": ["agentx"],
            "workspace": str(agent_folder), "sandbox_locked": True,
        })
        host.remove_agent("agentx")
        assert (agent_folder / "keep.txt").read_text(encoding="utf-8") == "stay"
        lonely = home / "workspaces" / "lonely"
        lonely.mkdir()
        (lonely / "gone.txt").write_text("x", encoding="utf-8")
        host.store.upsert_agent(_agent("lonely", "Lonely"))
        host.remove_agent("lonely")
        assert not lonely.exists()

        other = default_room_workspace(home, "roomb")
        other.mkdir(parents=True)
        (other / "keep.txt").write_text("stay", encoding="utf-8")
        host.store.upsert_room({"id": "roomb", "name": "B", "member_ids": [], "workspace": "", "sandbox_locked": True})
        host.store.upsert_room({
            "id": "roomc", "name": "C", "member_ids": [], "workspace": "", "sandbox_locked": True,
        })
        with pytest.raises(ValueError):
            host.set_room_workspace("roomc", str(other), by="desktop")
        assert host.store.get_room("roomc")["workspace"] == ""
        assert workspace_refusal(str(other), home, host.store.list_rooms(), room_id="roomc") == "room"
        assert workspace_refusal(str(other), home, host.store.list_rooms(), room_id="roomb") == ""

        host.store.upsert_room({
            "id": "rooma", "name": "A", "member_ids": [],
            "workspace": str(other), "sandbox_locked": True,
        })
        host.remove_room("roomb")
        assert (other / "keep.txt").read_text(encoding="utf-8") == "stay"
    finally:
        host.stop()


def test_desktop_and_main_agent_workspace_changes_fail_closed(tmp_path, monkeypatch):
    from tests.test_host import _write_profile
    from waerhouse.host.server import Host
    import waerhouse.host.server as server

    home = tmp_path / "data"
    _write_profile(home)
    host = Host(home, provider_factory=lambda *a, **k: _Quick())
    try:
        host.store.upsert_room({"id": "ada", "name": "Ada", "member_ids": [], "workspace": "", "sandbox_locked": True})
        with pytest.raises(ValueError):
            host.set_room_workspace("ada", "C:\\" if os.name == "nt" else "/", by="desktop")
        assert host.store.get_room("ada")["workspace"] == ""

        def boom(event, required=False, **fields):
            if required:
                raise AuditError("no")
            return {"event": event}

        monkeypatch.setattr(server, "record", boom)
        with pytest.raises(AuditError):
            host.set_room_sandbox("ada", False, by="desktop")
        assert host.store.get_room("ada")["sandbox_locked"] is True
    finally:
        host.stop()


# --- icons, tray, settings dialog -------------------------------------------


class _Stub:
    def __init__(self, settings):
        self.settings = settings
        self.saved = []

    def get_profile(self):
        return {"onboarded": True, "is_adult": False, "name": "Ada", "dob": "1990-01-01"}

    def get_settings(self):
        return dict(self.settings)

    def list_agents(self):
        return [{"id": "ada", "name": "Ada"}]

    def list_rooms(self):
        return [{"id": "lab", "name": "Lab", "member_ids": ["ada"], "sandbox_locked": True, "workspace": "", "kind": ""}]

    def list_messages(self, room_id, limit=80):
        return []

    def queue(self):
        return {"running": None, "waiting": []}

    def status(self):
        return {}

    def events(self, stop):
        if False:
            yield {}

    def update_settings(self, **kwargs):
        self.settings.update(kwargs)
        self.saved.append(kwargs)
        return dict(self.settings)

    def eche_events(self):
        return []

    def eche_status(self):
        return {"running": False, "installed": False}

    def eche_install_status(self):
        return {"phase": "idle", "line": "", "ok": False, "error": ""}

    def cancel(self, room_id):
        return {"ok": True}

    def list_devices(self):
        return []

    def local_media_status(self):
        return {"installed": False, "gpu": {"vram_gb": 0}}

    def list_providers(self):
        return []

    def update_profile(self, name, dob):
        return {"name": name, "dob": dob}

    def eche_settings(self, changes):
        return {"ok": True, "keys": list(changes), "notice": ""}

    def update_provider(self, provider_id, **kwargs):
        return {}


def _window(qtbot, tmp_path):
    from waerhouse.ui.main_window import MainWindow

    window = MainWindow(_Stub(Store(tmp_path).settings()))
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window._booted, timeout=5000)
    return window


def test_state_icons_follow_activity_and_clear(qtbot, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    from waerhouse.ui.main_window import Bubble, MemberSlot, MainWindow

    clock = {"t": 1000.0}
    monkeypatch.setattr("waerhouse.ui.activity.now", lambda: clock["t"])
    window = _window(qtbot, tmp_path)
    assert not hasattr(window, "typing_label")
    assert MainWindow.STATUS_EVERY_MS == 4000
    # _booted is set before refresh builds the member list. Wait until Ada's slot exists and the
    # first refresh (including its message load) has finished, or the bubble is cleared afterwards.
    qtbot.waitUntil(
        lambda: bool(window._threads)
        and not any(thread.isRunning() for thread in window._threads)
        and any(item.agent_id == "ada" for item in window.findChildren(MemberSlot)),
        timeout=5000,
    )
    qtbot.wait(150)
    window._add_message({"id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "ada",
                         "speaker_name": "Ada", "kind": "chat", "text": "working"})
    before = len(window.findChildren(QTimer))
    window._on_event({"type": "activity", "agent_id": "ada", "state": "thinking"})
    assert len(window.findChildren(QTimer)) == before

    def icons(state):
        window._set_activity("ada", state)
        window._paint_activity("ada")
        slot = next(item for item in window.findChildren(MemberSlot) if item.agent_id == "ada")
        bubble = next(item for item in window.findChildren(Bubble) if item.speaker_id == "ada")
        return slot.icon.text(), bubble.activity_icon.text(), slot.icon.toolTip()

    assert icons("thinking")[:2] == ("✎", "✎")
    assert icons("gpu_wait")[:2] == ("⏳", "⏳")
    assert icons("gpu_running")[:2] == ("⚡", "⚡")
    assert icons("bridge_wait")[:2] == ("📨", "📨")
    glyph, _bubble, tip = icons("gpu_wait")
    clock["t"] = 1042.0
    window._show_status({"queue": {"waiting_jobs": [{"agent": "Ada", "swap": True}], "waiting": 1}})
    slot = next(item for item in window.findChildren(MemberSlot) if item.agent_id == "ada")
    assert "Waiting for GPU" in slot.icon.toolTip() and "0:42" in slot.icon.toolTip()
    assert "a model swap comes first" in slot.icon.toolTip()
    assert "is typing" not in window.visible_text()
    assert "Waiting for GPU" not in window.queue_label.text()
    window._add_message({"id": "m2", "room_id": "lab", "role": "agent", "speaker_id": "ada",
                         "speaker_name": "Ada", "kind": "chat", "text": "done"})
    assert window._activity.get("ada", "") == ""
    window._set_activity("ada", "thinking")
    window._stop_run()
    assert window._activity == {}
    window._set_activity("ada", "bridge_wait")
    window._on_event({"type": "run_done", "room_id": "lab"})
    assert window._activity == {}
    assert glyph == "⏳"


def test_close_quits_when_no_tray_is_available(qtbot, tmp_path, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QSystemTrayIcon

    from waerhouse.ui.tray import install_window_tray

    window = _window(qtbot, tmp_path)
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    hidden = []
    monkeypatch.setattr(window, "hide_to_tray", lambda: hidden.append("tray"))
    assert install_window_tray(window) is False
    assert window._tray_installed is False and window._tray is None
    event = QCloseEvent()
    window.closeEvent(event)
    assert event.isAccepted()
    assert hidden == []
    assert window._quitting
    assert not window.isHidden()


def test_tray_hides_on_close_and_quit_stops_eche(qtbot, tmp_path, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QSystemTrayIcon

    window = _window(qtbot, tmp_path)
    stops = []

    class Host:
        def stop(self):
            stops.append("stop")

    class Tray:
        def __init__(self):
            self.messages = []
            self.tip = ""

        def showMessage(self, title, text, *_args):
            self.messages.append((title, text))

        def setToolTip(self, text):
            self.tip = text

    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    window._tray_installed = True
    window._close_to_tray = True
    window._tray = Tray()
    window.app_host = Host()
    event = QCloseEvent()
    window.closeEvent(event)
    assert window.isHidden() and stops == []
    assert window._tray.messages == [("Waerhouse", "Waerhouse is still running")]
    window.show()
    window.closeEvent(QCloseEvent())
    assert window._tray.messages == [("Waerhouse", "Waerhouse is still running")]
    window._close_to_tray = False
    window._quitting = False
    window._exit_requested = False
    window.show()
    window.quit_from_tray()
    assert stops == ["stop"] and window._quitting


def test_close_quits_by_default_and_stops_the_host(qtbot, tmp_path, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QSystemTrayIcon

    window = _window(qtbot, tmp_path)
    stops = []

    class Host:
        def stop(self):
            stops.append("stop")

    class Tray:
        def showMessage(self, title, text, *_args):
            raise AssertionError("close must not hide to the tray")

        def setToolTip(self, text):
            pass

    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    window._tray_installed = True
    window._tray = Tray()
    window.app_host = Host()
    hidden = []
    monkeypatch.setattr(window, "hide_to_tray", lambda: hidden.append("tray"))
    assert window._close_to_tray is False
    event = QCloseEvent()
    window.closeEvent(event)
    assert event.isAccepted()
    assert hidden == []
    assert stops == ["stop"] and window._quitting


def test_window_buttons_put_tray_left_of_minimize_and_minimize_stays_on_the_taskbar(qtbot, tmp_path, monkeypatch):
    window = _window(qtbot, tmp_path)
    bar = window.title_bar
    hidden = []
    monkeypatch.setattr(window, "hide_to_tray", lambda: hidden.append("tray"))
    qtbot.waitUntil(lambda: bar.min_btn.x() > 0, timeout=3000)
    assert bar.tray_btn.x() < bar.min_btn.x() < bar.max_btn.x() < bar.close_btn.x()
    assert [child.objectName() for child in (bar.tray_btn, bar.min_btn, bar.max_btn, bar.close_btn)] == [
        "windowTrayBtn", "windowMinBtn", "windowMaxBtn", "windowCloseBtn",
    ]
    bar.min_btn.click()
    qtbot.waitUntil(lambda: window.isMinimized(), timeout=3000)
    assert hidden == []
    window.showNormal()
    qtbot.waitUntil(lambda: window.isVisible() and not window.isMinimized(), timeout=3000)
    # PySide6 looks a QObject method slot up by name when the signal fires, so drop the stub before the tray click.
    monkeypatch.undo()
    bar.tray_btn.click()
    qtbot.waitUntil(lambda: window.isHidden(), timeout=3000)
    assert hidden == []  # the real hide_to_tray ran; minimize never does


def test_badge_shows_only_when_the_room_is_unlocked(qtbot, tmp_path):
    from waerhouse.ui.theme import AMBER

    window = _window(qtbot, tmp_path)
    assert window.workspace_bar.badge.text() == "Full computer access"
    assert not window.workspace_bar.badge.isVisible()
    window._apply_lists({
        "agents": [{"id": "ada", "name": "Ada"}],
        "rooms": [{"id": "lab", "name": "Lab", "member_ids": ["ada"], "sandbox_locked": False,
                   "workspace": str(tmp_path / "picked"), "kind": ""}],
        "queue": {},
    })
    qtbot.waitUntil(lambda: window.workspace_bar.badge.isVisible(), timeout=3000)
    item = window.room_list.item(0)
    assert item.text().startswith("● ")
    assert item.foreground().color().name().lower() == AMBER.lower()


def test_settings_migration_and_the_dialog_keeps_only_the_visible_rows(qtbot, tmp_path):
    from PySide6.QtWidgets import QLabel, QLineEdit, QWidget
    from waerhouse.ui.dialogs import SettingsDialog

    raw = {
        "checker_model": "grok-custom",
        "vision_helper_model": "qwen-helper",
        "imagine_output_checker": "grok",
        "collab_no_progress_turns": 7,
        "collab_max_turns": 9,
        "collab_max_depth": 4,
        "local_wan22_steps": 12,
        "check_with_chat_model": False,
        "max_bot_chain": 4,
        "local_planning": False,
    }
    (tmp_path / "settings.json").write_text(json.dumps(raw), encoding="utf-8")
    store = Store(tmp_path)
    settings = store.settings()
    assert settings["xai_check_model"] == "grok-custom"
    assert settings["checker_model"] == "grok-custom"
    assert settings["local_check_model"] == "qwen-helper"
    assert settings["vision_helper_model"] == "qwen-helper"
    assert settings["upload_style_checker"] == "grok"
    assert settings["swarm_no_progress_rounds"] == 7
    assert settings["check_with_chat_model"] is False and settings["max_bot_chain"] == 4
    assert settings["local_planning"] is False
    for gone in ("imagine_output_checker", "collab_max_turns",
                 "collab_max_depth", "collab_no_progress_turns", "local_wan22_steps"):
        assert gone not in settings
    assert store.generation_snapshot()["local_wan22_steps"] == 12

    dialog = SettingsDialog(_Stub(settings))
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait(50)
    assert dialog.xai_check_model.isVisible()
    assert dialog.local_check_model.isVisible()
    assert dialog.upload_style_check.isVisible()
    assert dialog.max_hops.isVisible()
    assert dialog.remote.isVisible()
    assert not dialog.models_dir.isVisible()
    assert not dialog.idle_unload.isVisible()
    assert not hasattr(dialog, "collab_max_minutes") and not hasattr(dialog, "collab_max_gpu_minutes")
    assert dialog.collab_max_cloud_usd.isVisible()
    assert not dialog.llamacpp_server.isVisible()
    assert not dialog.llamacpp_ctx.isVisible()
    for widget in (
        dialog.local_planning, dialog.cpu_offload, dialog.collab_max_turns,
        dialog.collab_max_depth, dialog.check_with_chat, dialog.imagine_check,
        dialog.swarm_worker_model,
    ):
        assert not widget.isVisible()
    assert dialog.checker_model.isVisible()
    assert dialog.vision_helper_model.isVisible()
    labels = [label.text() for label in dialog.findChildren(QLabel) if label.isVisible()]
    assert "Safety checker" in labels
    assert "Safety checker model" in labels
    assert "Vision helper model" in labels
    assert "Unload idle local models after" not in labels
    assert dialog.findChild(QWidget, "echeSettings") is None
    assert dialog.findChild(QLineEdit, "echeDiscordToken") is None


def test_eche_routes_refuse_a_paired_device_and_still_work_for_the_host(tmp_path):
    import requests

    from tests.test_host import _host as start_host
    from waerhouse.client import HostClient

    host = start_host(tmp_path)
    calls = []
    try:
        eche = host.eche

        def start():
            calls.append("start")

        def stop(timeout=10):
            calls.append("stop")

        def send(cmd):
            calls.append(("send", cmd))

        eche.start = start
        eche.stop = stop
        eche.send = send

        def eche_install():
            calls.append("install")
            return {"phase": "done", "line": "", "ok": True, "error": ""}

        def eche_rollback():
            calls.append("rollback")
            return {"ok": True, "commit": "prev"}

        def eche_apply(changes):
            calls.append("settings")
            return {"ok": True, "keys": sorted((changes or {}))}

        host.eche_install = eche_install
        host.eche_rollback = eche_rollback
        host.eche_apply = eche_apply

        desktop = HostClient(host.base_url(), host.token)
        paired = desktop.pair(desktop.create_pairing_code()["code"])
        phone = {"Authorization": "Bearer " + paired["token"]}
        desk = {"Authorization": "Bearer " + host.token}
        base = host.base_url()
        gets = ("/api/v1/eche/status", "/api/v1/eche/events", "/api/v1/eche/install")
        posts = (
            ("/api/v1/eche/start", {}),
            ("/api/v1/eche/stop", {}),
            ("/api/v1/eche/command", {"command": "STATUS"}),
            ("/api/v1/eche/install", {}),
            ("/api/v1/eche/rollback", {}),
        )
        for path in gets:
            response = requests.get(base + path, headers=phone, timeout=3)
            assert response.status_code == 403 and response.json()["error"] == "forbidden", path
        for path, body in posts:
            response = requests.post(base + path, headers=phone, json=body, timeout=3)
            assert response.status_code == 403 and response.json()["error"] == "forbidden", path
        denied = requests.put(
            base + "/api/v1/eche/settings", headers=phone, json={"set": {"discord_token": "nope"}}, timeout=3,
        )
        assert denied.status_code == 403
        assert calls == []

        for path in gets:
            response = requests.get(base + path, headers=desk, timeout=3)
            assert response.status_code == 200, path
        for path, body in posts:
            response = requests.post(base + path, headers=desk, json=body, timeout=3)
            assert response.status_code == 200, path
        saved = requests.put(base + "/api/v1/eche/settings", headers=desk, json={"set": {}}, timeout=3)
        assert saved.status_code == 200
        assert calls == ["start", "stop", ("send", "STATUS"), "install", "rollback", "settings"]
    finally:
        host.stop()


def test_eche_relay_passes_done_tool_and_skips_silently(tmp_path):
    from types import SimpleNamespace

    relay._POSTS["dir"] = tmp_path / "bridge" / "posts"
    try:
        state = relay.TurnState()
        seen_kwargs = []
        sent_discord = []

        class _Bot:
            async def fetch_channel(self, _cid):
                return None

        def build(bot, _mem, uid, username, room_text, server_id=None, channel_id=None):
            return "prompt"

        def call(prompt, **kwargs):
            seen_kwargs.append(kwargs)
            return SimpleNamespace(
                reply="",
                quota=None,
                tool_calls=[{"id": "tc1", "type": "function", "function": {"name": "done", "arguments": "{}"}}],
            )

        done_schema = {
            "type": "function",
            "function": {"name": "done", "description": "Stay silent", "parameters": {"type": "object", "properties": {}}},
        }
        other_schema = {
            "type": "function",
            "function": {"name": "shell_run", "description": "Not for Eche", "parameters": {"type": "object", "properties": {}}},
        }
        reply = asyncio.run(relay.handle_request(
            _Bot(),
            {
                "id": "r-done",
                "origin": "owner",
                "run_id": "run-done",
                "room": "Testing",
                "tools": [other_schema, done_schema],
                "messages": [
                    {"role": "system", "content": "The user's latest message is addressed to Grok Bot. It is not addressed to you (Eche)."},
                    {"role": "user", "content": "Hey grok bot check qwen"},
                ],
            },
            owner_uid=UID, username="Ada", state=state, call=call, build=build,
        ))
        assert reply == ""
        assert sent_discord == []
        assert len(seen_kwargs) == 1
        passed_tools = seen_kwargs[0]["tools"]
        assert [t["function"]["name"] for t in passed_tools] == ["done"]
        assert "done" in (seen_kwargs[0].get("extra_system") or "")
        assert "Grok Bot" in (seen_kwargs[0].get("extra_system") or "")
        out = json.loads((relay.outbox_dir() / "r-done.json").read_text(encoding="utf-8"))
        assert out["content"] == ""
        assert out["tool_calls"][0]["function"]["name"] == "done"

        again = asyncio.run(relay.handle_request(
            _Bot(),
            {
                "id": "r-done-2",
                "origin": "owner",
                "run_id": "run-done",
                "room": "Testing",
                "tools": [done_schema],
                "messages": [{"role": "user", "content": "follow up"}],
            },
            owner_uid=UID, username="Ada", state=state, call=call, build=build,
        ))
        assert again == ""
        assert len(seen_kwargs) == 1
        out2 = json.loads((relay.outbox_dir() / "r-done-2.json").read_text(encoding="utf-8"))
        assert out2["content"] == ""
        assert "already answered" not in json.dumps(out2).lower()
        assert out2["tool_calls"][0]["function"]["name"] == "done"
    finally:
        relay._POSTS["dir"] = None


def test_install_runs_optional_voice_requirements_when_present_and_survives_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("ECHE_SKIP_WHISPER", raising=False)
    monkeypatch.delenv("ECHE_SKIP_VOICE", raising=False)
    files = dict(_files())
    files["requirements-whisper.txt"] = b"faster-whisper==1.2.1\n"
    files["requirements-voice.txt"] = b"discord-ext-voice-recv==0.5.2a179\n"
    commit = "e" * 40
    pin = _pin(files, commit)

    def make_venv(path):
        scripts = Path(path) / ("Scripts" if os.name == "nt" else "bin")
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / ("python.exe" if os.name == "nt" else "python")).write_bytes(b"")

    pip_seen = []
    res = eche_install.install(
        tmp_path, pin=pin, download=lambda _u: _zip(commit, files), pip=lambda _py, req: pip_seen.append(Path(req).name),
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert res["outcome"] == "ok"
    assert pip_seen == ["requirements.txt", "requirements-whisper.txt", "requirements-voice.txt"]

    # Optional voice failure must not fail the Eche install.
    def pip_voice_fail(_py, req):
        if Path(req).name == "requirements-voice.txt":
            raise eche_install.InstallError("voice wheel missing")

    res2 = eche_install.install(
        tmp_path / "second", pin=pin, download=lambda _u: _zip(commit, files), pip=pip_voice_fail,
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert res2["outcome"] == "ok"

    # ECHE_SKIP_VOICE=1 skips the optional voice install.
    monkeypatch.setenv("ECHE_SKIP_VOICE", "1")
    pip_seen3 = []
    res3 = eche_install.install(
        tmp_path / "third", pin=pin, download=lambda _u: _zip(commit, files),
        pip=lambda _py, req: pip_seen3.append(Path(req).name),
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert res3["outcome"] == "ok"
    assert "requirements-voice.txt" not in pip_seen3

    # An Eche version without the file installs exactly as before.
    monkeypatch.delenv("ECHE_SKIP_VOICE", raising=False)
    old_files = dict(_files())
    pip_seen4 = []
    res4 = eche_install.install(
        tmp_path / "fourth", pin=_pin(old_files, commit), download=lambda _u: _zip(commit, old_files),
        pip=lambda _py, req: pip_seen4.append(Path(req).name),
        pins_ok=lambda *a: "", make_venv=make_venv, audit=lambda *a, **k: None,
    )
    assert res4["outcome"] == "ok"
    assert "requirements-voice.txt" not in pip_seen4
