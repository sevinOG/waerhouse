"""Built-in runtime: which llama-server, which flags, and the settings that remember them.

Nothing here starts a real server or touches the network. Popen and --help are fakes."""

from __future__ import annotations

import os

import pytest

from waerhouse.providers import llamacpp_server as ls
from waerhouse.providers.llamacpp_server import LaunchModel, ManagedServer
from waerhouse.runtime.config import (
    RuntimeConfig,
    ServerFlags,
    apply_runtime_settings,
    clear_help_cache,
    launch_args,
    probe_flags,
)
from waerhouse.store import Store

EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


def _builds(root, names):
    for name in names:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / EXE).write_bytes(b"exe")
    return root


def _touch(path, when):
    os.utime(path, (when, when))


def test_backend_selection_picks_vulkan_hip_or_the_newest_build(tmp_path):
    launch = _builds(tmp_path / "llama", ("b9000-vulkan", "b12628-vulkan", "b13000", "b8000-hip", "b11000-rocm"))
    _touch(launch / "b9000-vulkan" / EXE, 10)
    _touch(launch / "b12628-vulkan" / EXE, 20)
    assert ls.find_server_exe("auto", launch).endswith(os.path.join("b12628-vulkan", EXE))
    assert ls.find_server_exe(launch).endswith(os.path.join("b12628-vulkan", EXE))  # one path still means auto
    assert ls.find_server_exe("vulkan", launch).endswith(os.path.join("b12628-vulkan", EXE))
    assert ls.find_server_exe("hip", launch).endswith(os.path.join("b11000-rocm", EXE))
    assert ls.find_server_exe("auto", tmp_path / "missing") == ""
    assert ls.find_server_exe(tmp_path / "missing") == ""
    plain = _builds(tmp_path / "plain", ("b20000",))
    with pytest.raises(RuntimeError, match="No HIP llama-server found"):
        ls.find_server_exe("hip", plain)
    with pytest.raises(RuntimeError, match="No Vulkan llama-server found"):
        ls.find_server_exe("vulkan", plain)
    override = tmp_path / "custom-server.exe"
    override.write_bytes(b"exe")
    assert ls.find_server_exe("hip", plain, server_path=str(override)) == str(override)
    assert ls.find_server_exe("auto", launch, server_path=str(tmp_path / "absent.exe")).endswith(
        os.path.join("b12628-vulkan", EXE))


def test_launch_args_use_modern_flags_and_never_carry_the_api_key():
    launch = LaunchModel(gguf="C:/models/hero.gguf", mmproj="C:/models/mmproj.gguf", alias="hero")
    cfg = RuntimeConfig(flash_attn="on", kv_type="q8_0", ctx=16384)
    modern = ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, no_webui=True)
    args = launch_args(launch, cfg, modern, port=8090, ctx=32768, ngl=99, parallel=1)
    assert args[args.index("-fa") + 1] == "on"
    assert args[args.index("-ctk") + 1] == "q8_0"
    assert args[args.index("-ctv") + 1] == "q8_0"
    assert "--jinja" in args and "--no-webui" in args
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "8090"
    assert args[args.index("-c") + 1] == "32768"
    assert "--api-key" not in args
    joined = " ".join(args)
    assert "sk-" not in joined and "Bearer" not in joined and "secret" not in joined.lower()

    old = launch_args(launch, cfg, ServerFlags(), port=8090)
    for flag in ("-fa", "-ctk", "-ctv", "--jinja", "--no-webui"):
        assert flag not in old

    # Quantized KV is sent only when flash attention is actually on.
    off = launch_args(launch, RuntimeConfig(flash_attn="off", kv_type="q4_0"), modern, port=8090)
    assert "-fa" not in off
    assert off[off.index("-ctk") + 1] == "f16" and off[off.index("-ctv") + 1] == "f16"
    auto = launch_args(launch, RuntimeConfig(flash_attn="auto", kv_type="q8_0"), modern, port=8090)
    assert auto[auto.index("-fa") + 1] == "auto"
    assert auto[auto.index("-ctv") + 1] == "f16"
    bare = launch_args(launch, cfg, ServerFlags(fa=True, fa_value=False, ctk=True, ctv=True), port=8090)
    assert bare.count("-fa") == 1 and "on" not in bare[bare.index("-fa") + 1:bare.index("-fa") + 2]
    assert bare[bare.index("-ctv") + 1] == "q8_0"


def test_weights_are_mapped_by_default_and_read_only_when_asked(monkeypatch):
    monkeypatch.delenv("WAERHOUSE_LLAMA_MMAP", raising=False)
    launch = LaunchModel(gguf="C:/models/hero.gguf", mmproj="", alias="hero")
    new = ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, no_webui=True, load_mode=True)
    old = ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, no_webui=True, no_mmap=True)
    default = launch_args(launch, RuntimeConfig(), new, port=8090, ngl=99)
    assert "--no-mmap" not in default and "--load-mode" not in default
    monkeypatch.setenv("WAERHOUSE_LLAMA_MMAP", "off")
    on_new = launch_args(launch, RuntimeConfig(), new, port=8090, ngl=99)
    assert "--no-mmap" not in on_new and on_new[on_new.index("--load-mode") + 1] == "none"
    assert launch_args(launch, RuntimeConfig(), old, port=8090, ngl=99).count("--no-mmap") == 1
    bare = launch_args(launch, RuntimeConfig(), ServerFlags(), port=8090, ngl=99)
    assert "--no-mmap" not in bare and "--load-mode" not in bare  # never an unadvertised flag
    assert "--load-mode" not in launch_args(launch, RuntimeConfig(), new, port=8090, ngl=20)


def test_help_parse_sees_the_load_mode_and_no_mmap_flags():
    from waerhouse.runtime.config import _parse_help

    assert _parse_help("-lm,   --load-mode MODE   model loading mode").load_mode is True
    assert _parse_help("--mmap, --no-mmap   memory-map model").no_mmap is True
    assert _parse_help("--jinja").load_mode is False


def test_probe_flags_reads_help_once_and_caches_by_mtime(tmp_path):
    clear_help_cache()
    exe = tmp_path / EXE
    exe.write_bytes(b"exe")
    help_text = (
        "usage: llama-server\n"
        "-fa, --flash-attn [on|off|auto] flash attention\n"
        "-ctk, --cache-type-k type\n"
        "-ctv, --cache-type-v type\n"
        "--jinja\n"
        "--no-webui\n"
    )
    calls = []

    class _Done:
        stdout = help_text.encode()
        stderr = b""

    def fake_run(argv, **kw):
        calls.append((argv, kw))
        return _Done()

    flags = probe_flags(str(exe), run=fake_run)
    assert flags == ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, no_webui=True)
    again = probe_flags(str(exe), run=fake_run)
    assert again == flags and len(calls) == 1
    assert calls[0][0] == [str(exe), "--help"]
    assert calls[0][1]["timeout"] == 10
    if os.name == "nt":
        assert calls[0][1].get("creationflags")
    os.utime(exe, (20, 20))
    probe_flags(str(exe), run=fake_run)
    assert len(calls) == 2

    def boom(*_a, **_k):
        raise OSError("not a program")

    clear_help_cache()
    assert probe_flags(str(exe), run=boom) == ServerFlags(jinja=True)
    assert probe_flags(str(tmp_path / "missing.exe")) == ServerFlags(jinja=True)
    clear_help_cache()


class _Proc:
    def __init__(self, args, kw, code):
        self.args, self.kw, self.code, self.pid = args, kw, code, 42

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 0

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.terminate()


class _Health:
    def get(self, url, headers=None, timeout=None, **kw):
        class _Response:
            status_code = 200
        return _Response()


def test_fa_kv_failure_retries_once_without_them(tmp_path, monkeypatch):
    exe = tmp_path / EXE
    exe.write_bytes(b"exe")
    monkeypatch.setattr(
        "waerhouse.runtime.config.probe_flags",
        lambda _exe: ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, no_webui=True),
    )
    logs = []
    monkeypatch.setattr(
        "waerhouse.worker_log.log",
        lambda event, text="", **fields: logs.append((event, dict(fields))),
    )
    monkeypatch.setattr(ls, "IDLE_CHECK_S", 0.01)
    procs = []

    def popen(args, **kw):
        proc = _Proc(args, kw, 1 if not procs else None)
        procs.append(proc)
        return proc

    server = ManagedServer("llamacpp")
    launch = LaunchModel(gguf=str(tmp_path / "hero.gguf"), mmproj="", alias="hero")
    try:
        server.start(
            launch, exe=str(exe), base_url="http://127.0.0.1:8081/v1", ctx=32768,
            session=_Health(), timeout=5, popen=popen,
        )
        assert len(procs) == 2
        first, second = procs[0].args, procs[1].args
        assert first[first.index("-fa") + 1] == "on"
        assert first[first.index("-ctk") + 1] == "q8_0"
        assert first[first.index("-ctv") + 1] == "q8_0"
        assert second[second.index("-fa") + 1] == "auto"
        assert second[second.index("-ctk") + 1] == "f16"
        assert second[second.index("-ctv") + 1] == "f16"
        key = second[second.index("--api-key") + 1]
        blob = repr(logs)
        assert key not in blob and "llama-server-retry" in blob
        assert any(event == "llama-server-retry" and fields.get("model") == "hero" for event, fields in logs)
        assert server.running()
    finally:
        server.stop("test done")
        manager = ls._MANAGER
        if manager is not None:
            manager._closed = True
            manager.close("test done")


def test_a_load_timeout_does_not_retry(tmp_path, monkeypatch):
    exe = tmp_path / EXE
    exe.write_bytes(b"exe")
    monkeypatch.setattr(
        "waerhouse.runtime.config.probe_flags",
        lambda _exe: ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True),
    )
    procs = []

    def popen(args, **kw):
        proc = _Proc(args, kw, None)
        procs.append(proc)
        return proc

    class _Never:
        def get(self, *a, **k):
            raise OSError("down")

    server = ManagedServer("llamacpp")
    launch = LaunchModel(gguf="m.gguf", mmproj="", alias="hero")
    with pytest.raises(ls.LlamaCppStartError, match="did not load within 0 s"):
        server.start(
            launch, exe=str(exe), base_url="http://127.0.0.1:8081/v1",
            session=_Never(), timeout=0, popen=popen,
        )
    assert len(procs) == 1


def test_runtime_settings_round_trip_and_bad_values_fall_back(tmp_path):
    store = Store(tmp_path)
    fresh = store.settings()
    assert fresh["runtime_backend"] == "auto"
    assert fresh["runtime_port"] == 8090
    assert fresh["runtime_ctx"] == 16384
    assert fresh["runtime_flash_attn"] == "on"
    assert fresh["runtime_kv_type"] == "q8_0"
    assert fresh["runtime_extra_dirs"] == []
    assert fresh["runtime_import_ollama"] is True
    assert fresh["hero_thinking"] is False
    assert fresh["hero_bootstrap_done"] is False
    assert fresh["hero_tabs_seen"] == []
    assert fresh["lab_finetune_exe"] == ""
    assert fresh["lab_wsl_distro"] == ""
    saved = store.save_settings({
        "runtime_backend": "hip",
        "runtime_port": 9001,
        "runtime_ctx": 8192,
        "runtime_flash_attn": "auto",
        "runtime_kv_type": "f16",
        "runtime_extra_dirs": [r"D:\models\extra", r"D:\models\extra"],
        "runtime_import_ollama": False,
        "hero_thinking": True,
        "hero_bootstrap_done": True,
        "hero_tabs_seen": ["Models", "nope", "models", "chat"],
        "lab_finetune_exe": "C:\\llama\\llama-finetune-lora.exe\n",
        "lab_wsl_distro": "Ubuntu",
    })
    assert saved["runtime_backend"] == "hip"
    assert saved["runtime_port"] == 9001
    assert saved["runtime_ctx"] == 8192
    assert saved["runtime_flash_attn"] == "auto"
    assert saved["runtime_kv_type"] == "f16"
    assert saved["runtime_extra_dirs"] == [r"D:\models\extra"]
    assert saved["runtime_import_ollama"] is False
    assert saved["hero_thinking"] is True
    assert saved["hero_bootstrap_done"] is True
    assert saved["hero_tabs_seen"] == ["models", "chat"]
    assert saved["lab_finetune_exe"] == "C:\\llama\\llama-finetune-lora.exe"
    assert saved["lab_wsl_distro"] == "Ubuntu"
    again = Store(tmp_path).settings()
    for key in ("runtime_backend", "runtime_port", "runtime_ctx", "runtime_flash_attn", "runtime_kv_type",
                "runtime_extra_dirs", "runtime_import_ollama", "hero_thinking", "hero_bootstrap_done",
                "hero_tabs_seen", "lab_finetune_exe", "lab_wsl_distro"):
        assert again[key] == saved[key]
    rejected = store.save_settings({"lab_wsl_distro": "Ubuntu;rm", "lab_finetune_exe": "x" * 300})
    assert rejected["lab_wsl_distro"] == ""
    assert rejected["lab_finetune_exe"] == "x" * 260
    kept = apply_runtime_settings({"hero_tabs_seen": ["lab", "gallery", "lab"]})
    assert kept["hero_tabs_seen"] == ["lab"]
    clamped = apply_runtime_settings({
        "runtime_backend": "cuda",
        "runtime_port": 999999,
        "runtime_ctx": 10,
        "runtime_flash_attn": "maybe",
        "runtime_kv_type": "q2",
        "runtime_extra_dirs": [" a ", "a", ""],
        "runtime_import_ollama": "off",
        "hero_thinking": "yes",
        "hero_bootstrap_done": "no",
        "hero_tabs_seen": ["eche", "gallery", "eche"],
    })
    assert clamped["runtime_backend"] == "auto"
    assert clamped["runtime_port"] == 65535
    assert clamped["runtime_ctx"] == 2048
    assert clamped["runtime_flash_attn"] == "on"
    assert clamped["runtime_kv_type"] == "q8_0"
    assert clamped["runtime_extra_dirs"] == ["a"]
    assert clamped["runtime_import_ollama"] is False
    assert clamped["hero_thinking"] is True
    assert clamped["hero_bootstrap_done"] is False
    assert clamped["hero_tabs_seen"] == ["eche"]
    cfg = RuntimeConfig.from_settings({"server_path": r"C:\llama\llama-server.exe", "runtime_backend": "vulkan"})
    assert cfg.server_path.endswith("llama-server.exe") and cfg.backend == "vulkan"


def test_local_runtime_cannot_be_deleted_or_renamed(tmp_path):
    from tests.test_host import _host
    from waerhouse.client import ClientError, HostClient

    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        row = next(item for item in client.list_providers() if item["kind"] == "llamacpp")
        stored = host.store.get_provider(row["id"])
        assert stored["name"] == "Local runtime" and stored["builtin"] is True
        got = client.get_settings()
        assert got["runtime_port"] == 8090 and got["hero_thinking"] is False
        patched = client.update_settings(runtime_ctx=4096, hero_thinking=True, runtime_backend="vulkan")
        assert patched["runtime_ctx"] == 4096 and patched["hero_thinking"] is True
        assert patched["runtime_backend"] == "vulkan"
        with pytest.raises(ClientError, match="Local runtime can't be renamed") as renamed:
            client.update_provider(row["id"], name="My server")
        assert renamed.value.status == 400
        assert client.update_provider(row["id"], name="local runtime")["name"].lower() == "local runtime"
        with pytest.raises(ClientError, match="Local runtime can't be removed") as removed:
            client.request("DELETE", f"/api/v1/providers/{row['id']}")
        assert removed.value.status == 400
        assert host.store.get_provider(row["id"])["kind"] == "llamacpp"
    finally:
        host.stop()
