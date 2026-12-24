"""Pass 1 polish: Eche tools and thinking through the gateway, runtime Context/Backend at launch, every listed
model startable, download retries, and the --help probe. No real llama-server, network, or GPU."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest
import requests

from waerhouse.providers import llamacpp_server as ls
from waerhouse.runtime import gateway as gw
from waerhouse.runtime.config import RuntimeConfig, ServerFlags, clear_help_cache, launch_args, probe_flags

KEY = "runtime-private-key-polish-0123456789"
TOOLS = [{"type": "function", "function": {"name": "web_search", "description": "search",
                                            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]


# ---- 1 + 2: gateway -------------------------------------------------------------------------------------------

def test_ollama_request_keeps_tools_tool_calls_and_tool_replies():
    body = {
        "model": "hero",
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": "find cats"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "web_search", "arguments": {"q": "cats"}}},
            ]},
            {"role": "tool", "content": "cats are great", "tool_name": "web_search"},
        ],
    }
    out = gw._openai_from_ollama(body)
    assert out["tools"] == TOOLS
    assistant = out["messages"][1]
    [call] = assistant["tool_calls"]
    assert call["type"] == "function" and call["function"]["name"] == "web_search"
    assert json.loads(call["function"]["arguments"]) == {"q": "cats"}  # OpenAI wants a JSON string
    tool = out["messages"][2]
    assert tool["role"] == "tool" and tool["content"] == "cats are great"
    assert tool["tool_call_id"] == call["id"] and tool["name"] == "web_search"
    # An explicit id and string arguments pass through unchanged.
    again = gw._openai_from_ollama({"messages": [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_9", "function": {"name": "web_search", "arguments": '{"q": "dogs"}'}}]},
        {"role": "tool", "content": "ok", "tool_call_id": "call_9"},
    ]})
    assert again["messages"][0]["tool_calls"][0]["id"] == "call_9"
    assert again["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"q": "dogs"}'
    assert again["messages"][1]["tool_call_id"] == "call_9"


def test_thinking_is_off_unless_asked_for():
    assert gw._openai_from_ollama({"messages": []})["chat_template_kwargs"] == {"enable_thinking": False}
    assert gw._openai_from_ollama({"messages": [], "think": False})["chat_template_kwargs"] == {"enable_thinking": False}
    assert gw._openai_from_ollama({"messages": [], "think": True})["chat_template_kwargs"] == {"enable_thinking": True}


def test_openai_tool_calls_come_back_in_ollama_shape():
    payload = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": '{"q": "cats"}'}},
        {"id": "call_2", "type": "function", "function": {"name": "broken", "arguments": "not json"}},
    ]}}]}
    done = gw._done(payload, "ollama", "hero")
    assert done["done"] is True and done["message"]["content"] == ""
    calls = done["message"]["tool_calls"]
    assert calls[0] == {"id": "call_1", "function": {"name": "web_search", "arguments": {"q": "cats"}}}
    assert calls[1]["function"]["arguments"] == {}  # bad JSON becomes an empty object, not a crash
    plain = gw._done({"choices": [{"message": {"content": "hi"}}]}, "ollama", "hero")
    assert "tool_calls" not in plain["message"]


def test_streamed_tool_call_pieces_are_joined_and_sent_once():
    calls: dict = {}
    lines = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function",'
        '"function":{"name":"web_search","arguments":""}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"q\\": "}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"cats\\"}"}}]}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
        "data: [DONE]",
    ]
    out = b"".join(gw._ollama_line(line, "hero", calls) for line in lines)
    rows = [json.loads(row) for row in out.decode().splitlines() if row.strip()]
    with_calls = [row for row in rows if row["message"].get("tool_calls")]
    assert len(with_calls) == 1
    assert with_calls[0]["message"]["tool_calls"] == [
        {"id": "call_1", "function": {"name": "web_search", "arguments": {"q": "cats"}}}]
    assert rows[-1]["done"] is True
    # Plain text streaming is unchanged.
    text = gw._ollama_line('data: {"choices":[{"delta":{"content":"hi"}}]}', "hero", {})
    assert json.loads(text)["message"] == {"role": "assistant", "content": "hi"}


class _Entry:
    alias = "hero"
    mmproj = ""
    size = 1


class _Srv:
    base_url = "http://127.0.0.1:9/v1"
    api_key = KEY


class _Upstream:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, headers=None, stream=False, timeout=None):
        self.calls.append(json)

        class _R:
            status_code = 200

            def json(self):
                return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"x"}'}}]}}]}

            def iter_lines(self):
                yield b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"web_search","arguments":"{\\"q\\":\\"x\\"}"}}]}}]}'
                yield b"data: [DONE]"

            def close(self):
                pass

        return _R()


class _Client:
    def __init__(self, session):
        self.session = session

    def models(self):
        return [_Entry()]

    def gpu_key(self, alias):
        return f"llamacpp:{alias}"

    def ensure(self, alias):
        return _Srv()

    def http(self):
        return self.session


class _Spy:
    def __init__(self):
        self._lock = threading.Lock()

    def run(self, key, fn, **kw):
        with self._lock:
            return fn()

    def touch(self):
        pass


def test_eche_native_chat_round_trips_tools_through_the_gateway(monkeypatch):
    upstream = _Upstream()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: _Spy())
    gateway = gw.Gateway("127.0.0.1", 0, _Client(upstream))
    assert gateway.start()
    try:
        base = f"http://127.0.0.1:{gateway.port}"
        body = {"model": "hero", "messages": [{"role": "user", "content": "search x"}], "tools": TOOLS,
                "stream": False}
        reply = requests.post(base + "/api/chat", json=body, timeout=5)
        sent = upstream.calls[-1]
        assert sent["tools"] == TOOLS and sent["chat_template_kwargs"] == {"enable_thinking": False}
        message = reply.json()["message"]
        assert message["tool_calls"][0]["function"] == {"name": "web_search", "arguments": {"q": "x"}}
        assert KEY not in reply.text
        streamed = requests.post(base + "/api/chat", json={**body, "stream": True}, timeout=5)
        rows = [json.loads(line) for line in streamed.text.splitlines() if line.strip()]
        found = [row for row in rows if row["message"].get("tool_calls")]
        assert found and found[0]["message"]["tool_calls"][0]["function"]["arguments"] == {"q": "x"}
        assert rows[-1]["done"] is True and KEY not in streamed.text
    finally:
        gateway.stop()


# ---- 3 + 4: runtime_ctx and backend reach the launch -----------------------------------------------------------

class _FakeServer:
    key = "t"

    def __init__(self):
        self.lock = threading.RLock()
        self.started = []

    def serves(self, model):
        return False

    def running(self):
        return False

    def touch(self):
        pass

    def start(self, launch, **kw):
        self.started.append((launch, kw))


class _FakeManager:
    def __init__(self, srv):
        self.srv = srv

    def server(self, _key):
        return self.srv

    def stop_all(self, *a, **k):
        pass


def _provider(tmp_path, monkeypatch, settings, **kw):
    from waerhouse.providers import llamacpp as lc
    from waerhouse.store import Store

    store = Store(tmp_path / "home")
    store.save_settings(settings)
    srv = _FakeServer()
    monkeypatch.setattr(ls, "get_manager", lambda: _FakeManager(srv))
    monkeypatch.setattr(ls, "resolve_model", lambda *a, **k: ls.LaunchModel(gguf="m.gguf", mmproj="", alias="m"))
    monkeypatch.setattr(lc, "_sched", lambda: None)
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"x")
    picked = []

    def find(backend="auto", launch_dir=None, server_path=""):
        picked.append(backend)
        return str(exe)

    monkeypatch.setattr(ls, "find_server_exe", find)
    provider = lc.LlamaCppProvider(requests.Session(), base_url="http://127.0.0.1:8081/v1", provider_id="t", **kw)
    provider.home = store.home

    def down():
        raise lc.LlamaCppDown("down")

    monkeypatch.setattr(provider, "server_models", down)
    return provider, srv, picked


def test_runtime_ctx_and_backend_reach_the_launch(tmp_path, monkeypatch):
    provider, srv, picked = _provider(tmp_path, monkeypatch, {"runtime_ctx": 4096, "runtime_backend": "hip"}, ctx=32768)
    provider._ensure_server("m")
    [(_launch, kw)] = srv.started
    assert kw["ctx"] == 4096  # the Models tab's Context, not the old provider-row 32768
    assert picked == ["hip"]


def test_a_missing_backend_build_is_a_plain_start_error(tmp_path, monkeypatch):
    provider, _srv, _picked = _provider(tmp_path, monkeypatch, {"runtime_backend": "hip"})

    def none(*a, **k):
        raise RuntimeError("No HIP llama-server found.")

    monkeypatch.setattr(ls, "find_server_exe", none)
    with pytest.raises(ls.LlamaCppStartError, match="No HIP llama-server"):
        provider._ensure_server("m")


def test_an_explicit_server_path_still_wins(tmp_path, monkeypatch):
    exe = tmp_path / "custom-server"
    exe.write_bytes(b"x")
    provider, srv, picked = _provider(tmp_path, monkeypatch, {"runtime_backend": "vulkan"}, server_path=str(exe))
    provider._ensure_server("m")
    assert picked == [] and srv.started[0][1]["exe"] == str(exe)


# ---- 5: every listed model can be started ----------------------------------------------------------------------

def _world(tmp_path, monkeypatch):
    home = tmp_path / "userhome"
    custom = tmp_path / "custom"
    app = tmp_path / "appmodels"
    extra = tmp_path / "extra"
    for folder in (home / "models", custom, app / "gguf", extra):
        folder.mkdir(parents=True)
    (custom / "custom-model.gguf").write_bytes(b"g")
    (home / "models" / "home-model.gguf").write_bytes(b"g")
    (app / "gguf" / "app-model.gguf").write_bytes(b"g")
    (extra / "extra-model.gguf").write_bytes(b"g")
    manifests = home / ".ollama" / "models" / "manifests" / "registry.ollama.ai" / "library" / "olla"
    blobs = home / ".ollama" / "models" / "blobs"
    manifests.mkdir(parents=True)
    blobs.mkdir(parents=True)
    digest = "ab" * 32
    (blobs / f"sha256-{digest}").write_bytes(b"weights")
    (manifests / "latest").write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}", "size": 7}]}),
        encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr("waerhouse.localgen.models.models_dir", lambda: app)
    monkeypatch.setattr(ls, "_settings", lambda: {"runtime_extra_dirs": [str(extra)], "runtime_import_ollama": True})
    return custom


def test_agents_can_start_every_model_the_models_tab_lists(tmp_path, monkeypatch):
    from waerhouse.providers.llamacpp import scan_models

    custom = _world(tmp_path, monkeypatch)
    monkeypatch.delenv("WAERHOUSE_NO_STRAY_SCAN", raising=False)
    names = scan_models(custom)
    for alias in ("custom-model", "app-model", "home-model", "extra-model", "ollama-olla-latest"):
        assert alias in names
        launch = ls.resolve_model(alias, custom)
        assert launch is not None and launch.alias == alias
    assert names[0] == "custom-model"  # the explicit folder still comes first
    assert ls.resolve_model("ollama-olla-latest", custom).gguf.endswith("sha256-" + "ab" * 32)


def test_the_stray_scan_guard_still_limits_tests_to_the_explicit_folder(tmp_path, monkeypatch):
    from waerhouse.providers.llamacpp import scan_models

    custom = _world(tmp_path, monkeypatch)
    monkeypatch.setenv("WAERHOUSE_NO_STRAY_SCAN", "1")
    assert scan_models(custom) == ["custom-model"]
    assert ls.resolve_model("home-model", custom) is None
    assert ls.resolve_model("ollama-olla-latest", custom) is None


# ---- 7: --help probe -------------------------------------------------------------------------------------------

def test_a_failed_probe_is_not_cached_and_keeps_jinja(tmp_path):
    clear_help_cache()
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"x")
    calls = []

    def boom(argv, **kw):
        calls.append(argv)
        raise OSError("crashed")

    first = probe_flags(str(exe), run=boom)
    second = probe_flags(str(exe), run=boom)
    assert len(calls) == 2  # tried again: a failure is not cached
    assert first == second == ServerFlags(jinja=True)

    class _Empty:
        stdout = b""
        stderr = b""

    empty_calls = []

    def empty(argv, **kw):
        empty_calls.append(argv)
        return _Empty()

    assert probe_flags(str(exe), run=empty).jinja is True
    probe_flags(str(exe), run=empty)
    assert len(empty_calls) == 2

    class _Help:
        stdout = b"--jinja\n-fa, --flash-attn [on|off|auto]\n"
        stderr = b""

    good = probe_flags(str(exe), run=lambda argv, **kw: _Help())
    assert good.fa and good.jinja
    assert probe_flags(str(exe), run=boom) == good  # a real result is cached
    launch = ls.LaunchModel(gguf="m.gguf", mmproj="", alias="m")
    args = launch_args(launch, RuntimeConfig(), first, port=8081)
    assert "--jinja" in args and "-fa" not in args and "-ctk" not in args
    clear_help_cache()


# ---- nits: Hero's provider on bootstrap, hidden check window ----------------------------------------------------

def test_bootstrapped_gguf_moves_hero_to_the_local_runtime(tmp_path):
    from tests.test_host import _host

    host = _host(tmp_path)
    try:
        main_id = host.ensure_main_agent()
        cloud = next(row for row in host.store.list_providers() if row["kind"] == "xai")
        local = next(row for row in host.store.list_providers() if row["kind"] == "llamacpp")
        agent = dict(host.store.get_agent(main_id))
        agent.update(provider_id=cloud["id"], model="")
        host.store.upsert_agent(agent)
        host._assign_hero_model("Qwen3-8B-Q4_K_M")
        after = host.store.get_agent(main_id)
        assert after["model"] == "Qwen3-8B-Q4_K_M" and after["provider_id"] == local["id"]
        # A Hero that already has a model is left alone.
        host._assign_hero_model("other")
        assert host.store.get_agent(main_id)["model"] == "Qwen3-8B-Q4_K_M"
    finally:
        host.stop()


def test_waerhouse_check_hides_the_console_window(tmp_path, monkeypatch):
    from tests.test_hero_tools_code import _ctx, _repo
    from waerhouse.main_agent import code_tools

    _repo(tmp_path, monkeypatch)
    monkeypatch.setattr("waerhouse.winproc.hidden_kwargs", lambda nt=None: {"creationflags": 0x08000000})
    seen = []

    def fake_run(argv, **kwargs):
        seen.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(code_tools.subprocess, "run", fake_run)
    result = code_tools.tool_waerhouse_check(_ctx(), {"name": "git_status"})
    assert result.status == "ok"
    assert seen[0]["creationflags"] == 0x08000000 and seen[0]["shell"] is False
