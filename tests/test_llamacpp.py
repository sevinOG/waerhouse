"""The llama.cpp provider kind: OpenAI-compatible streaming chat on a local llama-server, optional key, model list,
a plain 'not running' line, reasoning kept out of the reply, the GPU queue. All mocked; nothing real is contacted."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import requests

from tests.fakes import FakeResponse
from tests.test_rooms import _agent, _room
from waerhouse.providers.base import build_provider
from waerhouse.providers.llamacpp import DEFAULT_BASE, LlamaCppDown, LlamaCppProvider

URL = "http://127.0.0.1:8081"


def _chunk(**delta):
    return "data: " + json.dumps({"choices": [{"delta": delta}]})


class _Stream:
    def __init__(self, lines, status=200):
        self.lines, self.status_code, self.text = lines, status, "err"

    def iter_lines(self, decode_unicode=True):
        yield from self.lines

    def close(self):
        pass


class _Session:
    """Answers POST /chat/completions with a stream and GET /models with a list; or refuses to connect."""

    def __init__(self, lines=None, models=None, down=False):
        self.lines = lines or [_chunk(content="hello"), "data: [DONE]"]
        self.models = models if models is not None else {"object": "list",
                                                         "data": [{"id": "atomic-inkling-2-mini"}]}
        self.down = down
        self.posts, self.gets = [], []

    def post(self, url, json=None, headers=None, timeout=None, stream=False, **kw):
        self.posts.append({"url": url, "json": json, "headers": dict(headers or {}), "timeout": timeout,
                           "stream": stream})
        if self.down:
            raise requests.ConnectionError("HTTPConnectionPool(host='127.0.0.1', port=8081): Max retries exceeded "
                                           "(Caused by NewConnectionError: [WinError 10061] refused)")
        return _Stream(self.lines)

    def get(self, url, headers=None, timeout=None, **kw):
        self.gets.append({"url": url, "headers": dict(headers or {}), "timeout": timeout})
        if self.down:
            raise requests.ConnectTimeout("connect timed out")
        return FakeResponse(200, self.models)


class _Sched:
    def __init__(self):
        self.jobs, self.touches, self.phases = [], 0, []

    def run(self, key, fn, **kw):
        self.jobs.append(key)
        return fn()

    def touch(self):
        self.touches += 1

    def set_phase(self, text):
        self.phases.append(text)


@pytest.fixture
def sched(monkeypatch):
    fake = _Sched()
    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: fake)
    return fake


def test_build_provider_defaults_and_optional_key(sched):
    session = _Session()
    p = build_provider({"kind": "llamacpp", "base_url": ""}, "", session)
    assert isinstance(p, LlamaCppProvider) and p.base_url == DEFAULT_BASE == URL + "/v1" and p.kind == "llamacpp"
    assert p.chat([{"role": "user", "content": "hi"}], model="atomic-inkling-2-mini").text == "hello"
    call = session.posts[0]
    assert call["url"] == URL + "/v1/chat/completions" and "Authorization" not in call["headers"]
    assert call["stream"] is True and call["json"]["stream"] is True
    assert call["timeout"][0] == 3.0  # short connect limit: a stopped server never hangs the chat
    keyed = build_provider({"kind": "llamacpp", "base_url": URL + "/v1"}, "local-key", session)
    keyed.chat([{"role": "user", "content": "hi"}])
    assert session.posts[1]["headers"]["Authorization"] == "Bearer local-key"
    assert "local-key" not in repr(keyed)


def test_reply_runs_on_the_gpu_queue_and_reasoning_stays_out(sched):
    session = _Session(lines=[_chunk(reasoning_content="Let me think about the user"),
                              _chunk(reasoning_content=" some more"), _chunk(content="The answer"),
                              _chunk(content=" is 4."), "data: [DONE]"])
    turn = LlamaCppProvider(session).chat([{"role": "user", "content": "2+2"}], model="atomic-inkling-2-mini")
    assert turn.text == "The answer is 4." and "think" not in turn.text
    assert sched.jobs == ["llamacpp:atomic-inkling-2-mini"]
    assert sched.phases == ["Thinking (still working)"]  # said once, however long it thinks
    assert sched.touches >= 5  # every streamed line restarts the queue's run limit


def test_tools_and_images_go_like_the_openai_kind(sched):
    calls = [_chunk(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "web_search", "arguments": '{"qu'}}]),
             _chunk(tool_calls=[{"index": 0, "function": {"arguments": 'ery": "llama"}'}}]), "data: [DONE]"]
    session = _Session(lines=calls)
    tools = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]
    turn = LlamaCppProvider(session).chat([{"role": "user", "content": "look"}], tools=tools,
                                          images=[{"mime": "image/png", "b64": "AAAA"}])
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [("web_search", {"query": "llama"})]
    body = session.posts[0]["json"]
    assert body["tools"] == tools and body["tool_choice"] == "auto"
    assert "image_url" in json.dumps(body["messages"])  # vision via mmproj, same as the openai kind
    from waerhouse.media_policy import bind_media, reset_media

    token = bind_media(False)  # media off for this user: no image goes out
    try:
        LlamaCppProvider(session).chat([{"role": "user", "content": "look"}], images=[{"mime": "image/png", "b64": "A"}])
    finally:
        reset_media(token)
    assert "image_url" not in json.dumps(session.posts[1]["json"]["messages"])


def test_server_not_running_is_one_plain_line_at_once(sched):
    session = _Session(down=True)
    with pytest.raises(LlamaCppDown) as info:
        LlamaCppProvider(session, base_url=URL + "/v1").chat([{"role": "user", "content": "hi"}])
    text = str(info.value)
    assert text == ("llama.cpp server at http://127.0.0.1:8081 isn't running — Auto-start "
                    "starts it on the first chat (see logs\\llama-server.log if it fails)")
    manual = LlamaCppProvider(session, base_url=URL + "/v1", auto_start=False)
    with pytest.raises(LlamaCppDown) as info2:
        manual.chat([{"role": "user", "content": "hi"}])
    assert str(info2.value) == "llama.cpp server at http://127.0.0.1:8081 isn't running — start it (e.g. start-inkling.cmd)"
    from waerhouse.rooms import short_reason

    assert short_reason(info.value) == text
    empty = tempfile.mkdtemp()
    with pytest.raises(LlamaCppDown):
        LlamaCppProvider(session, models_dir=empty).list_models()
    ok, why = LlamaCppProvider(session, models_dir=empty).test_connection()
    assert not ok and "isn't running" in why


def test_model_list_reads_v1_models(sched, tmp_path):
    session = _Session(models={"data": [{"id": "atomic-inkling-2-mini"}, {"id": "other"}],
                               "models": [{"model": "atomic-inkling-2-mini", "name": "x"}]})
    # An explicit empty folder: the list is the server's, not this machine's GGUF or Ollama blobs.
    p = LlamaCppProvider(session, models_dir=str(tmp_path / "none"))
    assert p.list_models() == ["atomic-inkling-2-mini", "other"]
    assert session.gets[0]["url"] == URL + "/v1/models" and "Authorization" not in session.gets[0]["headers"]
    assert session.gets[0]["timeout"][0] == 3.0
    assert p.test_connection() == (True, "connected (atomic-inkling-2-mini, other)")


def test_no_media_through_the_chat_server():
    from waerhouse.rooms import media_candidates

    p = LlamaCppProvider(_Session())
    assert not callable(getattr(p, "generate_image", None)) and not callable(getattr(p, "generate_video", None))
    agent = type("A", (), {"model": "atomic-inkling-2-mini", "gen": {}, "media_backends": {}})()
    try:
        found = media_candidates(agent, p, "image", store=None, secrets=None, session=None)
    except Exception:
        found = []
    assert all(prov is not p for _bid, prov in found)


# --- the app around it ---------------------------------------------------------------------------------------------

def _engine(tmp_path, session, models_dir=None):
    from tests.fakes import FakeSession
    from waerhouse.rooms import RoomEngine
    from waerhouse.safety.checker import AllowChecker
    from waerhouse.secrets import Secrets
    from waerhouse.store import Store

    store = Store(tmp_path)
    # A long pytest path is cut by the 180-character public error, so the log hint falls off.
    empty = Path(models_dir) if models_dir is not None else tmp_path / "no-models"
    empty.mkdir(parents=True, exist_ok=True)
    store.upsert_provider({"id": "lc", "name": "llama.cpp", "kind": "llamacpp", "base_url": URL + "/v1",
                           "models_dir": str(empty)})
    engine = RoomEngine(store, Secrets(), provider_factory=lambda prof, key, _s: build_provider(prof, key, session),
                        confirm=lambda _c: False, checker=AllowChecker(),
                        session=FakeSession(lambda *a: FakeResponse(200, {})), publish=lambda e: None)
    return store, engine


def test_room_reply_and_the_not_running_chat_line(tmp_path):
    from waerhouse.rooms import Run

    store, engine = _engine(tmp_path, _Session(lines=[_chunk(reasoning_content="hmm"), _chunk(content="Hi there."),
                                                      "data: [DONE]"]))
    ink = _agent("ink", "Inkling", provider_id="lc", model="atomic-inkling-2-mini")
    room = _room(store, [ink], max_hops=1)
    engine.run(room, Run(id="r", room_id="lab"), "hi")
    said = [r["text"] for r in store.list_messages("lab", limit=20) if r["role"] == "agent"]
    assert said == ["Hi there."]

    short = Path(tempfile.gettempdir()) / "whn"
    assert not any(short.glob("*.gguf"))
    store2, engine2 = _engine(tmp_path / "b", _Session(down=True), short)
    room2 = _room(store2, [ink], max_hops=1)
    engine2.run(room2, Run(id="r", room_id="lab"), "hi")
    errors = [r["text"] for r in store2.list_messages("lab", limit=20) if r.get("kind") == "error"]
    assert len(errors) == 1
    assert errors[0].startswith("Couldn't reply: llama-server failed to start: no GGUF for atomic-inkling-2-mini in ")
    assert str(short) in errors[0]
    assert "see logs\\llama-server.log" not in errors[0] and "start-inkling.cmd" not in errors[0]


def test_it_counts_as_a_local_gpu_agent_and_a_swarm_worker(tmp_path):
    from waerhouse.agents import agent_from_dict

    store, engine = _engine(tmp_path, _Session())
    row = _agent("ink", "Inkling", provider_id="lc", model="atomic-inkling-2-mini", swarm_worker=True)
    store.upsert_agent(row)
    agent = agent_from_dict(row)
    assert engine._is_local(agent) and engine._chat_gpu_key(agent) == "llamacpp:atomic-inkling-2-mini"
    assert engine._swarm_pool() == [
        {"id": "ink", "name": "Inkling", "model": "atomic-inkling-2-mini", "temperature": 0.2},
    ]


def test_scheduler_never_unloads_ollama_or_waits_for_vram_for_a_llamacpp_reply():
    from waerhouse.gpu_scheduler import GpuScheduler, friendly_model

    sched = GpuScheduler()
    unloaded = []
    sched.on_unload = unloaded.append
    sched.on_verify = lambda key: True
    sched._ps_detail = lambda: pytest.fail("llama.cpp jobs do not read Ollama's model list")
    sched._wait_vacated = lambda: pytest.fail("no VRAM wait: the server keeps its model by design")
    sched._diffusers_loaded = lambda: False
    sched._loaded = {"ollama:qwen3:8b": 1.0}
    # a swap all the same: starting the server unloads Ollama (vacate_ollama), just not from _prepare
    assert sched.needs_swap("llamacpp:atomic-inkling-2-mini") is True
    sched._prepare("llamacpp:atomic-inkling-2-mini")
    assert unloaded == []
    sched._resident = "diffusers:image:sdxl"
    assert sched.needs_swap("llamacpp:atomic-inkling-2-mini") is True
    sched._prepare("llamacpp:atomic-inkling-2-mini")
    assert unloaded == ["diffusers:any"] and sched._resident == ""  # never a chat while a pipeline is on the card
    assert friendly_model("llamacpp:atomic-inkling-2-mini") == "llama.cpp atomic-inkling-2-mini"


def test_real_scheduler_runs_the_reply_job(tmp_path):
    from waerhouse.gpu_scheduler import get_scheduler

    sched = get_scheduler()
    sched._diffusers_loaded = lambda: False
    turn = LlamaCppProvider(_Session()).chat([{"role": "user", "content": "hi"}], model="atomic-inkling-2-mini")
    assert turn.text == "hello"


# --- dialogs -------------------------------------------------------------------------------------------------------

class _Client:
    def __init__(self, models=None):
        self.models = models or []
        self.rows = [{"id": "lc", "name": "llama.cpp", "kind": "llamacpp", "base_url": URL + "/v1",
                      "default_model": "", "key_status": "not set"}]

    def list_providers(self):
        return self.rows

    def list_models(self, provider_id):
        return list(self.models)

    def __getattr__(self, name):
        def call(*a, **k):
            raise RuntimeError("offline")
        return call


def test_providers_dialog_offers_llama_cpp_with_its_default_url(qtbot):
    from waerhouse.ui.dialogs import ProvidersDialog

    dialog = ProvidersDialog(_Client())
    qtbot.addWidget(dialog)
    for thread in list(dialog._threads):
        thread.wait(2000)
    dialog._new()
    index = dialog.kind.findData("llamacpp")
    assert dialog.kind.itemText(index) == "llama.cpp"
    dialog.kind.setCurrentIndex(index)
    assert dialog._kind() == "llamacpp" and dialog.base_url.text() == "http://127.0.0.1:8081/v1"
    assert dialog.key.isEnabled() and "Optional" in dialog.key.placeholderText()
    assert dialog.default_model.text() == ""
    dialog._touched = False


@pytest.mark.parametrize("models, expect", [(["atomic-inkling-2-mini"], "atomic-inkling-2-mini"), ([], "my-alias")])
def test_agent_editor_lists_llama_cpp_models_or_takes_a_typed_name(qtbot, models, expect):
    from waerhouse.ui.dialogs import AgentEditor

    editor = AgentEditor(_Client(models), {"id": "a", "name": "Ink", "toolsets_v": 1, "provider_id": "lc"}, None)
    qtbot.addWidget(editor)
    qtbot.waitUntil(lambda: editor.provider.count() > 0, timeout=3000)
    for thread in list(editor._threads):
        thread.wait(2000)
    qtbot.wait(50)
    assert editor.model_list.isVisibleTo(editor) and not editor.model.isVisibleTo(editor)
    assert editor.refresh_models.isVisibleTo(editor) and editor.model_list.isEditable()
    if not models:
        editor.model_list.setEditText("my-alias")
    else:
        qtbot.waitUntil(lambda: editor.model_list.count() == 1, timeout=3000)
    assert editor._payload()["model"] == expect
    editor._touched = False


# --- the model list without a running server, and the wrong-model line --------------------------------------------

INKLING_CMD = r'''@echo off
rem Starts llama.cpp server for Inkling
set LLAMA_DIR=C:\Users\example\llama.cpp\b12628-vulkan
set MODEL_DIR=C:\Users\example\models\inkling2-mini-instruct
set PORT=8081
"%LLAMA_DIR%\llama-server.exe" ^
  -m "%MODEL_DIR%\Inkling-2-Mini-Instruct-AD-Q4_K.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Inkling-2-Mini-Instruct-F16.gguf" ^
  --jinja -c 32768 -ngl 99 --alias atomic-inkling-2-mini ^
  --host 127.0.0.1 --port %PORT%
'''


def _disk(tmp_path):
    models = tmp_path / "models"
    (models / "inkling2-mini-instruct").mkdir(parents=True)
    (models / "inkling2-mini-instruct" / "Inkling-2-Mini-Instruct-AD-Q4_K.gguf").write_bytes(b"GGUF")
    (models / "inkling2-mini-instruct" / "mmproj-Inkling-2-Mini-Instruct-F16.gguf").write_bytes(b"GGUF")
    (models / "big").mkdir()
    for part in (1, 2):
        (models / "big" / f"Qwen3-32B-Q4_K_M-0000{part}-of-00002.gguf").write_bytes(b"GGUF")
    launch = tmp_path / "llama.cpp"
    launch.mkdir()
    (launch / "start-inkling.cmd").write_text(INKLING_CMD, encoding="utf-8")
    return models, launch


def test_models_folder_fills_the_list_without_a_server(tmp_path, sched):
    from waerhouse.providers.llamacpp import launch_aliases, scan_models

    models, launch = _disk(tmp_path)
    assert launch_aliases(launch) == {"inkling-2-mini-instruct-ad-q4_k.gguf": "atomic-inkling-2-mini"}
    assert scan_models(models, launch) == ["Qwen3-32B-Q4_K_M", "atomic-inkling-2-mini"]  # no mmproj, split once
    down = LlamaCppProvider(_Session(down=True), models_dir=str(models), launch_dir=str(launch))
    assert down.list_models() == ["Qwen3-32B-Q4_K_M", "atomic-inkling-2-mini"]
    ok, why = down.test_connection()
    assert not ok and "isn't running" in why and "models folder has" in why
    up = LlamaCppProvider(_Session(), models_dir=str(models), launch_dir=str(launch))
    assert up.list_models() == ["atomic-inkling-2-mini", "Qwen3-32B-Q4_K_M"]  # served first, merged, no duplicate
    empty = LlamaCppProvider(_Session(down=True), models_dir=str(tmp_path / "none"), launch_dir=str(launch))
    with pytest.raises(LlamaCppDown):
        empty.list_models()


def test_build_provider_passes_the_models_folder(tmp_path):
    models, launch = _disk(tmp_path)
    p = build_provider({"kind": "llamacpp", "models_dir": str(models), "launch_dir": str(launch)}, "", _Session())
    assert p.models_dir == str(models) and "atomic-inkling-2-mini" in p.list_models()


def test_wrong_model_loaded_is_said_instead_of_answering_as_it(sched):
    session = _Session()  # serves atomic-inkling-2-mini
    with pytest.raises(Exception) as info:
        LlamaCppProvider(session).chat([{"role": "user", "content": "hi"}], model="Qwen3-32B-Q4_K_M")
    assert str(info.value) == ("llama.cpp server has atomic-inkling-2-mini loaded, agent wants Qwen3-32B-Q4_K_M — "
                               "start the right model")
    assert session.posts == []  # never sent to the wrong model
    from waerhouse.rooms import short_reason

    assert short_reason(info.value) == str(info.value)
    by_file = _Session(models={"data": [{"id": "C:\\models\\Qwen3-32B-Q4_K_M-00001-of-00002.gguf"}]})
    assert LlamaCppProvider(by_file).chat([{"role": "user", "content": "hi"}], model="Qwen3-32B-Q4_K_M").text == "hello"


def test_an_ollama_tag_for_a_loaded_copy_is_not_the_wrong_model(tmp_path, sched):
    """Hero still had the Ollama tag after the provider was switched to llama.cpp.

    The server is already serving the copied alias. The old check compared the raw tag
    and raised: llama.cpp server has ollama-Qwen3.8-27B-Instruct-latest loaded, agent
    wants orcarouter/Qwen3.8-27B-Instruct:latest — start the right model.
    """
    dest = tmp_path / "gguf"
    dest.mkdir()
    (dest / "ollama-Qwen3.8-27B-Instruct-latest.gguf").write_bytes(b"gguf")
    tag = "orcarouter/Qwen3.8-27B-Instruct:latest"
    alias = "ollama-Qwen3.8-27B-Instruct-latest"
    session = _Session(models={"data": [{"id": alias}]})
    provider = LlamaCppProvider(session, models_dir=str(dest))
    turn = provider.chat([{"role": "user", "content": "hi"}], model=tag)
    assert turn.text == "hello"
    assert session.posts and session.posts[0]["json"]["model"] == alias
    assert sched.jobs == [f"llamacpp:{alias}"]
    # Also with the tag written the way Ollama omits :latest
    short = _Session(models={"data": [{"id": alias}]})
    LlamaCppProvider(short, models_dir=str(dest)).chat(
        [{"role": "user", "content": "hi"}], model="orcarouter/Qwen3.8-27B-Instruct",
    )
    assert short.posts[0]["json"]["model"] == alias
    # A truly different model still raises, with the canonical name in the line.
    (dest / "other-model.gguf").write_bytes(b"gguf")
    with pytest.raises(Exception) as mismatch:
        LlamaCppProvider(session, models_dir=str(dest)).chat(
            [{"role": "user", "content": "hi"}], model="other-model",
        )
    assert str(mismatch.value) == (
        f"llama.cpp server has {alias} loaded, agent wants other-model — start the right model"
    )
    assert f"llama.cpp server has {alias} loaded, agent wants {tag} — start the right model" not in str(mismatch.value)


def test_host_saves_the_models_folder(tmp_path):
    from tests.test_host import _host
    from waerhouse.client import HostClient

    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        row = next(p for p in client.list_providers() if p["kind"] == "llamacpp")
        assert client.update_provider(row["id"], models_dir="D:\\gguf")["models_dir"] == "D:\\gguf"
        assert client.update_provider(row["id"], models_dir="E:\\m")["models_dir"] == "E:\\m"
    finally:
        host.stop()
