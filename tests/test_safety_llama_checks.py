"""Local safety checks resolve to llama.cpp GGUFs; xAI checks retry a 400 from max_tokens."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tests.check_runtime_fakes import install_llama_check_fakes
from tests.fakes import FakeResponse, FakeSession
from waerhouse.providers.llamacpp_server import LaunchModel
from waerhouse.safety import check_runtime
from waerhouse.safety.checker import GrokChecker, LocalChecker
from waerhouse.store import Store


def test_alias_for_maps_an_ollama_tag_to_a_copied_gguf(tmp_path, monkeypatch):
    from waerhouse.runtime.ollama_transfer import record_copy_mapping

    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    dest = tmp_path / "models" / "gguf"
    dest.mkdir(parents=True)
    path = dest / "ollama-qwen3-vl-4b-instruct.gguf"
    path.write_bytes(b"gguf")
    record_copy_mapping("qwen3-vl:4b-instruct", "ollama-qwen3-vl-4b-instruct", str(path))
    launch = LaunchModel(gguf=str(path), mmproj="", alias="ollama-qwen3-vl-4b-instruct")
    monkeypatch.setattr("waerhouse.providers.llamacpp_server.resolve_model", lambda *a, **k: launch)
    assert check_runtime.alias_if_known("qwen3-vl:4b-instruct") == "ollama-qwen3-vl-4b-instruct"
    settings = {"local_check_model": "qwen3-vl:4b-instruct", "vision_helper_model": "qwen3-vl:4b-instruct"}
    assert check_runtime.migrate_check_model_aliases(settings) is True
    assert settings["local_check_model"] == "ollama-qwen3-vl-4b-instruct"
    assert settings["vision_helper_model"] == "ollama-qwen3-vl-4b-instruct"


def test_settings_persist_checker_and_vision_helper_and_migrate_aliases(tmp_path, monkeypatch):
    monkeypatch.setattr("waerhouse.safety.check_runtime.alias_if_known", lambda name: "ollama-qwen3-vl-4b-instruct" if name == "qwen3-vl:4b-instruct" else "")
    store = Store(tmp_path)
    out = store.save_settings({
        "checker_model": "grok-4.20-0309-non-reasoning",
        "xai_check_model": "grok-4.20-0309-non-reasoning",
        "local_check_model": "qwen3-vl:4b-instruct",
        "vision_helper_model": "qwen3-vl:4b-instruct",
    })
    assert out["checker_model"] == "grok-4.20-0309-non-reasoning"
    assert out["vision_helper_model"] == "ollama-qwen3-vl-4b-instruct"
    assert out["local_check_model"] == "ollama-qwen3-vl-4b-instruct"
    again = store.settings()
    assert again["checker_model"] == "grok-4.20-0309-non-reasoning"
    assert again["vision_helper_model"] == "ollama-qwen3-vl-4b-instruct"


def test_list_local_check_models_puts_vision_first(monkeypatch):
    vision = SimpleNamespace(alias="ollama-qwen3-vl-4b-instruct", filename="ollama-qwen3-vl-4b-instruct.gguf",
                             stem="ollama-qwen3-vl-4b-instruct", ollama_name="qwen3-vl:4b-instruct",
                             mmproj="/tmp/mmproj.gguf")
    text = SimpleNamespace(alias="Qwen3.8-27B-Instruct-latest", filename="Qwen3.8-27B-Instruct-latest.gguf",
                           stem="Qwen3.8-27B-Instruct-latest", ollama_name="", mmproj="")
    proj = SimpleNamespace(alias="mmproj-foo", filename="mmproj-foo.gguf", stem="mmproj-foo", ollama_name="", mmproj="")
    monkeypatch.setattr("waerhouse.safety.check_runtime._gguf_entries", lambda settings=None: [text, proj, vision])
    rows = check_runtime.list_local_check_models()
    assert rows[0] == ("ollama-qwen3-vl-4b-instruct (vision)", "ollama-qwen3-vl-4b-instruct")
    assert rows[1] == ("Qwen3.8-27B-Instruct-latest", "Qwen3.8-27B-Instruct-latest")
    assert all(row[1] != "mmproj-foo" for row in rows)


def test_list_xai_check_models_falls_back_when_there_is_no_key():
    names = check_runtime.list_xai_check_models()
    assert "grok-4.20-0309-non-reasoning" in names
    assert "grok-4" in names


def test_grok_retries_with_max_tokens_after_a_400_on_max_completion_tokens():
    calls = []

    def handler(method, url, body, headers):
        calls.append(body)
        if "max_completion_tokens" in body:
            return FakeResponse(400, {"error": {"message": "unknown field max_completion_tokens"}})
        assert "max_tokens" in body
        return FakeResponse(200, {"choices": [{"message": {"content": "NO"}}]})

    assert GrokChecker(FakeSession(handler), "sk-test", model="grok-4.20-0309-non-reasoning").check_text("a bicycle") == ""
    assert len(calls) == 2
    assert "max_completion_tokens" in calls[0] and "max_tokens" not in calls[0]
    assert "max_tokens" in calls[1] and "max_completion_tokens" not in calls[1]


def test_local_checker_does_not_call_ollama_and_cpu_does_not_stop_gpu_servers(monkeypatch):
    from tests.check_runtime_fakes import install_llama_check_fakes, fake_launch, fake_server

    install_llama_check_fakes(monkeypatch, cpu=True)
    stopped = []

    def ensure(launch, *, cpu, session=None):
        assert cpu is True
        return fake_server(launch or fake_launch())

    monkeypatch.setattr("waerhouse.safety.check_runtime.ensure_check_server", ensure)
    monkeypatch.setattr("waerhouse.providers.llamacpp_server.stop_all", lambda reason: stopped.append(reason) or 0)

    def handler(method, url, body, headers):
        assert "/api/" not in url
        assert url.endswith("/chat/completions")
        return FakeResponse(200, {"choices": [{"message": {"content": "NO"}}]})

    assert LocalChecker(FakeSession(handler), model="qwen3-vl:4b-instruct").check_text("a tree") == ""
    assert stopped == []


def test_settings_checker_uses_refined_llamacpp_operating_model(tmp_path, monkeypatch):
    """Host SettingsChecker: a bound llama.cpp chat model is first, then the Qwen backup, then Grok."""
    from waerhouse.host.server import Host
    from waerhouse.safety import local_model
    from waerhouse.safety.checker import GrokChecker, LocalChecker

    install_llama_check_fakes(monkeypatch, model="Qwen3-VL-4B")
    host = Host(tmp_path)
    try:
        host.store.save_providers([{"id": "xai", "kind": "xai", "base_url": "https://api.x.ai/v1", "name": "xAI"}])
        host.secrets.set_key("xai", "sk-test")
        token = local_model.bind_operating(local_model.Operating("Qwen3-VL-4B", "http://127.0.0.1:8081", 8192))
        try:
            chain = host.checker._inner().chain
            assert [type(c).__name__ for c in chain] == ["LocalChecker", "LocalChecker", "GrokChecker"]
            assert isinstance(chain[0], LocalChecker) and chain[0].model == "Qwen3-VL-4B"
            assert chain[0].operating is not None and chain[0].operating.model == "Qwen3-VL-4B"
            assert isinstance(chain[1], LocalChecker) and chain[1].model != "Qwen3-VL-4B"
            assert isinstance(chain[2], GrokChecker)
        finally:
            local_model.reset_operating(token)
    finally:
        host.stop()


def test_llamacpp_provider_capabilities_follow_sibling_mmproj(tmp_path, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    monkeypatch.setenv("WAERHOUSE_NO_STRAY_SCAN", "1")
    folder = tmp_path / "models" / "gguf" / "vl"
    folder.mkdir(parents=True)
    (folder / "Qwen3-VL-4B.gguf").write_bytes(b"GGUF")
    (folder / "mmproj-Qwen3VL-4B-Instruct-F16.gguf").write_bytes(b"GGUF")
    (tmp_path / "models" / "gguf" / "text-only.gguf").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "gguf" / "text-only.gguf").write_bytes(b"GGUF")
    from waerhouse.providers.llamacpp import LlamaCppProvider

    provider = LlamaCppProvider(session=None, models_dir=str(tmp_path / "models"))
    assert provider.capabilities("Qwen3-VL-4B") == ["vision"]
    assert provider.lacks_vision("Qwen3-VL-4B") is False
    assert provider.capabilities("text-only") == []
    assert provider.lacks_vision("text-only") is True
