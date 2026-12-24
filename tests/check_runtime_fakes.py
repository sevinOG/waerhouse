"""Shared stubs so safety-check tests talk to a fake llama-server, not a real process or Ollama."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

from waerhouse.providers.llamacpp_server import LaunchModel


def fake_launch(name: str = "qwen3-vl:4b-instruct", *, mmproj: bool = True) -> LaunchModel:
    return LaunchModel(
        gguf="/tmp/fake-check.gguf",
        mmproj="/tmp/fake-mmproj.gguf" if mmproj else "",
        alias=name,
    )


def fake_server(launch: LaunchModel | None, base_url: str = "http://127.0.0.1:8081"):
    alias = launch.alias if launch is not None else ""
    return SimpleNamespace(
        model=alias,
        base_url=base_url,
        api_key="",
        vram_bytes=0,
        use=lambda: nullcontext(),
        serves=lambda model, a=alias: str(model or "").strip().casefold() == a.casefold(),
        running=lambda: True,
    )


def install_llama_check_fakes(monkeypatch, *, missing: bool = False, no_vision: bool = False,
                              model: str = "qwen3-vl:4b-instruct",
                              base_url: str = "http://127.0.0.1:8081", cpu: bool = False) -> LaunchModel | None:
    """Route check_runtime to a dummy LaunchModel / server. Does not start llama-server."""
    def launch_for(name: str = ""):
        if missing:
            return None
        return fake_launch(str(name or model).strip() or model, mmproj=not no_vision)

    monkeypatch.setattr(
        "waerhouse.safety.check_runtime.resolve_launch",
        lambda name="", *a, **k: launch_for(name),
    )
    monkeypatch.setattr(
        "waerhouse.safety.check_runtime.alias_if_known",
        lambda name, *a, **k: ("" if missing else str(name or model).strip() or model),
    )
    monkeypatch.setattr(
        "waerhouse.safety.check_runtime.alias_for",
        lambda name, *a, **k: str(name or model).strip() or model,
    )

    def ensure(launch=None, *a, **k):
        if missing:
            from waerhouse.safety.local_model import CheckFailure
            raise CheckFailure("load")
        return fake_server(launch or launch_for(), base_url)

    monkeypatch.setattr("waerhouse.safety.check_runtime.ensure_check_server", ensure)
    monkeypatch.setattr(
        "waerhouse.safety.check_runtime.find_running_server",
        lambda name="", *a, **k: (None if missing else fake_server(launch_for(name), base_url)),
    )
    monkeypatch.setattr("waerhouse.safety.local_model.on_cpu", lambda: cpu)
    return launch_for(model)
