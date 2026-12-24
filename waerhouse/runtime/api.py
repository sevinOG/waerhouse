"""The only entry point for Pass 2.

Lab and anything after this pass talk to the local runtime through RuntimeClient.
They do not import the gateway or start llama-server themselves.
"""

from __future__ import annotations

import requests


class RuntimeClient:
    """Discover models, name the GPU job, and start the one managed llama-server."""

    def __init__(self, settings=None, session=None):
        self.settings = settings
        self.session = session

    def _settings(self) -> dict:
        source = self.settings
        if callable(source):
            try:
                source = source()
            except Exception:
                source = None
        if isinstance(source, dict) and source:
            return source
        from waerhouse.store import Store

        return Store().settings()

    def endpoint(self) -> str:
        """The stable loopback chat URL. Eche's opt-in points here."""
        from waerhouse.runtime.config import RuntimeConfig

        port = RuntimeConfig.from_settings(self._settings()).port
        return f"http://127.0.0.1:{port}/v1/chat/completions"

    def models(self) -> list:
        from waerhouse.runtime.gguf import discover

        return discover(self._settings())

    def gpu_key(self, alias: str) -> str:
        from waerhouse.providers.llamacpp_server import canonical_model

        return f"llamacpp:{canonical_model(alias) or alias}"

    def ensure(self, alias: str):
        """Start or reuse the managed server for this alias. Same path as a llama.cpp chat."""
        from waerhouse.providers.llamacpp import LlamaCppProvider
        from waerhouse.store import Store

        row = {}
        try:
            for item in Store().list_providers():
                if str(item.get("kind") or "") == "llamacpp":
                    row = item
                    break
        except Exception:
            row = {}
        provider = LlamaCppProvider(
            self.session or requests.Session(),
            base_url=str(row.get("base_url") or "http://127.0.0.1:8081/v1"),
            models_dir="",
            launch_dir=str(row.get("launch_dir") or ""),
            provider_id=str(row.get("id") or "llamacpp"),
            server_path=str(row.get("server_path") or ""),
            auto_start=True,
            ctx=row.get("ctx"),
            parallel=row.get("parallel"),
            keep_alive_s=self.keep_alive(),
        )
        return provider._ensure_server(alias)

    def keep_alive(self) -> int:
        """The app's llama.cpp keep_alive in seconds (settings `llamacpp_keep_alive_s`, 300 by default)."""
        from waerhouse.providers.llamacpp_server import keep_alive_from_settings

        try:
            return keep_alive_from_settings(self._settings())
        except Exception:
            from waerhouse.providers.llamacpp_server import DEFAULT_KEEP_ALIVE_S

            return DEFAULT_KEEP_ALIVE_S

    def http(self):
        return self.session or requests
