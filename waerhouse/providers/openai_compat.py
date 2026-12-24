"""OpenAI-compatible chat completions. Base URL is per provider profile."""

from __future__ import annotations

from waerhouse.providers.xai import XaiProvider


class OpenAICompatProvider(XaiProvider):
    kind = "openai"
    media_source = "openai-compat"

    fallback_models: tuple = ()  # no guessed model name: an unreadable list stays empty and says why

    def __init__(self, session, api_key: str = "", base_url: str = "https://api.openai.com/v1", key_check_path: str = ""):
        super().__init__(session, api_key=api_key, base_url=base_url or "https://api.openai.com/v1")
        self.key_check_path = key_check_path


def _register_output_checker() -> None:
    from waerhouse.safety.output_check import register_checker, small_vl_factory

    register_checker("openai-compat", small_vl_factory)


_register_output_checker()
