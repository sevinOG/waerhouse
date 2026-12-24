"""Eche answers through the same bridge files as Grok Bot, with no webhook and its own cloud provider."""

from __future__ import annotations

from waerhouse.providers.base import Turn
from waerhouse.providers.bridge import BridgeProvider

STOPPED = "Eche isn't running — start it from the Eche panel."
_running = lambda: False  # noqa: E731 — replaced by the host


def set_running(fn) -> None:
    global _running
    _running = fn or (lambda: False)


class EcheProvider(BridgeProvider):
    kind = "eche"
    media_source = "eche"

    def __init__(self, session, api_key: str = "", base_url: str = "", *, reply_timeout_s: float | None = None,
                 home=None, poll_s: float = 0.5, clock=None, sleep=None):
        import time

        super().__init__(
            session,
            api_key="",
            base_url="",
            reply_timeout_s=float(reply_timeout_s or 300),
            home=home,
            poll_s=poll_s,
            clock=clock or time.monotonic,
            sleep=sleep or time.sleep,
        )
        self.bridge_bot = "eche"
        self.origin = "agent"

    def list_models(self) -> list[str]:
        return ["eche"]

    def chat(self, messages, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model: str = "",
             timeout: float | None = None) -> Turn:
        if not _running():
            return Turn(text=STOPPED)
        self.bridge_bot = "eche"
        self.webhook_url = ""
        return super().chat(
            messages,
            tools=tools,
            images=images,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model or "eche",
            timeout=timeout,
        )
