"""An agent's own API key (the "Unique key" box in the agent editor).

Stored exactly like the global cloud keys: in the OS keyring (service "waerhouse", user "agent-key:<agent id>"), never in
agents.json, a log, a reply or an API answer. agents.json records only `unique_key` (the box is on and a key is stored)
and `unique_key_hint`, a short masked suffix such as "…7f3a". The key applies to that one agent and overrides its
provider's global key; with the box off, or no key stored, the agent uses the global key. Only cloud kinds take one."""

from __future__ import annotations

PREFIX = "agent-key:"
KINDS = frozenset({"xai", "meta", "groq", "openrouter", "openai"})


def ref(agent_id: str) -> str:
    return PREFIX + str(agent_id or "")


def takes_key(kind: str) -> bool:
    return str(kind or "") in KINDS


def hint(key: str) -> str:
    from waerhouse.bridge.bots import mask

    return mask(key)


def stored_key(agent_id: str, secrets) -> str:
    """Internal use only (the Authorization header). Never log or show it."""
    if not agent_id:
        return ""
    try:
        return secrets.get_key(ref(agent_id)) or ""
    except Exception:
        return ""


def has_key(agent_id: str, secrets) -> bool:
    try:
        return bool(agent_id) and bool(secrets.has_key(ref(agent_id)))
    except Exception:
        return False


def set_key(agent_id: str, key: str, secrets) -> str:
    """Store the key; returns its masked hint. Raises SecretsError (nothing is stored then)."""
    from waerhouse.secrets import normalize_api_key

    secrets.set_key(ref(agent_id), key)
    return hint(normalize_api_key(key))


def clear_key(agent_id: str, secrets) -> None:
    if agent_id:
        secrets.delete_key(ref(agent_id))


def _field(agent, name: str, default=""):
    if isinstance(agent, dict):
        return agent.get(name, default)
    return getattr(agent, name, default)


def uses_own_key(agent, provider_row: dict | None) -> bool:
    """The agent's box is on and its provider is one that takes a key."""
    return bool(_field(agent, "unique_key", False)) and takes_key(str((provider_row or {}).get("kind") or ""))


def effective_key(agent, provider_row: dict | None, secrets) -> str:
    """The key this agent's calls use: its own when set, else the provider's global key. Never log or show it."""
    agent_provider = str(_field(agent, "provider_id", "") or "")
    provider_id = str((provider_row or {}).get("id") or agent_provider)
    if provider_row is not None and provider_id == agent_provider and uses_own_key(agent, provider_row):
        own = stored_key(str(_field(agent, "id", "") or ""), secrets)
        if own:
            return own
    if not provider_id:
        return ""
    try:
        return secrets.get_key(provider_id) or ""
    except Exception:
        return ""
