"""Phone-control completions for the Android CTRL agent.

The phone already talks to this Mobile server with a pairing token. Provider
keys stay on the PC. Model ids are ``provider_id/model``.
"""

from __future__ import annotations

import json

from waerhouse.media_policy import media_allowed, media_images
from waerhouse.profile import load_profile
from waerhouse.providers.base import ProviderError, describe_exception, log_provider_failure


def list_models(host) -> dict:
    """OpenAI-shaped catalog of models this PC can run. Keys are never included."""
    rows = []
    store = getattr(host, "store", None)
    if store is None:
        return {"object": "list", "data": []}
    providers = []
    try:
        providers = list(store.list_providers() or [])
    except Exception:
        providers = []
    seen: set[str] = set()
    for row in providers:
        provider_id = str(row.get("id") or "").strip()
        if not provider_id:
            continue
        names = _models_for(host, provider_id)
        label = str(row.get("name") or row.get("kind") or provider_id)
        for name in names:
            model_id = f"{provider_id}/{name}"
            if model_id in seen:
                continue
            seen.add(model_id)
            rows.append({
                "id": model_id,
                "object": "model",
                "name": f"{name} ({label})",
                "owned_by": provider_id,
            })
    if not rows:
        for agent in _agents(store):
            provider_id = str(agent.get("provider_id") or "").strip()
            model = str(agent.get("model") or "").strip()
            if not provider_id or not model:
                continue
            model_id = f"{provider_id}/{model}"
            if model_id in seen:
                continue
            seen.add(model_id)
            rows.append({
                "id": model_id,
                "object": "model",
                "name": f"{model} ({agent.get('name') or provider_id})",
                "owned_by": provider_id,
            })
    return {"object": "list", "data": rows}


def chat(host, body: dict) -> dict:
    """Run one OpenAI-style chat completion on a PC provider and return that shape."""
    if not isinstance(body, dict):
        raise ValueError("Send a JSON object.")
    model = str(body.get("model") or "").strip()
    messages = body.get("messages")
    if not model:
        raise ValueError("Pick a model.")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages is required.")
    provider_id, model_name = _split_model(host, model)
    row = _provider_row(host, provider_id)
    if row is None:
        raise KeyError(provider_id)
    key = _provider_key(host, row)
    factory = getattr(host, "provider_factory", None)
    session = getattr(host, "session", None)
    if factory is None:
        from waerhouse.providers.base import build_provider

        factory = build_provider
    provider = factory(row, key, session)
    tools = body.get("tools") if isinstance(body.get("tools"), list) else None
    temperature = body.get("temperature", 0.2)
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        temperature = 0.2
    max_tokens = body.get("max_tokens", 1024)
    try:
        max_tokens = int(max_tokens)
    except (TypeError, ValueError):
        max_tokens = 1024
    profile = None
    store = getattr(host, "store", None)
    if store is not None:
        try:
            profile = load_profile(store.home)
        except Exception:
            profile = None
    allowed = media_allowed(profile) if profile is not None else True
    try:
        with media_images(allowed):
            turn = provider.chat(
                messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model_name,
                stream=False,
            )
    except ProviderError:
        raise
    except Exception as exc:
        log_provider_failure("phone-control", exc, provider=provider_id)
        raise ProviderError(describe_exception(exc)) from exc
    return _openai_response(model, turn)


def _models_for(host, provider_id: str) -> list[str]:
    lister = getattr(host, "agent_model_list", None)
    if callable(lister):
        try:
            payload = lister(provider_id, "", "")
        except Exception:
            payload = {}
        names = [str(item).strip() for item in (payload.get("models") or []) if str(item or "").strip()]
        if names:
            return names
    store = getattr(host, "store", None)
    row = store.get_provider(provider_id) if store is not None else None
    default = str((row or {}).get("default_model") or "").strip()
    names = [default] if default else []
    for agent in _agents(store):
        if str(agent.get("provider_id") or "") != provider_id:
            continue
        model = str(agent.get("model") or "").strip()
        if model and model not in names:
            names.append(model)
    return names


def _agents(store) -> list[dict]:
    if store is None:
        return []
    try:
        return list(store.list_agents() or [])
    except Exception:
        return []


def _provider_row(host, provider_id: str) -> dict | None:
    store = getattr(host, "store", None)
    if store is None:
        return None
    try:
        return store.get_provider(provider_id)
    except Exception:
        return None


def _provider_key(host, row: dict) -> str:
    secrets = getattr(host, "secrets", None)
    if secrets is None:
        return ""
    kind = str(row.get("kind") or "")
    if kind == "ollama":
        return ""
    try:
        return str(secrets.get_key(row.get("id") or "") or "")
    except Exception:
        return ""


def _split_model(host, model: str) -> tuple[str, str]:
    if "/" in model:
        provider_id, name = model.split("/", 1)
        provider_id = provider_id.strip()
        name = name.strip()
        if provider_id and name:
            return provider_id, name
    store = getattr(host, "store", None)
    for agent in _agents(store):
        if str(agent.get("model") or "").strip() == model:
            provider_id = str(agent.get("provider_id") or "").strip()
            if provider_id:
                return provider_id, model
    providers = []
    if store is not None:
        try:
            providers = list(store.list_providers() or [])
        except Exception:
            providers = []
    if len(providers) == 1:
        provider_id = str(providers[0].get("id") or "").strip()
        if provider_id:
            return provider_id, model
    raise ValueError("Use a provider_id/model id from the phone-control model list.")


def _openai_response(model: str, turn) -> dict:
    tool_calls = []
    for call in getattr(turn, "tool_calls", None) or []:
        arguments = getattr(call, "arguments", {}) or {}
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        tool_calls.append({
            "id": str(getattr(call, "id", "") or "call"),
            "type": "function",
            "function": {
                "name": str(getattr(call, "name", "") or ""),
                "arguments": arguments,
            },
        })
    message = {
        "role": "assistant",
        "content": str(getattr(turn, "text", "") or ""),
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    finish = str(getattr(turn, "finish_reason", "") or "") or ("tool_calls" if tool_calls else "stop")
    return {
        "id": "phone-control",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
    }
