"""Route local safety and vision-helper checks through llama.cpp GGUFs, not Ollama.

Also lists xAI / Grok models for the Settings dropdowns, and migrates a saved
Ollama-style name (qwen3-vl:4b-instruct) to the matching copied GGUF alias.
"""

from __future__ import annotations

import logging
import os
import re
import socket
from typing import Any

from waerhouse.safety.local_model import CHECK_NUM_CTX, CheckFailure, Operating, answer_timeout, on_cpu

_LOG = logging.getLogger("waerhouse.safety.check_runtime")

CHECK_CPU_KEY = "safety-check-cpu"
CHECK_CPU_PORT = 8082

# Used when no xAI key is set, or /v1/models cannot be reached.
FALLBACK_XAI_MODELS = (
    "grok-4.20-0309-non-reasoning",
    "grok-4-1-fast-non-reasoning",
    "grok-4-fast-non-reasoning",
    "grok-4-fast-reasoning",
    "grok-4-1-fast-reasoning",
    "grok-4",
    "grok-3-mini",
    "grok-3",
    "grok-2-vision-1212",
    "grok-2-1212",
)

_VISION_NAME = re.compile(r"(^|[-_.])(vl|vision)([-_.]|$)", re.IGNORECASE)


def alias_for(name: str) -> str:
    """The GGUF alias for a saved name, or the trimmed name when nothing is discovered."""
    text = str(name or "").strip()
    if not text:
        return ""
    launch = resolve_launch(text)
    return launch.alias if launch is not None else text


def alias_if_known(name: str) -> str:
    """The GGUF alias when a file exists, otherwise '' (do not invent a name)."""
    text = str(name or "").strip()
    if not text:
        return ""
    launch = resolve_launch(text)
    return launch.alias if launch is not None else ""


def resolve_launch(name: str, settings: dict | None = None):
    """The llama.cpp LaunchModel for a check or helper name, or None.

    Folder GGUFs and copy mappings only. This must not call Store.settings() (it
    can run while settings are being saved) and must not query Ollama.
    """
    text = str(name or "").strip()
    if not text:
        return None
    try:
        from pathlib import Path as _Path

        from waerhouse.providers.llamacpp_server import LaunchModel
        from waerhouse.runtime.gguf import discover
        from waerhouse.runtime.ollama_transfer import alias_for_ollama_name, lookup_copy_mapping, normalize_ollama_tag

        low = text.lower()
        wanted = {low, _Path(low.replace("\\", "/")).name.replace(".gguf", "")}
        wanted.add(normalize_ollama_tag(text))
        alias_form = alias_for_ollama_name(text)
        if alias_form:
            wanted.add(alias_form.lower())
        mapped = lookup_copy_mapping(text)
        mapped_path = ""
        if mapped:
            if mapped.get("alias"):
                wanted.add(str(mapped["alias"]).lower())
            mapped_path = str(mapped.get("path") or "").strip()
        for entry in discover(dict(settings or {}), include_ollama=False):
            names = {
                str(getattr(entry, "alias", "") or "").lower(),
                str(getattr(entry, "stem", "") or "").lower(),
                _Path(str(getattr(entry, "filename", "") or getattr(entry, "path", "") or "")).stem.lower(),
            }
            tag = str(getattr(entry, "ollama_name", "") or "").strip()
            if tag:
                names.add(tag.lower())
                names.add(normalize_ollama_tag(tag))
            if wanted & {n for n in names if n}:
                return LaunchModel(gguf=entry.path, mmproj=str(getattr(entry, "mmproj", "") or ""), alias=entry.alias)
            if mapped_path and _Path(entry.path) == _Path(mapped_path):
                return LaunchModel(gguf=entry.path, mmproj=str(getattr(entry, "mmproj", "") or ""), alias=entry.alias)
        if mapped_path and _Path(mapped_path).is_file():
            return LaunchModel(gguf=mapped_path, mmproj="", alias=str((mapped or {}).get("alias") or _Path(mapped_path).stem))
    except Exception:
        return None
    return None


def migrate_check_model_aliases(settings: dict) -> bool:
    """Rewrite saved local/vision helper names to discovered GGUF aliases. True when something changed."""
    if not isinstance(settings, dict):
        return False
    changed = False
    for key in ("local_check_model", "vision_helper_model"):
        raw = str(settings.get(key) or "").strip()
        alias = alias_if_known(raw)
        if alias and alias != raw:
            settings[key] = alias
            changed = True
            _LOG.info("Migrated %s %s → %s", key, raw, alias)
    return changed


def list_xai_check_models(session=None, api_key: str = "", base: str = "") -> list[str]:
    """xAI/Grok chat model ids: the live /models list when a key is set, else the static fallback."""
    names: list[str] = []
    key = str(api_key or "").strip()
    root = (base or "https://api.x.ai/v1").rstrip("/")
    if session is not None and key:
        try:
            from waerhouse.providers.xai import XaiProvider

            names = list(XaiProvider(session, api_key=key, base_url=root).list_models() or [])
        except Exception:
            names = []
    names = [str(n).strip() for n in names if str(n).strip()]
    if not names or names == ["grok-4"]:
        # no key, a fetch failure, or the provider's single-item default
        names = list(FALLBACK_XAI_MODELS)
    else:
        seen = {n.casefold() for n in names}
        for item in FALLBACK_XAI_MODELS:
            if item.casefold() not in seen:
                names.append(item)
                seen.add(item.casefold())
    return names


def list_local_check_models(settings: dict | None = None) -> list[tuple[str, str]]:
    """Auto-discovered llama.cpp GGUFs as (label, alias). Vision-capable first, marked in the label."""
    entries = _gguf_entries(settings)
    vision: list[tuple[str, str]] = []
    other: list[tuple[str, str]] = []
    seen: set[str] = set()
    for entry in entries:
        alias = str(getattr(entry, "alias", "") or "").strip()
        if not alias or alias.casefold() in seen:
            continue
        if str(getattr(entry, "filename", "") or alias).lower().startswith("mmproj"):
            continue
        seen.add(alias.casefold())
        capable = _is_vision(entry)
        label = f"{alias} (vision)" if capable else alias
        (vision if capable else other).append((label, alias))
    return vision + other


def _gguf_entries(settings: dict | None = None) -> list:
    """Folder GGUFs only — Ollama is not queried (it can hang, and checks no longer use it)."""
    try:
        from waerhouse.runtime.gguf import discover

        return list(discover(dict(settings or {}), include_ollama=False) or [])
    except Exception:
        return []


def _is_vision(entry) -> bool:
    if str(getattr(entry, "mmproj", "") or "").strip():
        return True
    name = " ".join(
        str(getattr(entry, field, "") or "")
        for field in ("alias", "stem", "filename", "ollama_name")
    )
    return bool(_VISION_NAME.search(name.replace(" ", "-")))


def find_running_server(model: str):
    """A llama-server this app started that already serves `model`, or None."""
    text = str(model or "").strip()
    if not text:
        return None
    try:
        from waerhouse.providers import llamacpp_server as ls

        alias = ls.canonical_model(text)
        for srv in ls.get_manager().running():
            if srv.serves(text) or (alias and srv.serves(alias)):
                return srv
    except Exception:
        return None
    return None


def refine_operating(op: Operating | None) -> Operating | None:
    """Point an already-loaded chat model at the llama-server that holds it, when there is one."""
    if op is None or not str(op.model or "").strip():
        return None
    srv = find_running_server(op.model)
    if srv is not None:
        return Operating(srv.model or op.model, srv.base_url, op.num_ctx)
    alias = alias_if_known(op.model)
    if alias:
        return Operating(alias, str(op.base or ""), op.num_ctx)
    return op


def gguf_ready(model: str, *, need_vision: bool = False) -> bool:
    """True when a local GGUF exists (and has an mmproj when a picture check needs one)."""
    launch = resolve_launch(model)
    if launch is None:
        return False
    if need_vision and not str(getattr(launch, "mmproj", "") or "").strip() and not _VISION_NAME.search(launch.alias):
        return False
    return True


def ensure_check_server(launch, *, cpu: bool, session=None):
    """Start or reuse a llama-server for a local check. CPU starts do not stop the GPU chat server."""
    if launch is None:
        raise CheckFailure("load")
    if cpu:
        return _ensure_cpu_server(launch, session)
    srv = find_running_server(launch.alias)
    if srv is not None:
        return srv
    return _ensure_gpu_server(launch, session)


def _used_ports() -> set[int]:
    ports: set[int] = set()
    try:
        from waerhouse.providers import llamacpp_server as ls

        for srv in ls.get_manager().running():
            try:
                ports.add(int(ls._port(srv.base_url)))
            except Exception:
                pass
    except Exception:
        pass
    return ports


def _free_port(preferred: int = CHECK_CPU_PORT) -> int:
    used = _used_ports()
    for port in range(int(preferred), int(preferred) + 30):
        if port in used:
            continue
        sock = socket.socket()
        try:
            sock.bind(("127.0.0.1", port))
            sock.close()
            return port
        except OSError:
            try:
                sock.close()
            except Exception:
                pass
    raise CheckFailure("load")


def _server_exe():
    from waerhouse.providers import llamacpp_server as ls
    from waerhouse.runtime.config import RuntimeConfig
    from waerhouse.store import Store

    try:
        cfg = RuntimeConfig.from_settings(Store().settings())
    except Exception:
        cfg = RuntimeConfig()
    try:
        exe = ls.find_server_exe(cfg.backend, server_path=cfg.server_path)
    except Exception as exc:
        raise CheckFailure("load") from exc
    from pathlib import Path

    if not exe or not Path(exe).is_file():
        raise CheckFailure("load")
    return exe, cfg


def _ensure_cpu_server(launch, session):
    from waerhouse.providers import llamacpp_server as ls

    manager = ls.get_manager()
    srv = manager.server(CHECK_CPU_KEY)
    if srv.serves(launch.alias):
        return srv
    exe, _cfg = _server_exe()
    port = CHECK_CPU_PORT
    try:
        if srv.running() and srv.base_url:
            port = ls._port(srv.base_url)
    except Exception:
        port = _free_port()
    else:
        if not srv.running():
            port = _free_port(port)
    # Do not call stop_all: the GPU chat model must stay loaded.
    srv.start(
        launch,
        exe=exe,
        base_url=f"http://127.0.0.1:{port}",
        ctx=CHECK_NUM_CTX,
        ngl=0,
        session=session,
        keep_alive_s=120,
    )
    srv.vram_bytes = 0
    return srv


def _ensure_gpu_server(launch, session):
    """Load the check model on the default llama.cpp provider server (the GPU queue already vacated)."""
    from waerhouse.providers import llamacpp_server as ls

    provider = _llamacpp_provider(session)
    if provider is None:
        raise CheckFailure("load")
    srv = provider._ensure_server(launch.alias)
    if srv is None:
        raise CheckFailure("load")
    return srv


def _llamacpp_provider(session):
    try:
        from waerhouse.providers.llamacpp import LlamaCppProvider
        from waerhouse.store import Store

        store = Store()
        for row in store.list_providers() or []:
            if str(row.get("kind") or "") == "llamacpp":
                return LlamaCppProvider(
                    session,
                    base_url=str(row.get("base_url") or "http://127.0.0.1:8081"),
                    models_dir=str(row.get("models_dir") or ""),
                    server_path=str(row.get("server_path") or ""),
                    provider_id=str(row.get("id") or "llamacpp"),
                )
    except Exception:
        return None
    return None


def _openai_root(url: str) -> str:
    root = (url or "").strip().rstrip("/")
    if root.endswith("/v1"):
        return root
    return root + "/v1" if root else ""


def _server_auth(srv) -> tuple[str, dict]:
    root = _openai_root(getattr(srv, "base_url", "") or "")
    headers = {"Content-Type": "application/json"}
    key = str(getattr(srv, "api_key", "") or "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return root, headers


def chat_local(
    session,
    model: str,
    messages: list[dict],
    *,
    images: list[bytes] | None = None,
    operating: Operating | None = None,
    cpu: bool | None = None,
    need_vision: bool = False,
) -> str:
    """Chat with a local check model over llama-server's OpenAI API. Never calls Ollama."""
    if session is None:
        raise CheckFailure("http")
    if operating is not None:
        op = refine_operating(operating)
        srv = find_running_server(op.model) if op is not None else None
        if srv is None:
            launch = resolve_launch(operating.model)
            if launch is None:
                raise CheckFailure("load")
            if need_vision and not str(getattr(launch, "mmproj", "") or "").strip():
                raise CheckFailure("no-vision")
            srv = ensure_check_server(launch, cpu=False, session=session)
        return _post_openai(session, srv, messages, images, timeout=answer_timeout(False))
    launch = resolve_launch(model)
    if launch is None:
        raise CheckFailure("load")
    if need_vision and not str(getattr(launch, "mmproj", "") or "").strip():
        raise CheckFailure("no-vision")
    use_cpu = on_cpu() if cpu is None else bool(cpu)
    srv = ensure_check_server(launch, cpu=use_cpu, session=session)
    return _post_openai(session, srv, messages, images, timeout=answer_timeout(use_cpu))


def _post_openai(session, srv, messages: list[dict], images: list[bytes] | None, *, timeout: int) -> str:
    root, headers = _server_auth(srv)
    if not root:
        raise CheckFailure("http")
    payload_messages = [dict(msg) for msg in messages]
    if images:
        parts = [{"type": "text", "text": str(payload_messages[-1].get("content") or "")}]
        for data in images:
            import base64

            encoded = base64.b64encode(data).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
        payload_messages[-1] = {"role": payload_messages[-1].get("role") or "user", "content": parts}
    payload = {
        "model": getattr(srv, "model", "") or "default",
        "messages": payload_messages,
        "temperature": 0,
        "max_tokens": 32,
        "stream": False,
    }
    from contextlib import nullcontext

    use = srv.use() if hasattr(srv, "use") else nullcontext()
    try:
        with use:
            response = session.post(
                root + "/chat/completions",
                json=payload,
                headers=headers,
                timeout=timeout,
            )
    except Exception as exc:
        name = type(exc).__name__.lower()
        raise CheckFailure("timeout" if isinstance(exc, TimeoutError) or "timeout" in name else "http") from exc
    status = getattr(response, "status_code", 200) or 200
    if status >= 400:
        raise CheckFailure("http")
    try:
        data = response.json()
    except Exception as exc:
        raise CheckFailure("unparsed") from exc
    message = ((data.get("choices") or [{}])[0].get("message") or {}) if isinstance(data, dict) else {}
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return str(content)


def post_xai_chat(session, url: str, headers: dict, model: str, messages: list[dict], *, timeout: int = 30) -> dict:
    """POST /chat/completions to xAI. Prefer max_completion_tokens; retry with max_tokens on HTTP 400."""
    from waerhouse.providers.base import disarm_outbound

    disarm_outbound(session)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_completion_tokens": 32,
    }
    try:
        response = session.post(url, json=payload, headers=headers, timeout=timeout)
    except Exception as exc:
        name = type(exc).__name__.lower()
        raise RuntimeError("checker timed out" if isinstance(exc, TimeoutError) or "timeout" in name else "checker request failed") from exc
    status = getattr(response, "status_code", 200) or 200
    if status == 400:
        payload = {k: v for k, v in payload.items() if k != "max_completion_tokens"}
        payload["max_tokens"] = 32
        try:
            response = session.post(url, json=payload, headers=headers, timeout=timeout)
        except Exception as exc:
            raise RuntimeError("checker request failed") from exc
        status = getattr(response, "status_code", 200) or 200
    if status >= 400:
        raise RuntimeError(f"checker HTTP {status}{_xai_hint(response)}")
    try:
        return response.json()
    except Exception as exc:
        raise RuntimeError("checker unreadable answer") from exc


def _xai_hint(response) -> str:
    """A short, safe reason from an xAI error body. Never includes keys or prompt text."""
    try:
        data = response.json()
    except Exception:
        text = str(getattr(response, "text", "") or "")
        data = {}
        low = text.lower()
    else:
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            text = str(err.get("message") or err.get("type") or "")
        else:
            text = str(err or data.get("message") or "")
        low = text.lower()
    if not text:
        return ""
    if "model" in low and any(word in low for word in ("not found", "does not exist", "invalid", "unknown")):
        return " (model not found)"
    if "max_token" in low or "max_completion" in low:
        return " (token limit field rejected)"
    if "api key" in low or "authentication" in low or "unauthorized" in low:
        return " (key rejected)"
    return ""


# Imported by tests that want to skip a real llama-server start.
def _testing() -> bool:
    return bool(os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WAERHOUSE_NO_STRAY_SCAN"))
