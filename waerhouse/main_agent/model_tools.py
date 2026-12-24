"""Hero's model tools: what is on disk, what Hugging Face has, and a confirmed download.

Nothing here writes except the download, and that only after the owner confirms.
"""

from __future__ import annotations

import json
import threading
from urllib.parse import quote, quote_plus

from waerhouse.main_agent.tools import _audit, _gate, _refuse
from waerhouse.tools.registry import Tool, ToolResult, register

_HF = "https://huggingface.co/api/models"


def _noted(context, event: str, *, required: bool, **fields) -> bool:
    return _audit(context, event, required=required, **fields)


def _blocked(context, event: str) -> ToolResult | None:
    denied = _gate(context, workspace=False)
    if denied is None:
        return None
    _noted(context, event, required=False, outcome="refused")
    return denied


def _settings(context) -> dict:
    store = context.get("store")
    if store is None:
        return {}
    try:
        return dict(store.settings() or {})
    except Exception:
        return {}


def tool_list_local_models(context, arguments) -> ToolResult:
    denied = _blocked(context, "list_local_models")
    if denied is not None:
        return denied
    if not _noted(context, "list_local_models", required=True, outcome="listed"):
        return ToolResult(text="That could not be recorded. Details in logs.", declined=True, status="error")
    from waerhouse.runtime.gguf import discover

    rows = []
    try:
        found = discover(_settings(context))
    except Exception:
        found = []
    for entry in found or []:
        rows.append({
            "alias": str(getattr(entry, "alias", "") or ""),
            "size": int(getattr(entry, "size", 0) or 0),
            "source": str(getattr(entry, "source", "") or ""),
            "read_only": bool(getattr(entry, "read_only", False)),
        })
    return ToolResult(text=json.dumps(rows), ran=True, status="ok")


def _session_get(context, url: str):
    session = context.get("session")
    if session is None or not hasattr(session, "get"):
        raise RuntimeError("no session")
    return session.get(url, timeout=15)


def _payload(response):
    code = int(getattr(response, "status_code", 200) or 200)
    if code >= 400:
        raise RuntimeError("status")
    data = response.json()
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError("error")
    return data


def _gated(value) -> bool:
    if value is True:
        return True
    if value in {False, None, "", "false", "False"}:
        return False
    return bool(value)


def tool_hf_search_gguf(context, arguments) -> ToolResult:
    denied = _blocked(context, "hf_search")
    if denied is not None:
        return denied
    query = str((arguments or {}).get("query") or "").strip()
    if not query:
        return _refuse("Say what to search for.")
    query = query[:200]
    if not _noted(context, "hf_search", required=True, outcome="searched"):
        return ToolResult(text="That could not be recorded. Details in logs.", declined=True, status="error")
    url = f"{_HF}?search={quote_plus(query)}&filter=gguf&sort=downloads&limit=20"
    try:
        data = _payload(_session_get(context, url))
    except Exception:
        return ToolResult(text="Hugging Face did not answer. Try again.", declined=True, status="error")
    rows = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        repo = str(item.get("id") or item.get("modelId") or "").strip()
        if not repo or "/" not in repo:
            continue
        try:
            downloads = int(item.get("downloads") or 0)
        except (TypeError, ValueError):
            downloads = 0
        rows.append({"repo": repo, "downloads": downloads, "gated": _gated(item.get("gated"))})
        if len(rows) >= 20:
            break
    return ToolResult(text=json.dumps(rows), ran=True, status="ok")


def _repo_ok(repo: str) -> bool:
    parts = str(repo or "").strip().strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        return False
    for part in parts:
        if part in {".", ".."} or any(ch in part for ch in "\\?#"):
            return False
        if not all(ch.isalnum() or ch in "._-" for ch in part):
            return False
    return True


def _sha(value) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("sha256:"):
        text = text.split(":", 1)[1]
    return text if len(text) == 64 and all(ch in "0123456789abcdef" for ch in text) else ""


def gguf_files(context, repo: str) -> list[dict]:
    """`.gguf` files at the repo root tree: name, size, sha256. Raises on a bad answer."""
    url = f"{_HF}/{quote(repo, safe='/')}/tree/main"
    data = _payload(_session_get(context, url))
    rows = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("path") or item.get("rfilename") or "").replace("\\", "/").split("/")[-1]
        if not name.lower().endswith(".gguf"):
            continue
        lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
        try:
            size = int(item.get("size") or lfs.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        rows.append({"file": name, "size": size, "sha256": _sha(lfs.get("oid") or item.get("oid"))})
    return rows


def tool_hf_list_gguf_files(context, arguments) -> ToolResult:
    denied = _blocked(context, "hf_list")
    if denied is not None:
        return denied
    repo = str((arguments or {}).get("repo") or "").strip()
    if not _repo_ok(repo):
        return _refuse("That is not a Hugging Face repo name.")
    if not _noted(context, "hf_list", required=True, repo=repo, outcome="listed"):
        return ToolResult(text="That could not be recorded. Details in logs.", declined=True, status="error")
    try:
        rows = gguf_files(context, repo)
    except Exception:
        return ToolResult(text="Hugging Face did not answer. Try again.", declined=True, status="error")
    return ToolResult(text=json.dumps(rows), ran=True, status="ok")


def _gguf_name(file: str) -> str:
    name = str(file or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name:
        return ""
    if not name.lower().endswith(".gguf"):
        return ""
    return name


try:
    from waerhouse.runtime.gguf_tool import (  # type: ignore[import-not-found]
        download_card,
        register_download_tool as _register_download_tool,
        tool_download_gguf,
    )
except ImportError:
    download_card = None  # type: ignore[assignment]
    _register_download_tool = None
    tool_download_gguf = None  # type: ignore[assignment]


def install() -> None:
    register(Tool(
        name="list_local_models",
        description="List GGUF models Waerhouse can see: alias, size, source, and whether the file is read-only.",
        handler=tool_list_local_models,
        parameters={"type": "object", "properties": {}},
    ))
    register(Tool(
        name="hf_search_gguf",
        description="Search Hugging Face for GGUF repos. Returns repo, downloads, and whether the repo is gated.",
        handler=tool_hf_search_gguf,
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    ))
    register(Tool(
        name="hf_list_gguf_files",
        description="List .gguf files in a Hugging Face repo, with size and checksum.",
        handler=tool_hf_list_gguf_files,
        parameters={
            "type": "object",
            "properties": {"repo": {"type": "string"}},
            "required": ["repo"],
        },
    ))
    from waerhouse.features import gguf_download_package_present

    if gguf_download_package_present() and _register_download_tool is not None:
        _register_download_tool()
