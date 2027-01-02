"""Every Eche settings write goes through one helper process. Waerhouse never writes the secrets file itself."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

from waerhouse.eche.paths import active_backend, active_python, pointer_file, user_data_root
from waerhouse.safety.audit import redact
from waerhouse.winproc import hidden_kwargs

_LOCK = threading.Lock()
RESTART_KEYS = {
    "provider_backend",
    "cloud_model",
    "ollama_model",
    "openrouter_model",
    "xai_model",
    "meta_model",
    "gemini_model",
    "llamacpp_model",
    "discord_token",
    "home_server_id",
    "inf_api_key",
    "openrouter_api_key",
    "meta_api_key",
    "xai_api_key",
    "gemini_api_key",
    "chat_ctx",
    "runtime_backend",
    "gpu_vram_gb",
    "gpu_reserve_gb",
}
RESTART_NOTICE = "applies on the next Eche start"


def _split_ids(value) -> list[str]:
    text = str(value or "").replace(";", ",").replace(" ", ",")
    out = []
    for part in text.split(","):
        part = part.strip()
        if part and part not in out:
            out.append(part)
    return out


def merge_admin_ids(owner_uid: str, owner_id) -> str:
    """Admin IDs always include the Owner UID. A blank list is refused."""
    ids = _split_ids(owner_id)
    uid = str(owner_uid or "").strip()
    if uid and uid not in ids:
        ids.append(uid)
    if not ids:
        raise ValueError("Admin IDs can't be blank.")
    return ",".join(ids)


class SettingsClient:
    def __init__(self, home: Path, *, popen=None):
        self.home = Path(home)
        self._popen = popen or subprocess.run

    def apply(self, changes: dict, *, owner_uid: str = "", ensure_owner: bool = False) -> dict:
        """Merge `changes` through the helper. Returns {ok, keys, notice}.

        Admin IDs are merged inside the helper, onto the loaded list. Passing `owner_uid`
        does not by itself rewrite `owner_id`.
        """
        payload = dict(changes or {})
        uid = str(owner_uid or "").strip()
        if "owner_id" in payload:
            payload["owner_id"] = merge_admin_ids(uid if ensure_owner else "", payload.get("owner_id", ""))
        body: dict = {"set": payload}
        if ensure_owner and uid and "owner_id" not in payload:
            body["ensure_owner"] = uid
        if not payload and "ensure_owner" not in body:
            return {"ok": True, "keys": [], "notice": ""}
        with _LOCK:
            result = self._run(body)
        notice = RESTART_NOTICE if any(key in RESTART_KEYS for key in payload) else ""
        result["notice"] = notice
        return result

    def read(self) -> dict:
        """Public values and which secrets are set. An older helper has no read command."""
        with _LOCK:
            result = self._run({"get": True})
        return {
            "ok": True,
            "values": dict(result.get("values") or {}),
            "secrets_set": dict(result.get("secrets_set") or {}),
        }

    def list_models(self, slot: str, *, refresh: bool = False, key: str = "") -> dict:
        """Model ids for one provider slot. Keys never appear in the return or the log."""
        request = {"list_models": {"slot": str(slot or "").strip(), "refresh": bool(refresh)}}
        typed = str(key or "").strip()
        if typed:
            request["list_models"]["key"] = typed
        with _LOCK:
            result = self._run(request, packaged_first=True)
        models = [
            str(item).strip()
            for item in (result.get("models") or [])
            if isinstance(item, str) and str(item).strip()
        ]
        error = str(result.get("error") or "").strip()
        return {"ok": True, "models": models, "error": error}

    def _script(self, backend: Path, *, packaged_first: bool = False) -> Path:
        packaged = Path(__file__).resolve().parent / "runtime" / "waerhouse_eche_settings.py"
        copied = Path(backend) / "waerhouse_eche_settings.py"
        if packaged_first and packaged.is_file():
            return packaged
        if copied.is_file():
            return copied
        if packaged.is_file():
            return packaged
        raise FileNotFoundError("Update Eche to load saved values")

    def _run(self, body: dict, *, packaged_first: bool = False) -> dict:
        python = active_python(self.home)
        backend = active_backend(self.home)
        if python is None or backend is None:
            raise RuntimeError("Eche is not installed.")
        script = self._script(Path(backend), packaged_first=packaged_first)
        listing = "list_models" in body
        failed = (
            "Update Eche to load model lists" if listing else "Eche settings could not be saved. Details in logs."
        )
        data = user_data_root(self.home)
        pointer = pointer_file(self.home)
        env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper() and "KEY" not in k.upper()
               and "SECRET" not in k.upper()}
        env["ECHE_USER_ROOT"] = str(data)
        env["ECHE_POINTER_FILE"] = str(pointer)
        from waerhouse.eche.process import _managed_gguf_dir

        extra = _managed_gguf_dir(data)
        if extra is not None:
            env["ECHE_EXTRA_MODEL_DIRS"] = str(extra)
        cwd = str(backend if Path(backend).is_dir() else script.parent)
        existing = env.get("PYTHONPATH") or ""
        env["PYTHONPATH"] = cwd + ((os.pathsep + existing) if existing else "")
        proc = self._popen(
            [str(python), "-u", str(script)],
            input=json.dumps(body).encode("utf-8"),
            cwd=cwd,
            env=env,
            capture_output=True,
            timeout=60,
            **hidden_kwargs(),
        )
        if getattr(proc, "returncode", 1) != 0:
            err = redact((getattr(proc, "stderr", b"") or b"").decode("utf-8", "replace"))
            self._log(err)
            if "can't be blank" in err:
                raise ValueError("Admin IDs can't be blank.")
            if "needs a set object" in err:
                raise RuntimeError("Update Eche to load model lists" if listing else "Update Eche to load saved values")
            raise RuntimeError(failed)
        try:
            out = json.loads((proc.stdout or b"{}").decode("utf-8"))
        except ValueError as exc:
            raise RuntimeError(failed) from exc
        if not out.get("ok"):
            raise RuntimeError(failed)
        return {
            "ok": True,
            "keys": list(out.get("keys") or []),
            "values": dict(out.get("values") or {}),
            "secrets_set": dict(out.get("secrets_set") or {}),
            "models": list(out.get("models") or []),
            "error": str(out.get("error") or "").strip(),
        }

    def _log(self, text: str) -> None:
        try:
            path = self.home / "logs" / "eche.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(redact(text) + "\n")
        except OSError:
            pass
