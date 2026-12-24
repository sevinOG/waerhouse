"""Copy an Ollama GGUF into the models folder, and (only after that, and only if asked) remove it from Ollama.

Nothing here writes under ~/.ollama. `ollama rm` is never run unless the owner confirms.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

_CHUNK = 1024 * 1024


class TransferError(Exception):
    """A plain reason the copy or the removal did not finish."""


def _hex(value) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("sha256:"):
        text = text.split(":", 1)[1]
    if len(text) == 64 and all(ch in "0123456789abcdef" for ch in text):
        return text
    return ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def dest_name(alias: str) -> str:
    """A stable .gguf name in the models folder: the discovered alias, cleaned."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(alias or "").strip()).strip("-._")
    return (text or "model") + ".gguf"



def normalize_ollama_tag(name: str) -> str:
    """Lowercase, with a missing tag treated as :latest, the way Ollama does."""
    text = str(name or "").strip()
    if not text:
        return ""
    return text.lower() if ":" in text else text.lower() + ":latest"


def alias_for_ollama_name(name: str) -> str:
    """The alias a copied Ollama GGUF gets: ollama-<name>-<tag>, namespace dropped."""
    text = str(name or "").strip()
    if not text:
        return ""
    if ":" in text:
        model, tag = text.rsplit(":", 1)
    else:
        model, tag = text, "latest"
    base = model.split("/")[-1]
    def clean(part: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "-", part.strip()).strip("-._") or "model"

    return f"ollama-{clean(base)}-{clean(tag)}"


def _mapping_path() -> Path:
    from waerhouse.paths import data_dir

    return data_dir() / "ollama-copies.json"


def _tag_keys(name: str) -> list[str]:
    text = str(name or "").strip()
    if not text:
        return []
    keys = [text, text.lower(), normalize_ollama_tag(text)]
    folded = normalize_ollama_tag(text)
    if folded.endswith(":latest"):
        keys.append(folded[: -len(":latest")])
    found: list[str] = []
    seen: set[str] = set()
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            found.append(key)
    return found


def record_copy_mapping(ollama_name: str, alias: str, path: str, sha256: str = "") -> None:
    """Remember that this Ollama tag points at the copied GGUF alias."""
    name = str(ollama_name or "").strip()
    alias = str(alias or "").strip()
    dest = str(path or "").strip()
    if not name or not alias or not dest:
        return
    row = {"alias": alias, "path": dest, "sha256": str(sha256 or "")[:16], "ollama_name": name}
    file = _mapping_path()
    data: dict = {}
    try:
        if file.is_file():
            loaded = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
    except (OSError, ValueError):
        data = {}
    for key in _tag_keys(name):
        data[key] = row
    tmp = file.with_name(file.name + ".part")
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(file)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def lookup_copy_mapping(model: str) -> dict | None:
    """The recorded copy for an Ollama tag (including :latest folding), or None."""
    keys = _tag_keys(model)
    if not keys:
        return None
    file = _mapping_path()
    try:
        if not file.is_file():
            return None
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    for key in keys:
        row = data.get(key)
        if isinstance(row, dict) and (row.get("alias") or row.get("path")):
            return row
    return None


def _log(event: str, *, required: bool = True, **fields) -> None:
    from waerhouse.runtime.eventlog import LogError, record

    try:
        record(event, required=required, **fields)
    except LogError:
        if required:
            raise


def _dest_dir(dest_dir=None) -> Path:
    if dest_dir is not None:
        folder = Path(dest_dir)
    else:
        from waerhouse.localgen.models import models_dir

        folder = models_dir() / "gguf"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def find_verified_copy(entry, dest_dir=None) -> Path | None:
    """The copied file in the models folder, only when its sha256 matches the Ollama blob digest."""
    digest = _hex(getattr(entry, "sha256", None) if not isinstance(entry, dict) else entry.get("sha256"))
    alias = str(getattr(entry, "alias", "") if not isinstance(entry, dict) else entry.get("alias") or "")
    size = int(getattr(entry, "size", 0) if not isinstance(entry, dict) else entry.get("size") or 0)
    if not digest or not alias:
        return None
    try:
        folder = _dest_dir(dest_dir)
    except OSError:
        return None
    path = folder / dest_name(alias)
    try:
        if not path.is_file():
            return None
        if size > 0 and path.stat().st_size != size:
            return None
        if _sha256(path) != digest:
            return None
    except OSError:
        return None
    return path


def _quarantine(part: Path) -> None:
    if not part.name.endswith(".part"):
        return
    bad = part.with_name(part.name + ".bad")
    try:
        part.replace(bad)
    except OSError:
        try:
            part.unlink()
        except OSError:
            pass


def copy_ollama_blob(entry, dest_dir=None, progress=None):
    """Copy one Ollama model blob into models_dir()/gguf as a .gguf. The source is not moved or deleted.

    A file that is already there is never overwritten. A failed checksum leaves a .part.bad, not the
    final name. Returns the finished path (including when a verified copy is already there).
    """
    if isinstance(entry, dict):
        src = Path(str(entry.get("path") or ""))
        alias = str(entry.get("alias") or "")
        size = int(entry.get("size") or 0)
        digest = _hex(entry.get("sha256"))
        source_kind = str(entry.get("source") or "")
        ollama_name = str(entry.get("ollama_name") or "")
    else:
        src = Path(str(getattr(entry, "path", "") or ""))
        alias = str(getattr(entry, "alias", "") or "")
        size = int(getattr(entry, "size", 0) or 0)
        digest = _hex(getattr(entry, "sha256", ""))
        source_kind = str(getattr(entry, "source", "") or "")
        ollama_name = str(getattr(entry, "ollama_name", "") or "")
    if source_kind and source_kind != "ollama":
        raise TransferError("Only an Ollama model can be copied this way.")
    if not alias or not src.is_file():
        raise TransferError("That Ollama model could not be found.")
    if not digest:
        raise TransferError("The copy needs a checksum from the Ollama manifest.")
    try:
        _log("ollama_copy", required=True, outcome="start", alias=alias, dest=dest_name(alias))
    except Exception as exc:
        from waerhouse.runtime.eventlog import LogError

        if isinstance(exc, LogError):
            raise TransferError("The copy could not be logged. Check that the logs folder is writable.") from exc
        raise

    def fail(message: str, cause: BaseException | None = None) -> TransferError:
        try:
            _log("ollama_copy", required=True, outcome="error", alias=alias, error=message[:200])
        except Exception:
            pass
        err = TransferError(message)
        if cause is not None:
            err.__cause__ = cause
        return err

    folder = _dest_dir(dest_dir)
    filename = dest_name(alias)
    if ".." in filename or "/" in filename or "\\" in filename:
        raise fail("That model name is not safe to copy.")
    final = folder / filename
    part = folder / f"{filename}.part"
    found = find_verified_copy(entry, folder)
    if found is not None:
        return _copied(found, alias, ollama_name, digest, already=True)
    if final.is_file():
        raise fail("A different file with that name is already in the models folder.")
    try:
        source_size = src.stat().st_size
    except OSError as exc:
        raise fail("That Ollama model could not be read.", exc)
    need = int(size or source_size)
    from waerhouse.localgen.models import free_disk_gb

    free = int(float(free_disk_gb(folder) or 0) * (1024 ** 3))
    if free < need + (1024 ** 3):
        raise fail("Not enough free disk. Free some space and try again.")
    # A leftover .part is ours and is replaced; a finished model is never touched.
    try:
        if part.is_file():
            part.unlink()
    except OSError:
        pass
    done = 0
    total = source_size or need or 1
    try:
        with src.open("rb") as inp, part.open("wb") as out:
            while True:
                chunk = inp.read(_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress is not None:
                    try:
                        progress(done, total)
                    except Exception:
                        pass
        if not part.is_file() or _sha256(part) != digest:
            _quarantine(part)
            raise TransferError("The file's checksum did not match. Try again.")
        if final.is_file():
            _quarantine(part)
            raise TransferError("A different file with that name is already in the models folder.")
        part.replace(final)
        return _copied(final, alias, ollama_name, digest, already=False)
    except TransferError as exc:
        try:
            _log("ollama_copy", required=True, outcome="error", alias=alias, error=str(exc)[:200])
        except Exception:
            pass
        raise
    except OSError as exc:
        _quarantine(part)
        try:
            _log("ollama_copy", required=True, outcome="error", alias=alias, error="oserror")
        except Exception:
            pass
        raise TransferError("The copy failed. Try again.") from exc


def _copied(path: Path, alias: str, ollama_name: str, digest: str, *, already: bool) -> Path:
    name = str(ollama_name or "").strip() or str(alias or "").strip()
    try:
        record_copy_mapping(name, alias, str(path), digest)
    except OSError as exc:
        raise TransferError("The copy mapping could not be written.") from exc
    try:
        _log(
            "ollama_copy",
            required=not already,
            outcome="ok",
            alias=alias,
            dest=path.name,
            already=already,
        )
    except Exception as exc:
        from waerhouse.runtime.eventlog import LogError

        if isinstance(exc, LogError) and not already:
            raise TransferError("The copy could not be logged. Check that the logs folder is writable.") from exc
    return path


def ollama_rm(name: str, *, run=None) -> None:
    """Run `ollama rm <name>`. Never uses a shell. The name is a single argument."""
    model = str(name or "").strip()
    if not model or model.startswith("-"):
        raise TransferError("That is not an Ollama model name.")
    try:
        _log("ollama_rm", required=True, outcome="start", model=model)
    except Exception as exc:
        from waerhouse.runtime.eventlog import LogError

        if isinstance(exc, LogError):
            raise TransferError("The removal could not be logged. Check that the logs folder is writable.") from exc
        raise
    argv = ["ollama", "rm", model]
    from waerhouse.winproc import hidden_kwargs

    runner = run or subprocess.run
    try:
        proc = runner(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
            check=False,
            **hidden_kwargs(),
        )
    except FileNotFoundError as exc:
        try:
            _log("ollama_rm", required=True, outcome="error", model=model, error="not-on-path")
        except Exception:
            pass
        raise TransferError("Ollama is not installed, or it is not on the PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        try:
            _log("ollama_rm", required=True, outcome="error", model=model, error="timeout")
        except Exception:
            pass
        raise TransferError("Removing the model from Ollama timed out.") from exc
    except TypeError:
        # a test double may not accept hidden kwargs
        proc = runner(argv, shell=False, capture_output=True, text=True, timeout=120, check=False)
    code = int(getattr(proc, "returncode", 1) or 0)
    if code != 0:
        err = str(getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()
        reason = err[:300] or "Ollama could not remove that model."
        try:
            _log("ollama_rm", required=True, outcome="error", model=model, error=reason[:200])
        except Exception:
            pass
        raise TransferError(reason)
    try:
        from waerhouse.runtime.gguf import invalidate_ollama_discovery

        invalidate_ollama_discovery()
    except Exception:
        pass
    _log("ollama_rm", required=False, outcome="ok", model=model)


def _same_ollama_model(stored: str, name: str) -> bool:
    left = str(stored or "").strip()
    right = str(name or "").strip()
    if not left or not right:
        return False
    if left.lower() == right.lower():
        return True
    # Ollama treats a missing tag as :latest
    def fold(text: str) -> str:
        return text.lower() if ":" in text else text.lower() + ":latest"

    return fold(left) == fold(right)


def agent_uses_ollama_model(agent: dict, ollama_name: str, providers: dict) -> bool:
    """True when this agent is on the Ollama provider with this model name."""
    row = agent or {}
    provider = providers.get(str(row.get("provider_id") or "")) or {}
    if str(provider.get("kind") or "") != "ollama":
        return False
    return _same_ollama_model(str(row.get("model") or ""), ollama_name)


def repoint_agents(client, ollama_name: str, alias: str) -> list[str]:
    """Point every Ollama agent that used this model at the copied GGUF on the local runtime.

    The full agent row is sent so a PATCH does not clear the other fields. Returns the agent ids changed.
    """
    alias = str(alias or "").strip()
    name = str(ollama_name or "").strip()
    if not alias or not name:
        raise TransferError("The copy is missing a model name.")
    try:
        _log("ollama_repoint", required=True, outcome="start", model=name, alias=alias)
    except Exception as exc:
        from waerhouse.runtime.eventlog import LogError

        if isinstance(exc, LogError):
            raise TransferError("The agent update could not be logged. Check that the logs folder is writable.") from exc
        raise
    providers = {}
    try:
        for row in client.list_providers() or []:
            providers[str(row.get("id") or "")] = row
    except Exception as exc:
        raise TransferError("The provider list could not be read.") from exc
    runtime = next((row for row in providers.values() if str(row.get("kind") or "") == "llamacpp"), None)
    if not runtime or not runtime.get("id"):
        raise TransferError("The local runtime is not available.")
    runtime_id = str(runtime["id"])
    try:
        agents = list(client.list_agents() or [])
    except Exception as exc:
        raise TransferError("The agent list could not be read.") from exc
    changed: list[str] = []
    for agent in agents:
        if not isinstance(agent, dict) or not agent_uses_ollama_model(agent, name, providers):
            continue
        payload = dict(agent)
        payload["provider_id"] = runtime_id
        payload["model"] = alias
        payload["previous_provider"] = str(agent.get("provider_id") or "")
        payload["previous_model"] = str(agent.get("model") or "")
        try:
            client.update_agent(str(agent.get("id") or ""), **payload)
        except Exception as exc:
            try:
                _log("ollama_repoint", required=True, outcome="error", model=name, alias=alias, error="update")
            except Exception:
                pass
            raise TransferError("An agent could not be pointed at the copied model.") from exc
        if agent.get("id"):
            changed.append(str(agent["id"]))
    _log("ollama_repoint", required=False, outcome="ok", model=name, alias=alias, count=len(changed))
    return changed


def confirm_remove_text(ollama_name: str, alias: str) -> str:
    name = str(ollama_name or "").strip() or "this model"
    copied = str(alias or "").strip() or "the copied GGUF"
    return (
        f"Remove {name} from Ollama?\n\n"
        f"This runs `ollama rm {name}` and deletes Ollama's copy of the model. "
        f"Agents that use it will be pointed at {copied} on the local runtime. "
        f"The file in the Waerhouse models folder is kept. This is not undone automatically."
    )


def looks_like_ollama_tag(model: str) -> bool:
    """True when a saved model name still looks like an Ollama tag, not a GGUF alias."""
    text = str(model or "").strip()
    return bool(text) and (":" in text or "/" in text)


def migrate_llamacpp_agent_models(store, rows: list[dict] | None = None) -> list[str]:
    """Rewrite llamacpp agents whose model is an Ollama tag that maps to a copied alias.

    Mutates `rows` in place. previous_model is set only when it was empty, so a earlier
    Move to runtime is kept. Other fields are left alone. Returns the agent ids changed.
    """
    from waerhouse.providers.llamacpp_server import resolve_model

    try:
        providers = {str(row.get("id") or ""): row for row in (store.list_providers() or []) if isinstance(row, dict)}
    except Exception:
        return []
    if rows is None:
        try:
            data = store._read_json("agents.json", {"agents": []})
            agents = [dict(row) for row in data.get("agents") or []]
        except Exception:
            return []
    else:
        agents = rows
    changed: list[str] = []
    for agent in agents:
        if not isinstance(agent, dict):
            continue
        provider = providers.get(str(agent.get("provider_id") or "")) or {}
        if str(provider.get("kind") or "") != "llamacpp":
            continue
        model = str(agent.get("model") or "").strip()
        if not looks_like_ollama_tag(model):
            continue
        try:
            launch = resolve_model(model, str(provider.get("models_dir") or "") or None)
        except Exception:
            continue
        if launch is None or not launch.alias or launch.alias.lower() == model.lower():
            continue
        if not str(agent.get("previous_model") or "").strip():
            agent["previous_model"] = model
        agent["model"] = launch.alias
        if agent.get("id"):
            changed.append(str(agent["id"]))
    if changed:
        try:
            _log("ollama_repoint", required=False, outcome="migrate", count=len(changed))
        except Exception:
            pass
    return changed

