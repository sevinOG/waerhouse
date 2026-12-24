"""A/B eval of two folder GGUFs through RuntimeClient. One model call at a time.

This module does not import the gateway and does not start llama-server itself.
"""

from __future__ import annotations

import json
from pathlib import Path

from waerhouse.lab.jobs import LabError, is_cancelled, new_job, rough_estimates, start_job, update_job
from waerhouse.lab.train import folder_model
from waerhouse.paths import data_dir


def load_prompts(path) -> list[dict]:
    """JSONL `{"prompt","reference"}` or a UTF-8 file with one prompt per line."""
    file = Path(path)
    if not file.is_file():
        raise LabError("Pick a prompt file.")
    try:
        raw = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise LabError("The prompt file could not be read.") from exc
    lines = [line for line in raw.splitlines() if line.strip()]
    if not lines:
        raise LabError("The prompt file is empty.")
    json_rows = []
    json_ok = True
    for line in lines:
        try:
            obj = json.loads(line)
        except ValueError:
            json_ok = False
            break
        if not isinstance(obj, dict) or "prompt" not in obj:
            json_ok = False
            break
        json_rows.append(obj)
    if json_ok:
        prompts = []
        for obj in json_rows:
            text = str(obj.get("prompt") or "").strip()
            if not text:
                raise LabError("Each line needs a prompt.")
            prompts.append({"prompt": text, "reference": str(obj.get("reference") or "")})
        return prompts
    if any(line.strip().startswith("{") for line in lines):
        raise LabError("Use one JSON object per line, or one plain prompt per line.")
    return [{"prompt": line.strip(), "reference": ""} for line in lines]


def resolve_alias(name: str) -> str:
    """The folder alias for a picker name or a copied Ollama tag. Errors before any model call."""
    _path, alias = folder_model(name)
    if not alias:
        raise LabError(f"{name} is not a GGUF in the models folder.")
    return alias


def score(rows: list[dict]) -> dict:
    """Win rates include ties as not-wins. Exact match is filled only when a reference is present."""
    voted = [row for row in rows or [] if row.get("vote") in {"a", "b", "tie"}]
    n = len(voted)
    wins_a = sum(1 for row in voted if row.get("vote") == "a")
    wins_b = sum(1 for row in voted if row.get("vote") == "b")
    ties = sum(1 for row in voted if row.get("vote") == "tie")
    refs = [row for row in voted if str(row.get("reference") or "").strip()]
    exact_a = exact_b = None
    if refs:
        exact_a = sum(1 for row in refs if str(row.get("reply_a") or "") == str(row.get("reference") or ""))
        exact_b = sum(1 for row in refs if str(row.get("reply_b") or "") == str(row.get("reference") or ""))
    return {
        "n": n,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "win_rate_a": (wins_a / n) if n else 0.0,
        "win_rate_b": (wins_b / n) if n else 0.0,
        "exact_a": exact_a,
        "exact_b": exact_b,
    }


def _eval_id(eval_id: str) -> str:
    """The same id rule as job ids (an eval is saved under its job id): 6 or more hex characters."""
    text = str(eval_id or "").strip()
    if len(text) < 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise LabError("That eval was not found.")
    return text


def eval_path(eval_id: str) -> Path:
    return data_dir() / "lab" / "evals" / f"{_eval_id(eval_id)}.json"


def save_eval(record: dict) -> Path:
    path = eval_path(str(record.get("id") or ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(record)
    record["scores"] = score(record.get("rows") or [])
    blob = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(".json.part")
    tmp.write_text(blob, encoding="utf-8")
    tmp.replace(path)
    return path


def load_eval(eval_id: str) -> dict:
    path = eval_path(eval_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LabError("That eval was not found.") from exc
    if not isinstance(data, dict):
        raise LabError("That eval was not found.")
    return data


def list_evals() -> list[dict]:
    """Saved evals, newest first. Ids and model names only. No prompt or reply text."""
    folder = data_dir() / "lab" / "evals"
    rows = []
    try:
        files = sorted(folder.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    except OSError:
        return []
    for path in files:
        if path.name.endswith(".part"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        try:
            _eval_id(str(data.get("id") or ""))
        except LabError:
            continue
        rows.append({
            "id": str(data.get("id") or ""),
            "alias_a": str(data.get("alias_a") or ""),
            "alias_b": str(data.get("alias_b") or ""),
            "count": len(data.get("rows") or []),
        })
    return rows


def local_model_names() -> list[str]:
    """Folder GGUF aliases, the same names the Models tab and resolve_alias use."""
    names: list[str] = []
    try:
        from waerhouse.store import Store
        from waerhouse.ui.runtime_page import folder_aliases, list_entries

        names = folder_aliases(list_entries(Store().settings()))
    except Exception:
        names = []
    if names:
        return names
    from waerhouse.localgen.models import models_dir

    folder = models_dir() / "gguf"
    found: list[str] = []
    try:
        paths = sorted(folder.glob("*.gguf")) if folder.is_dir() else []
    except OSError:
        return []
    for path in paths:
        if not path.is_file() or path.name.lower().startswith("mmproj"):
            continue
        if path.stem and path.stem not in found:
            found.append(path.stem)
    return found


def apply_vote(eval_id: str, index: int, vote: str) -> dict:
    choice = str(vote or "").strip().lower()
    if choice == "skip":
        data = load_eval(eval_id)
        rows = list(data.get("rows") or [])
        try:
            slot = int(index)
        except (TypeError, ValueError) as exc:
            raise LabError("That prompt is not in this eval.") from exc
        if slot < 0 or slot >= len(rows):
            raise LabError("That prompt is not in this eval.")
        rows[slot]["vote"] = ""
        data["rows"] = rows
        save_eval(data)
        return data
    if choice not in {"a", "b", "tie"}:
        raise LabError("Vote A, B, or tie.")
    data = load_eval(eval_id)
    rows = list(data.get("rows") or [])
    try:
        slot = int(index)
    except (TypeError, ValueError) as exc:
        raise LabError("That prompt is not in this eval.") from exc
    if slot < 0 or slot >= len(rows):
        raise LabError("That prompt is not in this eval.")
    rows[slot]["vote"] = choice
    data["rows"] = rows
    save_eval(data)
    return data


def _reply_text(payload) -> str:
    if isinstance(payload, str):
        return payload
    data = payload
    if hasattr(payload, "json"):
        try:
            data = payload.json()
        except Exception:
            data = {}
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        if isinstance(message, dict):
            return str(message.get("content") or "")
    return str(data.get("content") or "")


def _ask(client, alias: str, prompt: str, temperature: float) -> str:
    client.ensure(alias)
    http = client.http()
    body = {
        "model": alias,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    response = http.post(client.endpoint(), json=body, timeout=120)
    return _reply_text(response)


def run_pairs(alias_a: str, alias_b: str, prompts: list[dict], client, *, eval_id: str, job_id: str = "",
              temperature: float = 0.0) -> dict:
    """Call A then B for each prompt. Cancel keeps the prompts already answered."""
    record = {
        "id": eval_id,
        "alias_a": alias_a,
        "alias_b": alias_b,
        "temperature": temperature,
        "rows": [],
    }
    total = max(1, len(prompts))
    for index, item in enumerate(prompts):
        if job_id and is_cancelled(job_id):
            break
        reply_a = _ask(client, alias_a, item["prompt"], temperature)
        if job_id and is_cancelled(job_id):
            break
        reply_b = _ask(client, alias_b, item["prompt"], temperature)
        record["rows"].append({
            "prompt": item["prompt"],
            "reference": item.get("reference") or "",
            "reply_a": reply_a,
            "reply_b": reply_b,
            "vote": "",
        })
        save_eval(record)
        if job_id:
            try:
                update_job(job_id, progress=len(record["rows"]) / total)
            except LabError:
                pass
    save_eval(record)
    return record


def start_eval(name_a: str, name_b: str, prompt_file: str, *, client=None, temperature: float = 0.0) -> dict:
    """Resolve both aliases before any RuntimeClient call, then run them one prompt at a time."""
    prompts = load_prompts(prompt_file)
    alias_a = resolve_alias(name_a)
    alias_b = resolve_alias(name_b)
    if client is None:
        from waerhouse.runtime.api import RuntimeClient

        client = RuntimeClient()
    estimates = rough_estimates("eval")
    job = new_job(
        "eval",
        names=[alias_a, alias_b],
        estimates=estimates,
        backend="runtime",
        gpu=True,
        params={"temperature": float(temperature), "count": len(prompts)},
    )

    def fn(live):
        if is_cancelled(live["id"]):
            return
        run_pairs(alias_a, alias_b, prompts, client, eval_id=live["id"], job_id=live["id"], temperature=temperature)

    return start_job(job, fn, scheduler_key="")
