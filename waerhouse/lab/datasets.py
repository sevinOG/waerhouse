"""Training data from evaluation chats.

Each graded Worker reply is one exchange in OpenAI / Gemma chat-messages format (system / user / assistant /
tool rows; an assistant tool-call row carries ``tool_calls``). Where it goes:

* chosen (Delegator pass, or thumbs up) -> ``hero_sft.jsonl``, or about 1 in 10 -> ``hero_holdout.jsonl``
  (the holdout rows also carry ``prompt`` / ``reference`` so Lab Evaluate reads them as a prompt file);
* rejected (Delegator fail, or thumbs down) -> ``hero_rejected.jsonl``.

Every row keeps ``id`` (the Worker message id) and ``pair_key`` (the chat and the instruction it answered) so a
chosen and a rejected reply to the same instruction can be paired later for preference data. A thumb overrides
the Delegator: recording an exchange again moves it out of the file it was in.

Fail closed: an exchange with a picture, clip or audio, a media tool call, or text that hits the minors list is not
written. Known keys, Bearer values, private keys and API-key-looking strings are masked before anything is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

from waerhouse.paths import data_dir

SFT_FILE = "hero_sft.jsonl"
REJECTED_FILE = "hero_rejected.jsonl"
HOLDOUT_FILE = "hero_holdout.jsonl"
INDEX_FILE = "hero_index.json"
HOLDOUT_EVERY = 10  # about 10% of chosen exchanges
MEDIA_TOOLS = {"make_media", "add_audio", "make_music", "add_voice", "lip_sync", "watch_video", "edit_media"}
_LOCK = threading.RLock()

_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)", re.S),
    re.compile(r"\b(?:xai|sk|sk-proj|sk-ant|gsk|hf|pk|rk)[-_][A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"\bxox[abpr]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|secret|password|passwd|auth[_-]?token)(\s*[\"']?\s*[:=]\s*[\"']?)"
               r"(?!\[redacted\])[^\s\"',}]{6,}"),
]
_DATA_URL = re.compile(r"data:(?:image|video|audio)/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]+")


def dataset_files(dataset: str = "") -> tuple[str, str, str]:
    """(sft, rejected, holdout) file names for a dataset. The default dataset keeps the hero_* names."""
    from waerhouse.delegation import clean_dataset

    name = clean_dataset(dataset)
    return f"{name}_sft.jsonl", f"{name}_rejected.jsonl", f"{name}_holdout.jsonl"


def datasets_dir(home: str | Path | None = None) -> Path:
    root = Path(home) if home else data_dir()
    path = root / "lab" / "datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def scrub(text: str) -> str:
    """Mask secrets. Uses the audit log's live-secret list too (keys loaded this session)."""
    out = str(text or "")
    try:
        from waerhouse.safety.audit import redact

        out = redact(out)
    except Exception:
        pass
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            out = pattern.sub(lambda m: m.group(1) + m.group(2) + "[redacted]", out)
        else:
            out = pattern.sub("[redacted]", out)
    return out


def _texts(messages: list[dict]):
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            yield content
        for call in message.get("tool_calls") or []:
            fn = (call or {}).get("function") or {}
            yield str(fn.get("name") or "")
            yield str(fn.get("arguments") or "")


def refuse_reason(messages: list[dict], *, has_media: bool = False) -> str:
    """'' when the exchange may be written, else why not. Errors refuse (fail closed)."""
    if has_media:
        return "media"
    try:
        for message in messages:
            if not isinstance(message.get("content", ""), str):
                return "media"  # a multimodal content list (an image part)
            for call in message.get("tool_calls") or []:
                if str(((call or {}).get("function") or {}).get("name") or "") in MEDIA_TOOLS:
                    return "media"
        joined = "\n".join(_texts(messages))
        if _DATA_URL.search(joined):
            return "media"
        from waerhouse.safety.blocklist import is_blocked

        if is_blocked(*list(_texts(messages))):
            return "blocked"
    except Exception:
        return "check failed"
    return ""


def clean_messages(messages: list[dict]) -> list[dict]:
    """Chat-messages rows with only the keys a trainer reads, secrets masked."""
    out = []
    for message in messages or []:
        role = str(message.get("role") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        row = {"role": role, "content": scrub(message.get("content") or "")}
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message.get("tool_calls") or []:
                fn = (call or {}).get("function") or {}
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args or {})
                calls.append({
                    "id": str((call or {}).get("id") or ""),
                    "type": "function",
                    "function": {"name": str(fn.get("name") or ""), "arguments": scrub(args)},
                })
            row["tool_calls"] = calls
        if role == "tool":
            row["tool_call_id"] = str(message.get("tool_call_id") or "")
            if message.get("name"):
                row["name"] = str(message["name"])
        out.append(row)
    return out


def in_holdout(exchange_id: str) -> bool:
    digest = hashlib.sha256(str(exchange_id or "").encode("utf-8")).digest()
    return digest[0] % HOLDOUT_EVERY == 0


def pair_key(room_id: str, instruction_id: str) -> str:
    return hashlib.sha256(f"{room_id}\n{instruction_id}".encode("utf-8")).hexdigest()[:16]


def _read_index(folder: Path) -> dict:
    try:
        data = json.loads((folder / INDEX_FILE).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _drop_line(path: Path, exchange_id: str) -> None:
    if not path.is_file():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            if str(json.loads(line).get("id") or "") == exchange_id:
                continue
        except ValueError:
            pass
        keep.append(line)
    _atomic(path, "".join(item + "\n" for item in keep))


def _append(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def record_exchange(exchange: dict, outcome: str, *, reason: str = "", source: str = "evaluator",
                    home: str | Path | None = None, dataset: str = "") -> dict:
    """Write (or move) one exchange. outcome is 'chosen' or 'rejected'. Returns {"written", "file", "why"}.

    dataset picks the file set (hero by default; "mine" writes mine_sft.jsonl, mine_rejected.jsonl and
    mine_holdout.jsonl). The masking and the media and minors refusal below apply to every dataset.
    """
    if outcome not in ("chosen", "rejected"):
        raise ValueError("outcome must be chosen or rejected")
    exchange_id = str(exchange.get("id") or "")
    if not exchange_id:
        return {"written": False, "file": "", "why": "no id"}
    messages = list(exchange.get("messages") or [])
    why = refuse_reason(messages, has_media=bool(exchange.get("has_media")))
    if why:
        return {"written": False, "file": "", "why": why}
    rows = clean_messages(messages)
    if not any(r["role"] == "user" for r in rows) or not any(r["role"] == "assistant" and r["content"].strip()
                                                               for r in rows):
        return {"written": False, "file": "", "why": "incomplete"}
    folder = datasets_dir(home)
    with _LOCK:
        index = _read_index(folder)
        sft_name, rejected_name, holdout_name = dataset_files(dataset)
        # a thumb or a re-grade moves the exchange: drop it from every file it may be in, in any dataset
        for entry in [str((index.get(exchange_id) or {}).get("file") or ""), sft_name, rejected_name, holdout_name]:
            if entry and (folder / entry).is_file():
                _drop_line(folder / entry, exchange_id)
        key = str(exchange.get("pair_key") or "")
        base = {"id": exchange_id, "pair_key": key, "messages": rows}
        if outcome == "rejected":
            name = rejected_name
            row = dict(base, reason=scrub(reason)[:500], source=source)
        elif in_holdout(exchange_id):
            name = holdout_name
            prompt = next((r["content"] for r in reversed(rows) if r["role"] == "user"), "")
            reference = next((r["content"] for r in reversed(rows) if r["role"] == "assistant" and r["content"]), "")
            row = dict(base, prompt=prompt, reference=reference)
        else:
            name = sft_name
            row = base
        _append(folder / name, row)
        index[exchange_id] = {"file": name, "source": source, "pair_key": key,
                              "room_id": str(exchange.get("room_id") or "")}
        _atomic(folder / INDEX_FILE, json.dumps(index, indent=1))
    return {"written": True, "file": name, "why": ""}


def recorded(exchange_id: str, home: str | Path | None = None) -> dict:
    return dict(_read_index(datasets_dir(home)).get(str(exchange_id or "")) or {})


def list_datasets(home: str | Path | None = None) -> list[dict]:
    """JSONL files under lab/datasets for the Lab pickers: name, path, rows, kind (sft, rejected, holdout)."""
    folder = datasets_dir(home)
    out = []
    for path in sorted(folder.glob("*.jsonl")):
        try:
            rows = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        except OSError:
            rows = 0
        stem = path.stem.lower()
        kind = "holdout" if stem.endswith("holdout") else "rejected" if stem.endswith("rejected") else "sft"
        out.append({"name": path.name, "path": str(path), "rows": rows, "kind": kind})
    return out


def _kind_of(file_name: str) -> str:
    stem = Path(str(file_name or "")).stem.lower()
    return "holdout" if stem.endswith("holdout") else "rejected" if stem.endswith("rejected") else "sft"


def room_counts(home: str | Path | None = None) -> dict:
    """{room_id: {"sft": n, "holdout": n, "rejected": n}} for the graded exchanges each chat wrote.

    Read from the index only (ids and file names, never the messages)."""
    counts: dict = {}
    for entry in _read_index(datasets_dir(home)).values():
        if not isinstance(entry, dict):
            continue
        room_id = str(entry.get("room_id") or "")
        if not room_id:
            continue
        row = counts.setdefault(room_id, {"sft": 0, "holdout": 0, "rejected": 0})
        row[_kind_of(str(entry.get("file") or ""))] += 1
    return counts


def dataset_names(home: str | Path | None = None) -> list[str]:
    """Dataset names that have files (hero, or anything made in the Lab Training card)."""
    names = set()
    for path in datasets_dir(home).glob("*.jsonl"):
        stem = path.stem
        for suffix in ("_sft", "_rejected", "_holdout"):
            if stem.endswith(suffix):
                names.add(stem[: -len(suffix)])
    return sorted(names)
