"""Eche version switcher: list Eche versions and switch the managed backend to one of them.

The managed install lives in <home>/eche: backend-<short>/ and venv-<short>/ per commit, and
current.txt names the active <short> (12 hex chars). Switching prepares the target side by side
with install(..., activate=False), checks it, stops Eche only after that succeeded, flips
current.txt, and leaves Eche stopped (eche_autostart is off; the user presses Run). The old
backend and venv stay on disk, and previous.txt plus versions/history.json record the switch so
"previous version" is one tap. Any failure before the flip leaves the current version as it was.

Safety: a target must carry every child, image, and age safety layer listed in SAFETY_FILES, the
modules the Waerhouse launcher imports, and pass Eche's own official_pins_ok(). Anything else is
blocked. There is no override.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from waerhouse.eche import install as installer
from waerhouse.eche.paths import backend_dir, current_file, eche_root, previous_file, venv_dir

REPO = installer.REPO
_FULL = re.compile(r"^[0-9a-f]{40}$")
_SHORT = re.compile(r"^[0-9a-f]{7,40}$")
LIST_LIMIT = 40
_CACHE_TTL = 300.0

# Child, image, and age-vision safety layers present in the pinned Eche (4e1d580, Dec 4 2026).
SAFETY_FILES = (
    "core/guardrails.py",
    "core/minor_claims.py",
    "core/asset_safety.py",
    "core/asset_review.py",
    "core/asset_filter.py",
    "core/media_scan.py",
    "core/safety.py",
    "core/safety_models.py",
    "core/summary_safety.py",
    "core/content_filter.py",
    "core/blocklist.py",
    "core/runtime/checker.py",
)
# Modules the Waerhouse launcher and settings helper import from the backend.
LAUNCHER_FILES = (
    "core/bot.py",
    "core/gui_bridge.py",
    "core/home_id.py",
    "core/media_scan.py",
    "core/paths.py",
    "core/secrets.py",
    "requirements.txt",
    "VERSION",
)


class SwitchError(RuntimeError):
    def __init__(self, line: str, code: str = "switch_failed", status: int = 409):
        super().__init__(line)
        self.line = line
        self.code = code
        self.status = status


# --- small file helpers ------------------------------------------------------------------------------------


def versions_dir(home: Path) -> Path:
    return eche_root(home) / "versions"


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def current_short(home: Path) -> str:
    text = _read(current_file(home)).lower()
    return text if text and text.isalnum() else ""


def previous_short(home: Path) -> str:
    text = _read(previous_file(home)).lower()
    return text if text and text.isalnum() else ""


def installed_shorts(home: Path) -> list[str]:
    root = eche_root(home)
    out = []
    if not root.is_dir():
        return out
    for path in sorted(root.iterdir()):
        name = path.name
        if not name.startswith("backend-") or not path.is_dir():
            continue
        short = name[len("backend-"):].lower()
        if _SHORT.fullmatch(short) and _venv_python(home, short) is not None:
            out.append(short)
    return out


def _venv_python(home: Path, short: str) -> Path | None:
    for sub, name in (("Scripts", "python.exe"), ("bin", "python")):
        path = venv_dir(home, short) / sub / name
        if path.is_file():
            return path
    return None


def backend_version(home: Path, short: str) -> str:
    if not short:
        return ""
    return _read(backend_dir(home, short) / "VERSION")[:32]


def _load_json(path: Path, default):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return data if isinstance(data, type(default)) else default


def known_map(home: Path) -> dict:
    return _load_json(versions_dir(home) / "known.json", {})


def remember(home: Path, rows: list[dict]) -> None:
    known = known_map(home)
    for row in rows:
        sha = str(row.get("sha") or "").lower()
        if _FULL.fullmatch(sha):
            known[sha[:12]] = {k: row.get(k) for k in ("sha", "date", "subject", "tag") if row.get(k)}
    try:
        _write_atomic(versions_dir(home) / "known.json", json.dumps(known, indent=1, sort_keys=True))
    except OSError:
        pass


def history(home: Path) -> list[dict]:
    return _load_json(versions_dir(home) / "history.json", [])


def _add_history(home: Path, entry: dict) -> None:
    rows = history(home)
    rows.append(entry)
    try:
        _write_atomic(versions_dir(home) / "history.json", json.dumps(rows[-200:], indent=1))
    except OSError:
        pass


# --- GitHub ------------------------------------------------------------------------------------------------


def _get_json(url: str, fetch=None):
    if fetch is not None:
        raw = fetch(url)
    else:
        import urllib.request

        request = urllib.request.Request(
            url, headers={"User-Agent": "waerhouse-eche-versions", "Accept": "application/vnd.github+json"}
        )
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310 — public listing, no credentials
            raw = response.read()
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    return json.loads(raw) if isinstance(raw, str) else raw


def _commit_row(item: dict) -> dict | None:
    sha = str((item or {}).get("sha") or "").lower()
    if not _FULL.fullmatch(sha):
        return None
    commit = item.get("commit") or {}
    message = str(commit.get("message") or "").strip().splitlines()
    date = str(((commit.get("committer") or {}).get("date")) or ((commit.get("author") or {}).get("date")) or "")
    return {"sha": sha, "date": date, "subject": (message[0] if message else "")[:160]}


_cache: dict = {"at": 0.0, "data": None}
_tree_cache: dict = {}
REMOTE_CHECK_BUDGET = 12  # GitHub tree lookups per listing call (unauthenticated limit is 60/hour)
_cache_lock = threading.Lock()


def remote_versions(*, fetch=None, now: float | None = None, refresh: bool = False) -> dict:
    """{"main": [...], "tags": [...], "error": ""} from GitHub, cached for 5 minutes. Never raises."""
    stamp = time.monotonic() if now is None else float(now)
    with _cache_lock:
        if not refresh and _cache["data"] is not None and stamp - _cache["at"] < _CACHE_TTL:
            return _cache["data"]
    main: list[dict] = []
    tags: list[dict] = []
    error = ""
    try:
        rows = _get_json(f"https://api.github.com/repos/{REPO}/commits?sha=main&per_page={LIST_LIMIT}", fetch)
        for item in rows if isinstance(rows, list) else []:
            row = _commit_row(item)
            if row:
                main.append(row)
    except Exception:
        error = "Could not load the Eche version list from GitHub."
    try:
        rows = _get_json(f"https://api.github.com/repos/{REPO}/tags?per_page=30", fetch)
        for item in rows if isinstance(rows, list) else []:
            sha = str(((item or {}).get("commit") or {}).get("sha") or "").lower()
            name = str((item or {}).get("name") or "")[:40]
            if _FULL.fullmatch(sha) and name:
                tags.append({"sha": sha, "tag": name})
    except Exception:
        pass
    known_rows = {r["sha"]: r for r in main}
    for t in tags:
        row = known_rows.get(t["sha"])
        if row is None:
            try:
                row = _commit_row(_get_json(f"https://api.github.com/repos/{REPO}/commits/{t['sha']}", fetch))
            except Exception:
                row = None
        if row:
            t["date"] = row.get("date", "")
            t["subject"] = row.get("subject", "")
    data = {"main": main, "tags": tags, "error": error}
    if main:
        with _cache_lock:
            _cache["data"] = data
            _cache["at"] = stamp
    return data


def resolve_commit(home: Path, ref: str, *, fetch=None) -> dict:
    """Full commit info for a sha (7-40 hex). Uses the cached listing, then GitHub. Raises SwitchError."""
    ref = str(ref or "").strip().lower()
    if not _SHORT.fullmatch(ref):
        raise SwitchError("That is not an Eche commit.", "bad_request", 400)
    remote = remote_versions(fetch=fetch)
    pool = list(remote["main"]) + [dict(t) for t in remote["tags"]]
    for short, row in known_map(home).items():
        if isinstance(row, dict) and row.get("sha"):
            pool.append(dict(row))
    hits = {r["sha"]: r for r in pool if str(r.get("sha", "")).startswith(ref)}
    if len(hits) == 1:
        return dict(next(iter(hits.values())))
    if len(hits) > 1:
        raise SwitchError("That commit is ambiguous.", "bad_request", 400)
    try:
        row = _commit_row(_get_json(f"https://api.github.com/repos/{REPO}/commits/{ref}", fetch))
    except Exception:
        row = None
    if not row:
        raise SwitchError("That Eche version was not found on GitHub.", "not_found", 404)
    return row


# --- safety ------------------------------------------------------------------------------------------------


def tree_problem(root: Path, python: str | None = None, pins_ok=None) -> str:
    """'' when the backend at root may be run, else a plain reason."""
    root = Path(root)
    if not root.is_dir():
        return "not installed"
    missing = [rel for rel in SAFETY_FILES if not (root / rel).is_file()]
    if missing:
        return "missing safety layers: " + ", ".join(missing)
    lacking = [rel for rel in LAUNCHER_FILES if not (root / rel).is_file()]
    if lacking:
        return "not compatible with Waerhouse: missing " + ", ".join(lacking)
    if python:
        try:
            reason = (pins_ok or installer._default_pins)(str(python), root)
        except Exception:
            return "the official safety pin check could not run"
        if str(reason or "") != "":
            return "official safety pins failed"
    return ""


def remote_tree_problem(sha: str, *, fetch=None) -> str | None:
    """Pre-check from the GitHub tree. None when the tree could not be read."""
    try:
        data = _get_json(f"https://api.github.com/repos/{REPO}/git/trees/{sha}?recursive=1", fetch)
        paths = {str(t.get("path") or "") for t in (data.get("tree") or []) if isinstance(t, dict)}
    except Exception:
        return None
    if not paths:
        return None
    base = installer.SUBDIR + "/"
    missing = [rel for rel in SAFETY_FILES if base + rel not in paths]
    if missing:
        return "missing safety layers: " + ", ".join(missing)
    lacking = [rel for rel in LAUNCHER_FILES if base + rel not in paths]
    if lacking:
        return "not compatible with Waerhouse: missing " + ", ".join(lacking)
    return ""


# --- listing -----------------------------------------------------------------------------------------------


def _info(home: Path, short: str, known: dict) -> dict:
    row = known.get(short) if isinstance(known.get(short), dict) else {}
    return {
        "short": short,
        "commit": str(row.get("sha") or ""),
        "version": backend_version(home, short),
        "date": str(row.get("date") or ""),
        "subject": str(row.get("subject") or ""),
    }


def list_versions(host, *, fetch=None, refresh: bool = False) -> dict:
    home = Path(host.store.home)
    remote = remote_versions(fetch=fetch, refresh=refresh)
    remember(home, remote["main"] + remote["tags"])
    known = known_map(home)
    cur = current_short(home)
    prev = previous_short(home)
    installed = set(installed_shorts(home))
    tags_by_sha: dict[str, list[str]] = {}
    for t in remote["tags"]:
        tags_by_sha.setdefault(t["sha"], []).append(t["tag"])
    rows: list[dict] = []
    seen: set[str] = set()

    def add(sha: str, date: str, subject: str, source: str) -> None:
        short = sha[:12]
        if short in seen:
            return
        seen.add(short)
        rows.append({
            "commit": sha,
            "short": short,
            "date": date,
            "subject": subject,
            "tags": tags_by_sha.get(sha, []),
            "source": source,
            "current": short == cur,
            "installed": short in installed,
            "previous": short == prev and short != cur,
            "version": backend_version(home, short),
        })

    for r in remote["main"]:
        add(r["sha"], r.get("date", ""), r.get("subject", ""), "main")
    for t in remote["tags"]:
        k = known.get(t["sha"][:12]) or {}
        add(t["sha"], str(k.get("date") or ""), str(k.get("subject") or ""), "tag")
    local = [cur] + sorted(installed) + [h.get("to", "") for h in history(home)] + [h.get("from", "") for h in history(home)]
    for short in local:
        short = str(short or "")
        if not short or short in seen:
            continue
        k = known.get(short) or {}
        seen.add(short)
        rows.append({
            "commit": str(k.get("sha") or short),
            "short": short,
            "date": str(k.get("date") or ""),
            "subject": str(k.get("subject") or ""),
            "tags": [],
            "source": "installed",
            "current": short == cur,
            "installed": short in installed,
            "previous": short == prev and short != cur,
            "version": backend_version(home, short),
        })
    # Safety hints: rows on disk are checked from their files; remote rows use the GitHub file
    # list once per commit (cached). Every switch is checked again when it is prepared.
    remote_checks = 0
    for row in rows:
        row["blocked"] = ""
        if row["installed"] or row["current"]:
            problem = tree_problem(backend_dir(home, row["short"]))
            if problem and problem != "not installed":
                row["blocked"] = problem
        elif _FULL.fullmatch(str(row["commit"])):
            sha = row["commit"]
            if sha not in _tree_cache and remote_checks < REMOTE_CHECK_BUDGET:
                remote_checks += 1
                problem = remote_tree_problem(sha, fetch=fetch)
                if problem is not None:
                    _tree_cache[sha] = problem
            row["blocked"] = _tree_cache.get(sha, "")
    prev_ok = bool(prev and prev != cur and prev in installed)
    previous = _info(home, prev, known) if prev_ok else None
    if previous is not None:
        previous["blocked"] = tree_problem(backend_dir(home, prev))
        if previous["blocked"] == "not installed":
            previous["blocked"] = ""
    return {
        "current": dict(_info(home, cur, known), installed=cur in installed) if cur else None,
        "previous": previous,
        "versions": rows,
        "latest": remote["main"][0]["sha"] if remote["main"] else "",
        "error": remote["error"],
        "job": job_status(host),
        "running": bool(getattr(getattr(host, "eche", None), "running", False)),
    }


# --- switching ---------------------------------------------------------------------------------------------

_jobs_lock = threading.Lock()
_jobs: dict[int, dict] = {}


def job_status(host) -> dict:
    with _jobs_lock:
        job = _jobs.get(id(host))
        return dict(job) if job else {"phase": "idle", "line": "", "target": "", "error": "", "result": None}


def _set_job(host, **fields) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(id(host), {"phase": "idle", "line": "", "target": "", "error": "", "result": None})
        job.update(fields)


def _audit(event: str, **fields) -> None:
    try:
        from waerhouse.safety.audit import record

        try:
            record(event, required=True, **fields)
        except TypeError:
            record(event, **fields)
    except Exception:
        pass


def _flip(home: Path, target: str, cur: str) -> None:
    if cur and cur != target:
        _write_atomic(previous_file(home), cur)
    _write_atomic(current_file(home), target)


def perform_switch(host, ref: str, *, fetch=None, install_fn=None, pins_ok=None, tree_fetch=None,
                   progress=None) -> dict:
    """Prepare, check, stop, flip. Raises SwitchError; on any error before the flip nothing changes."""
    say = progress or (lambda _line: None)
    home = Path(host.store.home)
    say("Finding that Eche version.")
    cur = current_short(home)
    ref = str(ref or "").strip().lower()
    local = [s for s in installed_shorts(home) if _SHORT.fullmatch(ref) and s.startswith(ref)]
    if len(local) == 1 and not (known_map(home).get(local[0]) or {}).get("sha"):
        # Already on disk and GitHub never told us its full sha: switch to the local copy as it is.
        info = {"sha": local[0]}
    else:
        info = resolve_commit(home, ref, fetch=fetch)
    sha = info["sha"]
    target = sha[:12]
    if len(sha) == 40:
        remember(home, [info])
    if target == cur:
        raise SwitchError("That Eche version is already selected.", "already_current", 409)
    backend = backend_dir(home, target)
    python = _venv_python(home, target)
    if not (backend.is_dir() and python is not None):
        say("Checking safety layers.")
        problem = remote_tree_problem(sha, fetch=tree_fetch or fetch)
        if problem:
            raise SwitchError("Blocked: this Eche version is " + problem + ".", "blocked", 409)
        say("Downloading and preparing Eche " + target + ". This can take a few minutes.")
        pin = None
        try:
            baseline = installer.load_pin()
            if str(baseline.get("commit") or "").lower() == sha:
                pin = baseline
        except Exception:
            pin = None
        if pin is None:
            pin = {"repo": REPO, "commit": sha, "subdir": installer.SUBDIR,
                   "exclude": list(installer.EXCLUDE), "files_sha256": {}}
        before_cur, before_prev = _read(current_file(home)), _read(previous_file(home))
        try:
            (install_fn or installer.install)(home, pin=pin, activate=False, progress=say)
        except Exception as exc:
            line = getattr(exc, "line", "") or "Eche could not be prepared."
            raise SwitchError(f"Could not prepare Eche {target}: {line} Still on {cur or 'the current version'}.",
                              "prepare_failed", 409) from None
        finally:
            # Preparing must never move the pointers, whatever the installer did.
            if _read(current_file(home)) != before_cur:
                if before_cur:
                    _write_atomic(current_file(home), before_cur)
            if _read(previous_file(home)) != before_prev and before_prev:
                _write_atomic(previous_file(home), before_prev)
        backend = backend_dir(home, target)
        python = _venv_python(home, target)
    say("Checking the prepared version.")
    problem = tree_problem(backend, str(python) if python else None, pins_ok=pins_ok)
    if problem:
        raise SwitchError(f"Blocked: Eche {target} is {problem}. Still on {cur or 'the current version'}.",
                          "blocked", 409)
    was_running = bool(getattr(getattr(host, "eche", None), "running", False))
    if was_running:
        say("Stopping Eche.")
        try:
            host.stop_eche()
        except Exception:
            pass
        if bool(getattr(getattr(host, "eche", None), "running", False)):
            raise SwitchError("Eche could not be stopped, so the version was not changed.", "stop_failed", 409)
    if current_short(home) != cur:
        raise SwitchError("The Eche version changed while preparing. Nothing was switched.", "conflict", 409)
    _flip(home, target, cur)
    _add_history(home, {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "from": cur,
        "to": target,
        "was_running": was_running,
        "by": "phone",
    })
    _audit("eche_version_switch", old=cur, new=target, was_running=was_running, outcome="ok")
    known = known_map(home)
    return {
        "ok": True,
        "from": cur,
        "to": target,
        "was_running": was_running,
        "running": bool(getattr(getattr(host, "eche", None), "running", False)),
        "current": _info(home, target, known),
        "message": f"Switched Eche to {target}. Eche is stopped; press Run to start it."
        if was_running else f"Switched Eche to {target}.",
    }


def start_switch(host, ref: str, **kwargs) -> dict:
    """Run perform_switch on a worker thread. Raises SwitchError when a switch is already running."""
    ref = str(ref or "").strip().lower()
    if not _SHORT.fullmatch(ref):
        raise SwitchError("That is not an Eche commit.", "bad_request", 400)
    with _jobs_lock:
        job = _jobs.get(id(host))
        if job and job.get("phase") == "running":
            raise SwitchError("An Eche version switch is already running.", "busy", 409)
        _jobs[id(host)] = {"phase": "running", "line": "Starting.", "target": ref, "error": "", "result": None}

    def run() -> None:
        def progress(line: str) -> None:
            _set_job(host, line=str(line))

        try:
            result = perform_switch(host, ref, progress=progress, **kwargs)
        except SwitchError as exc:
            _audit("eche_version_switch", new=ref, outcome="failed", reason=exc.code)
            _set_job(host, phase="failed", error=exc.line, line=exc.line)
            return
        except Exception:
            _set_job(host, phase="failed", error="The Eche version switch failed. Details in logs.",
                     line="The Eche version switch failed.")
            return
        _set_job(host, phase="done", line=result["message"], result=result)

    threading.Thread(target=run, name="waerhouse-eche-switch", daemon=True).start()
    return job_status(host)


def previous_target(host) -> str:
    home = Path(host.store.home)
    prev = previous_short(home)
    if not prev or prev == current_short(home) or prev not in installed_shorts(home):
        raise SwitchError("There is no previous Eche version to go back to.", "no_previous", 409)
    return prev


def reset_for_tests() -> None:
    with _jobs_lock:
        _jobs.clear()
    with _cache_lock:
        _cache["data"] = None
        _cache["at"] = 0.0
        _tree_cache.clear()
