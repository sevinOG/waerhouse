"""Ask GitHub whether a newer Waerhouse is available.

Scheme (docs/UPDATE.md):
- Prefer a GitHub Release whose tag is an app version (v1.2.3 or 1.2.3).
  Ignore mobile-v* and desktop-v* tags: those are APK / launcher artifacts.
- If no such release exists, use the same kind of tag.
- If neither exists, compare the local commit to the remote main HEAD.

A failed, offline, rate-limited, or unauthenticated check returns no update
and never raises. Results are cached for CHECK_TTL seconds.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from waerhouse.update.channel import channel, needs_auth, repo_for
from waerhouse.update.redact import redact
from waerhouse.update.token import github_token
from waerhouse.winproc import hidden_kwargs

CHECK_TTL = 6 * 60 * 60
_SHA = re.compile(r"^[0-9a-f]{40}$")
_SEMVER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$", re.IGNORECASE)
_APP_TAG = re.compile(r"^v?\d+\.\d+\.\d+(?:[-+].*)?$", re.IGNORECASE)
_SKIP_TAG = re.compile(r"^(?:mobile|desktop)-v", re.IGNORECASE)

_lock = threading.Lock()
_mem: dict = {"at": 0.0, "data": None}


class CheckError(RuntimeError):
    """Internal: a lookup failed. Callers of check_for_update never see this."""


def compare_versions(local: str, remote: str) -> int:
    """-1 if local < remote, 0 if equal, 1 if local > remote.

    Semver tags compare as numbers. Two 40-char SHAs are equal only when they
    match. Mixed kinds: a SHA is treated as different from a version tag.
    """
    a = str(local or "").strip()
    b = str(remote or "").strip()
    if not a and not b:
        return 0
    if not a:
        return -1
    if not b:
        return 0
    sa, sb = _SEMVER.fullmatch(a), _SEMVER.fullmatch(b)
    if sa and sb:
        left = tuple(int(x) for x in sa.groups())
        right = tuple(int(x) for x in sb.groups())
        return (left > right) - (left < right)
    aa, bb = a.lower(), b.lower()
    if _SHA.fullmatch(aa) and _SHA.fullmatch(bb):
        return 0 if aa == bb else -1
    if aa == bb or (len(aa) >= 7 and len(bb) >= 7 and (aa.startswith(bb) or bb.startswith(aa))
                    and _looks_sha(aa) and _looks_sha(bb)):
        return 0
    return -1 if aa != bb else 0


def _looks_sha(text: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{7,40}", text or ""))


def is_app_tag(name: str) -> bool:
    tag = str(name or "").strip()
    if not tag or _SKIP_TAG.match(tag):
        return False
    return bool(_APP_TAG.fullmatch(tag))


def local_identity(root: Path | None = None) -> dict:
    """Local version string, commit SHA (when known), and a display label."""
    from waerhouse import __version__
    from waerhouse.desktop_boot import install_root

    root = Path(root) if root is not None else install_root()
    sha = _read_commit_file(root) or _git_head(root)
    version = str(__version__ or "").strip() or "0.0.0"
    label = version if not sha else f"{version} ({sha[:12]})"
    return {"version": version, "commit": sha, "label": label, "root": str(root)}


def _read_commit_file(root: Path) -> str:
    for name in ("COMMIT", "app_versions/COMMIT"):
        path = root / name
        try:
            text = path.read_text(encoding="utf-8").strip().split()[0].lower()
        except (OSError, IndexError):
            continue
        if _SHA.fullmatch(text):
            return text
    return ""


def _git_head(root: Path) -> str:
    if not (root / ".git").exists():
        return ""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, timeout=8, **hidden_kwargs(),
        )
    except Exception:
        return ""
    if proc.returncode != 0:
        return ""
    text = (proc.stdout or b"").decode("utf-8", "replace").strip().lower()
    return text if _SHA.fullmatch(text) else ""


def _headers(token: str) -> dict:
    headers = {
        "User-Agent": "waerhouse-update-check",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get_json(url: str, *, fetch=None, token: str = ""):
    if fetch is not None:
        raw = fetch(url)
    else:
        import urllib.error
        import urllib.request

        request = urllib.request.Request(url, headers=_headers(token))
        try:
            with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310 — GitHub API
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise CheckError(redact(f"HTTP {exc.code}", token)) from None
        except Exception as exc:
            raise CheckError(redact(str(exc), token)) from None
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _cache_path(home: Path) -> Path:
    return Path(home) / "app_update" / "check.json"


def _load_disk(home: Path) -> dict | None:
    try:
        data = json.loads(_cache_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _save_disk(home: Path, data: dict) -> None:
    path = _cache_path(home)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def _empty(reason: str = "") -> dict:
    ident = local_identity()
    return {
        "available": False,
        "show": False,
        "channel": channel(),
        "repo": repo_for(),
        "current": ident["label"],
        "current_version": ident["version"],
        "current_commit": ident["commit"],
        "latest": "",
        "latest_version": "",
        "latest_commit": "",
        "source": "",
        "checked_at": 0.0,
        "quiet": True,
        "reason": reason,
    }


def _pick_release(rows) -> dict | None:
    if not isinstance(rows, list):
        return None
    chosen = None
    for item in rows:
        if not isinstance(item, dict) or item.get("draft"):
            continue
        tag = str(item.get("tag_name") or "")
        if not is_app_tag(tag):
            continue
        sha = str(((item.get("target_commitish") or "") if len(str(item.get("target_commitish") or "")) == 40
                   else "") or "")
        chosen = {
            "tag": tag.lstrip("vV") if tag[:1] in "vV" and _SEMVER.fullmatch(tag) else tag,
            "raw_tag": tag,
            "commit": sha.lower() if _SHA.fullmatch(sha.lower()) else "",
            "prerelease": bool(item.get("prerelease")),
        }
        if not item.get("prerelease"):
            return chosen
    return chosen


def _pick_tag(rows) -> dict | None:
    if not isinstance(rows, list):
        return None
    best = None
    best_key = None
    for item in rows:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("name") or "")
        if not is_app_tag(tag):
            continue
        sha = str(((item.get("commit") or {}).get("sha") or "")).lower()
        key = _SEMVER.fullmatch(tag)
        order = tuple(int(x) for x in key.groups()) if key else (0, 0, 0)
        if best is None or order > best_key:
            best = {"tag": tag.lstrip("vV") if tag[:1] in "vV" else tag, "raw_tag": tag,
                    "commit": sha if _SHA.fullmatch(sha) else ""}
            best_key = order
    return best


def _remote_main(repo: str, *, fetch=None, token: str = "") -> str:
    return _remote_ref(repo, "main", fetch=fetch, token=token)


def _remote_ref(repo: str, ref: str, *, fetch=None, token: str = "") -> str:
    data = _get_json(f"https://api.github.com/repos/{repo}/commits/{ref}", fetch=fetch, token=token)
    sha = str((data or {}).get("sha") or "").strip().lower() if isinstance(data, dict) else ""
    if not _SHA.fullmatch(sha):
        raise CheckError("bad sha")
    return sha


def check_for_update(*, fetch=None, token: str | None = None, now: float | None = None,
                     home: Path | None = None, root: Path | None = None,
                     refresh: bool = False, ttl: float = CHECK_TTL) -> dict:
    """Cached update status. Never raises. Failures are quiet (available=False)."""
    stamp = time.time() if now is None else float(now)
    ident = local_identity(root)
    ch = channel()
    repo = repo_for(ch)
    # Public channel never sends a token. Dev channel uses an optional token.
    if needs_auth(ch):
        secret = github_token() if token is None else str(token or "")
    else:
        secret = ""
    if home is None:
        from waerhouse.paths import data_dir

        home = data_dir()
    home = Path(home)

    with _lock:
        cached = _mem["data"]
        cached_at = float(_mem["at"] or 0.0)
    if not refresh and cached and stamp - cached_at < ttl:
        return dict(cached)
    disk = None if refresh else _load_disk(home)
    if disk and stamp - float(disk.get("checked_at") or 0.0) < ttl and disk.get("channel") == ch:
        with _lock:
            _mem["data"] = disk
            _mem["at"] = float(disk.get("checked_at") or stamp)
        return dict(disk)

    result = _empty()
    result["checked_at"] = stamp
    result["current"] = ident["label"]
    result["current_version"] = ident["version"]
    result["current_commit"] = ident["commit"]
    result["channel"] = ch
    result["repo"] = repo

    if needs_auth(ch) and not secret and fetch is None:
        result["reason"] = "unauthenticated"
        _store(home, result, stamp)
        return dict(result)

    try:
        latest_version = ""
        latest_commit = ""
        source = ""
        try:
            picked = _pick_release(_get_json(
                f"https://api.github.com/repos/{repo}/releases?per_page=20",
                fetch=fetch, token=secret,
            ))
        except CheckError:
            picked = None
        if picked:
            latest_version = picked["tag"]
            latest_commit = picked["commit"]
            source = "release"
        if not source:
            try:
                tagged = _pick_tag(_get_json(
                    f"https://api.github.com/repos/{repo}/tags?per_page=30",
                    fetch=fetch, token=secret,
                ))
            except CheckError:
                tagged = None
            if tagged:
                latest_version = tagged["tag"]
                latest_commit = tagged["commit"]
                source = "tag"
        if source and not latest_commit:
            try:
                ref = latest_version or "main"
                latest_commit = _remote_ref(repo, ref, fetch=fetch, token=secret)
            except CheckError:
                latest_commit = ""
        if not source:
            latest_commit = _remote_main(repo, fetch=fetch, token=secret)
            latest_version = latest_commit[:12]
            source = "main"

        available = False
        if source in {"release", "tag"}:
            available = compare_versions(ident["version"], latest_version) < 0
        elif ident["commit"]:
            available = ident["commit"] != latest_commit

        dismissed = _dismissed(home)
        latest_label = latest_version if source != "main" else latest_commit[:12]
        show = bool(available and dismissed != latest_label and dismissed != latest_commit)
        result.update({
            "available": available,
            "show": show,
            "latest": latest_label,
            "latest_version": latest_version,
            "latest_commit": latest_commit,
            "source": source,
            "quiet": False,
            "reason": "",
        })
    except Exception as exc:
        result = _empty(redact(str(exc), secret)[:80] or "check_failed")
        result["checked_at"] = stamp
        result["current"] = ident["label"]
        result["current_version"] = ident["version"]
        result["current_commit"] = ident["commit"]
        result["channel"] = ch
        result["repo"] = repo

    _store(home, result, stamp)
    return dict(result)


def _dismissed(home: Path) -> str:
    try:
        return (Path(home) / "app_update" / "dismissed.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def dismiss_version(home: Path, latest: str) -> None:
    path = Path(home) / "app_update" / "dismissed.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(latest or "").strip() + "\n", encoding="utf-8")
    except OSError:
        pass
    with _lock:
        if isinstance(_mem["data"], dict):
            _mem["data"] = dict(_mem["data"])
            _mem["data"]["show"] = False


def _store(home: Path, result: dict, stamp: float) -> None:
    clean = {k: v for k, v in result.items() if k != "token"}
    with _lock:
        _mem["data"] = clean
        _mem["at"] = stamp
    _save_disk(home, clean)


def reset_for_tests() -> None:
    with _lock:
        _mem["data"] = None
        _mem["at"] = 0.0
