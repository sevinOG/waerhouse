"""Phone view of Eche: a status light plus Run and Stop, using the desktop host's own Eche calls.

Status comes from the host's Eche process and install pointer only. It never reads Eche's event
queue (the desktop Eche tab drains that queue, so reading it here would steal its events), never
touches Eche settings, and never installs or updates anything.
"""

from __future__ import annotations

import threading
import time


_lock = threading.Lock()
_seen: dict[int, dict] = {}


def _state(host) -> dict:
    key = id(host)
    with _lock:
        st = _seen.get(key)
        if st is None:
            st = {"proc": None, "started_at": None, "phone_started": False, "stopped_by_user": False,
                  "last_error": "", "busy": ""}
            _seen[key] = st
            if len(_seen) > 16:
                for old in list(_seen)[:-16]:
                    _seen.pop(old, None)
        return st


def _redact(text: str) -> str:
    try:
        from waerhouse.safety.audit import redact

        return redact(str(text))
    except Exception:
        return ""


def _installed(host) -> bool:
    try:
        from waerhouse.eche.paths import active_backend

        return active_backend(host.store.home) is not None
    except Exception:
        return False


def _commit(host) -> str:
    try:
        from waerhouse.eche.paths import current_file

        pointer = current_file(host.store.home)
        text = pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else ""
        return text[:12] if text.isalnum() else ""
    except Exception:
        return ""


def status(host) -> dict:
    eche = getattr(host, "eche", None)
    st = _state(host)
    proc = getattr(eche, "proc", None)
    running = bool(getattr(eche, "running", False))
    now = time.monotonic()
    with _lock:
        if proc is not None and proc is not st["proc"]:
            # A new process (started from the desktop or the phone).
            st.update(proc=proc, started_at=now, phone_started=False, stopped_by_user=False, last_error="")
        if not running and st["proc"] is not None:
            code = None
            try:
                code = st["proc"].poll()
            except Exception:
                code = None
            if not st["stopped_by_user"] and code not in (None, 0):
                st["last_error"] = f"Eche stopped unexpectedly (exit code {code})."
            st["proc"] = None
        busy = st["busy"]
        error = st["last_error"]
        started_at = st["started_at"]
    installed = _installed(host)
    if busy == "starting":
        state = "starting"
    elif busy == "stopping":
        state = "stopping"
    elif running:
        state = "starting" if started_at is not None and now - started_at < 3.0 else "running"
    elif error:
        state = "error"
    elif not installed:
        state = "not_installed"
    else:
        state = "stopped"
    commit = _commit(host)
    detail = {
        "starting": "Starting Eche…",
        "stopping": "Stopping Eche…",
        "running": "Eche is running.",
        "stopped": "Eche is stopped.",
        "not_installed": "Eche is not installed. Install it from the desktop Eche tab.",
        "error": error or "Eche had an error.",
    }[state]
    return {
        "state": state,
        "running": running,
        "installed": installed,
        "commit": commit,
        "detail": _redact(detail),
        "can_run": installed and not running and not busy,
        "can_stop": running and not busy,
    }


def is_busy(host) -> bool:
    st = _state(host)
    with _lock:
        return bool(st["busy"])


def _switching(host) -> bool:
    try:
        from waerhouse.eche import versions

        return versions.job_status(host).get("phase") == "running"
    except Exception:
        return False


def run(host) -> dict:
    st = _state(host)
    if _switching(host):
        raise Busy("Eche is switching versions. Try again in a moment.")
    with _lock:
        if st["busy"]:
            raise Busy("Eche is busy. Try again in a moment.")
        st["busy"] = "starting"
        st["last_error"] = ""
    try:
        if not _installed(host):
            raise NotInstalled("Eche is not installed. Install it from the desktop Eche tab.")
        host.start_eche()
        with _lock:
            st["phone_started"] = True
    except (NotInstalled,):
        raise
    except Exception as exc:
        with _lock:
            st["last_error"] = _redact(" ".join(str(exc).split()))[:200] or "Eche could not be started."
        raise Failed(st["last_error"]) from None
    finally:
        with _lock:
            st["busy"] = ""
    return status(host)


def stop(host) -> dict:
    st = _state(host)
    with _lock:
        if st["busy"]:
            raise Busy("Eche is busy. Try again in a moment.")
        st["busy"] = "stopping"
        st["stopped_by_user"] = True
    try:
        host.stop_eche()
        with _lock:
            st["last_error"] = ""
    except Exception as exc:
        with _lock:
            st["last_error"] = _redact(" ".join(str(exc).split()))[:200] or "Eche could not be stopped."
        raise Failed(st["last_error"]) from None
    finally:
        with _lock:
            st["busy"] = ""
    return status(host)


class Busy(RuntimeError):
    pass


class NotInstalled(RuntimeError):
    pass


class Failed(RuntimeError):
    pass


def reset_for_tests() -> None:
    with _lock:
        _seen.clear()


def feed(host, since: str = "", kinds: str | None = None) -> dict:
    """Read-only phone feed. Reads the process's bounded copy of panel events; never drains the desktop queue.

    Cursor is "<epoch>:<seq>". Pass back the returned cursor as `since` to get only newer entries.
    `reset` is true when the cursor belongs to an older Eche process object or fell out of the buffer.
    """
    from waerhouse.eche import feed as feedlib

    wanted = feedlib.parse_kinds(kinds)
    eche = getattr(host, "eche", None)
    epoch, latest, rows = "", 0, []
    snap = getattr(eche, "feed_snapshot", None)
    if callable(snap):
        try:
            epoch, latest, rows = snap()
        except Exception:
            epoch, latest, rows = "", 0, []
    since_epoch, since_seq, reset = "", 0, False
    raw = str(since or "").strip()
    if raw:
        head, _, tail = raw.rpartition(":")
        try:
            since_seq = max(0, int(tail))
        except ValueError:
            since_seq, head = 0, ""
            raw = ""
        since_epoch = head
        if raw and (since_epoch != epoch or since_seq > latest):
            reset, since_seq = True, 0
        elif rows and since_seq and since_seq < rows[0][0] - 1:
            reset = True
    entries = []
    for seq, ts, event in rows:
        if seq <= since_seq and not reset:
            continue
        row = feedlib.entry_for(seq, ts, event)
        if row is not None and row["chip"] in wanted:
            entries.append(row)
    return {
        "cursor": f"{epoch}:{latest}",
        "reset": reset,
        "entries": entries,
        "kinds": sorted(wanted),
        "running": bool(getattr(eche, "running", False)),
        "limit": 500,
    }
