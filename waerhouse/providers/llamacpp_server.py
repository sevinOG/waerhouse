"""llama-server started and stopped by Waerhouse, the way Ollama loads and unloads its models.

Nothing is loaded when the app starts. The first request that needs a model (a chat, Hero, Swarm, the runtime
API on 127.0.0.1:8090, Eche's "use Waerhouse runtime" slot) starts llama-server with it (GGUF from the models folder,
its mmproj when one sits next to it, the launch script's --alias or the friendly name). Concurrent first requests wait
on one start. Like Ollama's keep_alive, the setting `llamacpp_keep_alive_s` says how long it stays loaded after the
last request ends: 300 s by default, -1 keeps it loaded, 0 unloads it as soon as the request is done. It is never
stopped while a request or a stream is running. Asking for another model unloads the old one first. It is also
stopped before an image/video/audio job or an Ollama model needs the card, and when the app exits; on Windows it sits
in a kill-on-close job, so it also goes when the app is killed. Only a server this process started is ever stopped:
an external llama-server is left alone.

Bound to 127.0.0.1 only, with a random per-launch --api-key kept in memory (never logged), so a browser page cannot
use the server. Start/stop and the reason go to logs/worker.log; llama-server's own output to logs/llama-server.log."""

from __future__ import annotations

import atexit
import os
import re
import secrets
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from waerhouse.providers.base import ProviderError

READY_TIMEOUT_S = 120.0
IDLE_CHECK_S = 15.0
DEFAULT_IDLE_MIN = 5.0
DEFAULT_KEEP_ALIVE_S = 300  # Ollama's default keep_alive (5 minutes)
KEEP_LOADED = -1  # keep_alive -1: never unloaded for being idle
KEEP_ALIVE_KEY = "llamacpp_keep_alive_s"
MAX_KEEP_ALIVE_S = 7 * 24 * 3600
DRAIN_TIMEOUT_S = 900.0  # longest wait for a running request before its model is switched out
DEFAULT_CTX = 32768
DEFAULT_NGL = 99
DEFAULT_PARALLEL = 1
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
START_LOCK = threading.RLock()  # one model load at a time in this process, whatever provider asks


class LlamaCppStartError(ProviderError):
    """llama-server could not be started or did not become ready. Its text is the chat line."""

    def __init__(self, reason: str, *, see_log: bool = False, **kw):
        text = f"llama-server failed to start: {reason}"
        if see_log:
            text += ", see logs\\llama-server.log"
        super().__init__(text, **kw)
        # ProviderError cuts messages at 180 characters, which dropped the searched folders (and the log hint)
        # on Windows, where temp and profile paths are long. Keep the start error readable, still redacted.
        from waerhouse.providers.base import public_error

        self.args = (public_error(text, limit=600),)
        self.reason = reason
        self.see_log = see_log


def _log(event: str, **fields) -> None:
    try:
        from waerhouse import worker_log

        worker_log.log(event, **fields)
    except Exception:
        pass


_BACKENDS = {"auto", "vulkan", "hip"}


def find_server_exe(backend: str | Path | None = "auto", launch_dir: str | Path | None = None,
                    server_path: str = "") -> str:
    """The llama-server to start.

    A set `server_path` that exists wins. Otherwise `auto` is the newest `b*-vulkan`, else the newest
    `b*`. `hip` is the newest `b*-hip` or `b*-rocm` (a plain error when none is installed).
    The first argument may still be a launch folder, which older callers pass on its own.
    """
    override = str(server_path or "").strip()
    if override and Path(override).is_file():
        return str(Path(override))
    if launch_dir is None and not (isinstance(backend, str) and backend.strip().lower() in _BACKENDS):
        launch_dir = backend
        backend = "auto"
    choice = str(backend or "auto").strip().lower()
    if choice not in _BACKENDS:
        choice = "auto"
    from waerhouse.providers.llamacpp import default_launch_dir

    root = Path(launch_dir) if launch_dir else default_launch_dir()
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    builds: list[tuple[str, int, float, Path]] = []
    try:
        for folder in root.glob("b*"):
            path = folder / exe_name
            if not folder.is_dir() or not path.is_file():
                continue
            match = re.match(r"b(\d+)", folder.name, re.IGNORECASE)
            build = int(match.group(1)) if match else 0
            name = folder.name.lower()
            if "vulkan" in name:
                family = "vulkan"
            elif "hip" in name or "rocm" in name:
                family = "hip"
            else:
                family = "plain"
            builds.append((family, build, path.stat().st_mtime, path))
    except OSError:
        builds = []
    if choice == "hip":
        picked = [item for item in builds if item[0] == "hip"]
        if not picked:
            raise RuntimeError("No HIP llama-server found. Add a b*-hip or b*-rocm build to the llama.cpp folder.")
        return str(max(picked, key=lambda item: item[1:3])[3])
    if choice == "vulkan":
        picked = [item for item in builds if item[0] == "vulkan"]
        if not picked:
            raise RuntimeError("No Vulkan llama-server found. Add a b*-vulkan build to the llama.cpp folder.")
        return str(max(picked, key=lambda item: item[1:3])[3])
    vulkan = [item for item in builds if item[0] == "vulkan"]
    pool = vulkan or builds
    if not pool:
        return ""
    return str(max(pool, key=lambda item: item[1:3])[3])


def normalize_keep_alive(value, default: int = DEFAULT_KEEP_ALIVE_S) -> int:
    """Seconds a loaded model stays after its last request: -1 keep loaded, 0 unload at once, else 1..7 days.

    Takes what Ollama's keep_alive takes: a number of seconds, or a string such as "5m", "1h", "30s", "-1"."""
    if value is None or value == "":
        return int(default)
    if isinstance(value, bool):
        return int(default)
    seconds: float
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = str(value).strip().lower()
        match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(ms|s|m|h)?", text)
        if not match:
            return int(default)
        number = float(match.group(1))
        unit = match.group(2) or "s"
        seconds = number * {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    if seconds < 0:
        return KEEP_LOADED
    return int(min(MAX_KEEP_ALIVE_S, round(seconds)))


def keep_alive_from_settings(settings: dict | None) -> int:
    """The app's keep_alive for llama.cpp models (settings `llamacpp_keep_alive_s`), 300 s when unset."""
    return normalize_keep_alive((settings or {}).get(KEEP_ALIVE_KEY))


@dataclass
class LaunchModel:
    gguf: str
    mmproj: str
    alias: str


def _settings() -> dict:
    try:
        from waerhouse.store import Store

        return dict(Store().settings() or {})
    except Exception:
        return {}


def runtime_entries(models_dir: str | Path | None = None, launch_dir: str | Path | None = None,
                    settings: dict | None = None) -> list:
    """Every GGUF the Models tab lists, so an agent can start any of them.

    An explicit folder (the provider's or the app's models folder) is scanned first, then the same sources the
    Models tab uses: models_dir()/gguf, ~/models, runtime_extra_dirs, and read-only Ollama refs. With
    WAERHOUSE_NO_STRAY_SCAN set (tests) only the explicit folder, or the app's gguf folder, is read.
    """
    from waerhouse.runtime.gguf import discover

    if os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):
        if not models_dir:
            from waerhouse.localgen.models import models_dir as app_models

            models_dir = Path(app_models()) / "gguf"
        return discover({}, scan_dirs=[Path(models_dir)], launch_dir=launch_dir, include_ollama=False)
    entries: list = []
    seen: set[str] = set()
    if models_dir:
        for entry in discover({}, scan_dirs=[Path(models_dir)], launch_dir=launch_dir, include_ollama=False):
            if entry.alias.lower() not in seen:
                seen.add(entry.alias.lower())
                entries.append(entry)
    try:
        wider = discover(_settings() if settings is None else dict(settings), launch_dir=launch_dir)
    except Exception:
        wider = []
    for entry in wider:
        if entry.alias.lower() not in seen:
            seen.add(entry.alias.lower())
            entries.append(entry)
    return entries


def searched_model_dirs(models_dir: str | Path | None = None, launch_dir: str | Path | None = None,
                        settings: dict | None = None) -> list[str]:
    """The folders resolve_model / runtime_entries actually scan, in order."""
    from waerhouse.runtime.gguf import roots

    found: list[str] = []
    seen: set[str] = set()

    def add(path) -> None:
        text = str(path or "").strip()
        if text and text not in seen:
            seen.add(text)
            found.append(text)

    if os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):
        if models_dir:
            add(Path(models_dir))
        else:
            from waerhouse.localgen.models import models_dir as app_models

            add(Path(app_models()) / "gguf")
        return found
    if models_dir:
        add(Path(models_dir))
    try:
        for folder in roots(_settings() if settings is None else dict(settings)):
            add(folder)
    except Exception:
        pass
    return found


def resolve_model(model: str, models_dir: str | Path | None = None,
                  launch_dir: str | Path | None = None) -> LaunchModel | None:
    """The GGUF for a model name, from any source the Models tab lists. Folder entries win, then Ollama refs.

    An Ollama tag (including a missing :latest) resolves to a copied ollama-… GGUF when a mapping was
    recorded at copy time, or when the alias matches the usual ollama-<name>-<tag> form.
    """
    want = (model or "").strip()
    if not want:
        return None
    low = want.lower()
    want_file = re.sub(r"\.gguf$", "", Path(low.replace("\\", "/")).name)
    wanted = {low, want_file}
    from waerhouse.runtime.ollama_transfer import alias_for_ollama_name, lookup_copy_mapping, normalize_ollama_tag

    wanted.add(normalize_ollama_tag(want))
    alias_form = alias_for_ollama_name(want)
    if alias_form:
        wanted.add(alias_form.lower())
    mapped = lookup_copy_mapping(want)
    mapped_path = ""
    if mapped:
        if mapped.get("alias"):
            wanted.add(str(mapped["alias"]).lower())
        mapped_path = str(mapped.get("path") or "").strip()
    for entry in runtime_entries(models_dir, launch_dir):
        names = {
            entry.alias.lower(),
            (entry.stem or entry.alias).lower(),
            Path(entry.filename or entry.path).stem.lower(),
        }
        tag = str(getattr(entry, "ollama_name", "") or "").strip()
        if tag:
            names.add(tag.lower())
            names.add(normalize_ollama_tag(tag))
        if wanted & names:
            return LaunchModel(gguf=entry.path, mmproj=entry.mmproj, alias=entry.alias)
        if mapped_path and Path(entry.path) == Path(mapped_path):
            return LaunchModel(gguf=entry.path, mmproj=entry.mmproj, alias=entry.alias)
    if mapped_path and Path(mapped_path).is_file() and not os.environ.get("WAERHOUSE_NO_STRAY_SCAN"):
        return LaunchModel(gguf=mapped_path, mmproj="", alias=str((mapped or {}).get("alias") or Path(mapped_path).stem))
    return None


def canonical_model(model: str, models_dir: str | Path | None = None,
                    launch_dir: str | Path | None = None) -> str:
    """The launch alias for a model name, or the trimmed name when nothing resolves.

    An Ollama tag that maps to a copied GGUF becomes that GGUF's alias, so start, idle
    reuse, the loaded-model check, and the chat request all use the same string.
    """
    want = (model or "").strip()
    if not want:
        return ""
    launch = resolve_model(want, models_dir, launch_dir)
    return launch.alias if launch is not None else want


def is_loopback(base_url: str) -> bool:
    try:
        return (urlparse(base_url).hostname or "").lower() in LOOPBACK
    except Exception:
        return False


def _port(base_url: str) -> int:
    try:
        return int(urlparse(base_url).port or 8081)
    except Exception:
        return 8081


def _gpu_budget_bytes(settings: dict | None = None) -> int:
    """Usable VRAM budget in bytes for MoE offload sizing. Uses the active scheduler budget when available."""
    try:
        from waerhouse import gpu_scheduler

        sched = gpu_scheduler._SINGLETON
        if sched is not None and getattr(sched, "budget", None) is not None:
            usable = int(sched.budget.usable)
            if usable > 0:
                return usable
    except Exception:
        pass
    try:
        from waerhouse.gpu_budget import VramBudget

        cfg = settings or {}
        total = cfg.get("gpu_vram_total_gb") or None
        reserve = cfg.get("gpu_reserve_gb")
        return int(VramBudget(total_gb=total, reserve_gb=reserve).usable)
    except Exception:
        return 20 * (1024 ** 3)

def _root(base_url: str) -> str:
    return f"http://127.0.0.1:{_port(base_url)}"


class ManagedServer:
    """One llama-server this process may start, per llama.cpp provider."""

    def __init__(self, key: str):
        self.key = key
        self.lock = threading.RLock()
        self.drained = threading.Condition(self.lock)  # notified whenever a request ends
        self.proc: subprocess.Popen | None = None
        self.model = ""  # the alias it was started with
        self.api_key = ""
        self.base_url = ""
        self.idle_min = DEFAULT_IDLE_MIN
        self.keep_alive_s = DEFAULT_KEEP_ALIVE_S
        self.last_used = 0.0
        self.inflight = 0
        self.used_since_start = False  # a request entered use() since the last start
        self.started_at = 0.0
        self.started_wall = 0.0  # time.time() of the start, for gpu.resident.waerhouse.json
        self.vram_bytes = 0  # estimated VRAM of the running server, for gpu.resident.waerhouse.json

    def set_keep_alive(self, seconds) -> None:
        """Ollama-style keep_alive in seconds (-1 keep loaded, 0 unload when the request ends)."""
        with self.lock:
            self.keep_alive_s = normalize_keep_alive(seconds)
            if self.keep_alive_s > 0:
                self.idle_min = self.keep_alive_s / 60.0
            else:
                self.idle_min = 0.0

    def unloads_in(self, now: float | None = None) -> float | None:
        """Seconds until the idle unload, 0 when due, None while a request runs, it is kept loaded, or not running."""
        with self.lock:
            if not self.running() or self.inflight > 0 or self.keep_alive_s < 0:
                return None
            now = time.monotonic() if now is None else now
            return max(0.0, self.keep_alive_s - (now - self.last_used))

    def wait_drained(self, timeout: float = DRAIN_TIMEOUT_S) -> bool:
        """Wait until no request or stream is using this server. True when none is."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self.drained:
            while self.inflight > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self.drained.wait(min(left, 1.0))
            return True

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def serves(self, model: str) -> bool:
        if not self.running():
            return False
        want = (model or "").strip()
        have = (self.model or "").strip()
        if not want or not have:
            return False
        if want.lower() == have.lower():
            return True
        return canonical_model(want).lower() == have.lower()

    def touch(self) -> None:
        self.last_used = time.monotonic()
        _share_activity()

    def use(self):
        server = self

        class _Use:
            def __enter__(self):
                with server.lock:
                    server.inflight += 1
                    server.used_since_start = True
                    server.touch()

            def __exit__(self, *_a):
                with server.lock:
                    server.inflight = max(0, server.inflight - 1)
                    server.touch()
                    server.drained.notify_all()
                    unload_now = server.inflight == 0 and server.keep_alive_s == 0 and server.running()
                if unload_now:
                    try:
                        server.stop("keep_alive 0")
                    except Exception:
                        pass
                return False

        return _Use()

    def start(self, launch: LaunchModel, *, exe: str, base_url: str, ctx: int = DEFAULT_CTX, ngl: int = DEFAULT_NGL,
              parallel: int = DEFAULT_PARALLEL, idle_min: float = DEFAULT_IDLE_MIN, session=None,
              timeout: float = READY_TIMEOUT_S, on_wait=None, popen=None, keep_alive_s=None) -> None:
        """Start llama-server and wait for /health 200. Raises LlamaCppStartError (process stopped) on failure.

        A model it is already running is unloaded first, once no request is using it."""
        with self.lock:
            if self.running():
                self.wait_drained()
                self.stop(f"switching to {launch.alias}")
            from waerhouse.runtime.config import RuntimeConfig, launch_args, moe_offload_args, probe_flags
            from waerhouse.runtime.gguf import plan_moe_offload

            raw_settings: dict = {}
            try:
                from waerhouse.store import Store

                raw_settings = dict(Store().settings() or {})
                cfg = RuntimeConfig.from_settings(raw_settings)
            except Exception:
                cfg = RuntimeConfig()
            flags = probe_flags(exe)
            budget_bytes = _gpu_budget_bytes(raw_settings)
            plans = [{"fa": None, "kv": None}]
            last: LlamaCppStartError | None = None
            for index, plan in enumerate(plans):
                if index == 1:
                    _log("llama-server-retry", model=launch.alias)
                fa_eff = (plan["fa"] if plan["fa"] is not None else cfg.flash_attn).strip().lower()
                kv_eff = (plan["kv"] if plan["kv"] is not None else cfg.kv_type).strip().lower()
                if not (fa_eff == "on" and flags.fa):
                    kv_eff = "f16"
                moe_plan = plan_moe_offload(
                    launch.gguf, mmproj=getattr(launch, "mmproj", ""),
                    ctx=int(ctx), kv_type=kv_eff, budget_bytes=budget_bytes, ngl=int(ngl),
                )
                if moe_plan is not None and moe_plan.n_cpu_moe > 0:
                    moe_flags = moe_offload_args(moe_plan, flags)
                    _log(
                        "llama-server-moe-offload",
                        model=launch.alias,
                        arch=moe_plan.info.arch,
                        experts=moe_plan.info.expert_count,
                        moe_layers=moe_plan.info.moe_layers,
                        cpu_moe_layers=moe_plan.n_cpu_moe,
                        gpu_moe_layers=moe_plan.gpu_moe_layers,
                        all_experts_cpu=moe_plan.all_experts_cpu,
                        flags=" ".join(moe_flags) or "unsupported",
                        full_gb=round(moe_plan.full_gpu_bytes / (1024 ** 3), 2),
                        gpu_gb=round(moe_plan.estimated_gpu_bytes / (1024 ** 3), 2),
                        cpu_gb=round(moe_plan.offloaded_bytes / (1024 ** 3), 2),
                        budget_gb=round(moe_plan.budget_bytes / (1024 ** 3), 2),
                    )
                body = launch_args(
                    launch, cfg, flags, port=_port(base_url), ctx=int(ctx), ngl=int(ngl),
                    parallel=max(1, int(parallel)), fa_override=plan["fa"], kv_override=plan["kv"],
                    moe_plan=moe_plan,
                )
                special = any(flag in body for flag in ("-fa", "-ctk", "-ctv"))
                try:
                    self._spawn(launch, exe, body, base_url, idle_min, popen, keep_alive_s)
                    self._wait_ready(session, timeout, on_wait)
                    last = None
                    break
                except LlamaCppStartError as exc:
                    exited = "exited while loading" in str(exc.reason)
                    self.stop(f"not ready: {exc.reason}")
                    last = exc
                    if index == 0 and exited and special:
                        plans.append({"fa": "auto", "kv": "f16"})
                        continue
                    raise
            if last is not None:
                raise last
            _log("llama-server-ready", model=launch.alias, seconds=round(time.monotonic() - self.started_at, 1))
            get_manager().ensure_watcher()
            get_manager().ensure_share_watcher(real=popen is None)

    def _spawn(self, launch: LaunchModel, exe: str, body: list[str], base_url: str, idle_min: float, popen,
               keep_alive_s=None) -> None:
        """Start one process. `body` has no API key; the key is appended here and kept in memory."""
        key = secrets.token_urlsafe(24)
        shown = " ".join(body)
        args = [exe, *body, "--api-key", key]
        from waerhouse.paths import data_dir
        from waerhouse.winproc import hidden_kwargs

        folder = data_dir() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        log_path = folder / "llama-server.log"
        try:
            err = open(log_path, "ab")
            err.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} start {launch.alias}\n".encode())
            err.flush()
        except OSError as exc:
            raise LlamaCppStartError(f"its log could not be opened ({type(exc).__name__})") from exc
        try:
            self.proc = (popen or subprocess.Popen)(
                args, stdin=subprocess.DEVNULL, stdout=err, stderr=err, cwd=str(Path(exe).parent),
                **hidden_kwargs())
            try:
                from waerhouse.proc_children import note_child

                note_child(getattr(self.proc, "pid", 0), "llama-server")
            except Exception:
                pass
        except OSError as exc:
            err.close()
            self.proc = None
            raise LlamaCppStartError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            try:
                err.close()
            except Exception:
                pass
        get_manager().contain(self.proc)
        self.model, self.api_key, self.base_url = launch.alias, key, base_url
        if keep_alive_s is None:
            self.set_keep_alive(float(idle_min or DEFAULT_IDLE_MIN) * 60.0)
        else:
            self.set_keep_alive(keep_alive_s)
        self.started_at = time.monotonic()
        self.started_wall = time.time()
        try:
            from waerhouse.gpu_resident import llama_bytes

            self.vram_bytes = int(llama_bytes(launch.gguf, getattr(launch, "mmproj", ""), body))
        except Exception:
            self.vram_bytes = 0  # gpu_resident counts 0 as the whole card
        self.used_since_start = False
        self.touch()
        _log("llama-server-start", model=launch.alias, pid=getattr(self.proc, "pid", ""), args=shown)
        _sync_resident_file()  # loading already takes VRAM: Eche must see it before /health is up

    def _wait_ready(self, session, timeout: float, on_wait) -> None:
        import requests

        http = session or requests
        url = _root(self.base_url) + "/health"
        deadline = time.monotonic() + float(timeout)
        while True:
            if self.proc is None or self.proc.poll() is not None:
                code = None if self.proc is None else self.proc.poll()
                raise LlamaCppStartError(f"it exited while loading {self.model} (code {code})", see_log=True)
            try:
                response = http.get(url, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=(2, 5))
                if int(getattr(response, "status_code", 0) or 0) == 200:
                    return
            except Exception:
                pass
            if on_wait is not None:
                try:
                    on_wait()
                except Exception:
                    pass
            if time.monotonic() >= deadline:
                raise LlamaCppStartError(f"{self.model} did not load within {int(timeout)} s", see_log=True)
            time.sleep(0.5)

    def stop(self, reason: str) -> bool:
        """Stop the server this process started (never another one). True when one was stopped."""
        with self.lock:
            proc, model = self.proc, self.model
            self.proc, self.model, self.api_key = None, "", ""
            if proc is None:
                return False
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            if proc.poll() is None:
                try:
                    from waerhouse.proc_children import kill_tree

                    kill_tree(getattr(proc, "pid", 0))
                except Exception:
                    pass
            try:
                from waerhouse.proc_children import forget_child

                forget_child(getattr(proc, "pid", 0))
            except Exception:
                pass
            _log("llama-server-stop", model=model, pid=getattr(proc, "pid", ""), reason=reason)
        _forget_resident()
        return True

    def idle_due(self, now: float | None = None) -> bool:
        """No request for keep_alive seconds (never while one runs, never with keep_alive -1)."""
        now = time.monotonic() if now is None else now
        if not self.running() or self.inflight > 0 or self.keep_alive_s < 0:
            return False
        if self.keep_alive_s == 0 and not self.used_since_start:
            # keep_alive 0: the request that loaded the model has not entered it yet. Unloading here would make that
            # request fail with "connection refused"; it unloads itself when it ends (use()).
            return False
        return now - self.last_used >= float(self.keep_alive_s)

    def idle_reason(self) -> str:
        if self.keep_alive_s == 0:
            return "keep_alive 0"
        return f"idle {self.idle_min:g} min"

    def status(self, now: float | None = None) -> dict:
        """What the status bar and /api/ps show: loaded or not, the model, and when it unloads."""
        with self.lock:
            running = self.running()
            return {
                "key": self.key, "loaded": running, "model": self.model if running else "",
                "port": _port(self.base_url) if (running and self.base_url) else "",
                "pid": (getattr(self.proc, "pid", 0) or 0) if running else 0,
                "inflight": self.inflight, "keep_alive_s": self.keep_alive_s,
                "unloads_in_s": self.unloads_in(now) if running else None,
            }


class ServerManager:
    def __init__(self, job_factory=None):
        self.lock = threading.Lock()
        self.start_lock = START_LOCK  # one load at a time: concurrent first requests wait on one start
        self.servers: dict[str, ManagedServer] = {}
        self._watcher: threading.Thread | None = None
        self._closed = False
        self._job_factory = job_factory
        self._job = None

    def contain(self, proc) -> bool:
        """Put a started llama-server in a kill-on-close job (Windows): it dies with the app, even a killed one,
        so a restart never finds an orphan holding the card on our port. False where there is no job."""
        if proc is None:
            return False
        try:
            with self.lock:
                if self._job is None:
                    if self._job_factory is not None:
                        factory = self._job_factory
                    else:
                        from waerhouse.winproc import KillOnCloseJob as factory
                    self._job = factory()
                job = self._job
            return bool(job.assign(proc))
        except Exception:
            return False

    def status(self, now: float | None = None) -> list[dict]:
        with self.lock:
            servers = list(self.servers.values())
        return [s.status(now) for s in servers if s.running()]

    def server(self, key: str) -> ManagedServer:
        with self.lock:
            srv = self.servers.get(key)
            if srv is None:
                srv = self.servers[key] = ManagedServer(key)
            return srv

    def running(self) -> list[ManagedServer]:
        with self.lock:
            return [s for s in self.servers.values() if s.running()]

    def stop_all(self, reason: str, *, except_key: str = "", drain: bool = False,
                 drain_timeout: float = DRAIN_TIMEOUT_S) -> int:
        """Stop the servers this process started. With `drain`, each first waits for its running request to end."""
        count = 0
        for srv in self.running():
            if srv.key == except_key:
                continue
            if drain:
                srv.wait_drained(drain_timeout)
            if srv.stop(reason):
                count += 1
        return count

    # ---- taking turns on the GPU with Eche (waerhouse.gpu_share) ----------------------------------------------------

    def share_inflight(self) -> int:
        """Requests running on our servers, plus 1 while the GPU queue runs a job or a model is loading."""
        busy = sum(max(0, int(s.inflight or 0)) for s in self.running())
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            if get_scheduler().is_busy():
                busy += 1
        except Exception:
            pass
        return busy

    def share_resident(self) -> bool:
        return bool(self.running())

    def yield_idle(self, reason: str) -> bool:
        """Stop our idle llama-servers so Eche can load. Never mid-request, never during a load. True when stopped."""
        if self.share_inflight() > 0:
            return False
        if not self.start_lock.acquire(blocking=False):
            return False  # a model is loading: not idle
        try:
            stopped = 0
            for srv in self.running():
                with srv.lock:
                    if srv.inflight > 0:
                        return bool(stopped)
                    stopped += srv.stop(reason)
            return bool(stopped)
        finally:
            self.start_lock.release()

    def ensure_share_watcher(self, *, real: bool = True) -> bool:
        """A model just finished loading: its minimum residency starts, and the request watcher runs."""
        try:
            from waerhouse import gpu_share

            gpu_share.note_loaded()
        except Exception:
            return False
        if not real or (os.environ.get("WAERHOUSE_NO_GPU_SHARE_WATCHER") or "").strip():
            return False
        try:
            return gpu_share.ensure_watcher(release=self.yield_idle, inflight=self.share_inflight,
                                            resident=self.share_resident, publish=_sync_resident_file)
        except Exception:
            return False

    def check_idle(self, now: float | None = None) -> int:
        """Stop each idle server (no request for idle_min minutes) while the GPU queue has nothing running."""
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            if get_scheduler().is_busy():
                return 0
        except Exception:
            pass
        count = 0
        for srv in self.running():
            with srv.lock:
                if srv.idle_due(now):
                    count += srv.stop(srv.idle_reason())
        return count

    def ensure_watcher(self) -> None:
        with self.lock:
            if self._closed or (self._watcher is not None and self._watcher.is_alive()):
                return
            self._watcher = threading.Thread(target=self._watch, name="llama-server-idle", daemon=True)
            self._watcher.start()

    def _watch(self) -> None:
        while not self._closed:
            time.sleep(IDLE_CHECK_S)
            try:
                self.check_idle()
            except Exception:
                pass
            _sync_resident_file()  # a server that died on its own drops out of the resident file here
            with self.lock:
                if not any(s.running() for s in self.servers.values()):
                    self._watcher = None
                    return

    def close(self, reason: str = "app exit") -> None:
        self._closed = True
        self.stop_all(reason)
        self.release_job()
        try:
            from waerhouse.proc_children import kill_recorded

            kill_recorded()
        except Exception:
            pass

    def release_job(self) -> None:
        """Close the kill-on-close job so anything still in it dies with the app."""
        with self.lock:
            job, self._job = self._job, None
        if job is not None:
            try:
                job.close()
            except Exception:
                pass


def _forget_resident() -> None:
    """A stopped server holds no VRAM: the GPU queue stops counting a llama.cpp model as on the card."""
    try:
        from waerhouse import gpu_scheduler

        sched = gpu_scheduler._SINGLETON
        if sched is not None:
            sched.forget_llama_resident()
    except Exception:
        pass
    _sync_resident_file()


def _share_activity() -> None:
    try:
        from waerhouse import gpu_share

        gpu_share.note_activity()
    except Exception:
        pass


def _sync_resident_file() -> None:
    """Refresh gpu.resident.waerhouse.json (advisory, for Eche). Never raises."""
    try:
        from waerhouse import gpu_resident

        gpu_resident.sync()
    except Exception:
        pass


_MANAGER: ServerManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_manager() -> ServerManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = ServerManager()
            atexit.register(_MANAGER.close)
        return _MANAGER


def stop_all(reason: str) -> int:
    """Stop every llama-server this process started (before a media job or an Ollama model needs VRAM, app exit)."""
    with _MANAGER_LOCK:
        manager = _MANAGER
    return manager.stop_all(reason) if manager is not None else 0


def shutdown(reason: str = "app exit") -> None:
    """Stop our llama-servers, close the kill-on-close job, and taskkill any recorded child still alive."""
    with _MANAGER_LOCK:
        manager = _MANAGER
    if manager is not None:
        manager.close(reason)
        return
    try:
        from waerhouse.proc_children import kill_recorded

        kill_recorded()
    except Exception:
        pass
