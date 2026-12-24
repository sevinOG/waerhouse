"""llama.cpp (llama-server) through its OpenAI-compatible API: a local GPU model like Ollama.

Chat is streamed (/v1/chat/completions), with tools and images exactly as the openai kind (llama-server takes images
when it was started with an mmproj). The API key is optional: none is sent when it is empty. Reasoning text
(`reasoning_content`) never reaches the reply; it only keeps the run alive and shows 'still working' in the queue.
Each reply runs as a job on the GPU queue (key `llamacpp:<model>`), so it never overlaps an image or video job."""

from __future__ import annotations

import re
from pathlib import Path, PureWindowsPath

import dataclasses

from waerhouse.providers.base import USER_AGENT, ProviderError, Turn, public_error, raise_for_status
from waerhouse.providers.xai import XaiProvider, turn_from_openai

DEFAULT_BASE = "http://127.0.0.1:8081/v1"
CONNECT_TIMEOUT_S = 3.0  # a local server answers at once or is not running: never a long hang
STREAM_IDLE_S = 300.0  # longest silence between chunks (prompt processing of a long chat on a big model)
START_HINT = "start-inkling.cmd"
RETRY_MIN_TOKENS = 2048  # a reply cut off inside its thought or tool call is what llama.cpp's Gemma 4 parser rejects
RETRY_MAX_TOKENS = 4096


class LlamaCppDown(ProviderError):
    """The server did not answer at all. Its text is the chat line."""


class LlamaCppWrongModel(ProviderError):
    """The server has another model loaded than the agent asks for (llama-server would answer with it anyway)."""


# --- models on disk: the list fills without a running server ---------------------------------------------------------

_SPLIT = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)


def default_models_dir() -> Path:
    return Path.home() / "models"


def default_launch_dir() -> Path:
    return Path.home() / "llama.cpp"


def _expand(text: str, env: dict) -> str:
    return re.sub(r"%(\w+)%", lambda m: env.get(m.group(1).upper(), m.group(0)), text)


def launch_aliases(launch_dir: str | Path | None = None) -> dict[str, str]:
    """{gguf file name (lower case): alias} from llama-server launch scripts (*.cmd / *.bat next to llama.cpp):
    `-m <file> ... --alias <name>`, with `set X=...` variables and ^ line continuations. Read only, never run."""
    root = Path(launch_dir) if launch_dir else default_launch_dir()
    out: dict[str, str] = {}
    try:
        scripts = [p for p in root.glob("*") if p.suffix.lower() in {".cmd", ".bat"} and p.is_file()]
    except OSError:
        return out
    for script in scripts[:50]:
        try:
            text = script.read_text(encoding="utf-8", errors="replace")[:20000]
        except OSError:
            continue
        env: dict[str, str] = {}
        for line in text.splitlines():
            m = re.match(r"\s*set\s+\"?(\w+)=([^\"\r\n]*)\"?\s*$", line, re.IGNORECASE)
            if m:
                env[m.group(1).upper()] = _expand(m.group(2).strip(), env)
        joined = re.sub(r"\^\s*\r?\n", " ", text)
        for line in joined.splitlines():
            if "llama-server" not in line.lower():
                continue
            line = _expand(line, env)
            model = re.search(r"(?:^|\s)(?:-m|--model)\s+(\"[^\"]+\"|\S+)", line)
            alias = re.search(r"(?:^|\s)(?:-a|--alias)\s+(\"[^\"]+\"|\S+)", line)
            if model and alias:
                name = PureWindowsPath(model.group(1).strip('"')).name.lower()
                out[name] = alias.group(1).strip('"')
    return out


def scan_models(models_dir: str | Path | None = None, launch_dir: str | Path | None = None) -> list[str]:
    """Model names from every GGUF source the Models tab lists: a launch script's --alias, else the stem.
    mmproj files are not names. Tests set WAERHOUSE_NO_STRAY_SCAN, which limits this to the explicit folder."""
    from waerhouse.providers.llamacpp_server import runtime_entries

    names: list[str] = []
    for entry in runtime_entries(models_dir, launch_dir):
        if entry.alias and entry.alias not in names:
            names.append(entry.alias)
    return names


def _server_root(base_url: str) -> str:
    base = (base_url or DEFAULT_BASE).rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def _runtime_log(event: str, *, required: bool = True, **fields) -> None:
    from waerhouse.runtime.eventlog import LogError, record

    try:
        record(event, required=required, **fields)
    except LogError:
        if required:
            raise


class LlamaCppProvider(XaiProvider):
    kind = "llamacpp"
    media_source = "llamacpp"
    connect_timeout_s = CONNECT_TIMEOUT_S

    def __init__(self, session, api_key: str = "", base_url: str = DEFAULT_BASE, *, models_dir: str = "",
                 launch_dir: str = "", provider_id: str = "", server_path: str = "", auto_start: bool = True,
                 idle_min: float | None = None, ctx: int | None = None, ngl: int | None = None,
                 parallel: int | None = None, keep_alive_s=None):
        from waerhouse.providers import llamacpp_server as ls

        super().__init__(session, api_key=api_key or "", base_url=base_url or DEFAULT_BASE)
        self.models_dir = str(models_dir or "")
        self.launch_dir = str(launch_dir or "")
        self.provider_id = str(provider_id or "") or self.base_url
        self.server_path = str(server_path or "")
        self.auto_start = bool(auto_start)
        self.idle_min = _num(idle_min, ls.DEFAULT_IDLE_MIN, float)
        self._idle_min_given = _num(idle_min, 0.0, float) > 0
        self.keep_alive_s = None if keep_alive_s in (None, "") else ls.normalize_keep_alive(keep_alive_s)
        self.ctx = _num(ctx, ls.DEFAULT_CTX, int)
        self.ngl = _num(ngl, ls.DEFAULT_NGL, int)
        self.parallel = max(1, _num(parallel, ls.DEFAULT_PARALLEL, int))
        self._said_working = False

    def _managed(self):
        """The llama-server this app may start for this provider; None when auto-start is off or not local."""
        from waerhouse.providers import llamacpp_server as ls

        if not self.auto_start or not ls.is_loopback(self.base_url):
            return None
        return ls.get_manager().server(self.provider_id)

    def _headers(self) -> dict:
        headers = super()._headers()
        key = self._key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _key(self) -> str:
        srv = self._managed()
        if srv is not None and srv.running() and srv.api_key:
            return srv.api_key
        return self.api_key

    def _runtime_settings(self) -> dict | None:
        """The app settings, or None when they can't be read."""
        try:
            from waerhouse.store import Store

            home = getattr(self, "home", None)
            return dict(Store(home).settings() if home else Store().settings())
        except Exception:
            return None

    def _runtime_config(self):
        from waerhouse.runtime.config import RuntimeConfig

        settings = self._runtime_settings()
        self._runtime_ctx_saved = bool(settings) and settings.get("runtime_ctx") not in (None, "")
        return RuntimeConfig.from_settings(settings or {})

    def _keep_alive(self) -> int:
        """Ollama-style keep_alive seconds: this provider's own value, else an explicit idle_min, else the app's
        `llamacpp_keep_alive_s` setting (300 s by default; -1 keep loaded, 0 unload when the request ends)."""
        from waerhouse.providers import llamacpp_server as ls

        if self.keep_alive_s is not None:
            return int(self.keep_alive_s)
        if self._idle_min_given:
            return ls.normalize_keep_alive(self.idle_min * 60.0)
        return ls.keep_alive_from_settings(self._runtime_settings())

    def _launch_ctx(self, runtime) -> int:
        """The Models tab's Context (runtime_ctx) when it is saved; the provider row's ctx only as a fallback."""
        if getattr(self, "_runtime_ctx_saved", False):
            return int(runtime.ctx)
        return int(self.ctx)

    def _ensure_server(self, model: str):
        """Like Ollama loading a model on the first prompt: start (or switch) the server this app runs. An external
        server is never touched (its model is checked by _check_loaded). Returns the managed server in use, or None."""
        from waerhouse.providers import llamacpp_server as ls

        srv = self._managed()
        if srv is None or not model:
            return None
        launch = ls.resolve_model(model, self.models_dir or None, self.launch_dir or None)
        alias = launch.alias if launch is not None else str(model or "").strip()
        keep_alive = self._keep_alive()
        manager = ls.get_manager()
        # One load at a time across every provider and the runtime API: a second first request waits here, then
        # finds the model loaded and reuses it.
        with getattr(manager, "start_lock", None) or ls.START_LOCK, srv.lock:
            if alias and srv.serves(alias):
                if not self._share_turn(manager, srv):
                    srv.set_keep_alive(keep_alive)
                    srv.touch()
                    return srv
            if not srv.running():
                try:
                    self.server_models()
                    return None  # someone else's llama-server answers on this port: leave it alone
                except LlamaCppDown:
                    pass
                except ProviderError:
                    return None
            if launch is None:
                folders = ls.searched_model_dirs(self.models_dir or None, self.launch_dir or None)
                shown = ", ".join(folders) if folders else str(self.models_dir or default_models_dir())
                err = ls.LlamaCppStartError(
                    f"no GGUF for {model} in {shown} — set the provider's models folder",
                    see_log=False,
                )
                _runtime_log("llama_start", required=False, outcome="error", model=model, error="no-gguf")
                raise err
            runtime = self._runtime_config()
            if self.server_path:
                exe = self.server_path
            else:
                try:
                    exe = ls.find_server_exe(runtime.backend, self.launch_dir or None,
                                             server_path=runtime.server_path)
                except RuntimeError as exc:  # the chosen backend has no build installed
                    raise ls.LlamaCppStartError(str(exc), see_log=False) from exc
            if not exe or not Path(exe).is_file():
                raise ls.LlamaCppStartError("llama-server.exe not found — set the provider's llama-server path",
                                            see_log=False)
            try:
                _runtime_log("llama_start", required=True, outcome="start", model=launch.alias)
            except Exception as exc:
                from waerhouse.runtime.eventlog import LogError

                if isinstance(exc, LogError):
                    raise ls.LlamaCppStartError("the start could not be logged", see_log=False) from exc
                raise
            manager.stop_all(f"switching to {launch.alias}", except_key=srv.key, drain=True)
            sched = _sched()
            if sched is not None:
                if getattr(sched, "in_worker", lambda: False)():
                    sched.vacate_ollama()
            self._share_make_room(srv, launch, runtime, sched)
            if sched is not None:
                sched.set_phase(f"Loading model {launch.alias}")
            try:
                srv.start(launch, exe=exe, base_url=self.base_url, ctx=self._launch_ctx(runtime), ngl=self.ngl, parallel=self.parallel,
                          idle_min=self.idle_min, session=self.session, keep_alive_s=keep_alive,
                          on_wait=(sched.touch if sched is not None else None))
            except ls.LlamaCppStartError as exc:
                _runtime_log("llama_start", required=False, outcome="error", model=launch.alias,
                             error=str(getattr(exc, "reason", exc))[:200])
                raise
            finally:
                _share_withdraw()
            if sched is not None and hasattr(sched, "restore_phase"):
                sched.restore_phase()
            _runtime_log("llama_start", required=False, outcome="ok", model=launch.alias)
            return srv

    def _share_turn(self, manager, srv) -> bool:
        """Between requests: Eche asked for the GPU and its turn is due, so unload ours first. True when we yielded
        (the caller then takes the load path, which lets Eche load and asks for the GPU back). Never mid-request."""
        try:
            from waerhouse import gpu_share

            busy = sum(max(0, int(s.inflight or 0)) for s in manager.running())
            chosen = gpu_share.should_yield(inflight=busy, resident=srv.running())
            if chosen is None:
                return False
            if not srv.stop(f"yield to {chosen.sender}"):
                return False
            gpu_share.mark_handoff(chosen)
            return True
        except Exception:
            return False

    def _share_make_room(self, srv, launch, runtime, sched) -> None:
        """Before a load: if Eche's model holds the room, ask it to unload (it does once idle) and wait, bounded.
        No information (no lock folder, an unreadable file, nothing held by Eche) loads as before."""
        from waerhouse import gpu_resident, gpu_share
        from waerhouse.providers import llamacpp_server as ls

        if not gpu_share.enabled():
            return
        if srv.running():  # the old model goes first, once its requests end (start() would do the same)
            srv.wait_drained()
            srv.stop(f"switching to {launch.alias}")
        try:
            ctx = int(self._launch_ctx(runtime))
        except Exception:
            ctx = int(self.ctx)
        need = gpu_resident.llama_bytes(launch.gguf, getattr(launch, "mmproj", ""), ["-c", str(ctx)])
        own = 0
        try:
            own = sum(int(r["bytes"]) for r in gpu_resident.collect() if not str(r["alias"]).startswith("llamacpp:"))
        except Exception:
            own = 0

        def on_wait(text: str) -> None:
            if sched is not None:
                sched.set_phase(text)
                sched.touch()

        outcome = gpu_share.make_room(need_bytes=int(need), model=launch.alias, own_bytes=own,
                                      total_bytes=gpu_resident._card_bytes(), on_wait=on_wait)
        if outcome == "timeout":
            holders = gpu_share.read_holders()
            who = gpu_share.app_name(sorted(holders.by_app())[0]) if holders.rows else "Eche"
            _runtime_log("llama_start", required=False, outcome="error", model=launch.alias, error="gpu-share-timeout")
            raise ls.LlamaCppStartError(
                f"{who} is still using the GPU, so {launch.alias} was not loaded — try again when it is done",
                see_log=False)

    def __repr__(self) -> str:
        return f"LlamaCppProvider(base_url={self.base_url!r})"

    def _down(self) -> LlamaCppDown:
        if self._managed() is not None:
            return LlamaCppDown(f"llama.cpp server at {_server_root(self.base_url)} isn't running — "
                                "Auto-start starts it on the first chat (see logs\\llama-server.log if it fails)")
        return LlamaCppDown(f"llama.cpp server at {_server_root(self.base_url)} isn't running — start it "
                            f"(e.g. {START_HINT})")

    def lacks_tools(self, model: str = "") -> bool:
        return False

    def capabilities(self, model: str) -> list:
        """Vision when a sibling mmproj sits next to the GGUF. Does not start llama-server."""
        from waerhouse.providers import llamacpp_server as ls

        launch = ls.resolve_model(model, self.models_dir or None, self.launch_dir or None)
        if launch is not None and str(getattr(launch, "mmproj", "") or "").strip():
            return ["vision"]
        return []

    def lacks_vision(self, model: str) -> bool:
        return "vision" not in {str(c).lower() for c in self.capabilities(model)}

    # a llama.cpp server makes no images or video: the xAI media calls it would inherit are switched off
    generate_image = None
    generate_video = None

    def chat(self, messages, *, tools=None, images=None, temperature=0.7, max_tokens=1024, model: str = "",
             timeout: float | None = None, stream: bool = True, total_timeout: float | None = None) -> Turn:
        """Always streamed: `timeout` is the longest silence between chunks (default 300 s)."""
        from waerhouse.gpu_scheduler import get_scheduler
        from waerhouse.media_policy import model_images, strip_message_images
        from waerhouse.providers.xai import _with_images

        del stream
        from waerhouse.reply_stream import current_tap

        # Captured on this thread. The GPU worker that reads the stream does not see context vars.
        tap = current_tap()
        from waerhouse.providers import llamacpp_server as ls

        alias = ls.canonical_model(model, self.models_dir or None, self.launch_dir or None)
        name = alias or model or "default"

        def work():
            from contextlib import nullcontext

            self._said_working = False
            srv = self._ensure_server(model)
            self._check_loaded(alias)
            with (srv.use() if srv is not None else nullcontext()):
                return send()

        def send():
            body = {
                "model": alias or model or "",
                "messages": _with_images(_scrub_history(strip_message_images(messages)), model_images(images)),
                "temperature": temperature,
                "max_tokens": int(max_tokens or 1024),
            }
            if tools:
                body["tools"] = tools
                body["tool_choice"] = "auto"
            thinking = getattr(self, "hero_thinking", None)
            if thinking is not None:
                body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
            idle = float(timeout or STREAM_IDLE_S)
            try:
                try:
                    turn = self._chat_stream(body, idle=idle, total=total_timeout, tap=tap)
                except ProviderError as exc:
                    if not is_parse_failure(exc):
                        raise
                    # llama.cpp's strict Gemma 4 parser rejected the reply (HTTP 500 "peg-gemma4"): ask once more,
                    # without streaming, one call at a time, with room to finish and the thought channel the
                    # template needs after a tool result, instead of failing the whole turn.
                    turn = self._retry_parse_failure(body, idle=idle)
            except ProviderError:
                raise
            except Exception as exc:
                if _is_connect_failure(exc):
                    raise self._down() from exc
                raise
            return finish_turn(turn, tools)

        return get_scheduler().run(f"llamacpp:{name}", work, label="chat")

    def _retry_parse_failure(self, body: dict, *, idle: float) -> Turn:
        """One more try after a peg-gemma4 500: a plain (non-streamed) request that avoids the usual causes."""
        retry = dict(body, stream=False)
        retry["max_tokens"] = min(max(int(body.get("max_tokens") or 0), RETRY_MIN_TOKENS), RETRY_MAX_TOKENS)
        if retry.get("tools"):
            retry["parallel_tool_calls"] = False  # one call per reply: the parser takes exactly one
        retry["chat_template_kwargs"] = {**dict(body.get("chat_template_kwargs") or {}), "enable_thinking": True}
        self._on_chunk()
        data = raise_for_status(self.session.post(
            self.base_url + "/chat/completions",
            json=retry,
            headers=self._headers(),
            timeout=(self.connect_timeout_s, idle),
        ))
        self._on_chunk()
        return turn_from_openai(data)

    def _on_chunk(self) -> None:
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            get_scheduler().touch()  # every streamed line is progress: the queue's run limit restarts
        except Exception:
            pass

    def _on_reasoning(self) -> None:
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            sched = get_scheduler()
            if not self._said_working:
                self._said_working = True
                sched.set_phase("Thinking (still working)")
        except Exception:
            pass

    def list_models(self) -> list[str]:
        """The server's models (when it runs) plus the GGUF files in the models folder, so the list fills without a
        running server. Raises LlamaCppDown only when the server is down AND the folder has nothing."""
        on_disk = scan_models(self.models_dir or None, self.launch_dir or None)
        try:
            served = self.server_models()
        except LlamaCppDown:
            if on_disk:
                return on_disk
            raise
        except ProviderError:
            if on_disk:
                return on_disk
            raise
        return served + [n for n in on_disk if n not in served]

    def _check_loaded(self, model: str) -> None:
        """llama-server answers with whatever it has loaded, whatever `model` says: a mismatch is said plainly
        instead of replying as the wrong model. A server that is down is said at once (no waiting on a chat)."""
        if not model:
            return
        try:
            served = self.server_models()
        except LlamaCppDown:
            raise
        except Exception:
            return  # a server without /v1/models: the chat itself will tell
        if not served:
            return
        from waerhouse.providers import llamacpp_server as ls

        alias = ls.canonical_model(model, self.models_dir or None, self.launch_dir or None)
        want = alias.strip().lower()
        stems = {PureWindowsPath(n).name.lower() for n in served}
        stems |= {_SPLIT.sub("", re.sub(r"\.gguf$", "", s)) for s in stems}
        if want in {n.lower() for n in served} or want in stems:
            return
        loaded = ", ".join(served[:3])
        raise LlamaCppWrongModel(f"llama.cpp server has {loaded} loaded, agent wants {alias} — start the right model")

    def server_models(self) -> list[str]:
        """GET /v1/models: the server's model ids (its --alias). Raises LlamaCppDown when it is not running."""
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        key = self._key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            response = self.session.get(self.base_url + "/models", headers=headers, timeout=(CONNECT_TIMEOUT_S, 10))
        except Exception as exc:
            if _is_connect_failure(exc):
                raise self._down() from exc
            raise ProviderError(f"llama.cpp model list failed ({type(exc).__name__})") from exc
        status = int(getattr(response, "status_code", 200) or 200)
        if status >= 400:
            raise ProviderError(f"HTTP {status} from the llama.cpp server", status=status)
        try:
            data = response.json() or {}
        except Exception as exc:
            raise ProviderError("The llama.cpp server returned unreadable JSON.") from exc
        names = []
        for item in list(data.get("data") or []) + list(data.get("models") or []):
            if isinstance(item, dict):
                mid = str(item.get("id") or item.get("model") or item.get("name") or "").strip()
                if mid and mid not in names:
                    names.append(mid)
        return names

    def test_connection(self) -> tuple[bool, str]:
        try:
            names = self.server_models()
        except Exception as exc:
            found = scan_models(self.models_dir or None, self.launch_dir or None)
            extra = f"; models folder has {', '.join(found[:3])}" if found else ""
            return False, public_error(str(exc)) + extra
        return True, f"connected ({', '.join(names[:3]) or 'no models listed'})"


def is_parse_failure(exc: BaseException) -> bool:
    """llama-server could not read the model's output as a tool call / reply (Gemma 4: "peg-gemma4 format", HTTP 500)."""
    text = str(exc).lower()
    if "peg-" in text and "format" in text:
        return True
    return int(getattr(exc, "status", 0) or 0) == 500 and "does not match the expected" in text


def _scrub_history(messages) -> list:
    """Earlier assistant text with Gemma 4 tool-call / thought markup in it (a reply stored before the fix, or one
    that leaked) would teach the model to keep writing calls as text: it is removed before the history is sent."""
    from waerhouse.providers.text_tools import has_gemma_markup, strip_gemma

    out = []
    for msg in messages or []:
        if (isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(msg.get("content"), str)
                and has_gemma_markup(msg["content"])):
            clean = strip_gemma(msg["content"]).strip()
            if not clean and not msg.get("tool_calls"):
                continue  # nothing left of it
            msg = dict(msg, content=clean)
        out.append(msg)
    return out


def finish_turn(turn: Turn, tools) -> Turn:
    """What the room sees: no tool-call markup in the text; a call the model wrote as text becomes a real call (only
    for a tool offered in this request) when llama.cpp did not already return structured ones. The room then runs it
    through the same tool gates as any other call."""
    from waerhouse.providers.text_tools import extract

    text, text_calls = extract(turn.text, tools)
    calls = list(turn.tool_calls) or text_calls
    reasoning = turn.reasoning or ""
    if reasoning:
        calls = [dataclasses.replace(c, reasoning=reasoning) for c in calls]
    return Turn(text=text, tool_calls=calls, reasoning=reasoning)


def _num(value, default, cast):
    try:
        out = cast(value)
        return out if out > 0 else default
    except (TypeError, ValueError):
        return default


def _sched():
    try:
        from waerhouse.gpu_scheduler import get_scheduler

        return get_scheduler()
    except Exception:
        return None


def _is_connect_failure(exc: BaseException) -> bool:
    """Refused, no route, or a connect timeout: the server is not there (a read timeout mid-answer is not this)."""
    try:
        import requests

        if isinstance(exc, requests.exceptions.ConnectTimeout):
            return True
        if isinstance(exc, requests.exceptions.ConnectionError) and not isinstance(exc, requests.exceptions.ReadTimeout):
            text = str(exc).lower()
            return "read timed out" not in text
    except Exception:
        pass
    return isinstance(exc, (ConnectionRefusedError, ConnectionError)) and "timed out" not in str(exc).lower()


def _share_withdraw() -> None:
    """Our server is in gpu.resident.waerhouse.json now (or failed): close any request we left open for it."""
    try:
        from waerhouse import gpu_share

        gpu_share.withdraw_all()
    except Exception:
        pass
