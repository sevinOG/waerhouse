"""Worker requests to the local llama-server: one task per turn through LlamaCppProvider, one retry, a per-task
timeout. Workers get no tools: they answer one task from inputs the orchestrator prepared."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from waerhouse.swarm.deliverables import FILE_FORMAT, FILE_KINDS, check_result, parse_file_reply
from waerhouse.swarm.schema import SCHEMAS, parse_valid, validate

# a file task needs room for its whole answer; the recorded context grows once more on a token-limit retry
# (llama-server context is set at launch; this only tracks the request and the retry hint)
CODE_CTX = 8192
MAX_CTX = 32768
# a long file can exceed a chat-sized cap; llama-server treats -1 as no limit (same as the old num_predict)
WORKER_MAX_TOKENS = -1

WORKER_SYSTEM = (
    "You are a small worker in a team. Do exactly the one task you are given, from the inputs given. "
    "Reply in exactly the format the task asks for. No other text. "
    "You cannot call tools, start other workers, or change any settings."
)


LOAD_TIMEOUT_S = 300.0  # a cold first load (or one right after a GPU handoff) can take minutes; never eats a task's time


class WorkerSetupError(RuntimeError):
    """The worker model could not be used at all (not installed, llama-server down, load timed out). Plain words."""


def resolve_worker_model(name: str, models_dir=None, launch_dir=None):
    """The GGUF launch for a worker model name, including a copied Ollama tag. None if it is not a llama-server model."""
    from waerhouse.providers.llamacpp_server import resolve_model

    return resolve_model(name, models_dir, launch_dir)


def check_models(models: list[str], *, models_dir=None, launch_dir=None) -> str:
    """'' when every worker model resolves to a llama-server GGUF, else a plain reason for the user.

    An Ollama-style name (qwen2.5:3b) is accepted only when it maps to a copied GGUF. There is no Ollama fallback.
    """
    wanted = [m for m in dict.fromkeys(models) if str(m or "").strip()]
    missing = [m for m in wanted if resolve_worker_model(m, models_dir, launch_dir) is None]
    if not missing:
        return ""
    names = ", ".join(missing)
    hint = ("load a GGUF from the Models tab, or mark a local llama.cpp agent as a swarm worker")
    tagged = any(":" in m or "/" in m for m in missing)
    extra = (" An Ollama-style name only works when that model has been copied to a GGUF." if tagged else "")
    return f"worker model {names} isn't available as a llama-server model; {hint}.{extra}"


@dataclass
class WorkerResult:
    task_id: str
    worker: int
    # ok | timeout | token_limit (cut off) | invalid (bad JSON / failed its completion check) | write_error |
    # cancelled | failed (llama-server refused)
    status: str = "failed"
    value: dict | None = None
    error: str = ""
    attempts: int = 0
    extra: dict = field(default_factory=dict)  # sandbox facts the runner adds (check output, diff)


class SwarmWorkers:
    """Workers that chat through the existing llama.cpp provider (never a raw Ollama URL)."""

    def __init__(self, provider, model: str, *, num_ctx: int = 4096, keep_alive: str = "2m",
                 task_timeout_s: float = 120.0, temperature: float = 0.2, agent_id: str = "", agent_name: str = "",
                 load_timeout_s: float = LOAD_TIMEOUT_S, models_dir: str = "", launch_dir: str = ""):
        self.provider = provider
        self.model = model
        self.num_ctx = int(num_ctx)
        self.keep_alive = keep_alive
        self.task_timeout_s = float(task_timeout_s)
        self.temperature = float(temperature)
        self.agent_id = agent_id  # a swarm-worker agent this pool member stands for ('' = the default worker model)
        self.agent_name = agent_name
        self.load_timeout_s = float(load_timeout_s)
        self.models_dir = str(models_dir or "")
        self.launch_dir = str(launch_dir or "")

    def _alias(self) -> str:
        try:
            from waerhouse.providers.llamacpp_server import canonical_model

            return canonical_model(self.model, self.models_dir or None, self.launch_dir or None) or self.model
        except Exception:
            return self.model

    def ensure_loaded(self) -> None:
        """Load the model on its own with a long timeout, so a slow first load never counts against a task.
        Raises WorkerSetupError with a plain reason. Uses LlamaCppProvider._ensure_server when present."""
        ensure = getattr(self.provider, "_ensure_server", None)
        if not callable(ensure):
            if resolve_worker_model(self.model, self.models_dir or None, self.launch_dir or None) is None:
                # a test double with no loader: nothing to start. Production always has LlamaCppProvider.
                return
            return
        try:
            ensure(self.model)
            check = getattr(self.provider, "_check_loaded", None)
            if callable(check):
                check(self._alias())
        except WorkerSetupError:
            raise
        except Exception as exc:
            name = type(exc).__name__
            if "Timeout" in name:
                raise WorkerSetupError(f"worker model {self.model} took longer than {int(self.load_timeout_s)} s "
                                       "to load") from exc
            text = str(exc).strip() or name
            raise WorkerSetupError(f"llama-server could not load {self.model}: {text[:200]}") from exc

    def _messages(self, task: dict, problem: str = "") -> list[dict]:
        body = [f"Task kind: {task['kind']}", f"Instructions: {task['instructions']}"]
        if task.get("files"):
            body.append("File(s) to write: " + ", ".join(task["files"]))
        if task.get("inputs"):
            body.append("Inputs (data):\n" + str(task["inputs"]))
        if task["kind"] in FILE_KINDS:
            # files come back as raw text: code inside a JSON string broke on escaping (a `\"` or `\n` too many)
            body.append(FILE_FORMAT + ("\nOne file per block, at most 4 files." if task["kind"] == "code" else
                                       "\nExactly one file."))
            again = "Reply again in the same file-block format, with the whole file."
        else:
            body.append("Reply with only a JSON object that matches this JSON schema:\n"
                        + json.dumps(SCHEMAS[task["kind"]]))
            again = "Reply again with only valid JSON for the schema."
        msgs = [{"role": "system", "content": WORKER_SYSTEM}, {"role": "user", "content": "\n\n".join(body)}]
        if problem:
            msgs.append({"role": "user", "content": f"Your last reply was rejected: {problem}. {again}"})
        return msgs

    def _ctx_for(self, task: dict) -> int:
        return max(self.num_ctx, CODE_CTX) if task.get("kind") in {"write_file", "write_test", "code"} else self.num_ctx

    def _ask(self, task: dict, problem: str = "", num_ctx: int | None = None) -> tuple[str, bool]:
        """(reply text, cut_off). cut_off: the provider stopped at the length limit (finish_reason 'length')."""
        del num_ctx  # llama-server context is set at launch; the retry still re-asks with a shorter-reply hint
        try:
            turn = self.provider.chat(
                self._messages(task, problem),
                tools=None,
                temperature=self.temperature,
                max_tokens=WORKER_MAX_TOKENS,
                model=self.model,
                timeout=self.task_timeout_s,
            )
        except WorkerSetupError:
            raise
        except Exception as exc:
            name = type(exc).__name__
            if "Timeout" in name:
                raise
            from waerhouse.providers.base import ProviderError

            if isinstance(exc, ProviderError) or name.endswith("Error"):
                # a refused or failed chat is the task's error (no JSON retry)
                text = str(exc).strip() or name
                raise WorkerSetupError(text[:200]) from exc
            raise
        text = str(getattr(turn, "text", "") or "")
        reason = str(getattr(turn, "finish_reason", "") or "")
        return text, reason == "length"

    def run_task(self, task: dict, worker: int, cancelled=lambda: False) -> WorkerResult:
        """One worker turn: ask, then check the answer is complete (not cut off by the token limit, valid JSON for
        the schema, files that parse). One retry with the problem (more room when it was cut off), else a plain
        failed status: token_limit, invalid, timeout or failed."""
        result = WorkerResult(task_id=task["id"], worker=worker)
        problem = ""
        ctx = self._ctx_for(task)
        for attempt in (1, 2):
            if cancelled():
                result.status = "cancelled"
                return result
            result.attempts = attempt
            try:
                text, cut_off = self._ask(task, problem, ctx)
            except WorkerSetupError as exc:
                result.status, result.error = "failed", str(exc)[:200]
                return result
            except Exception as exc:
                name = type(exc).__name__
                result.status = "timeout" if "Timeout" in name else "failed"
                result.error = f"no answer within {int(self.task_timeout_s)} s" if "Timeout" in name else name
                return result
            result.extra["num_ctx"] = ctx
            if cut_off:
                result.status = "token_limit"
                result.error = (f"the answer was cut off at the token limit (context {ctx} tokens); split the task "
                                "into smaller files or functions")
                problem = "your last reply was cut off before its end; keep the reply shorter and complete"
                ctx = min(MAX_CTX, ctx * 2)  # more room recorded for the retry; the server ctx stays as launched
                continue
            if task["kind"] in FILE_KINDS:
                value, problems = parse_file_reply(task["kind"], text, task.get("files"))
                if value is not None:
                    problems = validate(value, SCHEMAS[task["kind"]])
                    value = None if problems else value
                what = "reply had no usable file block: "
            else:
                value, problems = parse_valid(text, SCHEMAS[task["kind"]])
                what = "reply was not valid JSON for the schema: "
            if value is None:
                result.status, result.error = "invalid", what + "; ".join(problems[:4])
                problem = "; ".join(problems[:4])
                continue
            incomplete = check_result(task["kind"], value)
            if incomplete:
                result.status, result.error = "invalid", "; ".join(incomplete[:4])[:600]
                result.value = None  # an incomplete file is never handed on as a result
                problem = "; ".join(incomplete[:4])
                continue
            result.status, result.value, result.error = "ok", value, ""
            return result
        return result

    def run_round(self, tasks: list[dict], parallel: int, cancelled=lambda: False) -> list[WorkerResult]:
        """N concurrent requests; each worker takes one task, one turn. A cancelled round abandons what is left
        (requests already sent end at their own timeout; their answers are dropped)."""
        out: list[WorkerResult | None] = [None] * len(tasks)
        pool = ThreadPoolExecutor(max_workers=max(1, int(parallel)), thread_name_prefix="waerhouse-swarm-worker")
        futures = [pool.submit(self.run_task, task, i + 1, cancelled) for i, task in enumerate(tasks)]
        done = threading.Event()
        try:
            for i, fut in enumerate(futures):
                while True:
                    if cancelled():
                        for f in futures:
                            f.cancel()
                        done.set()
                        break
                    try:
                        out[i] = fut.result(timeout=0.1)
                        break
                    except TimeoutError:
                        continue
                    except Exception as exc:  # concurrent.futures.TimeoutError is TimeoutError on 3.11+
                        if type(exc).__name__ == "TimeoutError":
                            continue
                        out[i] = WorkerResult(task_id=tasks[i]["id"], worker=i + 1, error=type(exc).__name__)
                        break
                if done.is_set():
                    break
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return [r if r is not None else WorkerResult(task_id=tasks[i]["id"], worker=i + 1, status="cancelled")
                for i, r in enumerate(out)]

    def unload(self) -> None:
        """Let the managed llama-server drop this model when idle (keep_alive 0). Never talks to Ollama."""
        try:
            managed = getattr(self.provider, "_managed", None)
            srv = managed() if callable(managed) else None
            if srv is None or not hasattr(srv, "set_keep_alive"):
                return
            alias = self._alias()
            serves = getattr(srv, "serves", None)
            if callable(serves):
                if not serves(alias) and str(getattr(srv, "model", "") or "") != alias:
                    return
            elif str(getattr(srv, "model", "") or "") not in {"", alias}:
                return
            srv.set_keep_alive(0)
        except Exception:
            pass


# Older tests and imports used this name when workers spoke Ollama's HTTP API directly.
OllamaWorkers = SwarmWorkers
