"""Sandboxed commands and git worktrees for a swarm that targets an existing repo.

- Every worker gets its own scratch worktree and can only touch that folder.
- Commands come from an allowlist (build / test / lint / run a file inside the folder), run as argv lists (never a
  shell), with a time limit, and are killed on Stop.
- Network is off unless the orchestrator granted it for that task (and the user turned the swarm shell on). "Off" is
  best-effort, not an OS firewall: proxies point at a dead port and --offline is passed where the tool has it.
- The result lands on a new branch `waerhouse/swarm-<id>` made from HEAD in a separate worktree. The user's checked-out
  branch and working tree are never touched, and nothing is ever pushed.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

from waerhouse.tools.builtin import PathRejected, resolve_inside

_SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")
_GIT_FORBIDDEN = {"push", "fetch", "pull", "clone", "remote", "submodule", "lfs", "send-email", "request-pull"}


def _inside(root: Path, value: str) -> bool:
    try:
        resolve_inside(root, value)
        return True
    except PathRejected:
        return False


def _looks_like_path(arg: str) -> bool:
    return "/" in arg or "\\" in arg or arg.startswith(".") or arg.endswith((".py", ".js", ".mjs", ".ts"))


def check_command(command, root: Path) -> tuple[list[str], str]:
    """(argv, reason). reason is '' when the command is on the allowlist and stays inside `root`."""
    if isinstance(command, str):
        try:
            argv = shlex.split(command, posix=True)
        except ValueError:
            return [], "could not parse the command"
    else:
        argv = [str(a) for a in (command or [])]
    if not argv:
        return [], "empty command"
    text = " ".join(argv)
    if any(ch in text for ch in ("|", ";", "&", ">", "<", "`", "$(")):
        return argv, "shell operators are not allowed"
    if "://" in text:
        return argv, "URLs are not allowed"
    for arg in argv[1:]:
        if arg.startswith("-"):
            if "=" in arg:
                value = arg.split("=", 1)[1]
                if value and _looks_like_path(value) and not _inside(root, value):
                    return argv, "a path outside the sandbox folder"
            continue
        if arg.startswith(("/", "\\")) or (len(arg) > 1 and arg[1] == ":") or ".." in Path(arg.replace("\\", "/")).parts:
            return argv, "a path outside the sandbox folder"
    prog = Path(argv[0].replace("\\", "/")).name.lower()
    if prog.endswith(".exe"):
        prog = prog[:-4]
    rest = argv[1:]
    sub = rest[0] if rest else ""
    if prog in {"python", "python3", "py"}:
        if sub == "-m":
            mod = rest[1] if len(rest) > 1 else ""
            if mod in {"pytest", "unittest", "compileall", "py_compile"}:
                return argv, ""
            return argv, f"python -m {mod} is not allowed"
        if sub.endswith(".py") and _inside(root, sub):
            return argv, ""
        return argv, "python may only run a test module or a .py file inside the sandbox folder"
    if prog == "pytest":
        return argv, ""
    if prog == "ruff" and sub == "check":
        return argv, ""
    if prog in {"flake8", "mypy"}:
        return argv, ""
    if prog == "black" and "--check" in rest:
        return argv, ""
    if prog == "npm":
        if sub == "test" or (sub == "run" and len(rest) > 1 and rest[1] in {"test", "build", "lint"}):
            return argv, ""
        return argv, "only npm test and npm run test/build/lint are allowed"
    if prog == "cargo" and sub in {"build", "test", "check", "clippy"}:
        return argv, ""
    if prog == "go" and sub in {"build", "test", "vet"}:
        return argv, ""
    if prog == "make" and sub in {"test", "build", "lint"} and len(rest) == 1:
        return argv, ""
    if prog == "node" and sub and not sub.startswith("-") and _inside(root, sub):
        return argv, ""
    return argv, f"{prog} is not on the swarm allowlist"


def _clean_env(network: bool) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(word in k.upper() for word in _SECRET_WORDS)}
    if not network:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env[key] = "http://127.0.0.1:9"
        env["NO_PROXY"] = ""
        env["no_proxy"] = ""
        env["PIP_NO_INDEX"] = "1"
        env["CARGO_NET_OFFLINE"] = "true"
        env["GOFLAGS"] = (env.get("GOFLAGS", "") + " -mod=mod").strip()
        env["GOPROXY"] = "off"
        env["npm_config_offline"] = "true"
    return env


def _offline_args(argv: list[str], network: bool) -> list[str]:
    prog = Path(argv[0].replace("\\", "/")).name.lower()
    if not network and prog.startswith("cargo") and "--offline" not in argv:
        return argv[:2] + ["--offline"] + argv[2:]
    if not network and prog.startswith("npm") and "--offline" not in argv:
        return argv + ["--offline"]
    return argv


def _program(name: str) -> str:
    """python / py / python3 run with the Python found on PATH, else the app's own interpreter."""
    import shutil
    import sys

    if Path(name).name.lower() in {"python", "python3", "py", "python.exe", "py.exe"}:
        return shutil.which(name) or shutil.which("python3") or shutil.which("python") or sys.executable
    return shutil.which(name) or name


class Sandbox:
    """Runs allowlisted commands; Stop (kill_all) ends every live one with its whole process tree."""

    def __init__(self, timeout_s: float = 120.0, popen=subprocess.Popen):
        self.timeout_s = float(timeout_s)
        self._popen = popen
        self._live: set = set()
        self._lock = threading.Lock()

    def run(self, command, root: Path, *, network: bool = False, cancelled=lambda: False) -> tuple[int | None, str]:
        """(exit code or None when refused / timed out / cancelled, short output)."""
        root = Path(root)
        argv, reason = check_command(command, root)
        if reason:
            return None, f"refused: {reason}"
        argv = _offline_args(argv, network)
        argv = [_program(argv[0])] + argv[1:]
        kwargs: dict = {}
        if os.name == "nt":
            from waerhouse.winproc import hidden_kwargs

            kwargs.update(hidden_kwargs())
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | 0x00000200  # CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            proc = self._popen(argv, cwd=str(root), env=_clean_env(network), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, **kwargs)
        except (OSError, ValueError) as exc:
            return None, f"could not start: {type(exc).__name__}"
        with self._lock:
            self._live.add(proc)
        deadline = time.monotonic() + self.timeout_s
        why = ""
        try:
            while proc.poll() is None:
                if cancelled():
                    why = "cancelled"
                    break
                if time.monotonic() >= deadline:
                    why = f"timed out after {int(self.timeout_s)}s"
                    break
                time.sleep(0.05)
            if why:
                self._kill(proc)
                return None, why
            out = proc.stdout.read() if proc.stdout else ""
            return proc.returncode, (out or "")[-4000:]
        finally:
            with self._lock:
                self._live.discard(proc)

    def _kill(self, proc) -> None:
        try:
            if os.name == "nt":
                from waerhouse.winproc import hidden_kwargs

                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True, check=False, timeout=10, stdin=subprocess.DEVNULL,
                    **hidden_kwargs(),
                )
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def kill_all(self) -> int:
        with self._lock:
            live = list(self._live)
        for proc in live:
            self._kill(proc)
        return len(live)


def run_git(repo: Path, args: list[str], *, stdin: str | None = None, timeout: float = 60) -> tuple[int, str]:
    """git with a fixed identity; never a remote operation."""
    if args and args[0] in _GIT_FORBIDDEN:
        raise PermissionError(f"git {args[0]} is never run by the swarm")
    kwargs = {}
    if os.name == "nt":
        from waerhouse.winproc import hidden_kwargs

        kwargs.update(hidden_kwargs())
    proc = subprocess.run(
        ["git", "-c", "user.name=Waerhouse swarm", "-c", "user.email=swarm@waerhouse.local",
         "-c", "core.hooksPath=" + os.devnull, "-C", str(repo), *args],
        input=stdin, capture_output=True, text=True, timeout=timeout, check=False, **kwargs,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


class RepoTarget:
    """A new branch in a separate worktree, plus one scratch worktree per worker. Only our own temp folders are ever
    removed; the branch stays."""

    def __init__(self, repo_path: str, work_root: Path, swarm_id: str, git=run_git):
        self.repo = Path(repo_path).expanduser()
        self.root = Path(work_root)
        self.branch = f"waerhouse/swarm-{swarm_id}"
        self.integration = self.root / "integration"
        self.git = git
        self.workers: list[Path] = []

    def open(self) -> str:
        """'' when ready, else why not."""
        if not self.repo.is_dir():
            return "that folder does not exist"
        code, out = self.git(self.repo, ["rev-parse", "--show-toplevel"])
        if code != 0:
            return "that folder is not a git repository"
        self.repo = Path(out.strip().splitlines()[0])
        code, _out = self.git(self.repo, ["rev-parse", "--verify", "HEAD"])
        if code != 0:
            return "the repository has no commits yet"
        self.root.mkdir(parents=True, exist_ok=True)
        code, out = self.git(self.repo, ["worktree", "add", "-b", self.branch, str(self.integration), "HEAD"])
        if code != 0:
            return f"could not make the swarm branch ({out.strip()[:200]})"
        return ""

    def worker_tree(self, n: int) -> Path:
        path = self.root / f"w{n}"
        code, out = self.git(self.repo, ["worktree", "add", "--detach", str(path), self.branch])
        if code != 0:
            raise RuntimeError(f"worktree failed: {out.strip()[:200]}")
        self.workers.append(path)
        return path

    @staticmethod
    def write_files(folder: Path, files: list[dict]) -> list[str]:
        """Write worker files inside its folder only. Returns the relative paths written."""
        written = []
        for item in files or []:
            rel = str(item.get("path") or "")
            target = resolve_inside(Path(folder), rel)  # raises PathRejected for an escape
            if ".git" in Path(rel.replace("\\", "/")).parts:
                raise PathRejected("git internals")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(item.get("content") or ""), encoding="utf-8")
            written.append(rel)
        return written

    def diff(self, folder: Path) -> str:
        """Source changes only. A compile check's bytecode is not part of the patch."""
        self.git(folder, ["add", "-A"])
        # A compile check writes bytecode beside the source. It is not part of the change.
        self.git(folder, ["reset", "-q", "--", ":(glob)**/*.pyc"])
        _code, out = self.git(folder, ["diff", "--cached", "--binary"])
        return out

    def apply(self, diff: str) -> str:
        """'' when the diff went onto the integration branch, else why not."""
        if not diff.strip():
            return "empty diff"
        code, out = self.git(self.integration, ["apply", "--3way", "--index", "-"], stdin=diff)
        return "" if code == 0 else (out.strip()[:200] or "did not apply")

    def changed(self) -> list[str]:
        _code, out = self.git(self.integration, ["diff", "--cached", "--name-only"])
        return [line for line in out.splitlines() if line.strip()]

    def commit(self, message: str) -> bool:
        if not self.changed():
            return False
        code, _out = self.git(self.integration, ["commit", "-q", "--no-verify", "-m", message])
        return code == 0

    def _remove(self, path: Path) -> None:
        try:
            path.resolve().relative_to(self.root.resolve())
        except ValueError:
            return  # never anything outside our own temp folder
        self.git(self.repo, ["worktree", "remove", "--force", str(path)])

    def cleanup(self, keep_integration: bool = False) -> None:
        for path in list(self.workers):
            self._remove(path)
        self.workers.clear()
        if not keep_integration:
            self._remove(self.integration)
        self.git(self.repo, ["worktree", "prune"])
