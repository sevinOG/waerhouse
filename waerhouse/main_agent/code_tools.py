"""Read-only inspection of this Waerhouse checkout, plus four fixed checks.

No writes, no patches, no shell. Paths stay inside the checkout and skip secrets.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from waerhouse import paths
from waerhouse.main_agent.tools import _audit, _gate, _refuse
from waerhouse.tools import builtin
from waerhouse.tools.builtin import PathRejected, resolve_inside
from waerhouse.tools.registry import Tool, ToolResult, register
from waerhouse.workspace import is_legacy_eche_path

READ_BYTES = 100 * 1024
GREP_HITS = 200
GREP_FILE = 2 * 1024 * 1024
CHECK_TIMEOUT = 300
_WORDS = ("token", "credential", "password")


def source_root() -> Path | None:
    """The repo that contains this package. None when this is not a source checkout."""
    root = paths.package_dir().parent
    if (root / ".git").exists() and (root / "waerhouse").is_dir():
        return root.resolve()
    return None


def _noted(context, event: str, *, required: bool, **fields) -> bool:
    return _audit(context, event, required=required, **fields)


def _open(context, event: str) -> tuple[Path | None, ToolResult | None]:
    denied = _gate(context, workspace=False)
    if denied is not None:
        _noted(context, event, required=False, outcome="refused")
        return None, denied
    root = source_root()
    if root is None:
        _noted(context, event, required=False, outcome="refused")
        return None, _refuse("This is not a source checkout.")
    return root, None


def _bad_name(part: str) -> bool:
    name = str(part or "").lower()
    if not name or name in {".", ".."}:
        return name == ".."
    if name == ".git" or name.endswith(".dpapi.json") or name.endswith(".key") or name.endswith(".pem"):
        return True
    if name.startswith("secrets") or name.startswith(".env"):
        return True
    return any(word in name for word in _WORDS)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _denied(root: Path, raw: str, path: Path | None = None) -> bool:
    parts = Path(str(raw or "").replace("\\", "/")).parts
    if any(_bad_name(part) for part in parts):
        return True
    if path is None:
        return False
    try:
        rel = path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return True
    if any(_bad_name(part) for part in rel.parts):
        return True
    try:
        home = paths.data_dir().resolve()
    except OSError:
        home = paths.data_dir()
    if path.resolve() == home or _inside(path, home):
        return True
    if is_legacy_eche_path(path):
        return True
    return False


def _resolve(root: Path, raw: str) -> Path:
    return resolve_inside(root, str(raw or "").strip() or ".", locked=True)


def _unavailable() -> ToolResult:
    return _refuse("That path is not available.")


def _binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\x00" in handle.read(8192)
    except OSError:
        return True


def tool_waerhouse_files_list(context, arguments) -> ToolResult:
    root, denied = _open(context, "waerhouse_files_list")
    if denied is not None:
        return denied
    raw = str((arguments or {}).get("path") or ".").strip() or "."
    try:
        path = _resolve(root, raw)
    except PathRejected:
        _noted(context, "waerhouse_files_list", required=False, outcome="refused")
        return _unavailable()
    if _denied(root, raw, path):
        _noted(context, "waerhouse_files_list", required=False, outcome="refused")
        return _unavailable()
    if not _noted(context, "waerhouse_files_list", required=True, outcome="listed"):
        return ToolResult(text="That could not be recorded. Details in logs.", declined=True, status="error")
    if not path.exists():
        return ToolResult(text="Folder not found.", status="error")
    if path.is_file():
        return ToolResult(text=path.name, ran=True, status="ok")
    names = []
    try:
        children = sorted(path.iterdir(), key=lambda item: item.name.lower())
    except OSError:
        return ToolResult(text="Folder not found.", status="error")
    for child in children:
        if _bad_name(child.name) or builtin._is_reparse(child):
            continue
        rel = str(Path(raw) / child.name).replace("\\", "/")
        try:
            resolved = _resolve(root, rel)
        except PathRejected:
            continue
        if _denied(root, rel, resolved):
            continue
        mark = "/" if child.is_dir() else ""
        names.append(child.name + mark)
        if len(names) >= 200:
            break
    return ToolResult(text="\n".join(names) or "(empty)", ran=True, status="ok")


def tool_waerhouse_files_read(context, arguments) -> ToolResult:
    root, denied = _open(context, "waerhouse_files_read")
    if denied is not None:
        return denied
    raw = str((arguments or {}).get("path") or "").strip()
    if not raw:
        return _refuse("Say which file to read.")
    try:
        offset = int((arguments or {}).get("offset") or 0)
    except (TypeError, ValueError):
        return _refuse("That offset is not a number.")
    if offset < 0:
        return _refuse("That offset is not a number.")
    try:
        path = _resolve(root, raw)
    except PathRejected:
        _noted(context, "waerhouse_files_read", required=False, outcome="refused")
        return _unavailable()
    if _denied(root, raw, path):
        _noted(context, "waerhouse_files_read", required=False, outcome="refused")
        return _unavailable()
    if not _noted(context, "waerhouse_files_read", required=True, outcome="read"):
        return ToolResult(text="That could not be recorded. Details in logs.", declined=True, status="error")
    if not path.is_file():
        return ToolResult(text="File not found.", status="error")
    if _binary(path):
        return _refuse("That file is binary.")
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(READ_BYTES + 1)
    except OSError:
        return ToolResult(text="File not found.", status="error")
    more = len(data) > READ_BYTES
    text = data[:READ_BYTES].decode("utf-8", errors="replace")
    if more:
        text += f"\n… more from offset {offset + READ_BYTES}"
    return ToolResult(text=text, ran=True, status="ok")


def _grep_files(root: Path, start: Path, raw: str):
    if start.is_file():
        yield start
        return
    for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
        dirnames[:] = [name for name in dirnames if not _bad_name(name)]
        for name in filenames:
            if _bad_name(name):
                continue
            path = Path(dirpath) / name
            if builtin._is_reparse(path):
                continue
            rel = str(path.resolve().relative_to(root.resolve())).replace("\\", "/") if _inside(path, root) else ""
            if not rel:
                continue
            try:
                resolved = _resolve(root, rel)
            except PathRejected:
                continue
            if _denied(root, rel, resolved):
                continue
            yield resolved


def tool_waerhouse_grep(context, arguments) -> ToolResult:
    root, denied = _open(context, "waerhouse_grep")
    if denied is not None:
        return denied
    pattern = str((arguments or {}).get("pattern") or "")
    if not pattern.strip():
        return _refuse("Say what to look for.")
    if len(pattern) > 200:
        return _refuse("That pattern is too long.")
    try:
        rx = re.compile(pattern)
    except re.error:
        return _refuse("That pattern is not a valid regex.")
    raw = str((arguments or {}).get("path") or ".").strip() or "."
    try:
        start = _resolve(root, raw)
    except PathRejected:
        _noted(context, "waerhouse_grep", required=False, outcome="refused")
        return _unavailable()
    if _denied(root, raw, start):
        _noted(context, "waerhouse_grep", required=False, outcome="refused")
        return _unavailable()
    if not _noted(context, "waerhouse_grep", required=True, outcome="searched"):
        return ToolResult(text="That could not be recorded. Details in logs.", declined=True, status="error")
    if not start.exists():
        return ToolResult(text="Folder not found.", status="error")
    if start.is_file() and _binary(start):
        return _refuse("That file is binary.")
    hits = []
    try:
        files = _grep_files(root, start, raw)
        for path in files:
            if len(hits) >= GREP_HITS:
                break
            try:
                if not path.is_file() or path.stat().st_size > GREP_FILE or _binary(path):
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = path.resolve().relative_to(root.resolve()).as_posix()
            for number, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{number}:{line[:200]}")
                    if len(hits) >= GREP_HITS:
                        break
    except OSError:
        return ToolResult(text="Folder not found.", status="error")
    return ToolResult(text="\n".join(hits) or "No matches.", ran=True, status="ok")


def check_argv(name: str, test_rel: str = "") -> list[str] | None:
    """The only commands Hero may run. `None` when `name` is not one of them."""
    if name == "pytest":
        argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        if test_rel:
            argv.append(test_rel)
        return argv
    if name == "git_status":
        return ["git", "status", "--short"]
    if name == "git_diff_stat":
        return ["git", "diff", "--stat"]
    if name == "git_log":
        return ["git", "log", "-n", "20", "--oneline"]
    return None


def _test_rel(root: Path, test_path: str) -> str | None:
    raw = str(test_path or "").strip()
    if not raw:
        return ""
    try:
        resolved = _resolve(root, raw)
    except PathRejected:
        return None
    tests = (root / "tests").resolve()
    if not _inside(resolved, tests):
        return None
    try:
        return resolved.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _clip(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…"


def tool_waerhouse_check(context, arguments) -> ToolResult:
    root, denied = _open(context, "waerhouse_check")
    if denied is not None:
        return denied
    name = str((arguments or {}).get("name") or "").strip()
    test_path = str((arguments or {}).get("test_path") or "")
    rel = ""
    if name == "pytest":
        rel = _test_rel(root, test_path)
        if rel is None:
            _noted(context, "waerhouse_check", required=False, name=name, outcome="refused")
            return _refuse("That test path is outside tests/.")
    argv = check_argv(name, rel if name == "pytest" else "")
    if argv is None:
        _noted(context, "waerhouse_check", required=False, name=name, outcome="refused")
        return _refuse("Unknown check.")
    card = "Run " + " ".join(argv)
    confirm = context.get("confirm")
    if not callable(confirm):
        _noted(context, "waerhouse_check", required=False, name=name, outcome="refused")
        return _refuse("That check needs a confirmation.")
    try:
        allowed = bool(confirm(card))
    except Exception:
        allowed = False
    if not allowed:
        _noted(context, "waerhouse_check", required=False, name=name, outcome="refused")
        return _refuse("That was not confirmed.")
    if not _noted(context, "waerhouse_check", required=True, name=name, test_path=rel, outcome="ran"):
        return ToolResult(text="The check was not started. Details in logs.", declined=True, status="error")
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    from waerhouse.winproc import hidden_kwargs

    try:
        proc = subprocess.run(
            argv,
            cwd=str(root),
            shell=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=CHECK_TIMEOUT,
            check=False,
            env=env,
            **hidden_kwargs(),  # no console window flashes on Windows
        )
    except subprocess.TimeoutExpired:
        return ToolResult(text="Timed out.", ran=True, status="error")
    except Exception:
        return ToolResult(text="The check failed. Details in logs.", ran=False, status="error")
    output = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return ToolResult(text=_clip(f"exit {proc.returncode}\n{output}".strip()), ran=True, status="ok")


def install() -> None:
    register(Tool(
        name="waerhouse_files_list",
        description="List files in this Waerhouse source checkout. Read-only. Secrets are skipped.",
        handler=tool_waerhouse_files_list,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
        },
    ))
    register(Tool(
        name="waerhouse_files_read",
        description="Read a text file in this Waerhouse source checkout. 100 KB at a time. Read-only.",
        handler=tool_waerhouse_files_read,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}},
            "required": ["path"],
        },
    ))
    register(Tool(
        name="waerhouse_grep",
        description="Search text in this Waerhouse source checkout. Read-only. At most 200 hits.",
        handler=tool_waerhouse_grep,
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
            "required": ["pattern"],
        },
    ))
    register(Tool(
        name="waerhouse_check",
        description="Run one fixed check in this checkout: pytest, git status, git diff --stat, or git log. Asks first.",
        handler=tool_waerhouse_check,
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": ["pytest", "git_status", "git_diff_stat", "git_log"]},
                "test_path": {"type": "string"},
            },
            "required": ["name"],
        },
    ))
