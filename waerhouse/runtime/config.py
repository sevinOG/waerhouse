"""How the built-in llama-server is chosen and launched. The per-launch API key is never an argument here."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

_BACKENDS = ("auto", "vulkan", "hip")
_FLASH = ("on", "auto", "off")
_KV = ("f16", "q8_0", "q4_0")
_HELP_CACHE: dict[tuple[str, int], "ServerFlags"] = {}
# Bound at import so a test that replaces subprocess.Popen does not see this --help probe as a server start.
_REAL_POPEN = subprocess.Popen


@dataclass
class RuntimeConfig:
    backend: str = "auto"
    port: int = 8090
    ctx: int = 16384
    flash_attn: str = "on"
    kv_type: str = "q8_0"
    extra_dirs: list[str] | None = None
    import_ollama: bool = True
    hero_thinking: bool = False
    server_path: str = ""

    @classmethod
    def from_settings(cls, settings: dict | None) -> "RuntimeConfig":
        raw = apply_runtime_settings(dict(settings or {}))
        return cls(
            backend=raw["runtime_backend"],
            port=raw["runtime_port"],
            ctx=raw["runtime_ctx"],
            flash_attn=raw["runtime_flash_attn"],
            kv_type=raw["runtime_kv_type"],
            extra_dirs=list(raw["runtime_extra_dirs"]),
            import_ollama=raw["runtime_import_ollama"],
            hero_thinking=raw["hero_thinking"],
            server_path=str((settings or {}).get("server_path") or ""),
        )


def apply_link_settings(base: dict) -> dict:
    """Eche's opt-in to the runtime, and the provider values to put back when it is turned off."""
    if "eche_use_runtime" not in base or base.get("eche_use_runtime") is None:
        base["eche_use_runtime"] = False
    else:
        base["eche_use_runtime"] = _flag(base.get("eche_use_runtime"), False)
    prev = base.get("eche_runtime_previous")
    if not isinstance(prev, dict):
        prev = {}
    backend = str(prev.get("provider_backend") or "").strip().lower()
    if backend not in {"", "cloud", "ollama", "openrouter"}:
        backend = ""
    base["eche_runtime_previous"] = {
        "provider_backend": backend,
        "ollama_model": str(prev.get("ollama_model") or "").strip()[:200],
    }
    return base


def apply_runtime_settings(base: dict) -> dict:
    """Fill and clamp the runtime keys on a settings dict. Unknown values fall back to the defaults."""
    backend = str(base.get("runtime_backend") or "auto").strip().lower()
    base["runtime_backend"] = backend if backend in _BACKENDS else "auto"
    base["runtime_port"] = _clamp_int(base.get("runtime_port"), 8090, 1, 65535)
    base["runtime_ctx"] = _clamp_int(base.get("runtime_ctx"), 16384, 2048, 131072)
    flash = str(base.get("runtime_flash_attn") or "on").strip().lower()
    base["runtime_flash_attn"] = flash if flash in _FLASH else "on"
    kv = str(base.get("runtime_kv_type") or "q8_0").strip().lower()
    base["runtime_kv_type"] = kv if kv in _KV else "q8_0"
    base["runtime_extra_dirs"] = _dirs(base.get("runtime_extra_dirs"))
    if "runtime_import_ollama" not in base or base.get("runtime_import_ollama") is None:
        base["runtime_import_ollama"] = True
    else:
        base["runtime_import_ollama"] = _flag(base.get("runtime_import_ollama"), True)
    from waerhouse.providers.llamacpp_server import keep_alive_from_settings

    base["llamacpp_keep_alive_s"] = keep_alive_from_settings(base)
    base["hero_thinking"] = _flag(base.get("hero_thinking"), False)
    base["hero_bootstrap_done"] = _flag(base.get("hero_bootstrap_done"), False)
    base["hero_tabs_seen"] = _tabs_seen(base.get("hero_tabs_seen"))
    base["lab_finetune_exe"] = _lab_exe(base.get("lab_finetune_exe"))
    base["lab_wsl_distro"] = _lab_distro(base.get("lab_wsl_distro"))
    return base


def _clamp_int(value, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number))


def _lab_exe(value) -> str:
    text = str(value or "").replace("\r", "").replace("\n", "").strip()
    return text[:260]


def _lab_distro(value) -> str:
    text = str(value or "").replace("\r", "").replace("\n", "").strip()
    if any(ch in text for ch in "\\/;&|$`<>"):
        return ""
    return text[:64]


def _tabs_seen(value) -> list[str]:
    from waerhouse.main_agent.tab_guides import TABS

    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    seen: list[str] = []
    for item in items:
        name = str(item or "").strip().lower()
        if name in TABS and name not in seen:
            seen.append(name)
    return seen


def _flag(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value if value is not None else "").strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _dirs(value) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    out = []
    for item in items:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out


@dataclass(frozen=True)
class ServerFlags:
    """Which launch flags this llama-server build prints in --help."""

    fa: bool = False
    fa_value: bool = False
    ctk: bool = False
    ctv: bool = False
    jinja: bool = False
    no_webui: bool = False
    no_mmap: bool = False      # older builds: --no-mmap
    load_mode: bool = False    # newer builds (b12628+): --load-mode none replaced --no-mmap
    n_cpu_moe: bool = False    # --n-cpu-moe N: keep N MoE layers' experts on CPU
    cpu_moe: bool = False      # --cpu-moe: keep all MoE experts on CPU
    override_tensor: bool = False  # -ot / --override-tensor: regex tensor buffer overrides


def mmap_off_args(flags) -> list[str]:
    """The flag this build takes to read weights instead of mapping them; [] when it has none.

    b12628+ refuses ``--no-mmap`` as an invalid argument and exits before loading.
    """
    if getattr(flags, "no_mmap", False):
        return ["--no-mmap"]
    if getattr(flags, "load_mode", False):
        return ["--load-mode", "none"]
    return []

def moe_offload_args(plan, flags: ServerFlags) -> list[str]:
    """llama-server flags to keep MoE expert FFN tensors on CPU while attention/shared stay on GPU.

    Uses --n-cpu-moe / --cpu-moe when the probed binary supports them, and falls back to
    -ot regex overrides on builds where --n-cpu-moe is absent. Returns [] when no offload
    is needed or the binary supports neither flag.
    """
    if plan is None:
        return []
    n_cpu = int(getattr(plan, "n_cpu_moe", 0) or 0)
    if n_cpu <= 0:
        return []
    all_cpu = bool(getattr(plan, "all_experts_cpu", False))
    if all_cpu:
        if getattr(flags, "cpu_moe", False):
            return ["--cpu-moe"]
        if getattr(flags, "override_tensor", False):
            return ["-ot", "ffn_.*_exps=CPU"]
        if getattr(flags, "n_cpu_moe", False):
            return ["--n-cpu-moe", str(n_cpu)]
        return []
    if getattr(flags, "n_cpu_moe", False):
        return ["--n-cpu-moe", str(n_cpu)]
    if getattr(flags, "override_tensor", False):
        info = getattr(plan, "info", None)
        leading = max(0, int(getattr(info, "leading_dense_blocks", 0) or 0))
        layers = "|".join(str(idx) for idx in range(leading, leading + n_cpu))
        return ["-ot", f"blk\\.({layers})\\.ffn_.*_exps=CPU"]
    return []


def _help_run(argv, **kw):
    """`exe --help` through the real Popen, hidden, with a timeout. Not the test double."""
    extra = {key: kw[key] for key in ("creationflags", "startupinfo") if key in kw}
    proc = _REAL_POPEN(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **extra,
    )
    try:
        out, err = proc.communicate(timeout=kw.get("timeout", 10))
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def _fallback_flags() -> ServerFlags:
    """When --help can't be read: no optional flags, but --jinja stays on as it always was before the probe."""
    return ServerFlags(jinja=True)


def probe_flags(exe: str, *, run=None) -> ServerFlags:
    """Run `exe --help` once. Cached by path and mtime, but only when the probe worked.

    A failed or empty probe is not cached, so the next launch tries again. It means no optional flags except
    --jinja, which every supported llama-server build accepts.
    """
    path = Path(exe)
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return _fallback_flags()
    key = (str(path), int(stamp))
    cached = _HELP_CACHE.get(key)
    if cached is not None:
        return cached
    text = ""
    try:
        from waerhouse.winproc import hidden_kwargs

        proc = (run or _help_run)(
            [str(path), "--help"],
            capture_output=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
            **hidden_kwargs(),
        )
        text = (getattr(proc, "stdout", b"") or b"").decode("utf-8", "replace")
        text += (getattr(proc, "stderr", b"") or b"").decode("utf-8", "replace")
    except Exception:
        text = ""
    if not text.strip():
        return _fallback_flags()
    flags = _parse_help(text)
    if flags == ServerFlags():
        # Output that names none of the flags is not a real help page (a crash, a wrong binary). Retry later.
        return _fallback_flags()
    _HELP_CACHE[key] = flags
    return flags


def _parse_help(text: str) -> ServerFlags:
    low = text.lower()
    fa = "-fa" in low or "--flash-attn" in low
    fa_value = False
    if fa:
        fa_value = bool(re.search(r"(-fa|--flash-attn)\b[^\n]{0,48}(on\|off|\[on|auto)", low))
    return ServerFlags(
        fa=fa,
        fa_value=fa_value,
        ctk="-ctk" in low or "--cache-type-k" in low,
        ctv="-ctv" in low or "--cache-type-v" in low,
        jinja="--jinja" in low,
        no_webui="--no-webui" in low,
        no_mmap=bool(re.search(r"--no-mmap\b", low)),
        load_mode=bool(re.search(r"--load-mode\b", low)),
        n_cpu_moe=bool(re.search(r"--n-cpu-moe\b", low)),
        cpu_moe=bool(re.search(r"--cpu-moe\b", low)),
        override_tensor=bool(re.search(r"(?:^|[\s,])(-ot|--override-tensor)\b", low)),
    )


def no_mmap(ngl) -> bool:
    """Read a fully offloaded model instead of mapping it. Opt-in: ``WAERHOUSE_LLAMA_MMAP=off``.

    Mapping stays the default: every build supports it and the mapped pages
    are file cache Windows can drop.
    """
    if (os.environ.get("WAERHOUSE_LLAMA_MMAP") or "").strip().lower() not in ("0", "off", "false", "no"):
        return False
    try:
        return int(ngl) >= 99
    except (TypeError, ValueError):
        return False


def launch_args(launch, cfg: RuntimeConfig, flags: ServerFlags, *, port: int, ctx: int | None = None,
                ngl: int = 99, parallel: int = 1, fa_override: str | None = None,
                kv_override: str | None = None, moe_plan=None) -> list[str]:
    """argv after the executable. Never includes an API key.

    `-ctv` other than f16 is sent only when flash attention is actually turned on.
    """
    args = ["-m", launch.gguf]
    if getattr(launch, "mmproj", ""):
        args += ["--mmproj", launch.mmproj]
    context = int(ctx if ctx is not None else cfg.ctx)
    args += [
        "--alias", launch.alias,
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "-c", str(context),
        "-ngl", str(int(ngl)),
        "--parallel", str(max(1, int(parallel))),
    ]
    if no_mmap(ngl):
        args += mmap_off_args(flags)
    if flags.jinja:
        args.append("--jinja")
    fa = (fa_override if fa_override is not None else cfg.flash_attn).strip().lower()
    if fa not in _FLASH:
        fa = "on"
    kv = (kv_override if kv_override is not None else cfg.kv_type).strip().lower()
    if kv not in _KV:
        kv = "q8_0"
    fa_on = fa == "on" and flags.fa
    if flags.fa and fa != "off":
        if flags.fa_value:
            args += ["-fa", fa]
        else:
            args.append("-fa")
    # Quantized KV without flash attention is refused by current llama-server builds.
    kv_sent = kv if (fa_on or kv == "f16") else "f16"
    if flags.ctk:
        args += ["-ctk", kv_sent]
    if flags.ctv:
        args += ["-ctv", kv_sent]
    if flags.no_webui:
        args.append("--no-webui")
    if moe_plan is not None:
        args += moe_offload_args(moe_plan, flags)
    return args


def clear_help_cache() -> None:
    _HELP_CACHE.clear()
