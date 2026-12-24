"""LoRA fine-tune. WSL2 + ROCm + PEFT is the default. Vulkan is the fallback.

Both backends take the GPU through lab:train, so the managed llama-server is
stopped first. DirectML and AMD PyTorch-on-Windows are not offered.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from waerhouse.lab import wsl
from waerhouse.lab.jobs import (
    LabError,
    ensure_disk,
    is_cancelled,
    load_job,
    new_job,
    prepare_resume,
    rough_estimates,
    start_job,
    update_job,
)
from waerhouse.lab.proc import run
from waerhouse.paths import data_dir

QVAC_VULKAN = {
    "name": "llama-finetune-lora",
    "version": "b7349",
    "url": "https://github.com/tetherto/qvac-fabric-llm.cpp/releases/download/b7349/llama-b7349-bin-win-vulkan-x64.zip",
    "license": "MIT",
    "size_bytes": 56547881,
    "sha256": "eb52db3cee6937edbf727a1ecf9a2eb9204e0a13c14c7e4ba78c83815d81d0bc",
}
# Redirects are followed only over https and only to these hosts, at most 5 hops.
_VULKAN_HOSTS = {"github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"}
_VULKAN_HOPS = 5
_VULKAN_UNPACK_CAP = 1_500_000_000

_HELP: dict = {}
_LOSS = re.compile(r"(?i)\bloss[=:\s]+([0-9]*\.?[0-9]+(?:e-?[0-9]+)?)")
_STEP = re.compile(r"(?i)\bstep[=:\s]+(\d+)")
_CKPT = re.compile(r"(?i)\bcheckpoint[=:\s]+(\S+)")
_NOT_OFFERED = "DirectML is not offered. AMD PyTorch on Windows is not offered."


def hparams_from(values: dict | None = None) -> dict:
    raw = dict(values or {})

    def num(key, default, lo, hi, cast):
        try:
            value = cast(raw.get(key) if raw.get(key) is not None else default)
        except (TypeError, ValueError):
            value = cast(default)
        if value < lo:
            return lo
        if value > hi:
            return hi
        return value

    modules = raw.get("modules") or ["attention", "ffn"]
    if isinstance(modules, str):
        modules = [part.strip() for part in modules.split(",") if part.strip()]
    modules = [part for part in modules if part in {"attention", "ffn"}] or ["attention", "ffn"]
    return {
        "epochs": int(num("epochs", 1, 1, 100, int)),
        "lr": float(num("lr", 1e-5, 1e-8, 1e-2, float)),
        "batch": int(num("batch", 1, 1, 8, int)),
        "ubatch": int(num("ubatch", 1, 1, 8, int)),
        "ctx": int(num("ctx", 256, 64, 8192, int)),
        "rank": int(num("rank", 8, 1, 256, int)),
        "warmup": int(num("warmup", 0, 0, 1000, int)),
        "modules": modules,
    }


def validate_dataset(path) -> int:
    """JSONL chat rows. Anything else is a plain error. The file is not copied into the log."""
    file = Path(path)
    if not file.is_file():
        raise LabError("Pick a JSONL dataset file.")
    try:
        raw = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise LabError("The dataset could not be read.") from exc
    saw_user = False
    saw_assistant = False
    count = 0
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise LabError(f"Line {line_no} is not a JSON object. Fix the dataset and try again.") from exc
        messages = obj.get("messages") if isinstance(obj, dict) else None
        if not isinstance(messages, list) or not messages:
            raise LabError(f"Line {line_no} needs a messages list. Fix the dataset and try again.")
        for message in messages:
            if not isinstance(message, dict):
                raise LabError(f"Line {line_no} has a bad message. Fix the dataset and try again.")
            role = str(message.get("role") or "")
            # tool rows and an assistant's tool_calls row (OpenAI / Gemma chat-messages format) come from eval chats
            if role not in {"system", "user", "assistant", "tool"} or not isinstance(message.get("content"), str):
                raise LabError(f"Line {line_no} needs system, user, or assistant text. Fix the dataset and try again.")
            calls = message.get("tool_calls")
            if calls is not None and (role != "assistant" or not isinstance(calls, list)):
                raise LabError(f"Line {line_no} has a bad tool call. Fix the dataset and try again.")
            if role == "user":
                saw_user = True
            if role == "assistant":
                saw_assistant = True
        count += 1
    if count < 1 or not saw_user or not saw_assistant:
        raise LabError("The dataset needs at least one user turn and one assistant turn.")
    return count


def parse_progress(line: str) -> dict:
    text = str(line or "")
    found = {}
    loss = _LOSS.search(text)
    if loss:
        try:
            found["loss"] = float(loss.group(1))
        except ValueError:
            pass
    step = _STEP.search(text)
    if step:
        found["step"] = int(step.group(1))
    checkpoint = _CKPT.search(text)
    if checkpoint:
        found["checkpoint"] = checkpoint.group(1)
    return found


def choose_backend(preference: str, *, wsl_ok: bool, wsl_reason: str = "", vulkan_exe: str = "", distro: str = "") -> dict:
    """auto = WSL when the preflight passed, otherwise Vulkan. A user can force either."""
    choice = str(preference or "auto").strip().lower()
    if choice not in {"auto", "wsl", "vulkan"}:
        choice = "auto"
    exe = str(vulkan_exe or "").strip()
    if choice == "vulkan":
        if exe:
            return {"ok": True, "backend": "vulkan", "exe": exe, "distro": "",
                    "reason": "You picked Vulkan. llama-finetune-lora will run. " + _NOT_OFFERED}
        return {"ok": False, "backend": "", "exe": "", "distro": "",
                "reason": "You picked Vulkan, and llama-finetune-lora was not found. " + _NOT_OFFERED}
    if wsl_ok and choice in {"auto", "wsl"}:
        return {
            "ok": True,
            "backend": "wsl",
            "exe": "",
            "distro": distro,
            "reason": "WSL2 with Linux ROCm and PEFT will run. It is the default because it is the full LoRA stack on this PC. " + _NOT_OFFERED,
        }
    reason = wsl_reason or "WSL preflight did not pass."
    if exe:
        return {
            "ok": True,
            "backend": "vulkan",
            "exe": exe,
            "distro": "",
            "reason": f"WSL preflight did not pass ({reason}). Vulkan is the fallback. " + _NOT_OFFERED,
        }
    return {
        "ok": False,
        "backend": "",
        "exe": "",
        "distro": "",
        "reason": f"{reason} llama-finetune-lora was not found, so fine-tune cannot start. " + _NOT_OFFERED,
    }


def find_finetune(settings: dict | None = None, root: str | Path | None = None) -> str:
    """llama-finetune-lora next to the llama.cpp server, or the settings path."""
    settings = dict(settings or {})
    override = str(settings.get("lab_finetune_exe") or "").strip()
    if override:
        path = Path(override)
        if path.is_file() and path.name.lower() in {"llama-finetune-lora", "llama-finetune-lora.exe"}:
            return str(path)
    name = "llama-finetune-lora.exe" if os.name == "nt" else "llama-finetune-lora"
    folders: list[Path] = []
    if root:
        folders.append(Path(root))
    try:
        from waerhouse.providers.llamacpp_server import find_server_exe

        exe = find_server_exe()
        if exe:
            folders.append(Path(exe).resolve().parent)
            folders.append(Path(exe).resolve().parent.parent)
    except Exception:
        pass
    try:
        from waerhouse.providers.llamacpp import default_launch_dir

        folders.append(Path(default_launch_dir()))
    except Exception:
        pass
    seen = set()
    for folder in folders:
        key = str(folder)
        if key in seen:
            continue
        seen.add(key)
        direct = folder / name
        if direct.is_file():
            return str(direct)
        try:
            for found in folder.glob("*/" + name):
                if found.is_file():
                    return str(found)
        except OSError:
            continue
    return ""


def probe_finetune(exe: str, *, run=None) -> dict:
    """`--help` once. A failed probe is not cached."""
    path = Path(exe)
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return {"ok": False, "assistant_loss_only": False}
    key = (str(path), int(stamp))
    cached = _HELP.get(key)
    if cached is not None:
        return dict(cached)
    text = ""
    try:
        if run is None:
            import subprocess

            from waerhouse.winproc import hidden_kwargs

            proc = subprocess.run(
                [str(path), "--help"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=10,
                stdin=subprocess.DEVNULL,
                **hidden_kwargs(),
            )
            text = (proc.stdout or "") + (proc.stderr or "")
        else:
            proc = run([str(path), "--help"])
            text = str(getattr(proc, "stdout", "") or "") + str(getattr(proc, "stderr", "") or "")
    except Exception:
        text = ""
    if not str(text).strip():
        return {"ok": False, "assistant_loss_only": False}
    flags = {"ok": True, "assistant_loss_only": "assistant-loss-only" in text.lower()}
    _HELP[key] = flags
    return dict(flags)


def clear_help_cache() -> None:
    _HELP.clear()


def folder_model(model: str) -> tuple[str, str]:
    """(gguf path, folder alias). An Ollama tag is canonicalized, or it is an error."""
    from waerhouse.localgen.models import models_dir
    from waerhouse.providers.llamacpp_server import resolve_model

    name = str(model or "").strip()
    if not name:
        raise LabError("Pick a GGUF from the models folder.")
    launch = resolve_model(name)
    if launch is None or not getattr(launch, "gguf", ""):
        raise LabError(f"{name} is not a GGUF in the models folder.")
    root = (models_dir() / "gguf").resolve()
    try:
        path = Path(launch.gguf).resolve()
    except OSError as exc:
        raise LabError(f"{name} is not a GGUF in the models folder.") from exc
    if path.parent != root and root not in path.parents:
        raise LabError(f"{name} is not a GGUF in the models folder. Copy it on the Models tab first.")
    alias = str(getattr(launch, "alias", "") or path.stem)
    return str(path), alias


def vulkan_argv(exe: str, model_path: str, dataset: str, out_dir: str, hparams: dict, *,
                assistant_loss_only: bool = False, checkpoint: str = "") -> list[str]:
    argv = [
        str(exe), "-m", str(model_path), "-f", str(dataset),
        "-fa", "off", "-ngl", "99",
        "-c", str(int(hparams["ctx"])),
        "-b", str(int(hparams["batch"])),
        "-ub", str(int(hparams["ubatch"])),
        "--lr", str(hparams["lr"]),
        "--epochs", str(int(hparams["epochs"])),
        "--lora-rank", str(int(hparams["rank"])),
        "--lora-out", str(out_dir),
    ]
    if assistant_loss_only:
        argv.append("--assistant-loss-only")
    modules = ",".join(hparams.get("modules") or [])
    if modules:
        argv += ["--lora-modules", modules]
    if checkpoint:
        argv += ["--resume", str(checkpoint)]
    return argv


def vulkan_card() -> str:
    """The confirm text for the named QVAC Windows Vulkan download."""
    item = QVAC_VULKAN
    size_mb = int(item["size_bytes"] / 1_000_000)
    return "\n".join((
        "Download the named QVAC fabric Windows Vulkan build (llama-finetune-lora and its libraries).",
        f"Name: {item['name']}",
        f"Version: {item['version']}",
        f"URL: {item['url']}",
        f"SHA-256: {item['sha256']}",
        f"License: {item['license']}",
        f"Size: about {size_mb} MB. The whole zip is unpacked into a versioned Lab tools folder.",
        "The download is checked against that SHA-256 and thrown away if it does not match.",
        "Nothing is downloaded until you confirm.",
    ))


def _zip_slip(name: str) -> bool:
    text = str(name or "").replace("\\", "/")
    if not text or text.startswith("/") or (len(text) >= 2 and text[1] == ":"):
        return True
    parts = [part for part in text.split("/") if part not in {"", "."}]
    return any(part == ".." for part in parts)


def _vulkan_member_ok(info) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode not in (0o120000, 0o060000, 0o020000, 0o010000, 0o140000)


def _unpack_vulkan(blob: bytes, target: Path) -> Path:
    """Unpack the whole zip into the empty folder `target`. Returns the trainer path inside it."""
    import io
    import zipfile

    try:
        archive = zipfile.ZipFile(io.BytesIO(bytes(blob)))
    except zipfile.BadZipFile as exc:
        raise LabError("The Vulkan download was not a zip. Nothing was saved.") from exc
    want = "llama-finetune-lora.exe" if os.name == "nt" else "llama-finetune-lora"
    root = target.resolve()
    seen: set[str] = set()
    total = 0
    plan = []
    trainers = []
    for info in archive.infolist():
        if _zip_slip(info.filename) or not _vulkan_member_ok(info):
            raise LabError("The Vulkan zip has an unsafe path. Nothing was saved.")
        name = info.filename.replace("\\", "/").strip("/")
        if info.is_dir():
            continue
        key = name.lower()
        if key in seen:
            raise LabError("The Vulkan zip lists a file twice. Nothing was saved.")
        seen.add(key)
        total += int(info.file_size)
        if total > _VULKAN_UNPACK_CAP:
            raise LabError("The Vulkan zip unpacks larger than expected. Nothing was saved.")
        dest = (root / name).resolve()
        if root != dest and root not in dest.parents:
            raise LabError("The Vulkan zip has an unsafe path. Nothing was saved.")
        plan.append((info, dest))
        if name.rsplit("/", 1)[-1].lower() in {"llama-finetune-lora.exe", "llama-finetune-lora"}:
            trainers.append(dest)
    chosen = next((item for item in trainers if item.name.lower() == want), None)
    if chosen is None:
        if len(trainers) != 1:
            raise LabError("The Vulkan zip does not contain llama-finetune-lora. Nothing was saved.")
        chosen = trainers[0]
    for info, dest in plan:
        if dest.exists():
            raise LabError("The Vulkan zip would overwrite a file. Nothing was saved.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with archive.open(info) as src, open(dest, "xb") as out:
            while True:
                block = src.read(1024 * 1024)
                if not block:
                    break
                written += len(block)
                if written > int(info.file_size) or written > _VULKAN_UNPACK_CAP:
                    raise LabError("The Vulkan zip unpacks larger than expected. Nothing was saved.")
                out.write(block)
    return chosen


def _vulkan_blob_ok(data) -> bytes:
    """Exactly the pinned size and SHA-256, or LabError."""
    import hashlib

    if not isinstance(data, (bytes, bytearray)) or not data:
        raise LabError("The Vulkan download came back empty. Nothing was saved.")
    blob = bytes(data)
    if len(blob) != int(QVAC_VULKAN["size_bytes"]):
        raise LabError("The Vulkan download is not the expected size. Nothing was saved.")
    if hashlib.sha256(blob).hexdigest() != str(QVAC_VULKAN["sha256"]).lower():
        raise LabError("The Vulkan download did not match its SHA-256. Nothing was saved.")
    return blob


def _vulkan_hop_ok(url: str) -> bool:
    from urllib.parse import urlsplit

    parts = urlsplit(str(url))
    return parts.scheme == "https" and (parts.hostname or "").lower() in _VULKAN_HOSTS and not parts.username


def fetch_vulkan(url: str) -> bytes:
    """HTTPS GET of the pinned release. Follows at most 5 redirects, https and the GitHub hosts only."""
    pinned = str(QVAC_VULKAN["url"])
    if str(url) != pinned or not _vulkan_hop_ok(pinned):
        raise LabError("The Vulkan download URL does not match the pinned release. Nothing was saved.")
    import urllib.error
    import urllib.request
    from urllib.parse import urljoin

    cap = int(QVAC_VULKAN["size_bytes"])

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    current = pinned
    for _hop in range(_VULKAN_HOPS + 1):
        request = urllib.request.Request(current, headers={"User-Agent": "waerhouse"})
        try:
            with opener.open(request, timeout=60) as resp:
                length = resp.headers.get("Content-Length")
                if length is not None:
                    try:
                        if int(length) != cap:
                            raise LabError("The Vulkan download is not the expected size. Nothing was saved.")
                    except ValueError:
                        pass
                chunks = []
                total = 0
                while True:
                    block = resp.read(64 * 1024)
                    if not block:
                        break
                    total += len(block)
                    if total > cap:
                        raise LabError("The Vulkan download is larger than expected. Nothing was saved.")
                    chunks.append(block)
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                target = urljoin(current, str(exc.headers.get("Location") or "")) if exc.headers else ""
                if not target or not _vulkan_hop_ok(target):
                    raise LabError("The Vulkan download was redirected somewhere that is not allowed. Nothing was saved.") from exc
                current = target
                continue
            raise LabError("The Vulkan download failed. Nothing was saved.") from exc
        except LabError:
            raise
        except Exception as exc:
            raise LabError("The Vulkan download failed. Nothing was saved.") from exc
        data = b"".join(chunks)
        if not data:
            raise LabError("The Vulkan download came back empty. Nothing was saved.")
        return data
    raise LabError("The Vulkan download was redirected too many times. Nothing was saved.")


def download_vulkan(dest_dir: str | Path, *, confirmed: bool, fetch=None) -> Path:
    """Fetch the pinned release after confirm, check size and SHA-256, unpack the whole zip into
    `<dest_dir>/vulkan-<version>` (built as a .part folder, then renamed). Never overwrites."""
    import shutil

    if confirmed is not True:
        raise LabError("The Vulkan download was not confirmed. Nothing was downloaded.")
    folder = Path(dest_dir)
    folder.mkdir(parents=True, exist_ok=True)
    label = "vulkan-" + "".join(ch for ch in str(QVAC_VULKAN["version"]) if ch.isalnum() or ch in ".-_")
    final = folder / label
    partial = folder / (label + ".part")
    if final.exists():
        raise LabError(f"{final.name} is already there. Nothing was replaced.")
    getter = fetch if fetch is not None else fetch_vulkan
    try:
        data = getter(QVAC_VULKAN["url"])
    except LabError:
        raise
    except Exception as exc:
        raise LabError("The Vulkan download failed. Nothing was saved.") from exc
    blob = _vulkan_blob_ok(data)
    if partial.exists():
        shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        exe_part = _unpack_vulkan(blob, partial)
        relative = exe_part.resolve().relative_to(partial.resolve())
        if final.exists():
            raise LabError(f"{final.name} is already there. Nothing was replaced.")
        os.rename(partial, final)
    except LabError:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(partial, ignore_errors=True)
        raise LabError(f"Could not save {final.name}. Nothing was replaced.") from exc
    exe = final / relative
    try:
        from waerhouse.store import Store

        Store().save_settings({"lab_finetune_exe": str(exe)})
    except Exception as exc:
        raise LabError("The trainer was saved, but the setting could not be written.") from exc
    return exe


def vram_warning(hparams: dict, base_name: str = "") -> str:
    ctx = int(hparams.get("ctx") or 256)
    label = str(base_name or "")
    if ctx > 1024 or "32b" in label.lower() or "70b" in label.lower():
        return "This is larger than the 8B, context 256 design point. It may not fit in 24 GB. This is a warning, not a measurement."
    return ""


def _settings() -> dict:
    try:
        from waerhouse.store import Store

        return dict(Store().settings() or {})
    except Exception:
        return {}


def _adapter_dir(job_id: str) -> Path:
    path = data_dir() / "lab" / "adapters" / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _checkpoint_dir(job_id: str) -> Path:
    path = data_dir() / "lab" / "jobs" / job_id / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_argv(job: dict, *, translate=None, help_run=None, wsl_run=None) -> list[str]:
    """The child argv for a train job. Windows paths go through wslpath on the WSL backend."""
    backend = str(job.get("backend") or "")
    hparams = hparams_from(job.get("params") or {})
    paths = dict(job.get("paths") or {})
    dataset = str(paths.get("dataset") or "")
    checkpoint = str(job.get("checkpoint") or "")
    out = str(paths.get("adapter") or "")
    if backend == "vulkan":
        exe = str(paths.get("exe") or "")
        model_path = str(paths.get("gguf") or "")
        flags = probe_finetune(exe, run=help_run) if exe else {"assistant_loss_only": False}
        return vulkan_argv(
            exe, model_path, dataset, out, hparams,
            assistant_loss_only=bool(flags.get("assistant_loss_only")),
            checkpoint=checkpoint,
        )
    distro = str(paths.get("distro") or "")
    base = str(paths.get("base") or "")

    def convert(windows_path: str) -> str:
        if translate is not None:
            return translate(windows_path, distro)
        return wsl.wslpath(windows_path, distro, wsl_run or wsl._run_default)

    script = convert(str(wsl.driver_path()))
    base_linux = convert(base)
    data_linux = convert(dataset)
    out_linux = convert(out)
    ckpt_linux = convert(checkpoint) if checkpoint else ""
    merge_out = ""
    if job.get("params", {}).get("export") and paths.get("merge_out"):
        merge_out = convert(str(paths.get("merge_out")))
    return wsl.train_argv(
        distro, script,
        base=base_linux, dataset=data_linux, out=out_linux,
        checkpoint=ckpt_linux, hparams=hparams, merge_out=merge_out,
    )


def _watch(job_id: str, rows: int):
    def on_line(line: str) -> None:
        info = parse_progress(line)
        fields = {}
        if "loss" in info:
            fields["loss"] = info["loss"]
        if "checkpoint" in info and Path(info["checkpoint"]).exists():
            fields["checkpoint"] = info["checkpoint"]
        if "step" in info and rows:
            fields["progress"] = min(0.99, float(info["step"]) / float(max(rows, 1)))
        if fields:
            try:
                update_job(job_id, **fields)
            except LabError:
                pass
        try:
            from waerhouse.gpu_scheduler import get_scheduler

            get_scheduler().touch()
        except Exception:
            pass

    return on_line


def start_train(base: str, dataset: str, *, preference: str = "auto", hparams: dict | None = None,
                export: bool = False, spawn=None, preflight_result: dict | None = None,
                translate=None, help_run=None, wsl_run=None, settings: dict | None = None) -> dict:
    """Validate, pick a backend, then queue lab:train. A bad dataset starts nothing."""
    rows = validate_dataset(dataset)
    hp = hparams_from(hparams)
    cfg = dict(settings or _settings())
    checked = preflight_result
    if checked is None:
        checked = wsl.preflight(str(cfg.get("lab_wsl_distro") or ""), run=wsl_run)
    exe = find_finetune(cfg)
    decision = choose_backend(
        preference,
        wsl_ok=bool(checked.get("ok")),
        wsl_reason=str(checked.get("reason") or ""),
        vulkan_exe=exe,
        distro=str(checked.get("distro") or ""),
    )
    if not decision["ok"]:
        raise LabError(decision["reason"])
    estimates = rough_estimates("train", ctx=hp["ctx"])
    warning = vram_warning(hp, Path(base).name)
    if warning:
        estimates = dict(estimates)
        estimates["warning"] = warning
    ensure_disk(data_dir(), float(estimates["disk_gb"]))
    backend = decision["backend"]
    paths = {"dataset": str(dataset)}
    names = []
    if backend == "vulkan":
        gguf, alias = folder_model(base)
        paths["gguf"] = gguf
        paths["exe"] = decision["exe"]
        names = [alias]
    else:
        folder = Path(base)
        if not folder.is_dir():
            raise LabError("WSL training needs a Hugging Face or safetensors folder, not a GGUF.")
        paths["base"] = str(folder)
        paths["distro"] = decision["distro"]
        names = [folder.name]
    job = new_job(
        "train",
        names=names,
        estimates=estimates,
        backend=backend,
        gpu=True,
        scheduler_key="lab:train",
        params={**hp, "export": bool(export), "preference": preference},
        paths=paths,
    )
    adapter = _adapter_dir(job["id"])
    paths = dict(job.get("paths") or {})
    paths["adapter"] = str(adapter)
    paths["checkpoints"] = str(_checkpoint_dir(job["id"]))
    if export:
        paths["merge_out"] = str(data_dir() / "lab" / "merges" / job["id"])
    job["paths"] = paths

    def fn(live):
        if is_cancelled(live["id"]):
            return
        current = load_job(live["id"]) or job
        argv = build_argv(current, translate=translate, help_run=help_run, wsl_run=wsl_run)
        run(argv, spawn=spawn, job_id=live["id"], on_line=_watch(live["id"], rows))
        if is_cancelled(live["id"]):
            return
        latest = load_job(live["id"]) or {}
        if not latest.get("checkpoint"):
            ckpt = Path(paths["checkpoints"])
            if ckpt.exists():
                update_job(live["id"], checkpoint=str(ckpt))

    return start_job(job, fn, scheduler_key="lab:train")


def resume_train(job_id: str, *, spawn=None, translate=None, help_run=None, wsl_run=None) -> dict:
    """Queue the same train again. The argv includes the checkpoint path."""
    job = prepare_resume(job_id)
    dataset = str((job.get("paths") or {}).get("dataset") or "")
    if dataset:
        validate_dataset(dataset)

    def fn(live):
        if is_cancelled(live["id"]):
            return
        current = load_job(live["id"]) or job
        argv = build_argv(current, translate=translate, help_run=help_run, wsl_run=wsl_run)
        run(argv, spawn=spawn, job_id=live["id"], on_line=_watch(live["id"], 1))

    return start_job(job, fn, scheduler_key="lab:train")
