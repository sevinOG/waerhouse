"""Hero tools for Lab. Read status, or propose a job the owner confirms.

No tool starts a job without a confirm callback. There is no run-now tool.
"""

from __future__ import annotations

import json
from pathlib import Path

from waerhouse.tools.registry import Tool, ToolResult, register

_DROP = {"prompt", "prompts", "messages", "content", "dataset_text", "text", "key", "token", "secret", "password"}


def _refuse(text: str) -> ToolResult:
    return ToolResult(text=text, declined=True, status="not_allowed")


def _gate(context):
    from waerhouse.main_agent.tools import _gate as gate

    return gate(context, workspace=False)


def _noted(context, **fields) -> bool:
    from waerhouse.main_agent.tools import _audit

    return _audit(context, "lab_job", required=True, **fields)


def _path(value, label: str) -> str:
    text = str(value or "").strip()
    if not text or "\n" in text or "\r" in text or len(text) > 1024:
        raise ValueError(f"Pick a {label}.")
    return text


def _clean_args(arguments: dict) -> dict:
    return {str(key): value for key, value in dict(arguments or {}).items() if str(key) not in _DROP}


def tool_lab_list_jobs(context, arguments) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    if not _noted(context, action="list", outcome="read"):
        return ToolResult(text="Lab jobs could not be listed. Details in logs.", declined=True, status="error")
    from waerhouse.lab.jobs import list_jobs, public_job

    rows = [public_job(job) for job in list_jobs()]
    return ToolResult(text=json.dumps(rows, ensure_ascii=False), ran=True, status="ok")


def tool_lab_job_status(context, arguments) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    arguments = _clean_args(arguments)
    job_id = str(arguments.get("job_id") or "").strip()
    if not _noted(context, action="status", job_id=job_id, outcome="read"):
        return ToolResult(text="That job could not be read. Details in logs.", declined=True, status="error")
    from waerhouse.lab.jobs import load_job, public_job

    job = load_job(job_id)
    if job is None:
        return _refuse("No such job.")
    return ToolResult(text=json.dumps(public_job(job), ensure_ascii=False), ran=True, status="ok")


def _confirm(context, card: dict):
    confirm = context.get("confirm")
    if not callable(confirm):
        return False
    try:
        return bool(confirm(card))
    except Exception:
        return False


def _enqueue(context, card: dict) -> ToolResult:
    if not _noted(context, action="propose", kind=card.get("kind"), outcome="confirmed", backend=card.get("backend") or ""):
        return ToolResult(text="The job was not started. Details in logs.", declined=True, status="error")
    starter = context.get("enqueue")
    try:
        if callable(starter):
            job = dict(starter(card) or {})
        else:
            job = _start_real(card)
    except Exception as exc:
        return ToolResult(text=str(exc) or "The job did not start.", declined=True, status="error")
    job_id = str(job.get("id") or "")
    if not job_id:
        return ToolResult(text="The job did not start.", declined=True, status="error")
    return ToolResult(text=f"Lab job {job_id} queued.", ran=True, status="ok", meta={"job_id": job_id})


def _start_real(card: dict) -> dict:
    if card.get("confirmed") is not True:
        raise ValueError("Confirm this Lab job first. Nothing was started.")
    kind = str(card.get("kind") or "")
    paths = dict(card.get("paths") or {})
    if kind == "merge":
        from waerhouse.lab.merge import start_merge

        return start_merge(list(paths.get("models") or []), str(card.get("preset") or "linear"), card.get("yaml") or None, gpu=bool(card.get("gpu")))
    if kind == "quantize":
        from waerhouse.lab.quantize import start_quantize

        return start_quantize(str(paths.get("source") or ""), str(card.get("quant") or ""), str(paths.get("dest") or ""))
    if kind == "train":
        from waerhouse.lab.train import start_train

        return start_train(str(paths.get("base") or ""), str(paths.get("dataset") or ""), preference=str(card.get("preference") or "auto"))
    if kind == "eval":
        from waerhouse.lab.eval import start_eval

        return start_eval(str(paths.get("name_a") or ""), str(paths.get("name_b") or ""), str(paths.get("prompt_file") or ""))
    if kind == "adapter":
        from waerhouse.lab.adapters import start_adapter

        return start_adapter(
            str(card.get("action") or ""),
            str(paths.get("base") or ""),
            str(paths.get("dest") or ""),
            list(card.get("adapters") or []),
            quant=str(card.get("quant") or ""),
        )
    raise ValueError("Unknown Lab job.")


def _propose(context, card: dict) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    if not _confirm(context, card):
        return _refuse("That Lab job needs a confirmation.")
    started = dict(card)
    started["confirmed"] = True
    return _enqueue(context, started)


def tool_lab_propose_merge(context, arguments) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    arguments = _clean_args(arguments)
    try:
        models = [_path(item, "model folder") for item in list(arguments.get("models") or [])]
    except ValueError as exc:
        return _refuse(str(exc))
    if len(models) < 2:
        return _refuse("Add at least two model folders.")
    from waerhouse.lab.jobs import rough_estimates

    preset = str(arguments.get("preset") or "linear").strip().lower()
    card = {
        "kind": "merge",
        "names": [Path(item).name for item in models],
        "paths": {"models": models},
        "preset": preset,
        "estimates": rough_estimates("merge"),
        "backend": "gpu" if arguments.get("gpu") else "cpu",
        "gpu": bool(arguments.get("gpu")),
        "yaml": str(arguments.get("yaml") or ""),
    }
    return _propose(context, card)


def tool_lab_propose_quantize(context, arguments) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    arguments = _clean_args(arguments)
    try:
        source = _path(arguments.get("source"), "model folder")
        dest = _path(arguments.get("dest_name") or arguments.get("dest"), "GGUF file name")
    except ValueError as exc:
        return _refuse(str(exc))
    from waerhouse.lab.jobs import rough_estimates

    quant = str(arguments.get("quant") or "Q4_K_M")
    card = {
        "kind": "quantize",
        "names": [Path(source).name, dest],
        "paths": {"source": source, "dest": dest},
        "quant": quant,
        "estimates": rough_estimates("quantize", quant=quant),
        "backend": "cpu",
    }
    return _propose(context, card)


def tool_lab_propose_train(context, arguments) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    arguments = _clean_args(arguments)
    try:
        base = _path(arguments.get("base"), "base model")
        dataset = _path(arguments.get("dataset"), "dataset file")
    except ValueError as exc:
        return _refuse(str(exc))
    from waerhouse.lab.jobs import rough_estimates

    preference = str(arguments.get("preference") or "auto").strip().lower()
    if preference not in {"auto", "wsl", "vulkan"}:
        preference = "auto"
    backend = str(arguments.get("backend") or "").strip().lower()
    if backend not in {"wsl", "vulkan"}:
        backend = "vulkan" if preference == "vulkan" else "wsl"
    reason = (
        "WSL2 with Linux ROCm and PEFT will run. It is the default."
        if backend == "wsl"
        else "Vulkan llama-finetune-lora will run. It is the experimental fallback."
    )
    card = {
        "kind": "train",
        "names": [Path(base).name],
        "paths": {"base": base, "dataset": dataset},
        "preference": preference,
        "backend": backend,
        "experimental": True,
        "reason": reason + " DirectML is not offered. AMD PyTorch on Windows is not offered.",
        "estimates": rough_estimates("train"),
    }
    return _propose(context, card)


def tool_lab_propose_eval(context, arguments) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    arguments = _clean_args(arguments)
    try:
        name_a = _path(arguments.get("name_a"), "model")
        name_b = _path(arguments.get("name_b"), "model")
        prompt_file = _path(arguments.get("prompt_file"), "prompt file")
    except ValueError as exc:
        return _refuse(str(exc))
    from waerhouse.lab.jobs import rough_estimates

    card = {
        "kind": "eval",
        "names": [name_a, name_b],
        "paths": {"name_a": name_a, "name_b": name_b, "prompt_file": prompt_file},
        "estimates": rough_estimates("eval"),
        "backend": "runtime",
    }
    return _propose(context, card)


def tool_lab_propose_adapter(context, arguments) -> ToolResult:
    denied = _gate(context)
    if denied is not None:
        return denied
    arguments = _clean_args(arguments)
    action = str(arguments.get("action") or "").strip().lower()
    if action not in {"export", "merge"}:
        return _refuse("Pick export or merge.")
    try:
        base = _path(arguments.get("base"), "base model")
        dest = _path(arguments.get("dest_name") or arguments.get("dest"), "GGUF file name")
    except ValueError as exc:
        return _refuse(str(exc))
    raw_adapters = arguments.get("adapters")
    if raw_adapters is None and arguments.get("adapter"):
        raw_adapters = [{"path": arguments.get("adapter"), "scale": arguments.get("scale", 1)}]
    if not isinstance(raw_adapters, list) or not raw_adapters:
        return _refuse("Add an adapter.")
    clean = []
    for item in raw_adapters:
        if isinstance(item, str):
            item = {"path": item, "scale": 1}
        if not isinstance(item, dict):
            return _refuse("Each adapter needs a path and a scale.")
        try:
            path = _path(item.get("path"), "adapter")
        except ValueError as exc:
            return _refuse(str(exc))
        clean.append({"path": path, "scale": item.get("scale", 1)})
    from waerhouse.lab.jobs import rough_estimates

    card = {
        "kind": "adapter",
        "action": action,
        "names": [Path(base).name, Path(dest).name],
        "paths": {"base": base, "dest": dest},
        "adapters": clean,
        "quant": str(arguments.get("quant") or ""),
        "estimates": rough_estimates("adapter", quant=str(arguments.get("quant") or "").strip()),
        "backend": "cpu",
    }
    return _propose(context, card)


def install() -> None:
    register(Tool(
        name="lab_list_jobs",
        description="List Lab jobs: id, kind, status, progress, and error. No dataset or prompt text.",
        handler=tool_lab_list_jobs,
        parameters={"type": "object", "properties": {}},
    ))
    register(Tool(
        name="lab_job_status",
        description="Read one Lab job's status, progress, and error. No dataset or prompt text.",
        handler=tool_lab_job_status,
        parameters={
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    ))
    register(Tool(
        name="lab_propose_merge",
        description="Propose a merge of local Hugging Face folders. Starts only after the owner confirms.",
        handler=tool_lab_propose_merge,
        parameters={
            "type": "object",
            "properties": {
                "models": {"type": "array", "items": {"type": "string"}},
                "preset": {"type": "string"},
                "gpu": {"type": "boolean"},
            },
            "required": ["models"],
        },
    ))
    register(Tool(
        name="lab_propose_quantize",
        description="Propose a GGUF quantize into the models folder. Starts only after the owner confirms.",
        handler=tool_lab_propose_quantize,
        parameters={
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "quant": {"type": "string"},
                "dest_name": {"type": "string"},
            },
            "required": ["source", "dest_name"],
        },
    ))
    register(Tool(
        name="lab_propose_train",
        description="Propose an experimental LoRA fine-tune. Starts only after the owner confirms. WSL is the default.",
        handler=tool_lab_propose_train,
        parameters={
            "type": "object",
            "properties": {
                "base": {"type": "string"},
                "dataset": {"type": "string"},
                "preference": {"type": "string"},
                "backend": {"type": "string"},
            },
            "required": ["base", "dataset"],
        },
    ))
    register(Tool(
        name="lab_propose_eval",
        description="Propose an A/B eval of two local GGUF aliases. Starts only after the owner confirms.",
        handler=tool_lab_propose_eval,
        parameters={
            "type": "object",
            "properties": {
                "name_a": {"type": "string"},
                "name_b": {"type": "string"},
                "prompt_file": {"type": "string"},
            },
            "required": ["name_a", "name_b", "prompt_file"],
        },
    ))
    register(Tool(
        name="lab_propose_adapter",
        description="Propose exporting a LoRA adapter to GGUF, or merging adapters into a base. Starts only after the owner confirms.",
        handler=tool_lab_propose_adapter,
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "base": {"type": "string"},
                "dest_name": {"type": "string"},
                "adapters": {"type": "array"},
                "quant": {"type": "string"},
            },
            "required": ["action", "base", "dest_name", "adapters"],
        },
    ))
