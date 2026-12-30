"""LoRA driver for WSL. Invoked as `python3 wsl_peft.py ...`. Not imported by the Windows UI.

Torch, peft, and transformers are imported only when this file is executed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# When invoked as `python3 .../waerhouse/lab/wsl_peft.py`, Python puts waerhouse/lab on
# sys.path[0], where waerhouse/lab/datasets.py shadows Hugging Face's `datasets` package
# imported by `transformers.trainer`. Strip our own directory before importing ML libs.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)


def _strip_script_dir() -> None:
    resolved = Path(_SCRIPT_DIR).resolve()
    kept = []
    for entry in sys.path:
        try:
            if entry and Path(entry).resolve() == resolved:
                continue
        except OSError:
            pass
        kept.append(entry)
    sys.path[:] = kept


_ATTENTION_CANDIDATES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "qkv_proj", "c_attn", "c_proj", "query_key_value", "dense",
)
_FFN_CANDIDATES = (
    "gate_proj", "up_proj", "down_proj",
    "gate_up_proj", "c_fc", "dense_h_to_4h", "dense_4h_to_h",
)
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
)


def probe() -> int:
    _strip_script_dir()
    try:
        import torch
        import peft  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:
        print(f"gpu=0 missing={type(exc).__name__}")
        return 1
    ok = False
    try:
        ok = bool(torch.cuda.is_available())
    except Exception:
        ok = False
    print("gpu=1" if ok else "gpu=0")
    return 0 if ok else 3


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def _row_text(row: dict) -> str:
    """One chat row as plain text. A tool-call row keeps its calls; a tool row keeps its result."""
    parts = []
    for message in row.get("messages") or []:
        role = message.get("role")
        content = message.get("content") or ""
        for call in message.get("tool_calls") or []:
            fn = (call or {}).get("function") or {}
            content = (content + "\n" if content else "") + f"[tool call {fn.get('name')}({fn.get('arguments') or ''})]"
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _format_example(tokenizer, row: dict) -> tuple[str, str]:
    """Return (full_text, prompt_prefix) for one chat row.

    Uses the tokenizer's chat_template when present so instruction-tuned models keep their
    native formatting and special tokens. Falls back to plain `role: content` + EOS.
    """
    messages = list(row.get("messages") or [])
    eos = getattr(tokenizer, "eos_token", None) or ""
    last_assistant = -1
    for idx, msg in enumerate(messages):
        if str((msg or {}).get("role") or "") == "assistant":
            last_assistant = idx
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if has_template and messages:
        try:
            full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            if isinstance(full, str) and full:
                prefix = ""
                if last_assistant > 0:
                    try:
                        cand = tokenizer.apply_chat_template(
                            messages[:last_assistant], tokenize=False, add_generation_prompt=True
                        )
                        if isinstance(cand, str) and full.startswith(cand):
                            prefix = cand
                    except Exception:
                        prefix = ""
                return full, prefix
        except Exception:
            pass
    full = _row_text(row)
    if eos and not full.endswith(eos):
        full = full + eos
    prefix = ""
    if last_assistant > 0:
        cand = _row_text({"messages": messages[:last_assistant]}) + "\nassistant:"
        if full.startswith(cand):
            prefix = cand
    return full, prefix


def _encode_example(tokenizer, full_text: str, prompt_prefix: str, max_length: int) -> dict[str, list[int]]:
    """Tokenize and build labels with padding (-100) and prompt prefix (-100) masked."""
    tokens = tokenizer(full_text, truncation=True, max_length=max_length, padding="max_length")
    input_ids = list(tokens["input_ids"])
    attention_mask = list(tokens.get("attention_mask") or [1] * len(input_ids))
    labels = [tok_id if mask else -100 for tok_id, mask in zip(input_ids, attention_mask)]
    if prompt_prefix:
        prefix_ids = tokenizer(prompt_prefix, truncation=True, max_length=max_length, add_special_tokens=True)["input_ids"]
        # Only mask the prompt prefix if at least one unmasked assistant token remains.
        n_prefix = len(prefix_ids)
        if 0 < n_prefix < len(labels) and any(lbl != -100 for lbl in labels[n_prefix:]):
            for i in range(n_prefix):
                labels[i] = -100
    tokens["labels"] = labels
    return tokens


def _resolve_targets(model, modules: list[str]) -> list[str]:
    """Pick LoRA target leaf module names that actually exist in `model`."""
    wanted: list[str] = []
    if "attention" in modules:
        wanted.extend(_ATTENTION_CANDIDATES)
    if "ffn" in modules:
        wanted.extend(_FFN_CANDIDATES)
    if not wanted:
        wanted = ["q_proj", "v_proj", "c_attn", "qkv_proj"]
    present: set[str] = set()
    for name, _mod in model.named_modules():
        if name:
            present.add(name.rsplit(".", 1)[-1])
    matched = [name for name in wanted if name in present]
    if not matched:
        raise ValueError(f"No matching LoRA target modules found in base model (checked: {', '.join(wanted)}).")
    return matched


def _copy_base_tokenizer_files(base: Path, dest: Path) -> bool:
    """Copy original tokenizer/template files verbatim so pad_token fallback never mutates them."""
    copied = 0
    for name in _TOKENIZER_FILES:
        src = base / name
        if src.is_file():
            shutil.copy2(src, dest / name)
            copied += 1
    return copied > 0


def _save_adapter_staged(model, base: Path, out: Path) -> None:
    """Save PEFT adapter via staging dir, moving adapter_config.json last so half-saves aren't valid."""
    stage = out / ".part"
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(str(stage))
        _copy_base_tokenizer_files(base, stage)
        files = [item for item in sorted(stage.iterdir()) if item.is_file()]
        config_files = [item for item in files if item.name == "adapter_config.json"]
        other_files = [item for item in files if item.name != "adapter_config.json"]
        for item in other_files + config_files:
            os.replace(item, out / item.name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _save_merged_atomic(merged, base: Path, dest: Path, tokenizer, vocab_resized: bool) -> None:
    """Stage the merged HF model in a .part folder, preserve base tokenizer files, then rename."""
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"Merge output folder {dest} already exists and is not empty.")
    stage = dest.with_name(dest.name + ".part")
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True, exist_ok=True)
    try:
        merged.save_pretrained(str(stage), safe_serialization=True)
        if vocab_resized or not _copy_base_tokenizer_files(base, stage):
            tokenizer.save_pretrained(str(stage))
        if dest.exists():
            if any(dest.iterdir()):
                raise RuntimeError(f"Merge output folder {dest} already exists and is not empty.")
            dest.rmdir()
        os.rename(stage, dest)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def train(args) -> int:
    _strip_script_dir()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    base = Path(args.base)
    data = Path(args.data)
    out = Path(args.out)
    if _paths_overlap(base, out):
        raise ValueError("Output folder must not overlap the base model folder.")
    merge_dest = Path(args.merge_out) if args.merge_out else None
    if merge_dest is not None and (_paths_overlap(base, merge_dest) or _paths_overlap(out, merge_dest)):
        raise ValueError("Merge output folder must not overlap the base or adapter folder.")
    out.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(data)
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    orig_vocab = len(tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True)
    modules = [part.strip() for part in str(args.modules or "").split(",") if part.strip()]
    targets = _resolve_targets(model, modules)
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(args.rank),
            lora_alpha=int(args.rank) * 2,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    examples = [_format_example(tokenizer, row) for row in rows]
    max_len = int(args.ctx)

    class _Set(torch.utils.data.Dataset):
        def __len__(self):
            return len(examples)

        def __getitem__(self, index):
            full_text, prompt_prefix = examples[index]
            encoded = _encode_example(tokenizer, full_text, prompt_prefix, max_len)
            return {key: torch.tensor(value) for key, value in encoded.items()}

    checkpoint = str(args.resume or "") or None
    work = out / "checkpoints"
    work.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(work),
            num_train_epochs=float(args.epochs),
            learning_rate=float(args.lr),
            per_device_train_batch_size=max(1, int(args.batch)),
            warmup_steps=int(args.warmup),
            logging_steps=1,
            save_strategy="epoch",
            save_total_limit=2,
            report_to=[],
            fp16=False,
            bf16=bool(torch.cuda.is_available()),
        ),
        train_dataset=_Set(),
    )
    result = trainer.train(resume_from_checkpoint=checkpoint)
    loss = float(getattr(result, "training_loss", 0.0) or 0.0)
    steps = int(getattr(trainer.state, "global_step", len(examples)) or len(examples))
    _save_adapter_staged(model, base, out)
    print(f"step={steps} loss={loss:.6f} checkpoint={work}")
    if merge_dest is not None:
        merged = model.merge_and_unload()
        _save_merged_atomic(merged, base, merge_dest, tokenizer, vocab_resized=(len(tokenizer) != orig_vocab))
        print(f"merged={merge_dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wsl_peft")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--base", default="")
    parser.add_argument("--data", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--merge-out", default="")
    parser.add_argument("--epochs", default="1")
    parser.add_argument("--lr", default="1e-5")
    parser.add_argument("--batch", default="1")
    parser.add_argument("--ubatch", default="1")
    parser.add_argument("--ctx", default="256")
    parser.add_argument("--rank", default="8")
    parser.add_argument("--warmup", default="0")
    parser.add_argument("--modules", default="attention,ffn")
    args = parser.parse_args(argv)
    if args.probe:
        return probe()
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
