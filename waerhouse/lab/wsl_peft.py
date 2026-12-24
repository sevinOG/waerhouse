"""LoRA driver for WSL. Invoked as `python3 wsl_peft.py ...`. Not imported by the Windows UI.

Torch, peft, and transformers are imported only when this file is executed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def probe() -> int:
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


def train(args) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    base = Path(args.base)
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(data)
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True)
    modules = [part.strip() for part in str(args.modules or "").split(",") if part.strip()]
    targets = []
    if "attention" in modules:
        targets.extend(["q_proj", "k_proj", "v_proj", "o_proj"])
    if "ffn" in modules:
        targets.extend(["gate_proj", "up_proj", "down_proj"])
    if not targets:
        targets = ["q_proj", "v_proj"]
    model = get_peft_model(model, LoraConfig(r=int(args.rank), lora_alpha=int(args.rank) * 2, target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    texts = [_row_text(row) for row in rows]

    class _Set(torch.utils.data.Dataset):
        def __len__(self):
            return len(texts)

        def __getitem__(self, index):
            tokens = tokenizer(texts[index], truncation=True, max_length=int(args.ctx), padding="max_length")
            tokens["labels"] = list(tokens["input_ids"])
            return {key: torch.tensor(value) for key, value in tokens.items()}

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
            save_steps=1,
            save_total_limit=2,
            report_to=[],
            fp16=False,
            bf16=bool(torch.cuda.is_available()),
        ),
        train_dataset=_Set(),
    )
    result = trainer.train(resume_from_checkpoint=checkpoint)
    loss = float(getattr(result, "training_loss", 0.0) or 0.0)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    print(f"step={len(texts)} loss={loss:.6f} checkpoint={work}")
    if args.merge_out:
        merged = model.merge_and_unload()
        dest = Path(args.merge_out)
        dest.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(dest))
        tokenizer.save_pretrained(str(dest))
        print(f"merged={dest}")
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
