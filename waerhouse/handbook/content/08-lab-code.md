---
id: lab-code
title: The Lab (Training, Merging, Quantizing & Eval Code)
summary: Code-only overview of Waerhouse Lab jobs: model merging, GGUF quantization, LoRA training, adapter export, and A/B eval.
category: Architecture
order: 80
tags: lab, merge, quantize, train, lora, peft, eval, datasets, wsl
---
## Lab Architecture (`waerhouse.lab`)
The Lab contains code only — no model weights, trained adapters, merged checkpoints, or datasets are distributed or committed. Nothing in `waerhouse.lab` starts `llama-server`.
- `jobs.py` & `proc.py` & `log.py`: Job registry, subprocess runner with cancellation and per-job log streaming (`/api/v1/lab/jobs`), and host-only start guard (Hero can only *propose* jobs; the owner must explicitly press **Start** in the desktop Lab tab).
- `merge.py`: MergeKit wrapper supporting preset weight merges (fp16) with base-model immutability checks.
- `quantize.py`: `llama.cpp` quantization runner (`--allow-requantize` on merged GGUFs) with output verification.
- `train.py`, `wsl.py`, `wsl_peft.py`, `deps.py`: Local LoRA / QLoRA fine-tuning pipeline (Vulkan trainer or WSL PEFT backend) and optional dependency/WSL setup helpers.
- `adapters.py`: Exports or fuses trained LoRA adapters onto a base model.
- `datasets.py`: Builds training/preference datasets from local chat/delegation history using `exchange_id` holdout splits.
- `eval.py`: Blind A/B evaluation harness scoring human-voted prompt pairs.
- Hero integration (`waerhouse/main_agent/lab_tools.py`): Read-only `lab_list_jobs` / `lab_job_status` plus proposal-only `lab_propose_merge`, `lab_propose_quantize`, `lab_propose_train`, `lab_propose_eval`, and `lab_propose_adapter`.
