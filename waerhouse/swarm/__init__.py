"""Process swarm: a big orchestrator agent finishes a goal with many small local llama-server workers, in rounds.

capacity  how many workers fit (measured VRAM / RAM, minus margins)
schema    per-task JSON schemas and a tiny validator
workers   the worker requests through LlamaCppProvider (structured output, one retry)
sandbox   allowlisted commands and git worktrees for a repo target
runner    the plan -> round -> review loop with caps
"""
