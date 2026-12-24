"""A/B eval calls RuntimeClient one alias at a time. It does not import the gateway."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from waerhouse.lab.eval import apply_vote, load_eval, save_eval, score, start_eval
from waerhouse.lab.jobs import LabError, cancel_job, lab_busy, load_job, public_job
from waerhouse.localgen.models import models_dir
from waerhouse.runtime.ollama_transfer import record_copy_mapping


def _wait(job_id, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        job = load_job(job_id)
        if job and job.get("status") in {"done", "failed", "cancelled"} and not lab_busy():
            return job
        time.sleep(0.02)
    raise AssertionError(load_job(job_id))


def _gguf(name: str) -> Path:
    folder = models_dir() / "gguf"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"gguf")
    return path


def _prompts(path: Path) -> Path:
    path.write_text('{"prompt":"one","reference":"yes"}\n{"prompt":"two","reference":""}\n', encoding="utf-8")
    return path


class _Client:
    def __init__(self, cancel_on=None):
        self.calls = []
        self.cancel_on = cancel_on

    def ensure(self, alias):
        self.calls.append(("ensure", alias))
        if self.cancel_on and len([item for item in self.calls if item[0] == "ensure" and item[1] == self.cancel_on]) == 2:
            from waerhouse.lab.jobs import list_jobs

            for job in list_jobs():
                if job.get("kind") == "eval":
                    cancel_job(job["id"])
                    return

    def endpoint(self):
        return "http://127.0.0.1:9/v1/chat/completions"

    def http(self):
        return self

    def post(self, url, json=None, timeout=None):
        body = json or {}
        self.calls.append(("post", body.get("model"), body.get("temperature"), body["messages"][0]["content"]))
        return {"choices": [{"message": {"content": "reply-" + str(body.get("model"))}}]}


def test_eval_does_not_import_the_gateway():
    text = Path(__import__("waerhouse.lab.eval", fromlist=["eval"]).__file__).read_text(encoding="utf-8")
    assert "runtime.gateway" not in text


def test_calls_are_sequential_and_canonical(tmp_path):
    _gguf("alpha.gguf")
    _gguf("beta.gguf")
    client = _Client()
    job = start_eval("alpha", "beta", str(_prompts(tmp_path / "prompts.jsonl")), client=client)
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    assert client.calls == [
        ("ensure", "alpha"),
        ("post", "alpha", 0.0, "one"),
        ("ensure", "beta"),
        ("post", "beta", 0.0, "one"),
        ("ensure", "alpha"),
        ("post", "alpha", 0.0, "two"),
        ("ensure", "beta"),
        ("post", "beta", 0.0, "two"),
    ]
    view = public_job(saved)
    assert "prompt" not in view and "one" not in view["names"]


def test_ollama_tag_resolves_or_errors_before_a_call(tmp_path):
    copied = _gguf("ollama-qwen-latest.gguf")
    _gguf("other.gguf")
    record_copy_mapping("library/qwen:latest", "ollama-qwen-latest", str(copied))
    client = _Client()
    job = start_eval("library/qwen:latest", "other", str(_prompts(tmp_path / "p.jsonl")), client=client)
    saved = _wait(job["id"])
    assert saved["status"] == "done"
    assert client.calls[0] == ("ensure", "ollama-qwen-latest")
    assert "library/qwen:latest" not in [item[1] for item in client.calls if item[0] == "ensure"]
    missed = _Client()
    with pytest.raises(LabError, match="not a GGUF"):
        start_eval("missing/name:latest", "other", str(_prompts(tmp_path / "q.jsonl")), client=missed)
    assert missed.calls == []


def test_missing_alias_errors_before_any_call(tmp_path):
    client = _Client()
    with pytest.raises(LabError, match="not a GGUF"):
        start_eval("no-such", "also-missing", str(_prompts(tmp_path / "p.jsonl")), client=client)
    assert client.calls == []


def test_votes_score_ties_and_cancel_keeps_answered_prompts(tmp_path):
    rows = [
        {"vote": "a", "reference": "yes", "reply_a": "yes", "reply_b": "no"},
        {"vote": "tie", "reference": "", "reply_a": "x", "reply_b": "y"},
        {"vote": "b", "reference": "yes", "reply_a": "no", "reply_b": "yes"},
    ]
    scored = score(rows)
    assert scored["wins_a"] == 1 and scored["wins_b"] == 1 and scored["ties"] == 1
    assert scored["win_rate_a"] == pytest.approx(1 / 3)
    assert scored["exact_a"] == 1 and scored["exact_b"] == 1
    _gguf("alpha.gguf")
    _gguf("beta.gguf")
    client = _Client(cancel_on="alpha")
    prompts = _prompts(tmp_path / "prompts.jsonl")
    job = start_eval("alpha", "beta", str(prompts), client=client)
    saved = _wait(job["id"])
    assert saved["status"] == "cancelled"
    record = load_eval(job["id"])
    assert len(record["rows"]) == 1
    assert record["rows"][0]["prompt"] == "one"
    voted = apply_vote(job["id"], 0, "tie")
    assert voted["rows"][0]["vote"] == "tie"
    assert score(voted["rows"])["ties"] == 1
    view = public_job(saved)
    assert "prompt" not in view and "one" not in view["names"]
    save_eval({"id": job["id"], "rows": record["rows"]})
