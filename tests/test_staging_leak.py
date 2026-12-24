"""The 5B held 28 GB after staging: the prompt encoder ran with gradients on, and its autograd graph kept the
encoder's weights on the GPU after they were moved off. Mocks only (CPU torch, no GPU)."""

from __future__ import annotations

import types

import pytest

from waerhouse.localgen import engine as eng

torch = pytest.importorskip("torch")


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.moves = []

    def to(self, *a, **k):
        self.moves.append(a[0] if a else k.get("device"))
        return self


def _pipe(grad_seen):
    enc = _Encoder()

    def encode_prompt(prompt, negative_prompt=None, do_classifier_free_guidance=True, max_sequence_length=512, device=None):
        grad_seen.append(torch.is_grad_enabled())
        x = enc.lin(torch.ones(1, 4))  # a graph when gradients are on and the weights need them
        return x, (x * 2 if do_classifier_free_guidance else None)

    pipe = types.SimpleNamespace(
        text_encoder=enc, encode_prompt=encode_prompt,
        transformer=types.SimpleNamespace(moves=[], to=lambda d: pipe.transformer.moves.append(d)),
        vae=types.SimpleNamespace(moves=[], to=lambda d: pipe.vae.moves.append(d)),
    )
    return pipe, enc


def test_prompt_encoding_runs_without_gradients_and_leaves_no_graph(monkeypatch):
    monkeypatch.setattr(eng, "_empty_cache", lambda: None)
    seen = []
    pipe, enc = _pipe(seen)
    kwargs = {"prompt": "a wave", "negative_prompt": "blur", "guidance_scale": 5.0}
    restore = eng._stage_text_encoder(pipe, kwargs)
    assert seen == [False]  # no_grad: nothing for autograd to keep
    for key in ("prompt_embeds", "negative_prompt_embeds"):
        emb = kwargs[key]
        assert emb.grad_fn is None and not emb.requires_grad  # no graph holding the encoder's GPU weights
    assert enc.moves == ["cuda", "cpu"]  # the encoder went to the card alone and came back
    assert pipe.transformer.moves == ["cuda"] and pipe.vae.moves == ["cuda"] and pipe.text_encoder is None
    restore()
    assert pipe.text_encoder is enc and pipe.transformer.moves[-1] == "cpu"


def test_the_graph_really_would_have_kept_the_weights(monkeypatch):
    """The failure mode itself: with gradients on, the output references the parameters (so their old storage stays)."""
    enc = _Encoder()
    out = enc.lin(torch.ones(1, 4))
    assert out.grad_fn is not None  # the graph (and the weights it saved) lives as long as this tensor does
    eng.freeze_weights(types.SimpleNamespace(text_encoder=enc))
    assert enc.lin(torch.ones(1, 4)).grad_fn is None and not enc.training


def test_freeze_weights_covers_every_component():
    parts = {n: torch.nn.Linear(2, 2) for n in ("transformer", "text_encoder", "vae")}
    eng.freeze_weights(types.SimpleNamespace(**parts))
    assert all(not p.requires_grad for m in parts.values() for p in m.parameters())


def _engine_with(monkeypatch, first_error):
    e = eng.LocalMediaEngine()
    e.video_factory = lambda *a, **k: object()
    calls = []

    def ensure(kind, preset, force_offload=False):
        calls.append(force_offload)
        e.last_mode = "offload" if force_offload else "staged"
        e.last_mode_label = e.last_mode
        return object()

    def invoke(pipe, kind, preset, prompt, aspect):
        if first_error and len(calls) == 1:
            raise eng.WeightsDontFit("The video model holds 28.1 GB on the GPU after loading; the card has 24.0 GB")
        return b"mp4"

    monkeypatch.setattr(e, "_ensure_weights", lambda *a, **k: None)
    monkeypatch.setattr(e, "_ensure_pipe", ensure)
    monkeypatch.setattr(e, "_invoke", invoke)
    monkeypatch.setattr(e, "unload", lambda: None)
    return e, calls


def test_weights_over_the_card_reload_with_cpu_offload_automatically(monkeypatch):
    e, calls = _engine_with(monkeypatch, True)
    assert e._generate("video", {"id": "wan-2.2-ti2v-5b"}, "p", aspect="", allow_download=False, progress_cb=None) == b"mp4"
    assert calls == [False, True]  # the second load is the offload one
    assert "CPU offload" in e.last_note


def test_a_second_failure_after_offload_is_raised_with_the_numbers(monkeypatch):
    e, calls = _engine_with(monkeypatch, True)
    monkeypatch.setattr(e, "_invoke", lambda *a, **k: (_ for _ in ()).throw(eng.WeightsDontFit("28.1 GB vs 24.0 GB")))
    with pytest.raises(eng.WeightsDontFit):
        e._generate("video", {}, "p", aspect="", allow_download=False, progress_cb=None)
    assert calls == [False, True]  # tried offload once, then stopped


def test_the_guard_message_is_short_and_the_failure_reply_is_specific(monkeypatch):
    from waerhouse.media_backends import media_outcome
    from waerhouse.safety.generate import short_error
    from waerhouse.safety.prompts import SafetyRefusal

    monkeypatch.setattr(eng, "gpu_memory_gb", lambda: (28.1, 24.0))
    with pytest.raises(eng.WeightsDontFit) as err:
        eng.check_weights_fit("staged", "video model")
    line = short_error(err.value)
    assert "28.1 GB" in line and "24.0 GB" in line and "spill into system memory" in line and len(str(err.value)) < 180
    refusal = SafetyRefusal("backend")
    refusal.reasons, refusal.details = [("local", "error")], {"local": line}
    _label, reason, for_model = media_outcome(refusal)
    assert "28.1 GB" in reason and "28.1 GB" in for_model.replace(reason, reason)
    assert "hardware limit" in for_model and "unless the reason says so" in for_model  # no vague excuse
    assert "specific reason" in for_model
