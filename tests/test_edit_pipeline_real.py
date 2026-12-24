"""The edit pipeline that actually runs, built by the real diffusers `from_pipe` from a tiny real Chroma pipeline.

756d76b re-applied CPU offload to the edit pipeline but tested it with a fake, and missed that diffusers'
`from_pipe` casts the SHARED weights to float32 when no dtype is passed: Chroma's 16.6 GB bf16 transformer became
33.2 GB, so a 24 GB card spilled into shared memory (peak 33.9 GB, ~250 s per step). These tests build the real objects
(a randomly initialised few-KB Chroma: no download, no picture of anything) and check the dtypes, the offload hooks and
a real two-step edit run on the CPU. The accelerator is pinned to the CPU, so no GPU is touched even on the PC.

Skipped when diffusers isn't installed (the box test venv); they run in the app's venv.
"""

from __future__ import annotations

import io

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

from waerhouse.localgen import engine as eng  # noqa: E402

if not hasattr(diffusers, "ChromaImg2ImgPipeline"):
    pytest.skip("this diffusers has no Chroma", allow_module_level=True)


def _tiny_chroma(vae_fp32: bool = False):
    torch.manual_seed(0)
    transformer = diffusers.ChromaTransformer2DModel(
        patch_size=1, in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=16, num_attention_heads=2,
        joint_attention_dim=32, axes_dims_rope=[4, 4, 8], approximator_num_channels=8, approximator_hidden_dim=16,
        approximator_layers=1)
    text_encoder = transformers.T5EncoderModel(transformers.T5Config(
        vocab_size=64, d_model=32, d_kv=8, d_ff=37, num_layers=1, num_heads=4, decoder_start_token_id=0))
    vae = diffusers.AutoencoderKL(
        sample_size=32, in_channels=3, out_channels=3, block_out_channels=(4,), layers_per_block=1, latent_channels=1,
        norm_num_groups=1, use_quant_conv=False, use_post_quant_conv=False, shift_factor=0.0609,
        scaling_factor=1.5035)
    pipe = diffusers.ChromaPipeline(scheduler=diffusers.FlowMatchEulerDiscreteScheduler(), vae=vae,
                                    text_encoder=text_encoder, tokenizer=None, transformer=transformer)
    pipe.transformer.to(dtype=torch.bfloat16)
    pipe.text_encoder.to(dtype=torch.bfloat16)  # as loaded on the PC (vae=bfloat16 too)
    if not vae_fp32:
        pipe.vae.to(dtype=torch.bfloat16)
    return pipe


def _png(size=(48, 32)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(buf, format="PNG")
    return buf.getvalue()


def _bytes(module) -> int:
    return sum(p.numel() * p.element_size() for p in module.parameters())


@pytest.fixture
def cpu_offload(monkeypatch):
    """`enable_model_cpu_offload()` with the CPU standing in for the accelerator (never the real GPU)."""
    import diffusers.pipelines.pipeline_utils as pu

    monkeypatch.setattr(pu, "get_device", lambda: "cpu:0")


def test_from_pipe_alone_would_upcast_the_shared_weights():
    """The diffusers behaviour behind the slow edits (if a later diffusers stops doing it, this documents why)."""
    pipe = _tiny_chroma()
    bare = diffusers.ChromaImg2ImgPipeline.from_pipe(pipe)
    if bare.transformer.dtype == torch.bfloat16:
        pytest.skip("this diffusers keeps the dtype in from_pipe")
    assert pipe.transformer.dtype == torch.float32  # the LOADED pipeline's transformer was changed too


@pytest.mark.parametrize("maker", ["i2i", "inpaint"])
def test_the_edit_pipeline_keeps_the_loaded_dtypes(maker):
    pipe = _tiny_chroma(vae_fp32=True)  # a VAE kept in float32 (as some models do) must stay float32
    size = _bytes(pipe.transformer)
    runner = (eng._make_i2i if maker == "i2i" else eng._make_inpaint)(pipe)
    assert type(runner).__name__ == ("ChromaImg2ImgPipeline" if maker == "i2i" else "ChromaInpaintPipeline")
    assert runner.transformer is pipe.transformer  # shared, not copied
    assert runner.transformer.dtype == torch.bfloat16 and runner.text_encoder.dtype == torch.bfloat16
    assert runner.vae.dtype == torch.float32  # a module kept in float32 is not downcast either
    assert _bytes(runner.transformer) == size  # not doubled


def test_the_real_edit_runs_offloaded_in_bf16(cpu_offload):
    pipe = _tiny_chroma()
    pipe.enable_model_cpu_offload()
    e = eng.LocalMediaEngine()
    e.last_mode = "offload"
    preset = {"source": _png((1641, 1102)), "size": 64, "multiple": 16}
    runner, call = e._edit_call(pipe, preset, {"prompt": "p", "num_inference_steps": 2, "guidance_scale": 1.0})
    # the source is resized to the model's grid, long side the model's size
    assert (call["width"], call["height"]) == (64, 48) and call["image"].size == (64, 48)
    # the object that runs: bf16 weights, every model wrapped by an offload hook on the (stand-in) accelerator
    assert runner.transformer.dtype == torch.bfloat16 and runner.text_encoder.dtype == torch.bfloat16
    for name in ("transformer", "text_encoder", "vae"):
        hook = getattr(getattr(runner, name), "_hf_hook", None)
        assert hook is not None, name
    assert len(getattr(runner, "_all_hooks", [])) >= 3
    seen = {}

    def spy(_pipe, step, _t, kw):
        seen[step] = (runner.transformer.dtype, str(kw["latents"].dtype))
        return kw

    call = {k: v for k, v in call.items() if k != "prompt"}
    embeds = torch.zeros(1, 4, 32, dtype=torch.bfloat16)
    mask = torch.ones(1, 4, dtype=torch.long)
    out = runner(**call, prompt_embeds=embeds, prompt_attention_mask=mask, output_type="pil",
                 callback_on_step_end=spy, callback_on_step_end_tensor_inputs=["latents"])
    assert out.images[0].size == (64, 48)
    assert seen and all(dtype == torch.bfloat16 for dtype, _l in seen.values())
    assert pipe.transformer.dtype == torch.bfloat16  # the loaded pipeline is unchanged after the run


@pytest.mark.parametrize("steps,strength,expected", [(40, 0.8, 32), (40, 0.5, 20), (2, 0.2, 2), (1, 0.5, 1), (10, 0.05, 2)])
def test_the_real_edit_always_runs_at_least_one_step_and_changes_the_picture(steps, strength, expected):
    """strength x steps below one never gives an empty run (diffusers keeps at least one step), and the result is not
    the source handed back."""
    pipe = _tiny_chroma()
    e = eng.LocalMediaEngine()
    preset = {"source": _png((64, 64)), "size": 32, "multiple": 16, "edit_strength": strength}
    runner, call = e._edit_call(pipe, preset, {"prompt": "p", "num_inference_steps": steps, "guidance_scale": 1.0})
    ran = []

    def count(_pipe, step, _t, kw):
        ran.append(step)
        return kw

    call = {k: v for k, v in call.items() if k != "prompt"}
    out = runner(**call, prompt_embeds=torch.zeros(1, 4, 32, dtype=torch.bfloat16),
                 prompt_attention_mask=torch.ones(1, 4, dtype=torch.long), output_type="pil",
                 callback_on_step_end=count, callback_on_step_end_tensor_inputs=["latents"])
    floor = min(0.95, 1.05 / steps)
    assert call["strength"] == round(min(0.95, max(strength, floor)), 2)
    assert len(ran) == expected
    buf = io.BytesIO()
    out.images[0].save(buf, format="PNG")
    from waerhouse.tools.builtin import UNCHANGED_EDIT, _edit_change

    assert _edit_change(preset["source"], buf.getvalue()) >= UNCHANGED_EDIT
