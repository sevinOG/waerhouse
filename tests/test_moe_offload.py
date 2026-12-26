"""MoE expert offload: GGUF detection, split sizing, flag probing, launch args, and logging.

Nothing here starts a real llama-server or touches a GPU. GGUF headers, --help, and Popen are fakes."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from waerhouse import gpu_resident as gr
from waerhouse.providers import llamacpp_server as ls
from waerhouse.providers.llamacpp_server import LaunchModel, ManagedServer
from waerhouse.runtime.config import (
    RuntimeConfig,
    ServerFlags,
    clear_help_cache,
    launch_args,
    moe_offload_args,
    probe_flags,
)
from waerhouse.runtime.gguf import (
    gguf_shards,
    gguf_total_bytes,
    moe_info,
    plan_moe_offload,
    read_header,
)

GIB = 1024 ** 3
EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


def _gguf_bytes(pairs: list[tuple[str, str, object]]) -> bytes:
    parts = [b"GGUF", struct.pack("<I", 3), struct.pack("<Q", 0), struct.pack("<Q", len(pairs))]
    for key, kind, value in pairs:
        raw = key.encode()
        parts.append(struct.pack("<Q", len(raw)) + raw)
        if kind == "str":
            text = str(value).encode()
            parts.append(struct.pack("<I", 8) + struct.pack("<Q", len(text)) + text)
        elif kind == "u32":
            parts.append(struct.pack("<I", 4) + struct.pack("<I", int(value)))
    return b"".join(parts)


def _qwen_moe_header(*, arch: str = "qwen3moe", blocks: int = 48, experts: int = 128,
                     used: int = 8, embd: int = 2048, ffn_exp: int = 768,
                     heads: int = 32, kv_heads: int = 4, key_len: int = 128,
                     leading_dense: int = 0) -> dict:
    hdr = {
        "general.architecture": arch,
        f"{arch}.block_count": blocks,
        f"{arch}.expert_count": experts,
        f"{arch}.expert_used_count": used,
        f"{arch}.embedding_length": embd,
        f"{arch}.expert_feed_forward_length": ffn_exp,
        f"{arch}.attention.head_count": heads,
        f"{arch}.attention.head_count_kv": kv_heads,
        f"{arch}.attention.key_length": key_len,
    }
    if leading_dense:
        hdr[f"{arch}.leading_dense_block_count"] = leading_dense
    return hdr


def test_moe_info_detects_moe_and_ignores_dense():
    dense = {"general.architecture": "llama", "llama.block_count": 32, "llama.embedding_length": 4096}
    assert moe_info(dense) is None
    assert moe_info({}) is None
    assert moe_info(None) is None
    zero = dict(dense, **{"llama.expert_count": 0})
    assert moe_info(zero) is None

    info = moe_info(_qwen_moe_header())
    assert info is not None
    assert info.arch == "qwen3moe"
    assert info.expert_count == 128
    assert info.expert_used_count == 8
    assert info.block_count == 48
    assert info.leading_dense_blocks == 0
    assert info.moe_layers == 48
    assert 0.85 <= info.expert_share <= 0.95

    # Fallback scan when key prefix does not match general.architecture.
    weird = {"general.architecture": "custom", "qwen.expert_count": 64, "custom.block_count": 40}
    weird_info = moe_info(weird)
    assert weird_info is not None and weird_info.expert_count == 64 and weird_info.moe_layers == 40

    # DeepSeek-style leading dense blocks reduce moe_layers.
    ds = moe_info(_qwen_moe_header(arch="deepseek2", blocks=61, leading_dense=3))
    assert ds is not None and ds.leading_dense_blocks == 3 and ds.moe_layers == 58


def test_split_gguf_shards_and_total_bytes(tmp_path):
    p1 = tmp_path / "atomic_qwen4-00001-of-00002.gguf"
    p2 = tmp_path / "atomic_qwen4-00002-of-00002.gguf"
    p1.write_bytes(b"a" * 1000)
    p2.write_bytes(b"b" * 500)
    assert gguf_shards(p1) == [p1, p2]
    assert gguf_total_bytes(p1) == 1500
    single = tmp_path / "solo.gguf"
    single.write_bytes(b"x" * 250)
    assert gguf_shards(single) == [single]
    assert gguf_total_bytes(single) == 250


def test_plan_moe_offload_sizes_atomic_qwen4_and_fallbacks():
    # atomic_qwen4: 21.08 + 11.92 GiB split weights + 0.84 GiB mmproj
    weights = int(round((21.08 + 11.92) * GIB))
    mmproj = int(round(0.84 * GIB))
    hdr = _qwen_moe_header(blocks=48, experts=128, embd=2048, ffn_exp=768, heads=32, kv_heads=4, key_len=128)

    # 20.0 GiB usable budget (24 GB card - 4 GB default reserve) at ctx=16384 q8_0
    plan = plan_moe_offload(
        "atomic_qwen4-00001-of-00002.gguf",
        ctx=16384,
        kv_type="q8_0",
        budget_bytes=20 * GIB,
        header=hdr,
        weights_bytes=weights,
        mmproj_bytes=mmproj,
    )
    assert plan is not None
    assert 1 <= plan.n_cpu_moe < 48
    assert not plan.all_experts_cpu
    assert plan.estimated_gpu_bytes <= 20 * GIB
    assert plan.gpu_moe_layers == 48 - plan.n_cpu_moe

    # Small MoE model that fits on GPU needs zero CPU offload
    fits = plan_moe_offload(
        "small-moe.gguf",
        ctx=8192,
        kv_type="q8_0",
        budget_bytes=20 * GIB,
        header=hdr,
        weights_bytes=8 * GIB,
        mmproj_bytes=0,
    )
    assert fits is not None and fits.n_cpu_moe == 0 and not fits.all_experts_cpu

    # Huge MoE model caps at all_experts_cpu=True
    huge = plan_moe_offload(
        "huge-moe.gguf",
        ctx=16384,
        kv_type="q8_0",
        budget_bytes=6 * GIB,
        header=hdr,
        weights_bytes=80 * GIB,
        mmproj_bytes=0,
    )
    assert huge is not None and huge.all_experts_cpu and huge.n_cpu_moe == 48 and huge.gpu_moe_layers == 0

    # Missing block_count falls back to all experts on CPU
    no_blocks = {"general.architecture": "qwen3moe", "qwen3moe.expert_count": 64}
    fallback = plan_moe_offload(
        "no-blocks.gguf",
        ctx=16384,
        kv_type="q8_0",
        budget_bytes=20 * GIB,
        header=no_blocks,
        weights_bytes=33 * GIB,
        mmproj_bytes=0,
    )
    assert fallback is not None and fallback.all_experts_cpu and fallback.n_cpu_moe > 0

    # Dense model and CPU-only ngl=0 return None
    dense_hdr = {"general.architecture": "llama", "llama.block_count": 32}
    assert plan_moe_offload("dense.gguf", budget_bytes=20 * GIB, header=dense_hdr, weights_bytes=33 * GIB) is None
    assert plan_moe_offload("moe.gguf", budget_bytes=20 * GIB, ngl=0, header=hdr, weights_bytes=33 * GIB) is None


def test_probe_flags_and_moe_offload_args_choose_compatible_flag(tmp_path):
    exe = tmp_path / EXE
    exe.write_bytes(b"exe")
    clear_help_cache()

    class _Res:
        def __init__(self, out):
            self.stdout = out.encode()
            self.stderr = b""

    modern_help = "--jinja -fa [on|off|auto] -ctk -ctv --no-webui --cpu-moe --n-cpu-moe N -ot, --override-tensor <pattern>"
    flags_modern = probe_flags(str(exe), run=lambda *_a, **_k: _Res(modern_help))
    assert flags_modern.n_cpu_moe and flags_modern.cpu_moe and flags_modern.override_tensor
    clear_help_cache()

    ot_only_help = "--jinja -fa -ctk -ctv -ot, --override-tensor <pattern>"
    flags_ot = probe_flags(str(exe), run=lambda *_a, **_k: _Res(ot_only_help))
    assert not flags_ot.n_cpu_moe and not flags_ot.cpu_moe and flags_ot.override_tensor
    clear_help_cache()

    hdr = _qwen_moe_header(blocks=48, experts=128, leading_dense=2)
    partial = plan_moe_offload(
        "moe.gguf", ctx=16384, kv_type="q8_0", budget_bytes=20 * GIB,
        header=hdr, weights_bytes=30 * GIB, mmproj_bytes=0,
    )
    assert partial is not None and 1 <= partial.n_cpu_moe < 46

    # Modern build uses --n-cpu-moe N
    assert moe_offload_args(partial, flags_modern) == ["--n-cpu-moe", str(partial.n_cpu_moe)]

    # Build without --n-cpu-moe falls back to -ot regex starting at leading_dense=2
    ot_args = moe_offload_args(partial, flags_ot)
    assert ot_args[0] == "-ot"
    assert ot_args[1].startswith("blk\\.(2|3|")
    assert ot_args[1].endswith(")\\.ffn_.*_exps=CPU")

    # All-experts-on-CPU uses --cpu-moe on modern build, -ot ffn_.*_exps=CPU on ot-only build
    all_plan = plan_moe_offload(
        "huge.gguf", ctx=16384, kv_type="q8_0", budget_bytes=4 * GIB,
        header=hdr, weights_bytes=80 * GIB, mmproj_bytes=0,
    )
    assert moe_offload_args(all_plan, flags_modern) == ["--cpu-moe"]
    assert moe_offload_args(all_plan, flags_ot) == ["-ot", "ffn_.*_exps=CPU"]

    # Build with neither flag emits nothing (never crashes old builds)
    assert moe_offload_args(partial, ServerFlags(jinja=True)) == []
    assert moe_offload_args(all_plan, ServerFlags(jinja=True)) == []

    # launch_args wires moe_plan cleanly
    launch = LaunchModel(gguf="moe.gguf", mmproj="", alias="moe")
    cfg = RuntimeConfig()
    argv = launch_args(launch, cfg, flags_modern, port=8090, ctx=16384, ngl=99, moe_plan=partial)
    assert argv[argv.index("-ngl") + 1] == "99"
    assert argv[argv.index("--n-cpu-moe") + 1] == str(partial.n_cpu_moe)


class _Proc:
    def __init__(self, args):
        self.args, self.pid, self.code = args, 777, None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 0

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.terminate()


class _Health:
    def get(self, *_a, **_k):
        class _R:
            status_code = 200
        return _R()


def test_managed_server_start_offloads_oversized_moe_and_logs_split(tmp_path, monkeypatch):
    exe = tmp_path / EXE
    exe.write_bytes(b"exe")
    gguf = tmp_path / "atomic_qwen4-00001-of-00002.gguf"
    gguf.write_bytes(_gguf_bytes([
        ("general.architecture", "str", "qwen3moe"),
        ("qwen3moe.block_count", "u32", 48),
        ("qwen3moe.expert_count", "u32", 128),
        ("qwen3moe.expert_used_count", "u32", 8),
        ("qwen3moe.embedding_length", "u32", 2048),
        ("qwen3moe.expert_feed_forward_length", "u32", 768),
        ("qwen3moe.attention.head_count", "u32", 32),
        ("qwen3moe.attention.head_count_kv", "u32", 4),
        ("qwen3moe.attention.key_length", "u32", 128),
    ]))
    assert read_header(gguf)["qwen3moe.expert_count"] == 128

    # Mock total size as 33 GiB without creating a 33 GiB file on disk.
    monkeypatch.setattr("waerhouse.runtime.gguf.gguf_total_bytes", lambda _p: 33 * GIB)
    monkeypatch.setattr(ls, "_gpu_budget_bytes", lambda _s=None: 20 * GIB)
    monkeypatch.setattr(
        "waerhouse.runtime.config.probe_flags",
        lambda _exe: ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, n_cpu_moe=True, cpu_moe=True, override_tensor=True),
    )
    logs = []
    monkeypatch.setattr("waerhouse.worker_log.log", lambda event, text="", **fields: logs.append((event, dict(fields))))
    monkeypatch.setattr(ls, "IDLE_CHECK_S", 0.01)
    procs = []
    server = ManagedServer("llamacpp")
    launch = LaunchModel(gguf=str(gguf), mmproj="", alias="atomic_qwen4")
    try:
        server.start(
            launch, exe=str(exe), base_url="http://127.0.0.1:8081/v1", ctx=16384, ngl=99,
            session=_Health(), timeout=5, popen=lambda args, **kw: (procs.append(_Proc(args)) or procs[-1]),
        )
        assert len(procs) == 1
        argv = procs[0].args
        assert "-ngl" in argv and argv[argv.index("-ngl") + 1] == "99"
        assert "--n-cpu-moe" in argv
        n_cpu = int(argv[argv.index("--n-cpu-moe") + 1])
        assert 1 <= n_cpu < 48
        moe_logs = [fields for event, fields in logs if event == "llama-server-moe-offload"]
        assert len(moe_logs) == 1
        assert moe_logs[0]["model"] == "atomic_qwen4"
        assert moe_logs[0]["cpu_moe_layers"] == n_cpu
        assert moe_logs[0]["gpu_moe_layers"] == 48 - n_cpu
        assert moe_logs[0]["experts"] == 128
        assert f"--n-cpu-moe {n_cpu}" in moe_logs[0]["flags"]
    finally:
        server.stop("test done")
        if ls._MANAGER is not None:
            ls._MANAGER._closed = True
            ls._MANAGER.close("test done")


def test_managed_server_start_leaves_dense_models_unchanged(tmp_path, monkeypatch):
    exe = tmp_path / EXE
    exe.write_bytes(b"exe")
    gguf = tmp_path / "dense-70b.gguf"
    gguf.write_bytes(_gguf_bytes([
        ("general.architecture", "str", "llama"),
        ("llama.block_count", "u32", 80),
        ("llama.embedding_length", "u32", 8192),
        ("llama.attention.head_count", "u32", 64),
        ("llama.attention.head_count_kv", "u32", 8),
    ]))
    monkeypatch.setattr("waerhouse.runtime.gguf.gguf_total_bytes", lambda _p: 40 * GIB)
    monkeypatch.setattr(ls, "_gpu_budget_bytes", lambda _s=None: 20 * GIB)
    monkeypatch.setattr(
        "waerhouse.runtime.config.probe_flags",
        lambda _exe: ServerFlags(fa=True, fa_value=True, ctk=True, ctv=True, jinja=True, n_cpu_moe=True, override_tensor=True),
    )
    logs = []
    monkeypatch.setattr("waerhouse.worker_log.log", lambda event, text="", **fields: logs.append((event, dict(fields))))
    monkeypatch.setattr(ls, "IDLE_CHECK_S", 0.01)
    procs = []
    server = ManagedServer("llamacpp")
    launch = LaunchModel(gguf=str(gguf), mmproj="", alias="dense-70b")
    try:
        server.start(
            launch, exe=str(exe), base_url="http://127.0.0.1:8081/v1", ctx=16384, ngl=99,
            session=_Health(), timeout=5, popen=lambda args, **kw: (procs.append(_Proc(args)) or procs[-1]),
        )
        argv = procs[0].args
        assert "--n-cpu-moe" not in argv and "--cpu-moe" not in argv and "-ot" not in argv
        assert not any(event == "llama-server-moe-offload" for event, _ in logs)
    finally:
        server.stop("test done")
        if ls._MANAGER is not None:
            ls._MANAGER._closed = True
            ls._MANAGER.close("test done")


def test_gpu_resident_llama_bytes_subtracts_moe_cpu_offload(tmp_path, monkeypatch):
    gguf = tmp_path / "moe.gguf"
    gguf.write_bytes(_gguf_bytes([
        ("general.architecture", "str", "qwen3moe"),
        ("qwen3moe.block_count", "u32", 48),
        ("qwen3moe.expert_count", "u32", 128),
        ("qwen3moe.embedding_length", "u32", 2048),
        ("qwen3moe.expert_feed_forward_length", "u32", 768),
        ("qwen3moe.attention.head_count", "u32", 32),
        ("qwen3moe.attention.head_count_kv", "u32", 4),
    ]))
    monkeypatch.setattr(os.path, "getsize", lambda _p: 33 * GIB)
    full = gr.llama_bytes(str(gguf), "", ["-c", "16384", "-ctk", "q8_0", "-ngl", "99"])
    half = gr.llama_bytes(str(gguf), "", ["-c", "16384", "-ctk", "q8_0", "-ngl", "99", "--n-cpu-moe", "24"])
    all_cpu = gr.llama_bytes(str(gguf), "", ["-c", "16384", "-ctk", "q8_0", "-ngl", "99", "--cpu-moe"])
    ot_all = gr.llama_bytes(str(gguf), "", ["-c", "16384", "-ctk", "q8_0", "-ngl", "99", "-ot", "ffn_.*_exps=CPU"])
    ot_part = gr.llama_bytes(str(gguf), "", ["-c", "16384", "-ctk", "q8_0", "-ngl", "99", "-ot", "blk\\.(0|1|2|3|4|5|6|7|8|9|10|11)\\.ffn_.*_exps=CPU"])
    assert all_cpu == ot_all < half < ot_part < full
