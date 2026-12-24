"""GGUF discovery, a small header reader, and read-only Ollama manifest refs.

The fake .ollama tree is only read. The test checks that nothing under it changed."""

from __future__ import annotations

import json
import struct

from waerhouse.runtime.gguf import discover, estimate_vram_gb, ollama_refs, read_header, roots


def _gguf(pairs) -> bytes:
    parts = [b"GGUF", struct.pack("<I", 3), struct.pack("<Q", 0), struct.pack("<Q", len(pairs))]
    for key, kind, value in pairs:
        raw = key.encode()
        parts.append(struct.pack("<Q", len(raw)) + raw)
        if kind == "str":
            text = value.encode()
            parts.append(struct.pack("<I", 8) + struct.pack("<Q", len(text)) + text)
        elif kind == "u32":
            parts.append(struct.pack("<I", 4) + struct.pack("<I", int(value)))
        elif kind == "arr":
            parts.append(struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(value)))
            for item in value:
                text = item.encode()
                parts.append(struct.pack("<Q", len(text)) + text)
    return b"".join(parts)


def _listing(root):
    rows = []
    for path in sorted(root.rglob("*")):
        stat = path.stat()
        rows.append((str(path.relative_to(root)), stat.st_mtime_ns, stat.st_size, path.is_file()))
    return rows


def test_discovery_across_three_roots_pairs_mmproj_and_honours_the_launch_alias(tmp_path, monkeypatch):
    app = tmp_path / "appmodels"
    home = tmp_path / "homemods"
    extra = tmp_path / "extra"
    launch = tmp_path / "llama"
    (app / "gguf").mkdir(parents=True)
    home.mkdir()
    extra.mkdir()
    launch.mkdir()
    monkeypatch.setattr("waerhouse.localgen.models.models_dir", lambda: app)
    monkeypatch.setattr("waerhouse.providers.llamacpp.default_models_dir", lambda: home)
    (app / "gguf" / "Inkling-2-Mini-Instruct-AD-Q4_K.gguf").write_bytes(b"ink")
    (app / "gguf" / "mmproj-Inkling.gguf").write_bytes(b"proj")
    (home / "Qwen3-8B-Q4_K_M-00001-of-00002.gguf").write_bytes(b"a")
    (home / "Qwen3-8B-Q4_K_M-00002-of-00002.gguf").write_bytes(b"b")
    (home / "mmproj-qwen.gguf").write_bytes(b"q")
    (extra / "other-model.gguf").write_bytes(b"o")
    (extra / "mmproj-only.gguf").write_bytes(b"skip")
    (launch / "start.cmd").write_text(
        'llama-server -m "%MODEL%\\Inkling-2-Mini-Instruct-AD-Q4_K.gguf" --alias atomic-inkling-2-mini\n',
        encoding="utf-8",
    )
    found = roots({"runtime_extra_dirs": [str(extra), str(extra)]})
    assert found[0] == app / "gguf" and found[1] == home and found[2] == extra
    entries = discover({"runtime_extra_dirs": [str(extra)], "runtime_import_ollama": False}, launch_dir=launch)
    by_alias = {item.alias: item for item in entries}
    assert list(by_alias) == ["atomic-inkling-2-mini", "Qwen3-8B-Q4_K_M", "other-model"]
    ink = by_alias["atomic-inkling-2-mini"]
    assert ink.path.endswith("Inkling-2-Mini-Instruct-AD-Q4_K.gguf")
    assert ink.mmproj.endswith("mmproj-Inkling.gguf") and ink.source == "folder" and ink.read_only is False
    qwen = by_alias["Qwen3-8B-Q4_K_M"]
    assert qwen.path.endswith("00001-of-00002.gguf") and qwen.mmproj.endswith("mmproj-qwen.gguf")
    assert by_alias["other-model"].source == "folder"


def test_discovery_stops_at_500_files(tmp_path):
    folder = tmp_path / "many"
    folder.mkdir()
    for index in range(501):
        (folder / f"m{index:04d}.gguf").write_bytes(b"x")
    entries = discover({}, scan_dirs=[folder], include_ollama=False)
    assert len(entries) == 500
    assert entries[0].alias == "m0000"


def test_header_reader_on_a_synthetic_gguf_and_garbage(tmp_path):
    blob = _gguf([
        ("general.architecture", "str", "qwen2"),
        ("tokenizer.ggml.tokens", "arr", ["hi", "there"]),
        ("qwen2.block_count", "u32", 32),
        ("qwen2.attention.head_count_kv", "u32", 8),
        ("qwen2.embedding_length", "u32", 4096),
        ("qwen2.attention.head_count", "u32", 32),
        ("qwen2.context_length", "u32", 32768),
    ])
    path = tmp_path / "model.gguf"
    path.write_bytes(blob)
    header = read_header(path)
    assert header["general.architecture"] == "qwen2"
    assert header["qwen2.block_count"] == 32
    assert header["qwen2.attention.head_count_kv"] == 8
    assert header["qwen2.embedding_length"] == 4096
    assert header["qwen2.attention.head_count"] == 32
    assert header["qwen2.context_length"] == 32768
    assert "tokenizer.ggml.tokens" not in header
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"this is not a model")
    assert read_header(junk) == {}
    assert read_header(tmp_path / "missing.gguf") == {}
    short = tmp_path / "short.gguf"
    short.write_bytes(b"GGUF" + struct.pack("<I", 1))
    assert read_header(short) == {}
    size = 5_000_000_000
    figure = estimate_vram_gb(header, size, 16384, "q8_0")
    weights = size / (1024 ** 3)
    kv = 2.0 * 32 * 8 * (4096 / 32) * 16384 * 1.0 / (1024 ** 3)
    assert figure == round(weights + kv, 2)
    assert estimate_vram_gb({}, size, 16384, "q8_0") == round(weights, 2)
    assert estimate_vram_gb(None, -1, 0, "nope") == 0.0


def test_ollama_refs_are_read_only(tmp_path):
    root = tmp_path / ".ollama"
    manifests = root / "models" / "manifests" / "registry.ollama.ai" / "library" / "My Model!"
    blobs = root / "models" / "blobs"
    manifests.mkdir(parents=True)
    blobs.mkdir(parents=True)
    model_hex = "ab" * 32
    proj_hex = "cd" * 32
    (blobs / f"sha256-{model_hex}").write_bytes(b"weights")
    (blobs / f"sha256-{proj_hex}").write_bytes(b"proj")
    (manifests / "Q4_K").write_text(json.dumps({
        "layers": [
            {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{model_hex}", "size": 4321},
            {"mediaType": "application/vnd.ollama.image.projector", "digest": f"sha256:{proj_hex}", "size": 20},
            {"mediaType": "application/vnd.ollama.image.license", "digest": "sha256:" + "ee" * 32, "size": 3},
        ],
    }), encoding="utf-8")
    (manifests.parent / "broken").write_text("{not json", encoding="utf-8")
    before = _listing(root)
    entries = ollama_refs(root)
    after = _listing(root)
    assert before == after
    assert len(entries) == 1
    entry = entries[0]
    assert entry.alias == "ollama-My-Model-Q4_K"
    assert entry.path.endswith(f"sha256-{model_hex}")
    assert entry.mmproj.endswith(f"sha256-{proj_hex}")
    assert entry.size == 4321 and entry.source == "ollama" and entry.read_only is True
    assert entry.sha256 == model_hex and entry.ollama_name == "My Model!:Q4_K"
    # A missing blob is not a model. Folder entries stay ahead of Ollama refs.
    gone = tmp_path / "empty-ollama"
    (gone / "models" / "manifests" / "library" / "ghost").mkdir(parents=True)
    (gone / "models" / "manifests" / "library" / "ghost" / "latest").write_text(json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + "11" * 32, "size": 9}],
    }), encoding="utf-8")
    assert ollama_refs(gone) == []
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "local.gguf").write_bytes(b"g")
    mixed = discover({}, scan_dirs=[folder], include_ollama=True, ollama_root=root)
    assert [item.alias for item in mixed] == ["local", "ollama-My-Model-Q4_K"]
    assert mixed[0].source == "folder" and mixed[1].read_only is True
