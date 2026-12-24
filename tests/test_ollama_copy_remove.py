"""Copy an Ollama GGUF into the models folder, and remove it from Ollama only after a verified copy.

No real `ollama` binary, no network, and no GPU. The ~/.ollama tree is a fake folder we never write.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from waerhouse.runtime.gguf import ollama_refs
from waerhouse.runtime.ollama_transfer import (
    TransferError,
    confirm_remove_text,
    copy_ollama_blob,
    dest_name,
    find_verified_copy,
    ollama_rm,
    repoint_agents,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _entry(tmp_path, payload=b"gguf-weights", *, alias="ollama-qwen3-8b", name="qwen3:8b"):
    blob = tmp_path / "blobs" / f"sha256-{_sha(payload)}"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(payload)
    return {
        "alias": alias,
        "path": str(blob),
        "size": len(payload),
        "source": "ollama",
        "read_only": True,
        "sha256": _sha(payload),
        "ollama_name": name,
    }, blob


@pytest.fixture
def plenty(monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 100.0)


def test_dest_name_is_the_alias_as_a_gguf():
    assert dest_name("ollama-qwen3-8b") == "ollama-qwen3-8b.gguf"
    assert dest_name("weird/name") == "weird-name.gguf"


def test_copy_uses_a_sensible_name_and_leaves_the_blob_alone(tmp_path, plenty):
    entry, blob = _entry(tmp_path)
    before = blob.stat().st_mtime_ns
    listing = sorted(path.name for path in blob.parent.iterdir())
    dest = tmp_path / "gguf"
    progress = []
    path = copy_ollama_blob(entry, dest, progress=lambda done, total: progress.append((done, total)))
    assert path == dest / "ollama-qwen3-8b.gguf"
    assert path.read_bytes() == b"gguf-weights"
    assert find_verified_copy(entry, dest) == path
    assert blob.read_bytes() == b"gguf-weights" and blob.stat().st_mtime_ns == before
    assert sorted(path.name for path in blob.parent.iterdir()) == listing
    assert not list(dest.glob("*.part"))
    assert progress and progress[-1][0] == len(b"gguf-weights")


def test_copy_reads_the_manifest_blob_and_digest(tmp_path, plenty):
    root = tmp_path / ".ollama"
    manifests = root / "models" / "manifests" / "registry.ollama.ai" / "library" / "qwen3"
    blobs = root / "models" / "blobs"
    manifests.mkdir(parents=True)
    blobs.mkdir(parents=True)
    payload = b"manifest-weights"
    digest = _sha(payload)
    (blobs / f"sha256-{digest}").write_bytes(payload)
    (manifests / "8b").write_text(json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model",
                    "digest": f"sha256:{digest}", "size": len(payload)}],
    }), encoding="utf-8")
    [entry] = ollama_refs(root)
    assert entry.ollama_name == "qwen3:8b" and entry.sha256 == digest
    path = copy_ollama_blob(entry, tmp_path / "gguf")
    assert path.name == "ollama-qwen3-8b.gguf"
    assert path.read_bytes() == payload
    assert (blobs / f"sha256-{digest}").read_bytes() == payload


def test_a_namespaced_manifest_keeps_the_namespace(tmp_path):
    root = tmp_path / ".ollama"
    manifests = root / "models" / "manifests" / "registry.ollama.ai" / "someone" / "tool-model"
    blobs = root / "models" / "blobs"
    manifests.mkdir(parents=True)
    blobs.mkdir(parents=True)
    payload = b"ns"
    digest = _sha(payload)
    (blobs / f"sha256-{digest}").write_bytes(payload)
    (manifests / "latest").write_text(json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model",
                    "digest": f"sha256:{digest}", "size": 2}],
    }), encoding="utf-8")
    [entry] = ollama_refs(root)
    assert entry.ollama_name == "someone/tool-model:latest"
    assert entry.alias == "ollama-tool-model-latest"


def test_a_second_copy_is_a_no_op_when_the_file_already_matches(tmp_path, plenty):
    entry, blob = _entry(tmp_path)
    dest = tmp_path / "gguf"
    first = copy_ollama_blob(entry, dest)
    mtime = first.stat().st_mtime_ns
    again = copy_ollama_blob(entry, dest)
    assert again == first and first.stat().st_mtime_ns == mtime
    assert blob.is_file()


def test_an_existing_different_file_is_not_overwritten(tmp_path, plenty):
    entry, _blob = _entry(tmp_path)
    dest = tmp_path / "gguf"
    dest.mkdir()
    existing = dest / "ollama-qwen3-8b.gguf"
    existing.write_bytes(b"someone-else")
    with pytest.raises(TransferError, match="already in the models folder"):
        copy_ollama_blob(entry, dest)
    assert existing.read_bytes() == b"someone-else"
    assert find_verified_copy(entry, dest) is None


def test_a_bad_checksum_sets_the_part_aside(tmp_path, plenty):
    entry, blob = _entry(tmp_path)
    entry["sha256"] = "ab" * 32
    dest = tmp_path / "gguf"
    with pytest.raises(TransferError, match="checksum"):
        copy_ollama_blob(entry, dest)
    assert not (dest / "ollama-qwen3-8b.gguf").exists()
    assert not (dest / "ollama-qwen3-8b.gguf.part").exists()
    assert (dest / "ollama-qwen3-8b.gguf.part.bad").read_bytes() == blob.read_bytes()


def test_not_enough_disk_refuses_before_writing(tmp_path, monkeypatch):
    entry, _blob = _entry(tmp_path)
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 0.0)
    dest = tmp_path / "gguf"
    dest.mkdir()
    with pytest.raises(TransferError, match="free disk"):
        copy_ollama_blob(entry, dest)
    assert list(dest.iterdir()) == []


def test_ollama_rm_is_a_fixed_argv_and_never_uses_a_shell():
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    ollama_rm("qwen3:8b", run=fake_run)
    argv, kwargs = calls[-1]
    assert argv == ["ollama", "rm", "qwen3:8b"]
    assert kwargs["shell"] is False
    with pytest.raises(TransferError, match="not an Ollama model"):
        ollama_rm("-f", run=fake_run)
    assert len(calls) == 1

    def boom(argv, **kwargs):
        raise FileNotFoundError("ollama")

    with pytest.raises(TransferError, match="not on the PATH"):
        ollama_rm("qwen3:8b", run=boom)

    def fail(argv, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="model not found")

    with pytest.raises(TransferError, match="model not found"):
        ollama_rm("qwen3:8b", run=fail)


def test_repoint_moves_only_matching_ollama_agents():
    updates = []

    class Client:
        def list_providers(self):
            return [
                {"id": "ollama", "kind": "ollama"},
                {"id": "lc", "kind": "llamacpp"},
                {"id": "xai", "kind": "xai"},
            ]

        def list_agents(self):
            return [
                {"id": "a", "name": "Qwen", "provider_id": "ollama", "model": "qwen3:8b",
                 "personality": "Be brief.", "tool_search": True, "reply_mode": "always"},
                {"id": "b", "name": "Other", "provider_id": "ollama", "model": "llama3:latest",
                 "personality": "Stay."},
                {"id": "c", "name": "Cloud", "provider_id": "xai", "model": "qwen3:8b", "personality": "Nope."},
                {"id": "e", "name": "Latest", "provider_id": "ollama", "model": "llama3", "personality": "Hi."},
            ]

        def update_agent(self, agent_id, **fields):
            updates.append((agent_id, fields))
            return fields

    changed = repoint_agents(Client(), "qwen3:8b", "ollama-qwen3-8b")
    assert changed == ["a"]
    assert updates[0][0] == "a"
    row = updates[0][1]
    assert row["provider_id"] == "lc" and row["model"] == "ollama-qwen3-8b"
    assert row["personality"] == "Be brief." and row["tool_search"] is True
    assert row["previous_provider"] == "ollama" and row["previous_model"] == "qwen3:8b"
    later = repoint_agents(Client(), "llama3:latest", "ollama-llama3-latest")
    assert later == ["b", "e"]  # a missing tag is :latest


def test_confirm_text_names_the_model_and_what_will_happen():
    text = confirm_remove_text("qwen3:8b", "ollama-qwen3-8b")
    assert "qwen3:8b" in text and "ollama-qwen3-8b" in text
    assert "ollama rm qwen3:8b" in text
    assert "local runtime" in text.lower() or "local runtime" in text
    assert "models folder" in text


def test_remove_from_ollama_is_disabled_until_a_verified_copy_and_asks_first(
    qtbot, monkeypatch, tmp_path, plenty,
):
    from PySide6.QtWidgets import QLabel, QMessageBox, QPushButton

    from waerhouse.ui.runtime_page import RuntimePage

    entry, blob = _entry(tmp_path)
    dest = tmp_path / "models" / "gguf" / dest_name(entry["alias"])
    asked = []
    rms = []

    def rows(_settings=None):
        copied = ""
        if dest.is_file() and _sha(dest.read_bytes()) == entry["sha256"]:
            copied = str(dest)
        return [dict(entry, vram_gb=1.0, mmproj="", copied=copied)]

    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", rows)
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *args, **kwargs: asked.append(args[2] if len(args) > 2 else kwargs) or QMessageBox.StandardButton.No),
    )

    class Client:
        def get_settings(self):
            return {}

        def list_providers(self):
            return [{"id": "ollama", "kind": "ollama"}, {"id": "lc", "kind": "llamacpp"}]

        def list_agents(self):
            return [{"id": "a", "name": "Qwen", "provider_id": "ollama", "model": "qwen3:8b",
                     "personality": "Keep me.", "reply_mode": "always"}]

        def update_agent(self, agent_id, **fields):
            raise AssertionError("no update before a confirmed remove")

    page = RuntimePage(Client())
    qtbot.addWidget(page)
    page.show()
    qtbot.waitUntil(lambda: page.findChild(QPushButton, "copyModel_0") is not None, timeout=4000)
    remove = page.findChild(QPushButton, "removeOllama_0")
    assert remove is not None and not remove.isEnabled()
    remove.click()  # disabled, so this should do nothing even if click() fires
    assert asked == [] and rms == []

    page.findChild(QPushButton, "copyModel_0").click()
    qtbot.waitUntil(lambda: dest.is_file(), timeout=4000)
    qtbot.waitUntil(lambda: page.findChild(QPushButton, "removeOllama_0") is not None
                    and page.findChild(QPushButton, "removeOllama_0").isEnabled(), timeout=4000)

    page.findChild(QPushButton, "removeOllama_0").click()
    assert asked and "qwen3:8b" in str(asked[0])
    assert "ollama rm qwen3:8b" in str(asked[0])
    assert not rms  # declined
    assert blob.is_file()
    assert dest.is_file()

    updates = []
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )

    def fake_rm(name, run=None):
        rms.append(name)

    monkeypatch.setattr("waerhouse.runtime.ollama_transfer.ollama_rm", fake_rm)

    class Live(Client):
        def list_agents(self):
            return [{"id": "a", "name": "Qwen", "provider_id": "ollama", "model": "qwen3:8b",
                     "personality": "Keep me.", "reply_mode": "always"}]

        def update_agent(self, agent_id, **fields):
            updates.append((agent_id, fields))
            return fields

    page.client = Live()
    page.findChild(QPushButton, "removeOllama_0").click()
    qtbot.waitUntil(lambda: rms == ["qwen3:8b"], timeout=4000)
    qtbot.waitUntil(
        lambda: page.findChild(QLabel, "runtimeStatus").text() == "Removed from Ollama.",
        timeout=4000,
    )
    assert updates and updates[0][0] == "a"
    assert updates[0][1]["provider_id"] == "lc"
    assert updates[0][1]["model"] == "ollama-qwen3-8b"
    assert updates[0][1]["personality"] == "Keep me."
    assert blob.is_file()  # we never delete the fake blob ourselves; only ollama rm (mocked) ran
    page.close()


def _log_rows(tmp_path):
    path = tmp_path / "logs" / "runtime.log"
    if not path.is_file():
        return []
    import json
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def test_copy_records_a_tag_mapping_and_logs(tmp_path, plenty):
    from waerhouse.runtime.ollama_transfer import alias_for_ollama_name, lookup_copy_mapping

    entry, _blob = _entry(
        tmp_path,
        alias="ollama-Qwen3.8-27B-Instruct-latest",
        name="orcarouter/Qwen3.8-27B-Instruct:latest",
    )
    dest = tmp_path / "gguf"
    path = copy_ollama_blob(entry, dest)
    assert path.name == "ollama-Qwen3.8-27B-Instruct-latest.gguf"
    assert alias_for_ollama_name("orcarouter/Qwen3.8-27B-Instruct") == "ollama-Qwen3.8-27B-Instruct-latest"
    mapped = lookup_copy_mapping("orcarouter/Qwen3.8-27B-Instruct")
    assert mapped is not None and mapped["alias"] == "ollama-Qwen3.8-27B-Instruct-latest"
    assert lookup_copy_mapping("orcarouter/Qwen3.8-27B-Instruct:latest")["path"] == str(path)
    events = [row["event"] + ":" + str(row.get("outcome")) for row in _log_rows(tmp_path)]
    assert "ollama_copy:start" in events and "ollama_copy:ok" in events


def test_copy_refuses_when_the_log_cannot_be_written(tmp_path, plenty, monkeypatch):
    from waerhouse.runtime.eventlog import LogError

    entry, _blob = _entry(tmp_path)
    dest = tmp_path / "gguf"

    def boom(*_a, **_k):
        raise LogError("the runtime log could not be written")

    monkeypatch.setattr("waerhouse.runtime.eventlog.record", boom)
    with pytest.raises(TransferError, match="could not be logged"):
        copy_ollama_blob(entry, dest)
    assert not dest.exists() or list(dest.iterdir()) == []


def test_resolve_model_maps_an_ollama_tag_to_the_copied_gguf(tmp_path, plenty, monkeypatch):
    from waerhouse.providers import llamacpp_server as ls

    entry, _blob = _entry(
        tmp_path,
        alias="ollama-Qwen3.8-27B-Instruct-latest",
        name="orcarouter/Qwen3.8-27B-Instruct:latest",
    )
    dest = tmp_path / "gguf"
    path = copy_ollama_blob(entry, dest)
    monkeypatch.setenv("WAERHOUSE_NO_STRAY_SCAN", "1")
    for name in (
        "orcarouter/Qwen3.8-27B-Instruct:latest",
        "orcarouter/Qwen3.8-27B-Instruct",
        "ollama-Qwen3.8-27B-Instruct-latest",
    ):
        launch = ls.resolve_model(name, dest)
        assert launch is not None, name
        assert Path(launch.gguf) == path
        assert launch.alias == "ollama-Qwen3.8-27B-Instruct-latest"


def test_resolve_model_still_maps_a_tag_without_a_sidecar(tmp_path, monkeypatch):
    from waerhouse.providers import llamacpp_server as ls

    dest = tmp_path / "gguf"
    dest.mkdir()
    path = dest / "ollama-Qwen3.8-27B-Instruct-latest.gguf"
    path.write_bytes(b"gguf")
    monkeypatch.setenv("WAERHOUSE_NO_STRAY_SCAN", "1")
    launch = ls.resolve_model("orcarouter/Qwen3.8-27B-Instruct:latest", dest)
    assert launch is not None and Path(launch.gguf) == path


def test_start_error_lists_searched_dirs_and_omits_the_log_when_it_never_started(tmp_path):
    from waerhouse.providers import llamacpp_server as ls
    from waerhouse.providers.llamacpp import LlamaCppProvider, _runtime_log  # noqa: F401

    empty = tmp_path / "empty-models"
    empty.mkdir()
    session = type("S", (), {})()  # unused; _ensure_server hits resolve first after down check

    class DownSession:
        def get(self, *a, **k):
            raise ConnectionError("down")

    from waerhouse.providers.llamacpp import LlamaCppDown, LlamaCppProvider as P

    provider = P(DownSession(), models_dir=str(empty), auto_start=True, provider_id="lc")
    # Make it a managed auto-start provider on loopback.
    with pytest.raises(ls.LlamaCppStartError) as info:
        provider._ensure_server("orcarouter/Qwen3.8-27B-Instruct:latest")
    text = str(info.value)
    assert "no GGUF for orcarouter/Qwen3.8-27B-Instruct:latest in " in text
    assert str(empty) in text
    assert "see logs\\llama-server.log" not in text
    assert info.value.see_log is False
    events = [row for row in _log_rows(tmp_path) if row.get("event") == "llama_start"]
    assert events and events[-1].get("outcome") == "error"


def test_discover_drops_ollama_refs_when_ollama_lists_none(tmp_path, monkeypatch):
    from waerhouse.runtime.gguf import discover, invalidate_ollama_discovery, ollama_refs

    root = tmp_path / ".ollama"
    manifests = root / "models" / "manifests" / "registry.ollama.ai" / "library" / "qwen3"
    blobs = root / "models" / "blobs"
    manifests.mkdir(parents=True)
    blobs.mkdir(parents=True)
    payload = b"still-on-disk"
    digest = _sha(payload)
    (blobs / f"sha256-{digest}").write_bytes(payload)
    (manifests / "8b").write_text(json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model",
                    "digest": f"sha256:{digest}", "size": len(payload)}],
    }), encoding="utf-8")
    assert ollama_refs(root) and ollama_refs(root)[0].ollama_name == "qwen3:8b"
    monkeypatch.delenv("WAERHOUSE_NO_STRAY_SCAN", raising=False)
    invalidate_ollama_discovery()
    monkeypatch.setattr("waerhouse.runtime.gguf.installed_ollama_names", lambda **_k: [])
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "local.gguf").write_bytes(b"g")
    found = discover({}, scan_dirs=[folder], include_ollama=True, ollama_root=root)
    assert [item.alias for item in found] == ["local"]
    invalidate_ollama_discovery()
    monkeypatch.setattr("waerhouse.runtime.gguf.installed_ollama_names", lambda **_k: ["qwen3:8b"])
    found = discover({}, scan_dirs=[folder], include_ollama=True, ollama_root=root)
    assert [item.alias for item in found] == ["local", "ollama-qwen3-8b"]


def test_copy_points_matching_agents_at_the_local_copy(qtbot, monkeypatch, tmp_path, plenty):
    from PySide6.QtWidgets import QLabel, QPushButton

    from waerhouse.ui.runtime_page import RuntimePage

    entry, blob = _entry(tmp_path)
    dest = tmp_path / "models" / "gguf"
    updates = []

    def rows(_settings=None):
        copied = ""
        path = dest / dest_name(entry["alias"])
        if path.is_file() and _sha(path.read_bytes()) == entry["sha256"]:
            copied = str(path)
        return [dict(entry, vram_gb=1.0, mmproj="", copied=copied)]

    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", rows)
    monkeypatch.setattr("waerhouse.localgen.models.models_dir", lambda: tmp_path / "models")

    class Client:
        def get_settings(self):
            return {}

        def list_providers(self):
            return [{"id": "ollama", "kind": "ollama"}, {"id": "lc", "kind": "llamacpp"}]

        def list_agents(self):
            return [{"id": "hero", "name": "Hero", "provider_id": "ollama", "model": "qwen3:8b",
                     "personality": "Keep me.", "reply_mode": "always"}]

        def update_agent(self, agent_id, **fields):
            updates.append((agent_id, fields))
            return fields

    page = RuntimePage(Client())
    qtbot.addWidget(page)
    page.show()
    qtbot.waitUntil(lambda: page.findChild(QPushButton, "copyModel_0") is not None, timeout=4000)
    page.findChild(QPushButton, "copyModel_0").click()
    qtbot.waitUntil(
        lambda: "Copied. Pointed 1 agent at the local copy." in page.findChild(QLabel, "runtimeStatus").text(),
        timeout=4000,
    )
    assert (dest / dest_name(entry["alias"])).is_file()
    assert blob.is_file()
    assert updates and updates[0][0] == "hero"
    assert updates[0][1]["provider_id"] == "lc"
    assert updates[0][1]["model"] == "ollama-qwen3-8b"
    assert updates[0][1]["previous_provider"] == "ollama"
    assert updates[0][1]["previous_model"] == "qwen3:8b"
    assert updates[0][1]["personality"] == "Keep me."
    events = [row["event"] for row in _log_rows(tmp_path)]
    assert "ollama_copy" in events and "ollama_repoint" in events
    page.close()


def test_ollama_dropdown_drops_removed_models_when_the_list_is_empty(qtbot, monkeypatch):
    from waerhouse.ui.dialogs import AgentEditor

    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", lambda _settings=None: [])

    class Client:
        def list_providers(self):
            return [{"id": "ollama", "name": "Ollama", "kind": "ollama", "base_url": "http://127.0.0.1:11434"}]

        def models_status(self, provider_id):
            return {"models": [], "error": ""}

        def list_models(self, provider_id):
            return []

        def get_settings(self):
            return {}

        def __getattr__(self, name):
            def call(*a, **k):
                raise RuntimeError("offline")
            return call

    editor = AgentEditor(
        Client(),
        {"id": "a", "name": "Hero", "toolsets_v": 1, "provider_id": "ollama",
         "model": "orcarouter/Qwen3.8-27B-Instruct:latest"},
        None,
    )
    qtbot.addWidget(editor)
    qtbot.waitUntil(lambda: editor.provider.count() > 0, timeout=3000)
    for thread in list(editor._threads):
        thread.wait(2000)
    from waerhouse.ui.model_combo import MISSING_SUFFIX, current_model

    stale = "orcarouter/Qwen3.8-27B-Instruct:latest"
    qtbot.waitUntil(lambda: editor.model_list.findText(stale) < 0, timeout=4000)
    # Saved selection stays visible as missing; it is not a regular installed item.
    assert editor.model_list.findText(stale + MISSING_SUFFIX) >= 0
    assert current_model(editor.model_list) == stale
    assert editor.model_list.findText("llama3.1") < 0
    editor._touched = False


def test_list_agents_rewrites_a_llamacpp_ollama_tag_to_the_copied_alias(tmp_path, plenty):
    from waerhouse.runtime.ollama_transfer import record_copy_mapping
    from waerhouse.store import Store

    dest = tmp_path / "models" / "gguf"
    dest.mkdir(parents=True)
    path = dest / "ollama-Qwen3.8-27B-Instruct-latest.gguf"
    path.write_bytes(b"gguf")
    tag = "orcarouter/Qwen3.8-27B-Instruct:latest"
    alias = "ollama-Qwen3.8-27B-Instruct-latest"
    record_copy_mapping(tag, alias, str(path))
    store = Store(tmp_path)
    store.save_providers([
        {"id": "lc", "kind": "llamacpp"},
        {"id": "ollama", "kind": "ollama"},
    ])
    store.save_agents([
        {"id": "hero", "name": "Hero", "provider_id": "lc", "model": tag, "personality": "Keep me."},
        {"id": "ollama-bot", "name": "Orca", "provider_id": "ollama", "model": tag, "personality": "Stay."},
    ])
    rows = {row["id"]: row for row in store.list_agents()}
    assert rows["hero"]["model"] == alias
    assert rows["hero"]["previous_model"] == tag
    assert rows["hero"]["personality"] == "Keep me."
    assert rows["hero"]["provider_id"] == "lc"
    assert rows["ollama-bot"]["model"] == tag and "previous_model" not in rows["ollama-bot"]
    again = {row["id"]: row for row in store.list_agents()}
    assert again["hero"]["previous_model"] == tag and again["hero"]["model"] == alias


def test_llamacpp_dropdown_lists_only_folder_aliases_and_saves_the_mapped_alias(
    qtbot, monkeypatch,
):
    from waerhouse.ui.dialogs import AgentEditor

    rows = [
        {"alias": "ollama-Qwen3.8-27B-Instruct-latest", "source": "folder",
         "stem": "ollama-Qwen3.8-27B-Instruct-latest"},
        {"alias": "ollama-other-latest", "source": "ollama", "ollama_name": "other:latest",
         "stem": "ollama-other-latest"},
    ]
    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", lambda _settings=None: list(rows))

    def canon(model, models_dir=None, launch_dir=None):
        text = str(model or "").strip()
        if "orcarouter" in text or text == "ollama-Qwen3.8-27B-Instruct-latest":
            return "ollama-Qwen3.8-27B-Instruct-latest"
        return text

    monkeypatch.setattr("waerhouse.providers.llamacpp_server.canonical_model", canon)

    class Client:
        def list_providers(self):
            return [
                {"id": "lc", "name": "llama.cpp", "kind": "llamacpp", "base_url": "http://127.0.0.1:8081/v1"},
                {"id": "ollama", "name": "Ollama", "kind": "ollama"},
            ]

        def get_settings(self):
            return {}

        def list_models(self, provider_id):
            raise AssertionError("llamacpp dropdown should use folder entries, not list_models")

        def __getattr__(self, name):
            def call(*a, **k):
                raise RuntimeError("offline")
            return call

    tag = "orcarouter/Qwen3.8-27B-Instruct:latest"
    alias = "ollama-Qwen3.8-27B-Instruct-latest"
    editor = AgentEditor(
        Client(),
        {"id": "hero", "name": "Hero", "toolsets_v": 1, "provider_id": "lc", "model": tag},
        None,
    )
    qtbot.addWidget(editor)
    qtbot.waitUntil(lambda: editor.provider.count() > 0, timeout=3000)
    for thread in list(editor._threads):
        thread.wait(2000)
    qtbot.waitUntil(lambda: editor.model_list.findText(alias) >= 0, timeout=4000)
    names = [editor.model_list.itemText(i) for i in range(editor.model_list.count())]
    assert alias in names
    assert "ollama-other-latest" not in names
    assert tag not in names
    assert editor.model_list.currentText() == alias
    assert editor._payload()["model"] == alias
    editor._touched = False

