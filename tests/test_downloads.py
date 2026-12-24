"""Model downloads: space check with exact numbers, plain-file folders (no symlinks), resume, cancel."""

from __future__ import annotations

import threading

import pytest

from waerhouse.localgen import models as m


@pytest.fixture
def root(tmp_path, monkeypatch):
    folder = tmp_path / "models-d"
    folder.mkdir()
    monkeypatch.setattr(m, "models_dir", lambda: folder)
    return folder


def test_preset_sizes_match_what_is_actually_downloaded():
    # fp16 SDXL parts: 0.23 + 1.29 + 4.78 + 0.16 GB. Not every fp32/onnx/openvino copy.
    assert m.IMAGE_PRESETS["sdxl-base"]["size_gb"] >= 6.5
    pats = m.patterns_for("stabilityai/stable-diffusion-xl-base-1.0")
    assert "unet/diffusion_pytorch_model.fp16.safetensors" in pats
    assert "*.safetensors" not in pats and not any(p.startswith("**/") for p in pats)
    assert not any("onnx" in p or "openvino" in p or "msgpack" in p for p in pats)
    light = m.IMAGE_PRESETS["sdxl-lightning"]
    assert m.patterns_for(light["unet_repo"], light) == [light["unet_file"]]
    assert light["size_gb"] >= 6.5 + 4.8
    assert "*.safetensors" in m.patterns_for("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    # hub patterns are fnmatch: root-level files (model_index.json) must match
    import fnmatch

    for repo_files, repo in (
        (["model_index.json", "unet/config.json", "tokenizer/vocab.txt"], "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
        (["model_index.json", "unet/diffusion_pytorch_model.fp16.safetensors", "unet/config.json"],
         "stabilityai/stable-diffusion-xl-base-1.0"),
    ):
        pats = m.patterns_for(repo)
        for name in repo_files:
            assert any(fnmatch.fnmatch(name, pat) for pat in pats), (repo, name)
    assert not any(
        fnmatch.fnmatch("unet/diffusion_pytorch_model.safetensors", pat)
        for pat in m.patterns_for("stabilityai/stable-diffusion-xl-base-1.0")
    )


def test_plan_gives_exact_required_and_free_numbers(root, monkeypatch):
    monkeypatch.setattr(m, "_free_bytes", lambda path: int(4.9 * 1024 ** 3))
    plan = m.plan_download(m.IMAGE_PRESETS["sdxl-base"], root)
    assert plan["ok"] is False
    assert plan["free_gb"] == 4.9
    assert plan["required_gb"] == 9.0
    msg = plan["message"]
    assert "needs about 9.0 GB" in msg and "4.9 GB free" in msg and "another drive" in msg and "Browse" in msg
    monkeypatch.setattr(m, "_free_bytes", lambda path: int(40 * 1024 ** 3))
    assert m.plan_download(m.IMAGE_PRESETS["sdxl-base"], root)["ok"] is True


def test_partial_download_counts_toward_the_space_needed(root, monkeypatch):
    preset = m.IMAGE_PRESETS["sdxl-base"]
    part = m.local_dir_for(preset["repo"], root)
    part.mkdir(parents=True)
    (part / "unet.part").write_bytes(b"x" * (3 * 1024 * 1024))
    monkeypatch.setattr(m, "folder_bytes", lambda path: int(5 * 1024 ** 3))
    monkeypatch.setattr(m, "_free_bytes", lambda path: int(4.5 * 1024 ** 3))
    plan = m.plan_download(preset, root)
    assert plan["download_gb"] == 2.0  # 7 GB estimate - 5 GB already on disk
    assert plan["ok"] is True  # 2 + 2 spare <= 4.5 free


def test_disk_refusal_reports_the_message_and_never_touches_the_network(root, monkeypatch):
    monkeypatch.setattr(m, "_free_bytes", lambda path: 1024)
    detail = []
    err = m.download_preset(m.IMAGE_PRESETS["sdxl-base"], detail=detail)
    assert err == "disk"
    assert "free" in detail[0] and "needs about" in detail[0]


class _Snap:
    """snapshot_download stand-in that checks how it is called and writes a file."""

    def __init__(self, fail=None, chunks=3):
        self.kwargs = None
        self.fail = fail
        self.chunks = chunks

    def __call__(self, repo, **kwargs):
        self.kwargs = kwargs
        bar = kwargs["tqdm_class"](total=300, unit="B", desc="file")
        for _ in range(self.chunks):
            bar.update(100)
        if self.fail:
            raise self.fail
        from pathlib import Path

        Path(kwargs["local_dir"], "model.safetensors").write_bytes(b"x")
        return kwargs["local_dir"]


def _patch_snap(monkeypatch, fake):
    import types
    import sys

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)


def test_download_uses_local_dir_without_symlinks_and_marks_complete(root, monkeypatch):
    pytest.importorskip("huggingface_hub", reason="huggingface_hub is only installed with local media (INSTALL_LOCAL_MEDIA)")
    monkeypatch.setattr(m, "_free_bytes", lambda path: 100 * 1024 ** 3)
    fake = _Snap()
    _patch_snap(monkeypatch, fake)
    lines = []
    assert m.download("org/model", lines.append, estimate_gb_value=1.0) == ""
    folder = m.local_dir_for("org/model", root)
    assert fake.kwargs["local_dir"] == str(folder)
    assert "cache_dir" not in fake.kwargs and "local_dir_use_symlinks" not in fake.kwargs
    assert (folder / m.COMPLETE_MARK).is_file()
    assert m.is_downloaded("org/model", root)
    assert not any(p.is_symlink() for p in folder.rglob("*"))
    assert any("Downloading" in line and "%" in line for line in lines)
    # the model loads from that folder, offline
    source, kw = m.model_source("org/model", root)
    assert source == str(folder) and kw == {"local_files_only": True}
    # nothing downloaded under another name still uses the old cache layout
    source, kw = m.model_source("other/model", root)
    assert source == "other/model" and kw["cache_dir"] == str(root)


def test_failed_download_is_not_marked_complete_and_explains_itself(root, monkeypatch):
    pytest.importorskip("huggingface_hub", reason="huggingface_hub is only installed with local media (INSTALL_LOCAL_MEDIA)")
    monkeypatch.setattr(m, "_free_bytes", lambda path: 100 * 1024 ** 3)
    full = OSError(28, "No space left on device")
    _patch_snap(monkeypatch, _Snap(fail=full))
    detail = []
    assert m.download("org/model", estimate_gb_value=1.0, detail=detail) == "error"
    assert "filled up" in detail[0]
    assert not m.is_downloaded("org/model", root)


def test_cancel_stops_the_download_and_a_second_run_finishes(root, monkeypatch):
    pytest.importorskip("huggingface_hub", reason="huggingface_hub is only installed with local media (INSTALL_LOCAL_MEDIA)")
    monkeypatch.setattr(m, "_free_bytes", lambda path: 100 * 1024 ** 3)
    cancel = threading.Event()
    lines = []

    def progress(line):
        lines.append(line)
        cancel.set()

    _patch_snap(monkeypatch, _Snap())
    detail = []
    assert m.download("org/model", progress, estimate_gb_value=1.0, cancel=cancel, detail=detail) == "cancelled"
    assert "resume" in detail[0].lower()
    assert not m.is_downloaded("org/model", root)
    cancel.clear()
    assert m.download("org/model", estimate_gb_value=1.0, cancel=cancel) == ""
    assert m.is_downloaded("org/model", root)


@pytest.mark.parametrize(
    "exc,word",
    [
        (OSError(28, "No space left on device"), "filled up"),
        (PermissionError(13, "Access is denied"), "write"),
        (OSError("[WinError 206] The filename or extension is too long"), "too long"),
        (ConnectionError("boom"), "huggingface.co"),
        (RuntimeError("404 Client Error: Repository not found"), "not found"),
    ],
)
def test_error_explanations(exc, word, root):
    assert word in m.explain_download_error(exc, root)


def test_real_download_resumes_with_plain_files(root, monkeypatch):
    """Tiny public repo from the real hub: no symlinks, completes, and a cancelled run resumes."""
    try:
        import urllib.request

        urllib.request.urlopen("https://huggingface.co/api/models/hf-internal-testing/tiny-random-bert", timeout=8)
        import huggingface_hub  # noqa: F401
    except Exception:
        pytest.skip("no network or huggingface_hub")
    repo = "hf-internal-testing/tiny-random-bert"
    cancel = threading.Event()
    seen = []

    def progress(line):
        seen.append(line)
        cancel.set()

    first = m.download(repo, progress, estimate_gb_value=0.01, cancel=cancel)
    assert first in {"cancelled", ""}  # tiny file may finish before the first progress tick
    cancel.clear()
    assert m.download(repo, estimate_gb_value=0.01, cancel=cancel) == ""
    folder = m.local_dir_for(repo, root)
    assert (folder / "model.safetensors").is_file()
    assert not any(p.is_symlink() for p in folder.rglob("*"))
    assert m.is_downloaded(repo, root)


# --- host API + settings UI ----------------------------------------------------------------------

import time
from datetime import date

from waerhouse.client import ClientError, HostClient
from waerhouse.host import Host
from waerhouse.profile import Profile, save_profile
from waerhouse.safety.checker import AllowChecker


def _host(tmp_path, monkeypatch, *, free_gb):
    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))
    folder = tmp_path / "models-d"
    monkeypatch.setattr(m, "models_dir", lambda: folder)
    folder.mkdir(exist_ok=True)
    monkeypatch.setattr(m, "_free_bytes", lambda path: int(free_gb * 1024 ** 3))
    monkeypatch.setattr(
        "waerhouse.localgen.install.local_media_status",
        lambda: {"installed": True, "gpu": {"vram_gb": 24, "name": "GPU"}, "models_dir": str(folder),
                 "models_drive": "C:", "free_disk_gb": free_gb, "plans": {}},
    )
    host = Host(tmp_path, checker=AllowChecker())
    host.start()
    return host, folder


def test_download_button_error_shows_exact_numbers_not_a_bare_disk_error(tmp_path, monkeypatch):
    host, _folder = _host(tmp_path, monkeypatch, free_gb=4.9)
    try:
        client = HostClient(host.base_url(), host.token)
        for kind, needs in (("image", "needs about 9.0 GB"), ("video", "needs about 36.2 GB")):
            with pytest.raises(ClientError) as err:
                client.local_media_download(kind)
            text = str(err.value)
            assert needs in text and "4.9 GB free" in text and "Browse" in text, text
            assert err.value.status == 400
    finally:
        host.stop()


def test_unwritable_models_folder_is_reported(tmp_path, monkeypatch):
    host, folder = _host(tmp_path, monkeypatch, free_gb=100)
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    monkeypatch.setattr(m, "models_dir", lambda: blocker / "sub")
    try:
        client = HostClient(host.base_url(), host.token)
        with pytest.raises(ClientError) as err:
            client.local_media_download("image")
        assert "Can't write to the Models folder" in str(err.value)
    finally:
        host.stop()


def test_download_job_progress_in_queue_and_cancel(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub", reason="huggingface_hub is only installed with local media (INSTALL_LOCAL_MEDIA)")
    host, folder = _host(tmp_path, monkeypatch, free_gb=100)
    release = threading.Event()
    started = threading.Event()

    def snap(repo, **kwargs):
        bar = kwargs["tqdm_class"](total=1000, unit="B")
        started.set()
        for _ in range(200):
            bar.update(5)
            time.sleep(0.01)
            if release.is_set():
                break
        from pathlib import Path

        Path(kwargs["local_dir"], "x.safetensors").write_bytes(b"1")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snap)
    try:
        client = HostClient(host.base_url(), host.token)
        job = client.local_media_download("image")
        assert started.wait(3)
        queue = client.queue()
        assert queue["downloads"] and queue["downloads"][0]["id"] == job["id"]
        assert "image" in queue["downloads"][0]["label"]
        assert client.cancel_queue_job(job["id"]) == {"cancelled": True}
        deadline = time.time() + 5
        row = {}
        while time.time() < deadline:
            row = client.local_media_job(job["id"])
            if row["status"] != "running":
                break
            time.sleep(0.05)
        assert row["status"] == "error" and "cancelled" in row["error"].lower()
        assert client.queue()["downloads"] == []
        assert not m.is_downloaded(m.IMAGE_PRESETS["sdxl-base"]["repo"], folder)
        # pressing Download again resumes and finishes
        release.set()
        job2 = client.local_media_download("image")
        deadline = time.time() + 5
        while time.time() < deadline:
            row = client.local_media_job(job2["id"])
            if row["status"] != "running":
                break
            time.sleep(0.05)
        assert row["status"] == "done" and row["ok"] is True
    finally:
        host.stop()


def test_settings_labels_vram_and_disk_and_browse_picks_a_folder(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QLabel, QLineEdit, QMessageBox, QPushButton

    from waerhouse.ui.dialogs import SettingsDialog

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))

    host, _folder = _host(tmp_path, monkeypatch, free_gb=4.9)
    try:
        client = HostClient(host.base_url(), host.token)
        dialog = SettingsDialog(client)
        qtbot.addWidget(dialog)
        dialog._apply_local_status({
            "installed": True, "gpu": {"name": "AMD Radeon RX 7900 XTX", "vram_gb": 23.98},
            "free_disk_gb": 4.9, "models_drive": "C:",
            "plans": {"image": m.plan_download(m.IMAGE_PRESETS["sdxl-base"], tmp_path)},
        })
        text = dialog.findChild(QLabel, "localMediaStatus").text()
        assert "GPU memory (VRAM): 23.98 GB" in text
        assert "Disk space free on C:" in text and "4.9 GB" in text
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path / "bigdrive")))
        dialog.findChild(QPushButton, "modelsBrowse").click()
        assert dialog.findChild(QLineEdit, "modelsDir").text() == str(tmp_path / "bigdrive")
        assert dialog._local_fields()["models_dir"] == str(tmp_path / "bigdrive")
        for thread in list(dialog._threads):
            thread.wait(3000)
        qtbot.wait(50)
    finally:
        host.stop()


def test_queue_panel_lists_downloads_with_cancel(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    from waerhouse.ui.main_window import MainWindow

    host, _folder = _host(tmp_path, monkeypatch, free_gb=100)
    try:
        client = HostClient(host.base_url(), host.token)
        window = MainWindow(client)
        qtbot.addWidget(window)
        window._show_queue({"running": None, "waiting": [], "downloads": [
            {"id": "j1", "label": "Downloading image model", "kind": "image", "progress": "Downloading 1.00 / 6.46 GB (15%)"},
        ]})
        assert "15%" in window.queue_label.text()
        buttons = window.findChildren(QPushButton, "queueCancel")
        assert len(buttons) == 1 and "download" in buttons[0].text()
    finally:
        host.stop()


def test_settings_dialog_is_short_scrollable_and_resizable(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox, QPushButton, QScrollArea

    from waerhouse.ui.dialogs import SettingsDialog

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        dialog = SettingsDialog(HostClient(host.base_url(), host.token))
        qtbot.addWidget(dialog)
        assert dialog.default_height() <= 720
        assert dialog.height() <= 720
        scroll = dialog.findChild(QScrollArea, "settingsScroll")
        assert scroll is not None and scroll.widgetResizable()
        # no fixed height: the user can drag it shorter or taller
        assert dialog.minimumHeight() < 400 and dialog.maximumHeight() > 5000
        dialog.resize(520, 300)
        assert dialog.height() <= 400
        # Save sits outside the scrolling content, so it stays visible
        save = [b for b in dialog.findChildren(QPushButton) if b.text() == "Save"][0]
        assert not scroll.isAncestorOf(save)
        for thread in list(dialog._threads):
            thread.wait(3000)
        qtbot.wait(50)
    finally:
        host.stop()


# --- prompt check without an xAI key -------------------------------------------------------------

from waerhouse.safety.checker import LocalChecker
from tests.check_runtime_fakes import install_llama_check_fakes


class _OllamaSession:
    def __init__(self, reply, status=200):
        self.reply, self.status, self.calls = reply, status, []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json))
        if self.status != 200:
            return type("R", (), {"status_code": self.status, "json": lambda s: {}})()
        return type("R", (), {"status_code": 200, "json": lambda s: {"choices": [{"message": {"content": self.reply}}]}})()


@pytest.mark.parametrize("reply,expected", [("NO", ""), ("YES", "child-check-yes"), ("maybe? no", "child-check-error"), ("", "child-check-error")])
def test_local_prompt_check_maps_replies_and_fails_closed(reply, expected, monkeypatch):
    install_llama_check_fakes(monkeypatch, cpu=True)
    session = _OllamaSession(reply)
    checker = LocalChecker(session, model="qwen3-vl:4b-instruct", base_url="http://localhost:11434/v1")
    assert checker.check_text("a red flower in a vase") == expected
    url, body = session.calls[-1]
    assert url.endswith("/chat/completions") and body["model"] == "qwen3-vl:4b-instruct"
    assert body["stream"] is False


def test_local_prompt_check_errors_block(monkeypatch):
    install_llama_check_fakes(monkeypatch, cpu=True)
    assert LocalChecker(_OllamaSession("NO", status=404), model="m").check_text("x") == "child-check-error"
    assert LocalChecker(None, model="m").check_text("x") == "child-check-error"


def test_host_prompt_checker_is_local_when_no_xai_key(tmp_path, monkeypatch):
    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))
    host = Host(tmp_path)
    try:
        inner = host.checker._inner()
        assert isinstance(inner, LocalChecker) and inner.model == "qwen3-vl:4b-instruct"
    finally:
        host.stop()


# --- indicators never cover the chat ------------------------------------------------------------


def test_typing_and_queue_indicators_are_own_rows_and_keep_the_chat_at_the_bottom(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from waerhouse.ui.main_window import MainWindow

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    host, _folder = _host(tmp_path, monkeypatch, free_gb=100)
    try:
        window = MainWindow(HostClient(host.base_url(), host.token))
        qtbot.addWidget(window)
        window.resize(1000, 520)
        window.show()
        qtbot.waitExposed(window)
        for index in range(40):
            window._add_message({"id": f"m{index}", "room_id": "", "role": "agent", "speaker_id": "a",
                                 "speaker_name": "Ada", "text": f"line {index} " * 6})
        qtbot.wait(150)
        bar = window.scroll.verticalScrollBar()
        assert bar.maximum() > 0 and bar.value() == bar.maximum()
        # the transcript really moved, not just the bar value
        last = window.chat_layout.itemAt(window.chat_layout.count() - 2).widget()
        view_bottom = window.scroll.viewport().height()
        assert last.mapTo(window.scroll.viewport(), last.rect().bottomLeft()).y() <= view_bottom + 2

        def chat_bottom():
            return window.scroll.mapTo(window, window.scroll.rect().bottomLeft()).y()

        def top_of(widget):
            return widget.mapTo(window, widget.rect().topLeft()).y()

        from PySide6.QtWidgets import QLabel

        from waerhouse.ui.main_window import Bubble

        # thinking shows on the working message, not as a bar above the input
        window._on_event({"type": "activity", "agent_id": "a", "state": "thinking"})
        qtbot.wait(150)
        bubbles = [b for b in window.transcript.findChildren(Bubble) if b.speaker_id == "a"]
        assert bubbles[-1].activity_icon.text() == "✎"
        assert window.findChild(QLabel, "typing") is None
        assert bar.value() == bar.maximum()
        # the queue line and Cancel row appear too
        window._show_queue({"running": {"id": "j", "agent": "Ada", "model": "diffusers:video:x", "step": "generate",
                                        "phase": "Loading Wan"}, "waiting": []})
        qtbot.wait(150)
        assert top_of(window.queue_label) > chat_bottom()
        assert bar.value() == bar.maximum()
        # and going away keeps the reader at the bottom
        window._on_event({"type": "activity", "agent_id": "a", "state": ""})
        window._show_queue({})
        qtbot.wait(150)
        assert bubbles[-1].activity_icon.text() == ""
        assert bar.value() == bar.maximum()
        # a reader who scrolled up is left where they were
        bar.setValue(0)
        window._on_event({"type": "activity", "agent_id": "a", "state": "thinking"})
        qtbot.wait(150)
        assert bar.value() == 0
        for thread in list(window._threads):
            thread.wait(3000)
    finally:
        host.stop()


def test_progress_counts_bytes_on_disk_not_the_hub_bars(tmp_path):
    folder = tmp_path / "repo"
    partial = folder / ".cache" / "huggingface" / "download"
    partial.mkdir(parents=True)
    (folder / "a.safetensors").write_bytes(b"x" * 700)
    (partial / "b.safetensors.incomplete").write_bytes(b"x" * 600)  # in-flight file counts too
    lines = []
    progress = m._Progress(lines.append, folder=folder, expected_bytes=3300)
    progress.register(1, "B", 3300)
    # the hub bars overcount (a retry counted twice): 4100 "bytes" of 3300
    progress.add(1, "B", 2000)
    progress.last = 0
    progress.add(1, "B", 2100)
    assert lines, lines
    assert "(39%)" in lines[-1], lines[-1]  # 1300 / 3300 from the disk, not 124%
    assert "%)" in lines[-1] and "124" not in lines[-1]


def test_progress_never_reaches_100_before_the_download_finishes(tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "w.safetensors").write_bytes(b"x" * 5000)
    progress = m._Progress(None, folder=folder, expected_bytes=3000)  # estimate was low
    assert "(99%)" in progress.text()
