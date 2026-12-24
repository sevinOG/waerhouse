"""The Vulkan trainer download: pinned hash, redirects, whole-zip unpack. Tests never touch the network."""

from __future__ import annotations

import hashlib
import io
import os
import urllib.error
import zipfile

import pytest
from PySide6.QtWidgets import QMessageBox

from tests.test_lab_page import _settle, _window
from waerhouse.lab.train import LabError, QVAC_VULKAN, download_vulkan, fetch_vulkan, vulkan_card
from waerhouse.paths import data_dir
from waerhouse.store import Store


def _zip(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buf.getvalue()


def _name() -> str:
    return "llama-finetune-lora.exe" if os.name == "nt" else "llama-finetune-lora"


def _pin(monkeypatch, blob: bytes):
    """Pin the fake zip the way the real release is pinned."""
    monkeypatch.setitem(QVAC_VULKAN, "size_bytes", len(blob))
    monkeypatch.setitem(QVAC_VULKAN, "sha256", hashlib.sha256(blob).hexdigest())


def _release(extra=None) -> bytes:
    members = {_name(): b"trainer", "ggml.dll": b"dll1", "qvac-ggml-vulkan.dll": b"dll2", "sub/readme.txt": b"hi"}
    members.update(extra or {})
    return _zip(members)


def test_pins_are_the_real_b7349_release():
    assert QVAC_VULKAN["url"] == (
        "https://github.com/tetherto/qvac-fabric-llm.cpp/releases/download/b7349/llama-b7349-bin-win-vulkan-x64.zip"
    )
    assert QVAC_VULKAN["sha256"] == "eb52db3cee6937edbf727a1ecf9a2eb9204e0a13c14c7e4ba78c83815d81d0bc"
    assert QVAC_VULKAN["size_bytes"] == 56547881
    assert "eb52db3c" in vulkan_card()


def test_download_unpacks_the_whole_zip_into_a_versioned_folder(tmp_path, monkeypatch):
    blob = _release()
    _pin(monkeypatch, blob)
    seen = []

    def fetch(url):
        seen.append(url)
        return blob

    path = download_vulkan(tmp_path / "tools", confirmed=True, fetch=fetch)
    assert seen == [QVAC_VULKAN["url"]]
    assert path == tmp_path / "tools" / "vulkan-b7349" / _name()
    assert path.read_bytes() == b"trainer"
    assert (path.parent / "ggml.dll").read_bytes() == b"dll1"
    assert (path.parent / "qvac-ggml-vulkan.dll").read_bytes() == b"dll2"
    assert (path.parent / "sub" / "readme.txt").read_bytes() == b"hi"
    assert Store().settings()["lab_finetune_exe"] == str(path)
    assert [item.name for item in (tmp_path / "tools").iterdir()] == ["vulkan-b7349"]


def test_a_hash_mismatch_fails_closed_and_leaves_nothing(tmp_path, monkeypatch):
    blob = _release()
    _pin(monkeypatch, blob)
    other = _release({"extra.dll": b"tampered"})
    monkeypatch.setitem(QVAC_VULKAN, "size_bytes", len(other))
    with pytest.raises(LabError, match="SHA-256"):
        download_vulkan(tmp_path / "tools", confirmed=True, fetch=lambda url: other)
    assert list((tmp_path / "tools").iterdir()) == []
    assert Store().settings().get("lab_finetune_exe", "") == ""
    with pytest.raises(LabError, match="expected size"):
        download_vulkan(tmp_path / "tools", confirmed=True, fetch=lambda url: blob + b"0")
    assert list((tmp_path / "tools").iterdir()) == []


def test_unconfirmed_and_bad_flags_do_not_fetch(tmp_path):
    called = []

    def fetch(url):
        called.append(url)
        return b"zip"

    for flag in (False, "true", 1, None):
        with pytest.raises(LabError, match="not confirmed"):
            download_vulkan(tmp_path, confirmed=flag, fetch=fetch)
    assert called == []


def test_zip_slip_absolute_duplicate_and_missing_trainer_leave_nothing(tmp_path, monkeypatch):
    cases = {
        "unsafe": _zip({f"../{_name()}": b"bad", _name(): b"ok"}),
        "unsafe ": _zip({"/abs/evil.dll": b"bad", _name(): b"ok"}),
        "unsafe  ": _zip({"C:/evil.dll": b"bad", _name(): b"ok"}),
        "does not contain": _zip({"readme.txt": b"nope", "ggml.dll": b"x"}),
    }
    for match, blob in cases.items():
        _pin(monkeypatch, blob)
        with pytest.raises(LabError, match=match.strip()):
            download_vulkan(tmp_path / "tools", confirmed=True, fetch=lambda url, blob=blob: blob)
        assert list((tmp_path / "tools").iterdir()) == []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(_name(), b"a")
        archive.writestr(_name(), b"b")
    blob = buf.getvalue()
    _pin(monkeypatch, blob)
    with pytest.raises(LabError, match="twice"):
        download_vulkan(tmp_path / "tools", confirmed=True, fetch=lambda url: blob)
    assert list((tmp_path / "tools").iterdir()) == []


def test_an_existing_version_folder_is_not_overwritten(tmp_path, monkeypatch):
    blob = _release()
    _pin(monkeypatch, blob)
    keep = tmp_path / "tools" / "vulkan-b7349"
    keep.mkdir(parents=True)
    (keep / "marker").write_bytes(b"keep")
    called = []
    with pytest.raises(LabError, match="already"):
        download_vulkan(tmp_path / "tools", confirmed=True, fetch=lambda url: called.append(url) or blob)
    assert called == []
    assert (keep / "marker").read_bytes() == b"keep"


def test_fetch_refuses_any_url_other_than_the_pinned_one(monkeypatch):
    monkeypatch.setattr("urllib.request.build_opener", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network")))
    with pytest.raises(LabError, match="URL"):
        fetch_vulkan("https://example.com/other.zip")
    with pytest.raises(LabError, match="URL"):
        fetch_vulkan("http://github.com/nope.zip")


class _Resp:
    def __init__(self, body: bytes, length=None):
        self._body = io.BytesIO(body)
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def read(self, count):
        return self._body.read(count)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _redirect(url, location):
    return urllib.error.HTTPError(url, 302, "Found", {"Location": location}, None)


class _Opener:
    """Maps a url to a response, or to a redirect when the value is a string."""

    def __init__(self, routes):
        self.routes = routes
        self.opened = []

    def open(self, request, timeout=None):
        assert timeout == 60
        self.opened.append(request.full_url)
        step = self.routes[request.full_url]
        if isinstance(step, str):
            raise _redirect(request.full_url, step)
        return step


def test_fetch_follows_a_github_redirect_over_https(monkeypatch):
    blob = b"payload"
    monkeypatch.setitem(QVAC_VULKAN, "size_bytes", len(blob))
    hop = "https://release-assets.githubusercontent.com/github-production-release-asset/abc"
    opener = _Opener({QVAC_VULKAN["url"]: hop, hop: _Resp(blob, len(blob))})
    monkeypatch.setattr("urllib.request.build_opener", lambda *args, **kwargs: opener)
    assert fetch_vulkan(QVAC_VULKAN["url"]) == blob
    assert opener.opened == [QVAC_VULKAN["url"], hop]


def test_fetch_refuses_redirects_to_other_hosts_schemes_and_loops(monkeypatch):
    for bad in ("https://evil.example.com/x.zip", "http://objects.githubusercontent.com/x", "https://github.com.evil.io/x"):
        opener = _Opener({QVAC_VULKAN["url"]: bad})
        monkeypatch.setattr("urllib.request.build_opener", lambda *args, **kwargs: opener)
        with pytest.raises(LabError, match="not allowed"):
            fetch_vulkan(QVAC_VULKAN["url"])
        assert opener.opened == [QVAC_VULKAN["url"]]
    loop = "https://objects.githubusercontent.com/loop"
    opener = _Opener({QVAC_VULKAN["url"]: loop, loop: loop})
    monkeypatch.setattr("urllib.request.build_opener", lambda *args, **kwargs: opener)
    with pytest.raises(LabError, match="too many"):
        fetch_vulkan(QVAC_VULKAN["url"])
    assert len(opener.opened) == 6


def test_fetch_stops_when_the_body_is_not_the_pinned_size(monkeypatch):
    class _Never(_Resp):
        def read(self, count):
            raise AssertionError("body should not be read")

    opener = _Opener({QVAC_VULKAN["url"]: _Never(b"", int(QVAC_VULKAN["size_bytes"]) + 8)})
    monkeypatch.setattr("urllib.request.build_opener", lambda *args, **kwargs: opener)
    with pytest.raises(LabError, match="expected size"):
        fetch_vulkan(QVAC_VULKAN["url"])
    monkeypatch.setitem(QVAC_VULKAN, "size_bytes", 4)
    opener = _Opener({QVAC_VULKAN["url"]: _Resp(b"123456789")})
    monkeypatch.setattr("urllib.request.build_opener", lambda *args, **kwargs: opener)
    with pytest.raises(LabError, match="larger"):
        fetch_vulkan(QVAC_VULKAN["url"])


def test_download_button_confirms_before_it_fetches(qtbot, monkeypatch):
    calls = []

    blob = _release()
    _pin(monkeypatch, blob)

    def fetch(url):
        calls.append(url)
        return blob

    answers = {"value": QMessageBox.StandardButton.No}
    monkeypatch.setattr("waerhouse.lab.train.fetch_vulkan", fetch)
    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", lambda *args, **kwargs: answers["value"])
    window = _window(qtbot)
    page = window.lab_page
    page.vulkan_download.click()
    _settle(window)
    assert calls == []
    assert "not confirmed" in page.hint.text().lower()
    answers["value"] = QMessageBox.StandardButton.Yes
    page.vulkan_download.click()
    _settle(window)
    saved = data_dir() / "lab" / "tools" / "vulkan-b7349" / _name()
    assert calls == [QVAC_VULKAN["url"]]
    assert saved.is_file() and saved.read_bytes() == b"trainer" and (saved.parent / "ggml.dll").is_file()
    assert Store().settings()["lab_finetune_exe"] == str(saved)
    assert _name() in page.backend_label.text()
