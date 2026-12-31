"""GGUF download: resume, checksum, cancel, disk, and the host job. No network and no real weights."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pytest

from waerhouse.localgen.models import models_dir
from waerhouse.runtime.catalog import HERO_DEFAULT
from waerhouse.runtime.download import DownloadError, download
from waerhouse.safety.audit import AuditError, audit_path


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Resp:
    def __init__(self, status, chunks):
        self.status_code = status
        self._chunks = list(chunks)
        self.closed = False

    def iter_content(self, _size):
        yield from self._chunks

    def close(self):
        self.closed = True


class _Session:
    def __init__(self, resp):
        self.resp = resp
        self.gets = []
        self.closed = False

    def get(self, url, headers=None, stream=None, timeout=None, allow_redirects=None):
        self.gets.append({"url": url, "headers": dict(headers or {})})
        return self.resp

    def close(self):
        self.closed = True


@pytest.fixture
def plenty(monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 100.0)


def _dest() -> Path:
    folder = models_dir() / "gguf"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def test_resume_sends_range_and_appends(plenty):
    folder = _dest()
    payload = b"hello world"
    part = folder / "model.gguf.part"
    part.write_bytes(b"hello")
    (folder / "keep.gguf").write_bytes(b"keep")
    session = _Session(_Resp(206, [b" world"]))
    final = download("org/name", "model.gguf", folder, len(payload), _sha(payload), session=session)
    assert final.read_bytes() == payload
    assert not part.exists()
    assert (folder / "keep.gguf").read_bytes() == b"keep"
    assert session.gets[0]["headers"]["Range"] == "bytes=5-"
    assert session.gets[0]["headers"]["User-Agent"] == "Waerhouse/1.0"
    assert "huggingface.co/org/name/resolve/main/model.gguf" in session.gets[0]["url"]
    assert not session.closed
    text = audit_path().read_text(encoding="utf-8")
    assert "gguf_download" in text and _sha(payload) not in text


def test_a_full_response_rewrites_the_part(plenty):
    folder = _dest()
    (folder / "model.gguf.part").write_bytes(b"OLD")
    payload = b"new-bytes"
    session = _Session(_Resp(200, [payload]))
    final = download("org/name", "model.gguf", folder, len(payload), _sha(payload), session=session)
    assert final.read_bytes() == payload


def test_an_existing_file_is_left_alone(plenty):
    folder = _dest()
    final = folder / "model.gguf"
    final.write_bytes(b"keep")
    session = _Session(_Resp(200, [b"nope"]))
    with pytest.raises(DownloadError, match="already in the models folder"):
        download("org/name", "model.gguf", folder, 4, _sha(b"nope"), session=session)
    assert final.read_bytes() == b"keep"
    assert session.gets == []


def test_a_bad_checksum_sets_the_part_aside_and_deletes_nothing(plenty):
    folder = _dest()
    sibling = folder / "keep.gguf"
    sibling.write_bytes(b"keep")
    before = sibling.stat().st_mtime_ns
    session = _Session(_Resp(200, [b"not-the-file"]))
    with pytest.raises(DownloadError, match="checksum"):
        download("org/name", "model.gguf", folder, 12, "ab" * 32, session=session)
    assert not (folder / "model.gguf").exists()
    # The bad bytes are moved aside, so the next try starts from zero instead of resuming them.
    assert not (folder / "model.gguf.part").exists()
    assert (folder / "model.gguf.part.bad").read_bytes() == b"not-the-file"
    assert sibling.read_bytes() == b"keep"
    assert sibling.stat().st_mtime_ns == before


def test_cancel_leaves_the_part(plenty):
    folder = _dest()
    state = {"n": 0}

    def cancel():
        return state["n"] >= 1

    def progress(_done, _total):
        state["n"] += 1

    session = _Session(_Resp(200, [b"abc", b"def"]))
    with pytest.raises(DownloadError, match="cancelled"):
        download("org/name", "model.gguf", folder, 6, _sha(b"abcdef"), progress, cancel, session=session)
    assert (folder / "model.gguf.part").read_bytes() == b"abc"
    assert not (folder / "model.gguf").exists()


def test_a_gated_repo_says_so_and_writes_nothing(plenty):
    folder = _dest()
    session = _Session(_Resp(401, [b"no"]))
    with pytest.raises(DownloadError, match="gated or needs a Hugging Face login"):
        download("org/name", "model.gguf", folder, 2, _sha(b"no"), session=session)
    assert not (folder / "model.gguf").exists()
    assert not (folder / "model.gguf.part").exists()
    session403 = _Session(_Resp(403, [b"no"]))
    with pytest.raises(DownloadError, match="gated or needs a Hugging Face login"):
        download("org/name", "other.gguf", folder, 2, _sha(b"no"), session=session403)


def test_low_disk_is_refused_before_the_request(monkeypatch):
    monkeypatch.setattr("waerhouse.localgen.models.free_disk_gb", lambda path=None: 0.1)
    folder = _dest()
    session = _Session(_Resp(200, [b"x"]))
    with pytest.raises(DownloadError, match="Not enough free disk"):
        download("org/name", "model.gguf", folder, 5 * 1024 ** 3, "ab" * 32, session=session)
    assert session.gets == []
    assert not (folder / "model.gguf.part").exists()


def test_a_path_outside_the_models_folder_is_refused(tmp_path, monkeypatch, plenty):
    calls = []

    def spy(event, **kwargs):
        calls.append(event)

    monkeypatch.setattr("waerhouse.safety.audit.record", spy)
    outside = tmp_path / "outside"
    nested = models_dir() / "gguf" / ".." / ".." / "outside"
    session = _Session(_Resp(200, [b"x"]))
    with pytest.raises(DownloadError, match="inside the models folder"):
        download("org/name", "model.gguf", outside, 1, "ab" * 32, session=session)
    with pytest.raises(DownloadError, match="inside the models folder"):
        download("org/name", "model.gguf", nested, 1, "ab" * 32, session=session)
    assert not outside.exists()
    assert calls == []
    assert session.gets == []
    with pytest.raises(DownloadError, match="Only a .gguf"):
        download("org/name", "../model.gguf", _dest(), 1, "ab" * 32, session=session)
    with pytest.raises(DownloadError, match="Only a .gguf"):
        download("org/name", "notes.txt", _dest(), 1, "ab" * 32, session=session)


def test_a_failed_audit_blocks_the_download(monkeypatch, plenty):
    def boom(event, **kwargs):
        raise AuditError("audit log could not be written")

    monkeypatch.setattr("waerhouse.safety.audit.record", boom)
    folder = _dest()
    session = _Session(_Resp(200, [b"x"]))
    with pytest.raises(AuditError):
        download("org/name", "model.gguf", folder, 1, "ab" * 32, session=session)
    assert session.gets == []
    assert not (folder / "model.gguf.part").exists()
    assert not (folder / "model.gguf").exists()


def _wait_job(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = client.runtime_download_status(job_id)
        if str(last.get("status") or "") != "running":
            return last
        time.sleep(0.02)
    raise AssertionError(last)


def test_the_host_job_assigns_hero_only_when_the_model_is_empty(tmp_path, monkeypatch):
    from tests.test_host import _host
    from waerhouse.client import ClientError, HostClient

    written = []

    def fake(repo, file, dest_dir, expected_size, expected_sha256, progress=None, cancel=None, session=None):
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / Path(str(file)).name
        path.write_bytes(b"gguf-test")
        written.append(path)
        if progress:
            progress(9, 9)
        return path

    monkeypatch.setattr("waerhouse.runtime.download.download", fake)
    host = _host(tmp_path)
    try:
        host.ensure_main_agent()
        agent_id = host.store.settings()["main_agent_id"]
        assert host.store.get_agent(agent_id)["model"] == ""
        client = HostClient(host.base_url(), host.token)
        assert HERO_DEFAULT is None
        with pytest.raises(Exception):
            client.runtime_download()
        job = client.runtime_download(repo="org/custom-gguf", file="Custom-Model-Q4_K_M.gguf", size=9, sha256="ab" * 32)
        done = _wait_job(client, job["id"])
        assert done["status"] == "done"
        assert done["alias"] == "Custom-Model-Q4_K_M"
        assert ("ab" * 32) not in str(done)
        assert host.store.get_agent(agent_id)["model"] == "Custom-Model-Q4_K_M"
        assert host.store.settings()["hero_bootstrap_done"] is False
        row = host.store.get_agent(agent_id)
        row["model"] = "kept"
        host.store.upsert_agent(row)
        again = client.runtime_download(repo="org/custom-gguf", file="Custom-Model-Q4_K_M.gguf", size=9, sha256="ab" * 32)
        second = _wait_job(client, again["id"])
        assert second["status"] == "done"
        assert host.store.get_agent(agent_id)["model"] == "kept"
        assert written
    finally:
        host.stop()


def test_download_routes_refuse_a_device_a_bad_name_and_an_unknown_job(tmp_path, monkeypatch):
    from tests.test_host import _host
    from waerhouse.client import ClientError, HostClient
    from waerhouse.safety.audit import AuditError as Audit

    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        with pytest.raises(ClientError, match="Only a .gguf") as bad:
            client.runtime_download(repo="org/name", file="notes.txt", size=1, sha256="ab" * 32)
        assert bad.value.status == 400
        with pytest.raises(ClientError, match="not found") as missing:
            client.runtime_download_status("missing-job")
        assert missing.value.status == 404
        code = client.create_pairing_code()
        device = HostClient(host.base_url(), client.pair(code["code"])["token"])
        with pytest.raises(ClientError, match="forbidden") as refused:
            device.runtime_download()
        assert refused.value.status == 403

        from waerhouse.safety import audit

        real = audit.record

        def gated(event, **kwargs):
            if event == "gguf_download":
                raise AuditError("audit log could not be written")
            return real(event, **kwargs)

        monkeypatch.setattr(audit, "record", gated)
        failed = _wait_job(client, client.runtime_download(repo="org/custom-gguf", file="Custom-Model.gguf")["id"])
        assert failed["status"] == "error"
        assert failed["error"] == "The download could not be recorded. Try again."
        assert list((models_dir() / "gguf").glob("*.part")) == []
    finally:
        host.stop()


class _Seq:
    """Hands out one response per get, in order."""

    def __init__(self, *resps):
        self.resps = list(resps)
        self.gets = []

    def get(self, url, headers=None, stream=None, timeout=None, allow_redirects=None):
        self.gets.append({"url": url, "headers": dict(headers or {})})
        return self.resps.pop(0)

    def close(self):
        pass


def test_a_retry_after_a_bad_checksum_starts_fresh(plenty):
    folder = _dest()
    payload = b"the-real-file"
    first = _Session(_Resp(200, [b"garbage-bytes"]))
    with pytest.raises(DownloadError, match="checksum"):
        download("org/name", "model.gguf", folder, len(payload), _sha(payload), session=first)
    second = _Session(_Resp(200, [payload]))
    final = download("org/name", "model.gguf", folder, len(payload), _sha(payload), session=second)
    assert final.read_bytes() == payload
    assert "Range" not in second.gets[0]["headers"]


def test_416_with_a_complete_good_part_finishes_it(plenty):
    folder = _dest()
    payload = b"already-all-here"
    part = folder / "model.gguf.part"
    part.write_bytes(payload)
    session = _Seq(_Resp(416, []))
    final = download("org/name", "model.gguf", folder, len(payload), _sha(payload), session=session)
    assert final.read_bytes() == payload
    assert not part.exists()
    assert len(session.gets) == 1 and session.gets[0]["headers"]["Range"] == f"bytes={len(payload)}-"


def test_416_with_a_bad_part_sets_it_aside_and_downloads_again(plenty):
    folder = _dest()
    payload = b"good-bytes"
    part = folder / "model.gguf.part"
    part.write_bytes(b"corrupt-and-too-long")
    session = _Seq(_Resp(416, []), _Resp(200, [payload]))
    final = download("org/name", "model.gguf", folder, len(payload), _sha(payload), session=session)
    assert final.read_bytes() == payload
    assert (folder / "model.gguf.part.bad").read_bytes() == b"corrupt-and-too-long"
    assert len(session.gets) == 2
    assert "Range" in session.gets[0]["headers"] and "Range" not in session.gets[1]["headers"]
