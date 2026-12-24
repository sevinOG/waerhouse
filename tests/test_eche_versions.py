"""Phone Eche version switcher: list, switch up/down with confirm, rollback, fail closed, safety block."""

from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from pathlib import Path

import aiohttp
import pytest

from tests.test_mobile import phone  # noqa: F401  (fixture)
from waerhouse.eche import versions
from waerhouse.eche.paths import backend_dir, current_file, previous_file, venv_dir
from waerhouse.mobile import eche_view

CUR = "4e1d580ccd31c3fff854cbb6b4c9878a0feb6756"
OLD = "d09596a" + "0" * 33
NEW = "53ff560" + "e" * 33
UNSAFE = "00d7bcd" + "1" * 33

SAFE = list(versions.SAFETY_FILES) + ["core/bot.py", "core/gui_bridge.py", "core/home_id.py", "core/paths.py",
                                      "core/secrets.py", "requirements.txt"]


def _files(safe=True):
    files = {"VERSION": b"2.2.0\n", "requirements.txt": b"pkg==1\n", "core/__init__.py": b""}
    for rel in SAFE:
        files.setdefault(rel, b"# layer\n")
    if not safe:
        for rel in ("core/minor_claims.py", "core/media_scan.py"):
            files.pop(rel, None)
    return files


def _zip(commit, files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.comment = commit.encode()
        for rel, data in files.items():
            archive.writestr(f"eche-{commit}/eche_source/{rel}", data)
    return buf.getvalue()


def _backend(home: Path, sha: str, safe=True):
    short = sha[:12]
    b = backend_dir(home, short)
    for rel, data in _files(safe).items():
        (b / rel).parent.mkdir(parents=True, exist_ok=True)
        (b / rel).write_bytes(data)
    py = venv_dir(home, short) / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    py2 = venv_dir(home, short) / "bin" / "python"
    py2.parent.mkdir(parents=True, exist_ok=True)
    py2.write_bytes(b"")
    return b


class FakeProc:
    def poll(self):
        return None


class FakeEche:
    def __init__(self):
        self.proc = None

    @property
    def running(self):
        return self.proc is not None


class Host:
    def __init__(self, home):
        class S:
            pass
        self.store = S()
        self.store.home = home
        self.eche = FakeEche()
        self.stops = 0
        self.starts = 0

    def stop_eche(self):
        self.stops += 1
        self.eche.proc = None

    def start_eche(self):
        self.starts += 1
        self.eche.proc = FakeProc()


def _fetch(commits=None, unsafe_remote=False):
    commits = commits or [(NEW, "Discord context fix"), (CUR, "One clean xAI key"), (OLD, "Don't hard-trim"),
                          (UNSAFE, "Bump version to 1.3.1")]

    def fetch(url):
        if "/commits?sha=main" in url:
            return json.dumps([{"sha": s, "commit": {"message": m, "committer": {"date": "2026-12-04T21:42:45Z"}}}
                               for s, m in commits])
        if url.endswith("/tags?per_page=30"):
            return json.dumps([{"name": "v1.3.1", "commit": {"sha": UNSAFE}}])
        if "/git/trees/" in url:
            sha = url.split("/git/trees/")[1].split("?")[0]
            files = _files(safe=not (unsafe_remote and sha == UNSAFE))
            return json.dumps({"tree": [{"path": "eche_source/" + r} for r in files]})
        if "/commits/" in url:
            ref = url.rsplit("/", 1)[1]
            for s, m in commits:
                if s.startswith(ref):
                    return json.dumps({"sha": s, "commit": {"message": m, "committer": {"date": "2026-12-01T00:00:00Z"}}})
            raise OSError("404")
        raise OSError(url)
    return fetch


@pytest.fixture
def host(tmp_path):
    versions.reset_for_tests()
    home = tmp_path / "home"
    _backend(home, CUR)
    current_file(home).write_text(CUR[:12], encoding="utf-8")
    return Host(home)


def _installer(home_files_safe=True, fail=False, calls=None):
    def fake_install(home, *, pin, activate=True, progress=None, **kw):
        if calls is not None:
            calls.append((pin["commit"], activate))
        assert activate is False
        if fail:
            from waerhouse.eche.install import InstallError
            raise InstallError()
        _backend(Path(home), pin["commit"], safe=home_files_safe)
        return {"commit": pin["commit"], "outcome": "ok"}
    return fake_install


def test_list_marks_current_and_installed(host):
    out = versions.list_versions(host, fetch=_fetch())
    assert out["current"]["short"] == CUR[:12] and out["current"]["version"] == "2.2.0"
    assert out["current"]["subject"] == "One clean xAI key"
    shorts = [r["short"] for r in out["versions"]]
    assert shorts[:4] == [NEW[:12], CUR[:12], OLD[:12], UNSAFE[:12]]
    cur = [r for r in out["versions"] if r["current"]]
    assert len(cur) == 1 and cur[0]["short"] == CUR[:12]
    assert out["previous"] is None


def test_switch_prepares_side_by_side_stops_and_flips_without_starting(host):
    home = host.store.home
    host.eche.proc = FakeProc()
    calls = []
    res = versions.perform_switch(host, NEW, fetch=_fetch(), install_fn=_installer(calls=calls), pins_ok=lambda *a: "")
    assert calls == [(NEW, False)]
    assert current_file(home).read_text().strip() == NEW[:12]
    assert previous_file(home).read_text().strip() == CUR[:12]
    assert backend_dir(home, CUR[:12]).is_dir()  # old kept for rollback
    assert host.stops == 1 and host.starts == 0 and not host.eche.running
    assert res["was_running"] is True and "press Run" in res["message"]
    out = versions.list_versions(host, fetch=_fetch())
    assert out["previous"]["short"] == CUR[:12]
    assert versions.history(home)[-1]["to"] == NEW[:12]


def test_downgrade_to_installed_version_needs_no_download(host):
    home = host.store.home
    _backend(home, OLD)
    calls = []
    versions.perform_switch(host, OLD[:7], fetch=_fetch(), install_fn=_installer(calls=calls), pins_ok=lambda *a: "")
    assert calls == []
    assert current_file(home).read_text().strip() == OLD[:12]
    assert host.stops == 0  # was stopped, stays stopped
    # one-tap previous goes back up
    prev = versions.previous_target(host)
    assert prev == CUR[:12]
    versions.perform_switch(host, prev, fetch=_fetch(), install_fn=_installer(calls=calls), pins_ok=lambda *a: "")
    assert current_file(home).read_text().strip() == CUR[:12]
    assert previous_file(home).read_text().strip() == OLD[:12]


def test_prepare_failure_keeps_current_and_running(host):
    home = host.store.home
    host.eche.proc = FakeProc()
    with pytest.raises(versions.SwitchError) as err:
        versions.perform_switch(host, NEW, fetch=_fetch(), install_fn=_installer(fail=True), pins_ok=lambda *a: "")
    assert err.value.code == "prepare_failed"
    assert current_file(home).read_text().strip() == CUR[:12]
    assert host.stops == 0 and host.eche.running


def test_unsafe_target_is_blocked_before_download(host):
    home = host.store.home
    calls = []
    with pytest.raises(versions.SwitchError) as err:
        versions.perform_switch(host, UNSAFE, fetch=_fetch(unsafe_remote=True), install_fn=_installer(calls=calls),
                                pins_ok=lambda *a: "")
    assert err.value.code == "blocked" and "safety" in err.value.line
    assert calls == []
    assert current_file(home).read_text().strip() == CUR[:12]


def test_prepared_tree_missing_layers_or_failing_pins_is_blocked(host):
    home = host.store.home
    with pytest.raises(versions.SwitchError) as err:
        versions.perform_switch(host, NEW, fetch=_fetch(), install_fn=_installer(home_files_safe=False),
                                pins_ok=lambda *a: "")
    assert err.value.code == "blocked"
    assert current_file(home).read_text().strip() == CUR[:12]
    with pytest.raises(versions.SwitchError) as err:
        versions.perform_switch(host, NEW, fetch=_fetch(), install_fn=_installer(), pins_ok=lambda *a: "mismatch")
    assert err.value.code == "blocked"
    assert current_file(home).read_text().strip() == CUR[:12]


def test_same_version_and_bad_ref_refused(host):
    with pytest.raises(versions.SwitchError) as err:
        versions.perform_switch(host, CUR, fetch=_fetch(), install_fn=_installer(), pins_ok=lambda *a: "")
    assert err.value.code == "already_current"
    with pytest.raises(versions.SwitchError):
        versions.perform_switch(host, "../../x", fetch=_fetch())
    with pytest.raises(versions.SwitchError) as err:
        versions.previous_target(host)
    assert err.value.code == "no_previous"


def test_real_installer_activate_false_leaves_pointer(tmp_path):
    from waerhouse.eche import install as installer

    home = tmp_path / "h"
    _backend(home, CUR)
    current_file(home).write_text(CUR[:12], encoding="utf-8")

    def make_venv(path):
        (Path(path) / "bin").mkdir(parents=True, exist_ok=True)
        (Path(path) / "bin" / "python").write_bytes(b"")
        (Path(path) / "Scripts").mkdir(parents=True, exist_ok=True)
        (Path(path) / "Scripts" / "python.exe").write_bytes(b"")

    installer.install(home, pin={"repo": "sevinOG/eche", "commit": NEW, "subdir": "eche_source", "exclude": [],
                                 "files_sha256": {}},
                      download=lambda _u: _zip(NEW, _files()), pip=lambda *a: None, pins_ok=lambda *a: "",
                      make_venv=make_venv, audit=lambda *a, **k: None, activate=False)
    assert current_file(home).read_text().strip() == CUR[:12]
    assert not previous_file(home).exists()
    assert backend_dir(home, NEW[:12]).is_dir()


def _wait(host, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        job = versions.job_status(host)
        if job["phase"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("switch did not finish")


def test_phone_endpoints(phone, monkeypatch):
    host, runtime, port = phone
    versions.reset_for_tests()
    home = Path(host.store.home)
    _backend(home, CUR)
    current_file(home).write_text(CUR[:12], encoding="utf-8")
    host.eche = FakeEche()
    monkeypatch.setattr(versions, "remote_versions", lambda **kw: {
        "main": [{"sha": s, "date": "2026-12-04T21:42:45Z", "subject": m} for s, m in
                 [(NEW, "Discord context fix"), (CUR, "One clean xAI key"), (OLD, "Don't hard-trim")]],
        "tags": [], "error": ""})
    monkeypatch.setattr(versions, "resolve_commit", lambda home, ref, fetch=None: next({"sha": s} for s in (NEW, CUR, OLD) if s.startswith(ref)))
    monkeypatch.setattr(versions.installer, "install", _installer())
    monkeypatch.setattr(versions.installer, "_default_pins", lambda *a: "")
    base = f"http://127.0.0.1:{port}"

    async def go():
        async with aiohttp.ClientSession(trust_env=False) as s:
            async with s.get(base + "/api/v1/eche/versions") as r:
                assert r.status == 401
            code = runtime.snapshot()["code"]
            async with s.post(base + "/api/v1/pair", json={"code": code, "device_name": "Phone"}) as r:
                h = {"Authorization": f"Bearer {(await r.json())['token']}"}
            async with s.get(base + "/api/v1/eche/versions", headers=h) as r:
                body = await r.json()
                assert body["current"]["short"] == CUR[:12]
                assert len(body["versions"]) == 3
            async with s.post(base + "/api/v1/eche/versions/switch", headers=h, json={"commit": NEW}) as r:
                assert r.status == 400  # confirm required
            assert current_file(home).read_text().strip() == CUR[:12]
            async with s.post(base + "/api/v1/eche/versions/previous", headers=h, json={"confirm": True}) as r:
                assert r.status == 409  # nothing previous yet
            async with s.post(base + "/api/v1/eche/versions/switch", headers=h,
                              json={"confirm": True, "commit": NEW}) as r:
                assert r.status == 202
            job = await asyncio.to_thread(_wait, host)
            assert job["phase"] == "done", job
            assert current_file(home).read_text().strip() == NEW[:12]
            async with s.post(base + "/api/v1/eche/versions/previous", headers=h, json={"confirm": True}) as r:
                assert r.status == 202
            job = await asyncio.to_thread(_wait, host)
            assert job["phase"] == "done", job
            assert current_file(home).read_text().strip() == CUR[:12]

    asyncio.run(go())
    eche_view.reset_for_tests()
