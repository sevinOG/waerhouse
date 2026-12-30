"""Tests for generic one-click standalone installer, adoption, migration, and Media integration."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
import zipfile
from pathlib import Path

import pytest

from waerhouse import extensions, standalone as sa
from waerhouse.standalone_installer import (
    StandaloneInstallError,
    detect_existing_install,
    extract_verified_archive,
    install_standalone_app,
    known_spec,
    resolve_commit_sha,
    validate_repo,
)
from waerhouse.standalone_migration import check_migration, dismiss_migration
from waerhouse.tools import registry as tool_registry



@pytest.fixture(autouse=True)
def _clean_extensions_registry():
    yield
    extensions.registry().clear()
    for tname in ("media_list", "media_probe", "video_edit", "video_auto_edit", "media_job_status", "video_contact_sheet", "video_plan_edit", "video_qa_check"):
        tool_registry._TOOLS.pop(tname, None)


def _make_repo_zip(repo_name: str, sha: str, files: dict[str, str], *, bad_comment: bool = False) -> bytes:
    buf = io.BytesIO()
    prefix = f"{repo_name}-{'0' * 40 if bad_comment else sha}"
    with zipfile.ZipFile(buf, "w") as zf:
        zf.comment = (b"0" * 40) if bad_comment else sha.encode("ascii")
        for rel, content in files.items():
            zf.writestr(f"{prefix}/{rel}", content)
    return buf.getvalue()


def test_validate_repo_and_can_auto_install():
    assert validate_repo("sevinOG/trade") == "sevinOG/trade"
    assert validate_repo("sevinOG/media") == "sevinOG/media"
    with pytest.raises(StandaloneInstallError):
        validate_repo("https://github.com/sevinOG/trade")
    with pytest.raises(StandaloneInstallError):
        validate_repo("sevinOG/../evil")

    pub = sa.StandaloneSpec(key="trade", label="Trade", repo="sevinOG/trade", private=False, installer="github")
    assert pub.can_auto_install() is True

    priv = sa.StandaloneSpec(key="secret", label="Secret", repo="sevinOG/secret", private=True, installer="github")
    assert priv.can_auto_install() is False


def test_resolve_commit_sha_and_archive_verification(tmp_path):
    sha = "a" * 40
    got = resolve_commit_sha("sevinOG/trade", "main", fetch=lambda _u: json.dumps({"sha": sha}))
    assert got == sha

    good_zip = tmp_path / "good.zip"
    good_zip.write_bytes(_make_repo_zip("trade", sha, {"launch_trade.pyw": "print('ok')\n"}))
    extracted = extract_verified_archive(good_zip, sha, tmp_path / "out_ok")
    assert (extracted / "launch_trade.pyw").is_file()

    bad_zip = tmp_path / "bad.zip"
    bad_zip.write_bytes(_make_repo_zip("trade", sha, {"launch_trade.pyw": "x"}, bad_comment=True))
    with pytest.raises(StandaloneInstallError):
        extract_verified_archive(bad_zip, sha, tmp_path / "out_bad")

    # Zip-slip protection
    slip_buf = io.BytesIO()
    with zipfile.ZipFile(slip_buf, "w") as zf:
        zf.comment = sha.encode("ascii")
        zf.writestr(f"trade-{sha}/../../evil.txt", "nope")
    slip_zip = tmp_path / "slip.zip"
    slip_zip.write_bytes(slip_buf.getvalue())
    with pytest.raises(StandaloneInstallError):
        extract_verified_archive(slip_zip, sha, tmp_path / "out_slip")


def test_install_standalone_app_end_to_end_and_refuses_private(tmp_path, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    extensions.registry().clear()

    # Private spec must be refused
    priv = sa.StandaloneSpec(key="priv", label="Priv", repo="sevinOG/priv", private=True, installer="github")
    with pytest.raises(StandaloneInstallError):
        install_standalone_app(priv, home=tmp_path, allow_adopt=False)

    sha = "b" * 40
    archive_bytes = _make_repo_zip(
        "media",
        sha,
        {
            "launch_media.pyw": "print('media')\n",
            "pyproject.toml": "[project]\nname='waerhouse-media'\nversion='1.0.0'\n",
            "media_app/mobile_web/media.js": "export function mount() {}",
        },
    )
    ran_cmds: list[list[str]] = []

    def fake_run(argv: list[str]):
        ran_cmds.append(list(argv))
        # Simulate venv creation so _venv_python exists
        if "-m" in argv and "venv" in argv:
            vdir = Path(argv[-1])
            (vdir / "bin").mkdir(parents=True, exist_ok=True)
            (vdir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")

    spec = known_spec("media")
    assert spec is not None
    stages: list[str] = []
    res = install_standalone_app(
        spec,
        home=tmp_path,
        on_progress=lambda _p, st, _m: stages.append(st),
        fetch=lambda _u: json.dumps({"sha": sha}),
        fetch_bytes=lambda _u: archive_bytes,
        run_cmd=fake_run,
        allow_adopt=False,
    )
    assert res.phase == "completed"
    assert res.adopted is False
    assert Path(res.app_dir, "launch_media.pyw").is_file()
    assert Path(res.manifest_path).is_file()
    assert "completed" in stages
    assert any("venv" in c for c in ran_cmds)
    assert any("pip" in c for c in ran_cmds)

    # Extension is discovered and its tool_proxy tools are registered
    ext = extensions.registry().get("media")
    assert ext is not None
    assert "media_list" in extensions.registry().tool_names_for_permission("allow_video_edit")
    assert tool_registry.get("media_list") is not None


def test_detect_and_adopt_existing_trade_install(tmp_path, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path / "wh_home"))
    manual_trade = tmp_path / "ManualTrade"
    manual_trade.mkdir()
    (manual_trade / "launch_trade.pyw").write_text("# existing manual install\n", encoding="utf-8")
    monkeypatch.setenv("TRADE_APP_DIR", str(manual_trade))

    extensions.registry().clear()
    found = detect_existing_install("trade", known_spec("trade"), home=tmp_path / "wh_home")
    assert found is not None
    assert found["source"] == "env:TRADE_APP_DIR"
    assert Path(found["app_dir"]) == manual_trade.resolve()

    # install_standalone_app adopts it without hitting network
    def _boom(_url):
        raise AssertionError("Should not download when adopting an existing install")

    res = install_standalone_app(
        known_spec("trade"),
        home=tmp_path / "wh_home",
        fetch=_boom,
        fetch_bytes=_boom,
        allow_adopt=True,
    )
    assert res.phase == "adopted"
    assert res.adopted is True
    assert Path(res.app_dir) == manual_trade.resolve()
    assert (tmp_path / "wh_home" / "extensions" / "trade" / "extension.json").is_file()


def test_migration_detection_and_dismissal_never_deletes_user_data(tmp_path, monkeypatch):
    wh_home = tmp_path / "wh_home"
    wh_home.mkdir()
    monkeypatch.setenv("WAERHOUSE_HOME", str(wh_home))
    monkeypatch.delenv("TRADE_APP_DIR", raising=False)

    # Fresh install: no prompt
    fresh = check_migration(home=wh_home, settings={}, registered_ids=set())
    assert fresh["show"] is False

    # Existing install with media_library data + ai_picker_settings.json
    lib_dir = wh_home / "media_library"
    lib_dir.mkdir()
    user_clip = lib_dir / "keep_me.mp4"
    user_clip.write_bytes(b"precious-user-data")
    (wh_home / "ai_picker_settings.json").write_text('{"enabled": true}', encoding="utf-8")

    mig = check_migration(home=wh_home, settings={"media_editor_enabled": True}, registered_ids=set())
    assert mig["show"] is True
    ids = [a["id"] for a in mig["apps"]]
    assert "media" in ids and "trade" in ids
    assert "install separately" in mig["message"].lower()

    # User data untouched
    assert user_clip.read_bytes() == b"precious-user-data"

    # Dismiss persists
    dismiss_migration(["media", "trade"], home=wh_home)
    after = check_migration(home=wh_home, settings={"media_editor_enabled": True}, registered_ids=set())
    assert after["show"] is False


def test_desktop_dialogs_and_migration_banner(qtbot, tmp_path):
    from waerhouse.ui.extension_page import ExtensionHostPage
    from waerhouse.ui.standalone_install_ui import StandaloneInstallProgressDialog, StandaloneMigrationBanner
    from waerhouse.ui.tab_popout import StandaloneInstallDialog

    pub_spec = sa.StandaloneSpec(
        key="trade", label="Trade", repo="sevinOG/trade", private=False, installer="github",
        app_dir=str(tmp_path / "missing_trade"),
    )
    dlg = StandaloneInstallDialog(pub_spec)
    qtbot.addWidget(dlg)
    assert dlg.install_btn is not None
    assert "Install Trade" in dlg.install_btn.text()

    priv_spec = sa.StandaloneSpec(
        key="priv", label="Priv", repo="sevinOG/priv", private=True, installer="github",
        app_dir=str(tmp_path / "missing_priv"),
    )
    dlg_priv = StandaloneInstallDialog(priv_spec)
    qtbot.addWidget(dlg_priv)
    assert dlg_priv.install_btn is None
    assert dlg_priv.download_btn is not None

    prog = StandaloneInstallProgressDialog(pub_spec, auto_start=False)
    qtbot.addWidget(prog)
    prog.set_snapshot({"phase": "running", "progress": 65, "message": "Creating virtual environment…"})
    assert prog.bar.value() == 65
    assert prog.launch_btn.isVisible() is False
    prog.set_snapshot({"phase": "completed", "progress": 100, "message": "Trade installed."})
    assert prog.bar.value() == 100
    assert prog.launch_btn.isHidden() is False

    ext = extensions.Extension(
        id="media", label="Media", base_url="http://127.0.0.1:19999",
        standalone={"launch": ["{pythonw}", "{dir}/launch_media.pyw"], "dir": str(tmp_path / "absent"), "repo": "sevinOG/media", "private": False, "installer": "github"},
    )
    host_page = ExtensionHostPage(ext)
    qtbot.addWidget(host_page)
    assert host_page.install_btn.isHidden() is False
    assert host_page.launch_btn.isHidden() is True

    banner = StandaloneMigrationBanner()
    qtbot.addWidget(banner)
    banner.apply_state({"show": True, "apps": [{"id": "media", "label": "Media"}], "message": "Media now installs separately — Install", "action_label": "Install"})
    assert banner.isHidden() is False
    assert "Media" in banner.label.text()


def test_waerhouse_with_and_without_media_extension(tmp_path, monkeypatch):
    monkeypatch.setenv("WAERHOUSE_HOME", str(tmp_path))
    extensions.registry().clear()
    # Remove any leftover media tools from registry
    for tname in ("media_list", "media_probe", "video_edit", "video_auto_edit", "media_job_status", "video_contact_sheet", "video_plan_edit", "video_qa_check"):
        tool_registry._TOOLS.pop(tname, None)

    # Without Media installed: no media tools
    assert extensions.registry().tool_names_for_permission("allow_video_edit") == []
    assert tool_registry.get("media_list") is None

    # With standalone Media repo on path, register its extension against a live MediaServer
    media_repo = Path("/workspace/lds156/media")
    if not media_repo.is_dir():
        pytest.skip("standalone media repo not present at /workspace/lds156/media")
    if str(media_repo) not in sys.path:
        sys.path.insert(0, str(media_repo))

    from media_app.config import MediaStore
    from media_app.server import MediaServer
    from media_app.waerhouse_ext import get_extension

    store = MediaStore(root=tmp_path / "media_srv_data", auto_migrate=False)
    srv = MediaServer(store=store, host="127.0.0.1", port=0)
    ready = threading.Event()
    holder: dict[str, object] = {}

    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(srv.start())
        holder["loop"] = loop
        holder["url"] = srv.base_url
        ready.set()
        try:
            loop.run_forever()
        finally:
            loop.run_until_complete(srv.stop())
            loop.close()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)
    try:
        ext = get_extension(base_url=str(holder["url"]))
        extensions.registry().register(ext)
        extensions.registry().register_tools()
        names = extensions.registry().tool_names_for_permission("allow_video_edit")
        assert len(names) == 8
        assert "media_list" in names
        res = tool_registry.execute("media_list", {}, {"allow_video_edit": True})
        assert res.ran is True
        assert "library" in res.text
    finally:
        holder["loop"].call_soon_threadsafe(holder["loop"].stop)