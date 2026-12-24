"""Generation settings live in the agent window: migration, defaults, the generating agent's settings apply."""

from __future__ import annotations

import json
import threading
import types

import pytest

from tests.test_downloads import _host
from waerhouse.client import HostClient
from waerhouse.localgen import engine as eng
from waerhouse.localgen import gen_settings as G
from waerhouse.localgen import models as M
from waerhouse.store import Store


def _agent_row(agent_id, name, **extra):
    row = {"id": agent_id, "name": name, "avatar_color": "#8B5CF6", "kind": "chat", "provider_id": "xai",
           "model": "grok-4", "personality": "", "temperature": 0.5, "max_tokens": 64, "toolsets_v": 1,
           "tool_media": True, "reply_mode": "auto", "enabled": True}
    row.update(extra)
    return row


# --- migration ------------------------------------------------------------------------------------------------

def test_existing_agents_keep_the_global_values_they_had_once(tmp_path):
    store = Store(tmp_path)
    store.save_settings({"local_image_preset": "sdxl-turbo", "local_video_preset": "wan-1.3b",
                         "local_video_steps": 41, "local_chroma_steps": 33, "local_wan22_resolution": "720p",
                         "local_video_expand": False, "local_video_max_seconds": 12})
    store.save_agents([_agent_row("a", "Ada"), _agent_row("b", "Bram")])  # saved before agents had their own
    rows = {r["id"]: r for r in Store(tmp_path).list_agents()}
    for row in rows.values():
        assert row["gen_v"] == 1
        assert row["gen"]["local_image_preset"] == "sdxl-turbo" and row["gen"]["local_video_preset"] == "wan-1.3b"
        assert row["gen"]["local_video_steps"] == 41 and row["gen"]["local_chroma_steps"] == 33
        assert row["gen"]["local_wan22_resolution"] == "720p" and row["gen"]["local_video_expand"] is False
        assert row["gen"]["local_video_max_seconds"] == 12
    # once: it is on disk, and a later change to the old global values does not reach the agents
    on_disk = json.loads((tmp_path / "agents.json").read_text())["agents"]
    assert all(r["gen_v"] == 1 and "gen" in r for r in on_disk)
    store.save_settings({"local_image_preset": "z-image-turbo"})
    assert Store(tmp_path).get_agent("a")["gen"]["local_image_preset"] == "sdxl-turbo"


def test_an_agent_with_its_own_settings_is_not_overwritten_by_migration(tmp_path):
    store = Store(tmp_path)
    store.save_settings({"local_image_preset": "sdxl-turbo"})
    store.save_agents([_agent_row("a", "Ada", gen_v=1, gen={"local_image_preset": "chroma1-hd"})])
    assert Store(tmp_path).get_agent("a")["gen"]["local_image_preset"] == "chroma1-hd"


# --- new agents -----------------------------------------------------------------------------------------------

def test_a_new_agent_starts_on_the_defaults_and_an_edit_keeps_its_own(tmp_path, monkeypatch):
    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        client = HostClient(host.base_url(), host.token)
        host.store.save_settings({"local_image_preset": "sdxl-turbo"})  # an old global value: not for new agents
        made = client.create_agent(name="Nova", toolsets_v=1, tool_media=True)
        assert made["gen"]["local_video_preset"] == "wan-2.2-ti2v-5b" and made["gen"]["local_wan22_resolution"] == "480p"
        assert made["gen"]["local_image_preset"] == "chroma1-hd"
        assert [(b["id"], b["enabled"]) for b in made["media_backends"]] == [("local", True), ("imagine", True)]
        changed = client.update_agent(made["id"], gen={"local_image_preset": "z-image-turbo", "local_wan22_resolution": "720p"})
        assert changed["gen"]["local_image_preset"] == "z-image-turbo" and changed["gen"]["local_wan22_resolution"] == "720p"
        renamed = client.update_agent(made["id"], name="Nova 2")  # an edit that omits `gen` leaves it alone
        assert renamed["gen"]["local_image_preset"] == "z-image-turbo"
        assert host.store.get_agent(made["id"])["gen"]["local_wan22_resolution"] == "720p"
    finally:
        host.stop()


def test_gen_values_are_validated():
    gen = G.normalize_gen({"local_wan22_resolution": "8k", "local_chroma_steps": 9999, "local_image_preset": "",
                           "junk": 1})
    assert gen["local_wan22_resolution"] == "480p" and gen["local_chroma_steps"] <= 50 and gen["local_image_preset"] == "chroma1-hd"
    assert "junk" not in gen and set(gen) == set(G.GEN_KEYS)


# --- the generating agent's settings apply ---------------------------------------------------------------------

def test_the_overlay_changes_what_the_engine_reads_and_only_inside_the_block(monkeypatch):
    monkeypatch.setattr(eng, "_vram_gb", lambda: 24)
    monkeypatch.setattr("waerhouse.store.Store.settings", lambda self: {"local_video_preset": "wan-1.3b", "local_image_preset": "sdxl-base"})
    assert M.video_preset(eng._settings(), 24)["id"] == "wan-1.3b"
    with G.bind_gen({"local_video_preset": "wan-2.2-ti2v-5b", "local_wan22_resolution": "720p", "other": 1}):
        preset = M.video_preset(eng._settings(), 24)
        assert preset["id"] == "wan-2.2-ti2v-5b" and (preset["width"], preset["height"]) == (704, 1280)
        assert "other" not in G.current_gen()
        with G.bind_gen({"local_video_preset": "wan-1.3b"}):
            assert M.video_preset(eng._settings(), 24)["id"] == "wan-1.3b"  # a nested agent's own
    assert M.video_preset(eng._settings(), 24)["id"] == "wan-1.3b" and G.current_gen() == {}


def test_two_agents_in_one_chat_each_generate_with_their_own_models(monkeypatch):
    """The model that makes the picture is the generating agent's, even though the GPU scheduler runs it on its own thread."""
    from waerhouse.providers.localgen import LocalMediaProvider

    seen = []

    class Engine:
        last_note = ""

        def generate_image(self, prompt, aspect="", allow_download=False, source=None):
            seen.append(eng._settings()["local_image_preset"])
            return b"png"

    class Sched:
        def run(self, key, fn, **kw):
            box = []
            thread = threading.Thread(target=lambda: box.append(fn()))
            thread.start()
            thread.join()
            return box[0]

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: Sched())
    monkeypatch.setattr("waerhouse.store.Store.settings", lambda self: {"local_image_preset": "sdxl-base"})
    provider = LocalMediaProvider(engine=Engine())
    for gen in ({"local_image_preset": "chroma1-hd"}, {"local_image_preset": "z-image-turbo"}, {}):
        with G.bind_gen(gen):
            provider.generate_image("a house")
    assert seen == ["chroma1-hd", "z-image-turbo", "sdxl-base"]


def test_make_media_runs_under_the_calling_agents_settings(monkeypatch):
    from contextlib import nullcontext

    from tests.test_long_video_and_wan22 import _tool_ctx
    from waerhouse.tools import builtin

    monkeypatch.setattr("waerhouse.gpu_scheduler.get_scheduler", lambda: type("S", (), {
        "run": lambda self, key, work, **kw: work(), "chain": lambda self, **kw: nullcontext()})())
    monkeypatch.setattr("waerhouse.media_policy.media_allowed", lambda profile: True)
    monkeypatch.setattr("waerhouse.safety.generate.check_output", lambda data, mime, source="": "")
    seen = []

    class Img:
        media_source = "local-diffusers"
        diffusion = True
        segment = None

        def generate_image(self, prompt, aspect="", source=None):
            seen.append(G.current_gen().get("local_image_preset"))
            import io
            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", (8, 8)).save(buf, "PNG")
            return buf.getvalue(), "image/png"

    for name, gen in (("Ada", {"local_image_preset": "chroma1-hd"}), ("Bram", {"local_image_preset": "sdxl-turbo"})):
        ctx = _tool_ctx(Img(), user_text="make an image of a house")
        ctx["media_candidates"] = lambda kind: [("local", Img())]
        ctx["gen"] = gen
        assert builtin.tool_make_media(ctx, {"prompt": "a house", "kind": "image"}).ran
    assert seen == ["chroma1-hd", "sdxl-turbo"]


def test_the_rooms_context_carries_the_agents_settings(tmp_path):
    from tests.test_rooms import _agent, _engine, _room

    ada = _agent("ada", "Ada", tool_media=True, gen_v=1, gen={"local_image_preset": "z-image-turbo", "local_wan22_resolution": "720p"})
    store, engine, _log = _engine(tmp_path, [])
    _room(store, [ada])
    store.save_settings({"local_image_preset": "sdxl-base"})
    from waerhouse.agents import agent_from_dict

    agent = agent_from_dict(store.get_agent("ada"))
    merged = engine._agent_settings(agent)
    assert merged["local_image_preset"] == "z-image-turbo" and merged["local_wan22_resolution"] == "720p"
    assert merged["max_hops"] == store.settings()["max_hops"]  # the app-wide items are still there


def test_the_job_sent_to_the_worker_carries_the_agents_settings_and_the_worker_applies_them(monkeypatch):
    from waerhouse.localgen import worker

    seen = {}

    class FakeEngine:
        last_mode = last_mode_label = mode_reason = ""

        reset = classmethod(lambda cls: None)

        def __init__(self):
            pass

        def generate_image(self, prompt, aspect="", allow_download=False, **kw):
            seen["preset"] = eng._settings()["local_image_preset"]
            return b"x"

        def unload(self):
            pass

    monkeypatch.setattr(eng, "LocalMediaEngine", FakeEngine)
    import os
    import tempfile

    out = os.path.join(tempfile.mkdtemp(), "o.bin")
    try:
        result = worker.run({"kind": "image", "prompt": "p", "out": out, "gen": {"local_image_preset": "chroma1-hd", "bad": 1}})
        assert result["ok"] and seen["preset"] == "chroma1-hd"
        assert "bad" not in G.WORKER_GEN
    finally:
        G.WORKER_GEN.clear()


# --- the windows ------------------------------------------------------------------------------------------------

def test_agent_window_loads_and_saves_its_own_generation_settings_with_no_use_global(qtbot, tmp_path, monkeypatch):
    from tests.gen_ui import agent_panel

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        agent = _agent_row("a1", "Ada", gen_v=1, gen={"local_image_preset": "z-image-turbo", "local_video_preset": "wan-1.3b",
                                                      "local_video_steps": 37})
        editor, panel = agent_panel(qtbot, host, {"installed": True, "gpu": {"vram_gb": 24}, "present": {}}, agent=agent)
        assert panel.image_preset.currentData() == "z-image-turbo" and panel.video_preset.currentData() == "wan-1.3b"
        assert panel.video_steps.value() == 37
        for combo in (panel.image_preset, panel.video_preset, panel.video_resolution):
            assert all("global" not in combo.itemText(i).lower() for i in range(combo.count()))
        panel.video_steps.setValue(40)
        payload = editor._payload()
        assert payload["gen"]["local_video_steps"] == 40 and payload["gen"]["local_image_preset"] == "z-image-turbo"
        assert payload["media_backends"][0]["id"] == "local"
        # shown only while the agent can make media
        editor.show()
        assert panel.isVisibleTo(editor)
        editor.tool_media.setChecked(False)
        assert not panel.isVisibleTo(editor)
    finally:
        host.stop()


def test_a_new_agent_window_defaults_to_5b_480p_and_an_installed_image_model(qtbot, tmp_path, monkeypatch):
    from tests.gen_ui import agent_panel

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        status = {"installed": True, "gpu": {"vram_gb": 24},
                  "present": {"image": {"sdxl-base": True, "chroma1-hd": False}, "video": {"wan-2.2-ti2v-5b": True}}}
        editor, panel = agent_panel(qtbot, host, status, agent={})  # no id: a new agent
        assert panel.video_preset.currentData() == "wan-2.2-ti2v-5b" and panel.video_resolution.currentData() == "480p"
        assert panel.image_preset.currentData() == "sdxl-base"  # Chroma isn't downloaded yet: the installed one
        status["present"]["image"]["chroma1-hd"] = True
        editor2, panel2 = agent_panel(qtbot, host, status, agent={})
        assert panel2.image_preset.currentData() == "chroma1-hd"
    finally:
        host.stop()


def test_a_minor_has_no_media_generation_settings_at_all(qtbot, tmp_path, monkeypatch):
    from waerhouse.ui.dialogs import AgentEditor

    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        editor = AgentEditor(HostClient(host.base_url(), host.token), _agent_row("a1", "Ada", tool_media=False), media_allowed=False)
        qtbot.addWidget(editor)
        assert editor.gen_panel is None and "gen" not in editor._payload()
        for thread in list(editor._threads):
            thread.wait(3000)
    finally:
        host.stop()


def test_settings_no_longer_has_generation_fields_but_keeps_the_global_ones(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from waerhouse.ui.dialogs import SettingsDialog

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    host, _folder = _host(tmp_path, monkeypatch, free_gb=50)
    try:
        d = SettingsDialog(HostClient(host.base_url(), host.token))
        qtbot.addWidget(d)
        for thread in list(d._threads):
            thread.wait(3000)
        fields = d._local_fields()
        assert not (set(fields) & set(G.GEN_KEYS))
        assert {"models_dir", "local_gpu_safe_mode", "local_cpu_offload", "local_check_on_cpu", "check_with_chat_model",
                "local_attention_slicing", "local_idle_unload_s"} <= set(fields)
        assert d.profile_dob is not None  # the age gate stays here
        # saving Settings does not touch an agent's own values
        before = host.store.settings().get("local_image_preset")
        d._save()
        for thread in list(d._threads):
            thread.wait(3000)
        assert host.store.settings().get("local_image_preset") == before
    finally:
        host.stop()
