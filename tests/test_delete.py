"""Delete agents and chats. The audit log stays."""

from __future__ import annotations

from datetime import date

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMessageBox

from waerhouse.client import ClientError, HostClient
from waerhouse.host import Host
from waerhouse.profile import Profile, save_profile
from waerhouse.providers.base import Turn
from waerhouse.safety.audit import audit_path
from waerhouse.safety.checker import AllowChecker
from waerhouse.ui.main_window import Bubble, MainWindow
from waerhouse.ui.theme import TEXT_DIM


class Hello:
    def chat(self, messages=None, **kwargs):
        del messages, kwargs
        return Turn(text="Hello from the lab.")

    def list_models(self):
        return ["grok-4"]

    def test_connection(self):
        return True, "connected"


def _host(tmp_path):
    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda *_args: Hello())
    host.start()
    return host


def test_delete_agent_clears_membership_and_keeps_messages(tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Ada", kind="chat", provider_id="xai", model="grok-4")
        room = client.create_room("Lab", [agent["id"]])
        other = client.create_room("Other", [agent["id"]])
        host.store.workspace_for(agent["id"])
        marker = host.store.home / "workspaces" / agent["id"] / "note.txt"
        marker.write_text("keep-out", encoding="utf-8")
        host.store.append_message({
            "id": "m1",
            "room_id": room["id"],
            "role": "agent",
            "speaker_id": agent["id"],
            "speaker_name": "Ada",
            "text": "still here",
        })
        raw_before = (host.store.home / "messages" / f"{room['id']}.jsonl").read_text(encoding="utf-8")
        assert client.delete_agent(agent["id"])["ok"] is True
        assert client.list_agents() == []
        assert agent["id"] not in client.list_rooms()[0]["member_ids"]
        assert agent["id"] not in client.list_rooms()[1]["member_ids"]
        rows = client.list_messages(room["id"])
        assert rows[0]["speaker_name"] == "Ada"
        assert rows[0]["text"] == "still here"
        assert rows[0]["speaker_deleted"] is True
        raw_after = (host.store.home / "messages" / f"{room['id']}.jsonl").read_text(encoding="utf-8")
        assert raw_after == raw_before
        assert "speaker_deleted" not in raw_after
        assert not marker.exists()
        assert (host.store.home / "workspaces").is_dir()
        try:
            client.delete_agent(agent["id"])
            raise AssertionError("missing agent was deleted twice")
        except ClientError as exc:
            assert exc.status == 404
        del other
    finally:
        host.stop()


def test_delete_room_removes_its_media_and_leaves_the_audit_log(tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        first = client.create_room("Lab", [])
        second = client.create_room("Keep", [])
        only = host.store.save_media(b"only-here", "image/png")
        shared = host.store.save_media(b"shared", "image/png")
        kept = host.store.save_media(b"kept", "image/png")
        host.store.append_message({
            "id": "a", "room_id": first["id"], "role": "agent", "speaker_id": "ada",
            "speaker_name": "Ada", "text": "pic", "media_id": only,
        })
        host.store.append_message({
            "id": "b", "room_id": first["id"], "role": "agent", "speaker_id": "ada",
            "speaker_name": "Ada", "text": "shared", "media_id": shared,
        })
        host.store.append_message({
            "id": "c", "room_id": second["id"], "role": "agent", "speaker_id": "ada",
            "speaker_name": "Ada", "text": "shared", "media_id": shared,
        })
        host.store.append_message({
            "id": "d", "room_id": second["id"], "role": "agent", "speaker_id": "ada",
            "speaker_name": "Ada", "text": "kept", "media_id": kept,
        })
        log = audit_path()
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('{"event":"leave-me"}\n', encoding="utf-8")
        before = log.read_bytes()
        assert client.delete_room(first["id"])["ok"] is True
        assert log.read_bytes() == before
        assert not (host.store.home / "messages" / f"{first['id']}.jsonl").exists()
        assert not (host.store.home / "media" / only).exists()
        assert (host.store.home / "media" / shared).is_file()
        assert (host.store.home / "media" / kept).is_file()
        names = [room["name"] for room in client.list_rooms()]
        assert "Lab" not in names
        assert "Keep" in names
        assert client.delete_room(second["id"])["ok"] is True
        assert log.read_bytes() == before
        assert not (host.store.home / "media" / shared).exists()
        assert not (host.store.home / "media" / kept).exists()
    finally:
        host.stop()


def test_local_media_and_queue_routes(tmp_path, monkeypatch):
    # Pretend torch/diffusers are absent even on a PC that has them, and never probe a real GPU.
    import importlib.util

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name in {"torch", "diffusers"} else real_find_spec(name, *a, **k),
    )
    monkeypatch.setattr(
        "waerhouse.localgen.hardware.detect_gpu",
        lambda *a, **k: {"vendor": "none", "name": "", "vram_gb": 0, "gfx": "", "torch_ok": False, "device": "cpu"},
    )
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        status = client.local_media_status()
        assert status["installed"] is False
        assert "gpu" in status
        assert "models_dir" in status
        queue = client.queue()
        assert queue["running"] is None
        assert queue["waiting"] == []
        try:
            client.local_media_download("image")
            raise AssertionError("download ran before install")
        except ClientError as exc:
            assert exc.status == 400
            assert exc.args[0].endswith("not installed") or "not installed" in str(exc)

        monkeypatch.setattr(
            "waerhouse.localgen.install.run_install",
            lambda cb: cb("hello") or (True, "Installed. Restart the app to use local image support."),
        )
        job = client.local_media_install()
        assert job["id"]
        seen = {}

        def wait():
            row = client.local_media_job(job["id"])
            seen["row"] = row
            return row.get("status") in {"done", "error"}

        from tests.test_scheduler import _wait_until

        _wait_until(wait)
        assert seen["row"]["ok"] is True
        assert "Restart" in seen["row"]["summary"]
    finally:
        host.stop()


def test_ui_delete_confirms_and_greys_deleted_names(qtbot, tmp_path, monkeypatch):
    host = _host(tmp_path)
    window = None
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Ada", kind="chat", provider_id="xai", model="grok-4")
        client.create_room("Lab", [agent["id"]])
        window = MainWindow(client)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitUntil(lambda: bool(window._booted and window.current_room_id()), timeout=5000)
        menu = window._agent_context_menu(window.agent_list.item(0))
        assert [action.text() for action in menu.actions()] == ["Edit", "Delete"]
        room_menu = window._room_context_menu(window.room_list.item(0))
        assert [action.text() for action in room_menu.actions()] == ["Rename", "Delete"]
        assert window.findChild(QLabel, "queueIndicator") is not None
        assert window.findChild(QLabel, "queueIndicator").text() == ""
        asked = {}

        def question(*args, **kwargs):
            asked["text"] = args[2] if len(args) > 2 else kwargs.get("text")
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question", question)
        window._delete_agent(agent)
        assert asked["text"] == "Delete agent Ada?"
        assert client.list_agents()
        question_yes = lambda *args, **kwargs: QMessageBox.StandardButton.Yes
        monkeypatch.setattr(QMessageBox, "question", question_yes)
        window._delete_agent(agent)
        qtbot.waitUntil(lambda: client.list_agents() == [], timeout=5000)
        asked.clear()

        def question_room(*args, **kwargs):
            asked["text"] = args[2]
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question", question_room)
        window._delete_current_room()
        assert asked["text"] == "Delete chat Lab and its messages?"
        assert client.list_rooms()
        monkeypatch.setattr(QMessageBox, "question", question_yes)
        window._delete_current_room()
        qtbot.waitUntil(lambda: client.list_rooms() == [], timeout=5000)
        bubble = Bubble({
            "speaker_name": "Ada",
            "speaker_deleted": True,
            "text": "hi",
            "role": "agent",
            "speaker_id": "gone",
        })
        qtbot.addWidget(bubble)
        name = bubble.findChild(QLabel, "deletedSpeaker")
        assert name is not None
        assert name.text() == "Ada"
        assert TEXT_DIM in name.styleSheet()
        assert window.findChild(object, "deleteRoom") is not None or window.findChild(
            __import__("PySide6.QtWidgets", fromlist=["QPushButton"]).QPushButton, "deleteRoom"
        )
    finally:
        host.stop()
        if window is not None:
            window.close()
