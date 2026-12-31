"""Eche voice settings: pipe commands, reply routing, request helper, and the desktop Voice card."""

from __future__ import annotations

import io
import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from waerhouse.eche import voice_control
from waerhouse.eche.process import EcheProcess


class _Stdin:
    def __init__(self):
        self.lines = []

    def write(self, data):
        self.lines.append(data)

    def flush(self):
        pass


class _Proc:
    def __init__(self):
        self.stdin = _Stdin()

    def poll(self):
        return None


def _proc(tmp_path):
    proc = EcheProcess(tmp_path)
    proc.proc = _Proc()
    return proc


def test_voice_commands_are_allowed_and_validated(tmp_path):
    proc = _proc(tmp_path)
    for ok in ("VOICE_GET abc123", "VOICE_LEAVE abc 1001", "VOICE_SET abc 1001 af_bella auto never", "VOICE_SET abc 1001 - - -"):
        proc.send(ok)
    assert proc.proc.stdin.lines[-1] == b"VOICE_SET abc 1001 - - -\n"
    for bad in (
        "VOICE_GET", "VOICE_SET abc 1001 af_bella auto", "VOICE_SET abc x af_bella auto never",
        "VOICE_SET abc 1001 af_bella loud never", "VOICE_LEAVE abc", "VOICE_GET a b", "VOICE_SET abc 1001 af_bella auto never\nX",
    ):
        with pytest.raises(ValueError, match="bad command"):
            proc.send(bad)


def test_voice_replies_stay_out_of_the_panel_queue(tmp_path):
    proc = _proc(tmp_path)
    proc.proc.stdout = io.BytesIO(
        b'{"event": "voice_control", "data": {"req": "r1", "ok": true, "guilds": []}}\n'
        b'{"event": "chat", "data": {"text": "hi"}}\n'
    )
    proc._read()
    assert proc.take_voice_reply("r1") == {"req": "r1", "ok": True, "guilds": []}
    assert proc.take_voice_reply("r1") is None
    events = []
    while not proc.events().empty():
        events.append(proc.events().get_nowait())
    assert [e["event"] for e in events] == ["chat"]


def test_build_command_validates():
    assert voice_control.build_command("get") == "VOICE_GET"
    assert voice_control.build_command("leave", {"guild_id": "42"}) == "VOICE_LEAVE 42"
    assert voice_control.build_command("set", {"guild_id": "42", "barge_in": "never"}) == "VOICE_SET 42 - - never"
    for action, body in (
        ("set", {"guild_id": "x", "voice_id": "af_heart"}),
        ("set", {"guild_id": "1", "voice_id": "Bad Voice"}),
        ("set", {"guild_id": "1", "addressing": "loud"}),
        ("set", {"guild_id": "1"}),
        ("leave", {}),
        ("dance", {}),
    ):
        with pytest.raises(ValueError):
            voice_control.build_command(action, body)


class _FakeEche:
    def __init__(self, reply=True, running=True):
        self.running = running
        self.sent = []
        self.reply = reply
        self._replies = {}

    def send(self, command):
        self.sent.append(command)
        if self.reply:
            req = command.split()[1]
            self._replies[req] = {"req": req, "ok": True, "guilds": [{"id": "1", "name": "twins stream"}]}

    def take_voice_reply(self, req):
        return self._replies.pop(req, None)


def test_request_round_trip_and_not_running():
    eche = _FakeEche()
    row = voice_control.request(eche, "set", {"guild_id": "1", "voice_id": "af_bella"}, timeout=1)
    assert row["ok"] and row["running"]
    assert eche.sent[0].startswith("VOICE_SET ") and eche.sent[0].endswith(" 1 af_bella - -")
    off = voice_control.request(_FakeEche(running=False), "get")
    assert not off["ok"] and "isn't running" in off["error"]
    slow = voice_control.request(_FakeEche(reply=False), "get", timeout=0.2)
    assert not slow["ok"] and slow.get("timeout")


def _voices():
    ids = ["af_heart", "af_bella", "bm_george"]
    return [{"id": v, "name": v, "description": ""} for v in ids]


def _snapshot(**over):
    row = {
        "ok": True,
        "guilds": [
            {"id": "1002", "name": "Game Night", "on": False, "channel": "", "voice_id": "bm_george", "addressing": "auto", "barge_in": "never"},
            {"id": "1001", "name": "twins stream", "on": True, "channel": "twins stream waiting room", "voice_id": "af_heart", "addressing": "name", "barge_in": "addressed_clear"},
        ],
        "voices": _voices(),
    }
    row.update(over)
    return row


def test_voice_card_shows_servers_status_and_sends_changes(qtbot):
    from waerhouse.ui.eche_settings import EcheSettings

    form = EcheSettings()
    qtbot.addWidget(form)
    assert "Voice" in form.card_titles()
    card = form.voice_card
    calls = []

    def request(action, **fields):
        calls.append((action, fields))
        return _snapshot(note="Voice settings saved.")

    card.bind(request)
    card.show_data(_snapshot())
    # Picks the server where voice is on.
    assert card.guild.currentData() == "1001"
    assert card.status.text() == "On, in twins stream waiting room"
    assert card.voice.count() == 3 and card.voice.currentData() == "af_heart"
    assert card.leave_btn.isEnabled()

    card.guild.setCurrentIndex(card.guild.findData("1002"))
    assert card.status.text().startswith("Off")
    assert card.voice.currentData() == "bm_george"
    assert card.addressing.currentData() == "auto"
    assert not card.leave_btn.isEnabled()

    card.voice.setCurrentIndex(card.voice.findData("af_bella"))
    card.apply()
    qtbot.waitUntil(lambda: bool(calls) and not card._busy, timeout=3000)
    assert calls[-1] == ("set", {"guild_id": "1002", "voice_id": "af_bella", "addressing": "auto", "barge_in": "never"})
    assert card.note.text() == "Voice settings saved."
    assert card.guild.currentData() == "1002"


def test_voice_card_leave_and_eche_stopped(qtbot):
    from waerhouse.ui.eche_voice_settings import VoiceSettingsCard

    card = VoiceSettingsCard()
    qtbot.addWidget(card)
    calls = []

    def request(action, **fields):
        calls.append((action, fields))
        return _snapshot(note="Voice chat off. Eche left the voice channel.")

    card.bind(request)
    card.show_data(_snapshot())
    card.leave()
    qtbot.waitUntil(lambda: bool(calls) and not card._busy, timeout=3000)
    assert calls[-1] == ("leave", {"guild_id": "1001"})

    card.show_data({"ok": False, "running": False, "error": "Eche isn't running. Press Run, then refresh.", "guilds": []})
    assert not card.apply_btn.isEnabled()
    assert "isn't running" in card.note.text()
