"""Phone control is an agent tool, offered only to the Android APK."""

from __future__ import annotations

import threading
import time

from waerhouse.agents import Agent, agent_from_dict, apply_kind_limits
from waerhouse.mobile.phone_bridge import PHONE_TOOLS, PhoneBridge, install_phone_tools
from waerhouse.rooms import allowed_tool_names
from waerhouse.tools.builtin import install
from waerhouse.tools.registry import execute, specs_for


def test_phone_control_defaults_off_and_stays_off_for_old_chat_agents():
    agent = Agent(id="a", name="Ada")
    assert agent.tool_phone is False
    row = apply_kind_limits({"kind": "chat", "tool_phone": True})
    assert row["tool_phone"] is False
    kept = agent_from_dict({"id": "a", "name": "Ada", "toolsets_v": 1, "tool_phone": True})
    assert kept.tool_phone is True
    assert kept.to_dict()["tool_phone"] is True


def test_phone_tools_are_offered_only_on_the_apk_when_checked():
    agent = agent_from_dict({"id": "a", "name": "Ada", "toolsets_v": 1, "tool_phone": True})
    assert allowed_tool_names(agent) == []
    assert allowed_tool_names(agent, phone=False) == []
    names = allowed_tool_names(agent, phone=True)
    assert names == list(PHONE_TOOLS)
    plain = agent_from_dict({"id": "b", "name": "Bea", "toolsets_v": 1})
    assert allowed_tool_names(plain, phone=True) == []


def test_phone_tool_waits_for_the_apk_result():
    install()
    install_phone_tools()
    bridge = PhoneBridge()
    bridge.note_client("room1", True)
    agent = agent_from_dict({"id": "ada", "name": "Ada", "toolsets_v": 1, "tool_phone": True})
    context = {
        "allow_phone": True,
        "phone_bridge": bridge,
        "room_id": "room1",
        "agent_id": agent.id,
    }

    def apk():
        job = None
        for _ in range(50):
            job = bridge.claim()
            if job:
                break
            time.sleep(0.02)
        assert job and job["name"] == "phone_tap"
        assert bridge.finish(job["id"], "ok")

    worker = threading.Thread(target=apk)
    worker.start()
    result = execute("phone_tap", {"index": 3}, context)
    worker.join(timeout=2)
    assert result.ran and result.text == "ok"
    assert "phone_tap" in {item["function"]["name"] for item in specs_for(["phone_tap"])}
    launch = specs_for(["phone_launch_app"])[0]["function"]["description"]
    screen = specs_for(["phone_screen"])[0]["function"]["description"]
    assert "Do not launch the app again" in screen
    assert "launching it again" in launch
    assert "phone_screen" in launch


def test_phone_tool_refuses_a_desktop_chat():
    install()
    bridge = PhoneBridge()
    bridge.note_client("room1", False)
    result = execute("phone_tap", {"index": 1}, {
        "allow_phone": True,
        "phone_bridge": bridge,
        "room_id": "room1",
        "agent_id": "ada",
    })
    assert result.declined
    assert "Android app" in result.text


def test_agent_editor_lists_phone_control(tmp_path):
    from waerhouse.host.records import editor_catalog
    from waerhouse.host.server import Host

    host = Host(tmp_path)
    meta = editor_catalog(host)
    assert {"id": "tool_phone", "label": "Phone control"} in meta["tools"]
    host.stop() if hasattr(host, "stop") else None
