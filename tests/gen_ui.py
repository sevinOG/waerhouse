"""Test helper: an agent window with its generation panel, on a host in a temp folder."""

from __future__ import annotations


def agent_panel(qtbot, host, status=None, agent=None):
    from waerhouse.client import HostClient
    from waerhouse.ui.dialogs import AgentEditor

    row = agent if agent is not None else {"id": "a1", "name": "Ada", "toolsets_v": 1, "tool_media": True}
    editor = AgentEditor(HostClient(host.base_url(), host.token), row)
    qtbot.addWidget(editor)
    for thread in list(editor._threads) + list(editor.gen_panel._threads):
        thread.wait(3000)
    qtbot.wait(50)
    if status is not None:
        editor.gen_panel.apply_status(status)
    return editor, editor.gen_panel
