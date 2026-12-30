"""Phone-control tools run on the Android APK, not on this PC.

The room engine offers the tools only when the agent has Phone control checked
and the latest message in that chat came from the APK. The tool handler waits
here until the APK claims the job and posts the result.
"""

from __future__ import annotations

import threading
import time
import uuid

PHONE_TOOLS = (
    "phone_screen",
    "phone_tap",
    "phone_type",
    "phone_swipe",
    "phone_scroll",
    "phone_global",
    "phone_open_app",
    "phone_launch_app",
    "phone_open_url",
    "phone_wait_for",
    "phone_screenshot",
)

_WAIT_S = 90.0


class PhoneBridge:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._apk_rooms: set[str] = set()
        self._job: dict | None = None
        self._result: str | None = None
        self._done = threading.Event()
        self._stop = threading.Event()

    def note_client(self, room_id: str, phone_apk: bool) -> None:
        room_id = str(room_id or "")
        if not room_id:
            return
        with self._lock:
            if phone_apk:
                self._apk_rooms.add(room_id)
            else:
                self._apk_rooms.discard(room_id)

    def is_apk(self, room_id: str) -> bool:
        with self._lock:
            return str(room_id or "") in self._apk_rooms

    def run(self, name: str, arguments: dict, room_id: str, agent_id: str = "") -> str:
        job = {
            "id": uuid.uuid4().hex,
            "name": str(name or ""),
            "arguments": dict(arguments or {}),
            "room_id": str(room_id or ""),
            "agent_id": str(agent_id or ""),
            "claimed": False,
        }
        with self._lock:
            if self._job is not None:
                return "Another phone action is already running."
            self._job = job
            self._result = None
            self._done.clear()
            self._stop.clear()
        deadline = time.monotonic() + _WAIT_S
        while time.monotonic() < deadline:
            if self._stop.is_set():
                self._clear(job["id"])
                return "stopped: user"
            if self._done.wait(0.2):
                with self._lock:
                    text = self._result if self._job and self._job.get("id") == job["id"] else None
                self._clear(job["id"])
                return text or "The phone returned no result."
        self._clear(job["id"])
        return "The phone did not finish that action."

    def claim(self) -> dict | None:
        with self._lock:
            job = self._job
            if job is None or job.get("claimed"):
                return None
            job["claimed"] = True
            return {
                "id": job["id"],
                "name": job["name"],
                "arguments": dict(job["arguments"]),
                "room_id": job["room_id"],
                "agent_id": job["agent_id"],
            }

    def finish(self, job_id: str, result: str) -> bool:
        with self._lock:
            job = self._job
            if job is None or job.get("id") != str(job_id or ""):
                return False
            self._result = str(result or "")[:8000]
            self._done.set()
            return True

    def stop(self) -> None:
        self._stop.set()
        self._done.set()

    def pending_agent(self) -> str:
        with self._lock:
            if self._job is None:
                return ""
            return str(self._job.get("agent_id") or "")

    def _clear(self, job_id: str) -> None:
        with self._lock:
            if self._job is not None and self._job.get("id") == job_id:
                self._job = None
                self._result = None


def install_phone_tools() -> None:
    from waerhouse.tools.registry import Tool, ToolResult, get, register

    if get("phone_tap") is not None:
        return

    def handler(context, arguments):
        bridge = context.get("phone_bridge")
        name = str(context.get("phone_tool") or "")
        if bridge is None or not context.get("allow_phone"):
            return ToolResult(
                text="Phone control is only available in the Waerhouse Android app.",
                ran=False,
                status="not_allowed",
                declined=True,
            )
        if not bridge.is_apk(str(context.get("room_id") or "")):
            return ToolResult(
                text="Phone control runs only when this chat is open in the Waerhouse Android app.",
                ran=False,
                status="not_allowed",
                declined=True,
            )
        text = bridge.run(
            name,
            arguments or {},
            str(context.get("room_id") or ""),
            str(context.get("agent_id") or ""),
        )
        stopped = text.startswith("stopped")
        return ToolResult(text=text, ran=not stopped, status="stopped" if stopped else "ok")

    specs = {
        "phone_screen": (
            "Read the phone screen as a text feed. The phone retries while the feed is empty. Use the #index values with phone_tap and phone_type. If the feed is still empty, call phone_screen again. Do not launch the app again.",
            {"type": "object", "properties": {}},
        ),
        "phone_tap": (
            "Tap a control on the phone. Pass index from phone_screen, or x and y.",
            {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "long_press": {"type": "boolean"},
                },
            },
        ),
        "phone_type": (
            "Type text into a field on the phone. Password fields are refused.",
            {
                "type": "object",
                "properties": {"text": {"type": "string"}, "index": {"type": "integer"}},
                "required": ["text"],
            },
        ),
        "phone_swipe": (
            "Swipe on the phone from x1,y1 to x2,y2.",
            {
                "type": "object",
                "properties": {
                    "x1": {"type": "integer"},
                    "y1": {"type": "integer"},
                    "x2": {"type": "integer"},
                    "y2": {"type": "integer"},
                    "duration_ms": {"type": "integer"},
                },
                "required": ["x1", "y1", "x2", "y2"],
            },
        ),
        "phone_scroll": (
            "Scroll the phone screen or a scrollable control.",
            {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "direction": {"type": "string"},
                },
            },
        ),
        "phone_global": (
            "Press a phone system button: back, home, recents, notifications, or quick_settings.",
            {
                "type": "object",
                "properties": {"action": {"type": "string"}},
                "required": ["action"],
            },
        ),
        "phone_open_app": (
            "Open an app on the phone by name or package. The phone then waits and reads the screen. If the app is already open, call phone_screen instead of opening it again.",
            {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        ),
        "phone_launch_app": (
            "Launch an app on the phone by name or package. The phone then waits and reads the screen. If the app is already open, call phone_screen instead of launching it again.",
            {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        ),
        "phone_open_url": (
            "Open a URL on the phone.",
            {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        ),
        "phone_wait_for": (
            "Wait until text appears on the phone screen. Use this after launching an app instead of launching it again.",
            {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "timeout_ms": {"type": "integer"},
                },
                "required": ["text"],
            },
        ),
        "phone_screenshot": (
            "Capture the phone screen when screenshots are allowed.",
            {"type": "object", "properties": {}},
        ),
    }
    for name, (description, parameters) in specs.items():
        def bound(context, arguments, tool_name=name):
            ctx = dict(context)
            ctx["phone_tool"] = tool_name
            return handler(ctx, arguments)

        register(Tool(name=name, description=description, handler=bound, parameters=parameters))
