"""The real phone page against the real mobile server. No model calls and no secrets.

Skipped unless Playwright is installed under mobile_web/dev (npm install && npx playwright install chromium).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from waerhouse.host.server import Host
from waerhouse.mobile.runtime import MobileRuntime
from waerhouse.providers.base import Turn
from waerhouse.safety.checker import AllowChecker
from tests.test_mobile import _free_port, _on
from tests.test_rooms import _agent, _profile


ROOT = Path(__file__).resolve().parents[1]
PLAYWRIGHT = ROOT / "mobile_web" / "dev" / "node_modules" / "playwright"


def _latest_user(messages) -> str:
    for msg in reversed(messages or []):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            bits = []
            for part in content:
                if isinstance(part, dict):
                    bits.append(str(part.get("text") or ""))
            content = " ".join(bits)
        return str(content or "")
    return ""


def _cancelled(host) -> bool:
    return any(getattr(run, "cancel", None) is not None and run.cancel.is_set() for run in host.runs.values())


class Slow:
    """Streams a few words, and stops as soon as the desktop Stop flag is set. No network."""

    media_source = "unit-live"

    def __init__(self, host_box):
        self.host_box = host_box
        self.saw_cancel = False

    def chat(self, messages=None, **kwargs):
        from waerhouse.reply_stream import note_delta

        host = self.host_box[0]
        if "From the desktop" in _latest_user(messages):
            note_delta("Seen.")
            return Turn(text="Seen.")
        parts = ["Got it. ", "The night crop ", "stays on the phone. ", "Logged on the phone."]
        sent = []
        for index, part in enumerate(parts):
            if _cancelled(host):
                self.saw_cancel = True
                break
            note_delta(part)
            sent.append(part)
            if index == len(parts) - 1:
                break
            if _cancelled(host):
                self.saw_cancel = True
                break
            # Stop has to land while this reply is still being written.
            deadline = time.monotonic() + 0.7
            while time.monotonic() < deadline:
                if _cancelled(host):
                    self.saw_cancel = True
                    return Turn(text="".join(sent))
                time.sleep(0.05)
        return Turn(text="".join(sent) or "Got it.")


@pytest.mark.skipif(not PLAYWRIGHT.is_dir(), reason="install Playwright in mobile_web/dev to run the live browser pass")
def test_phone_page_against_the_real_server(tmp_path):
    home = tmp_path / "home"
    _profile(home)
    box = [None]
    slow = Slow(box)
    host = Host(
        home,
        checker=AllowChecker(),
        confirm=lambda _command: False,
        provider_factory=lambda *args, **kwargs: slow,
    )
    box[0] = host
    ada = _agent("ada", "Ada Voss", reply="always")
    nia = _agent("nia", "Nia Cole", reply="always", enabled=False)
    host.store.upsert_agent(ada)
    host.store.upsert_agent(nia)
    host.store.upsert_room({
        "id": "lab", "name": "Ada Voss", "kind": "dm", "member_ids": ["ada"],
        "max_hops": 1, "sandbox_locked": True,
    })
    host.store.upsert_room({
        "id": "night", "name": "Night shift", "kind": "group", "member_ids": ["ada", "nia"],
        "max_hops": 1, "sandbox_locked": True,
    })
    for index in range(1, 56):
        host.store.append_message({
            "id": f"old{index}",
            "room_id": "lab",
            "role": "agent",
            "speaker_id": "ada",
            "speaker_name": "Ada Voss",
            "text": "Note 1. Older than this page." if index == 1 else f"Note {index}.",
            "kind": "chat",
            "ts": f"2026-12-14T00:{index // 60:02d}:{index % 60:02d}Z",
        })
    image = tmp_path / "still.png"
    Image.new("RGB", (240, 160), (124, 109, 242)).save(image)
    media_id = host.store.save_media(image.read_bytes(), "image/png", name="still.png")
    host.store.append_message({
        "id": "still",
        "room_id": "lab",
        "role": "agent",
        "speaker_id": "ada",
        "speaker_name": "Ada Voss",
        "text": "Holding the slate.",
        "kind": "chat",
        "media_id": media_id,
        "ts": "2026-12-15T00:00:01Z",
    })

    calls = []
    original = host.post_message

    def wrapped(room_id, text, images=None, *args, **kwargs):
        calls.append({"room_id": room_id, "text": text, "source": kwargs.get("source")})
        return original(room_id, text, images, *args, **kwargs)

    host.post_message = wrapped

    port = _free_port()
    runtime = MobileRuntime(host, detect=lambda: [], web_root=ROOT / "mobile_web")
    snap = runtime.apply(_on(port))
    assert snap["running"], snap["status"]
    phase_file = tmp_path / "phase"
    phase_file.write_text("boot", encoding="utf-8")
    artifacts = Path("/opt/cursor/artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "LIVE_BASE": f"http://127.0.0.1:{port}",
        "LIVE_CODE": snap["code"],
        "ARTIFACT_DIR": str(artifacts),
        "PHASE_FILE": str(phase_file),
    })
    seen = {"path": False}
    stop_watch = threading.Event()

    def watch() -> None:
        while not stop_watch.is_set():
            for run in list(host.runs.values()):
                if run.room_id == "lab" and run.source == "desktop" and run.origin == "owner":
                    seen["path"] = True
            time.sleep(0.05)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    proc = subprocess.Popen(
        ["node", "mobile_web/dev/e2e_live.mjs"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_lines = []

    def drain() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            log_lines.append(line)

    threading.Thread(target=drain, daemon=True).start()
    try:
        posted = False
        revoked = False
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            phase = phase_file.read_text(encoding="utf-8").strip()
            if phase == "stopped" and not posted:
                posted = True
                original("lab", "From the desktop", None, source="desktop")
            if phase == "desktop_seen" and not revoked:
                revoked = True
                device_id = runtime.auth.public_devices()[-1]["id"]
                assert runtime.auth.revoke(device_id)
                runtime.drop_device(device_id)
            time.sleep(0.05)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(0.2)
        log = "".join(log_lines)
        assert proc.returncode == 0, log
        phone = [row for row in calls if row["text"] == "Ship the night crop"]
        assert phone and phone[0]["source"] == "desktop" and phone[0]["room_id"] == "lab"
        assert seen["path"], "the phone send did not start an owner desktop run"
        assert slow.saw_cancel, "Stop did not cancel the run the desktop was writing"
        stored = host.store.list_messages("lab", limit=200)
        assert any(row.get("text") == "Ship the night crop" and row.get("role") == "user" for row in stored)
        assert any(row.get("text") == "From the desktop" and row.get("role") == "user" for row in stored)
        assert not any(row.get("text") == "Logged on the phone." for row in stored)
    finally:
        stop_watch.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        runtime.stop()
        host.stop()
