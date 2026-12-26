"""Start the reference scheduler broker from WAERHOUSE_SCHED_BROKER_ROOT.

Prints one JSON line {port, token} and then serves until killed. Used only
when that checkout is available. Never talks to a live Waerhouse PC.
"""

from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def main() -> None:
    home = Path(sys.argv[1]) / "home"
    home.mkdir(parents=True, exist_ok=True)
    from waerhouse.host.server import EventBus
    from waerhouse.mobile.runtime import MobileRuntime
    from waerhouse.scheduler_broker import SchedulerBroker
    from waerhouse.store import Store

    class Host:
        def __init__(self):
            self.store = Store(home)
            self.bus = EventBus()
            self.engine = SimpleNamespace(reply_listener=None)

    broker = SchedulerBroker(gpu_slots=1, auto_clear_idle=False)
    port = _free_port()
    runtime = MobileRuntime(Host(), detect=lambda: ["127.0.0.1"], broker=broker)
    snap = runtime.apply({"mobile_enabled": True, "mobile_port": port, "mobile_allow_loopback": True})
    if not snap.get("running"):
        raise SystemExit(f"broker runtime did not start: {snap}")
    # Pair once so the client can use a Bearer token.
    import urllib.request

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/v1/pair",
        data=json.dumps({"code": snap["code"], "device_name": "schedule-client-test"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        token = json.loads(resp.read().decode("utf-8"))["token"]
    print(json.dumps({"port": port, "token": token}), flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        runtime.stop()


if __name__ == "__main__":
    main()
