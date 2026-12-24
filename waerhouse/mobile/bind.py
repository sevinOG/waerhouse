"""Listen addresses for the phone server.

The server binds only to this machine's Tailscale addresses (CGNAT 100.64.0.0/10
and the Tailscale IPv6 range fd7a:115c:a1e0::/48). It never binds 0.0.0.0 or ::.
127.0.0.1 is included only when the testing switch is on.
"""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import subprocess
import time

TAILSCALE_V4 = ipaddress.ip_network("100.64.0.0/10")
TAILSCALE_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
LOOPBACK_V4 = ipaddress.ip_address("127.0.0.1")
WILDCARDS = {"0.0.0.0", "::", "::0"}

_magic = {"at": 0.0, "name": ""}


class BindError(ValueError):
    """The server must not start. `str(exc)` is safe to show in Settings."""


def parse_ip(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    text = str(raw or "").strip()
    if not text or text in WILDCARDS:
        return None
    if text.startswith("[") and "]" in text:
        text = text[1:text.index("]")]
    if "%" in text:
        text = text.split("%", 1)[0]
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def is_tailscale(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.version == 4:
        return ip in TAILSCALE_V4
    return ip in TAILSCALE_V6


def choose_addresses(detect, *, allow_loopback: bool = False) -> list[str]:
    """Tailscale addresses from `detect()`, plus 127.0.0.1 when testing is on.

    Anything else, including wildcards, is dropped. Raises BindError when the
    result would be empty.
    """
    try:
        found = list(detect() or [])
    except Exception:
        found = []
    v4: list[str] = []
    v6: list[str] = []
    for raw in found:
        ip = parse_ip(str(raw))
        if ip is None or not is_tailscale(ip):
            continue
        text = str(ip)
        if ip.version == 4:
            if text not in v4:
                v4.append(text)
        elif text not in v6:
            v6.append(text)
    chosen = v4 + v6
    if allow_loopback and "127.0.0.1" not in chosen:
        chosen.append("127.0.0.1")
    for addr in chosen:
        if addr in WILDCARDS:
            raise BindError("Refusing to listen on every address.")
    if not chosen:
        raise BindError(
            "No Tailscale address on this PC (100.64.0.0/10 or fd7a:115c:a1e0::/48). "
            "Connect Tailscale, or turn on 127.0.0.1 for testing."
        )
    return chosen


def _hidden_output(args: list[str], timeout: float) -> str:
    from waerhouse.winproc import hidden_kwargs

    return subprocess.check_output(
        args,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **hidden_kwargs(),
    )


def _linux_ips() -> list[str]:
    try:
        raw = _hidden_output(["ip", "-j", "addr"], 3)
        data = json.loads(raw)
    except Exception:
        return []
    found: list[str] = []
    for iface in data if isinstance(data, list) else []:
        for addr in iface.get("addr_info") or []:
            local = str(addr.get("local") or "").strip()
            if local:
                found.append(local)
    return found


def _windows_ips() -> list[str]:
    try:
        raw = _hidden_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-NetIPAddress | ForEach-Object { $_.IPAddress }"],
            8,
        )
    except Exception:
        return []
    return [line.strip() for line in raw.splitlines() if line.strip()]


def detect_host_ips() -> list[str]:
    """Every address on this machine. Filtering happens in choose_addresses."""
    if os.name == "nt":
        return _windows_ips()
    return _linux_ips()


def magic_dns() -> str:
    """This node's MagicDNS name, or '' when Tailscale's CLI is not available."""
    now = time.time()
    if now - _magic["at"] < 30:
        return _magic["name"]
    name = ""
    if shutil.which("tailscale"):
        try:
            raw = _hidden_output(["tailscale", "status", "--json"], 1.5)
            data = json.loads(raw)
            name = str((data.get("Self") or {}).get("DNSName") or "").strip().rstrip(".")
        except Exception:
            name = ""
    _magic["at"] = now
    _magic["name"] = name
    return name


def pair_url(host: str, port: int, *, tls: bool, code: str = "") -> str:
    scheme = "https" if tls else "http"
    shown = host
    if ":" in host and not host.startswith("["):
        shown = f"[{host}]"
    base = f"{scheme}://{shown}:{int(port)}/"
    if code:
        return base + "?code=" + code
    return base


def preferred_host(addresses: list[str], magic: str = "") -> str:
    """Host name used in the pairing QR. MagicDNS when we know it, else a Tailscale IP."""
    if magic:
        return magic
    v4 = [addr for addr in addresses if ":" not in addr and addr != "127.0.0.1"]
    if v4:
        return v4[0]
    others = [addr for addr in addresses if addr != "127.0.0.1"]
    if others:
        return others[0]
    return addresses[0] if addresses else ""
