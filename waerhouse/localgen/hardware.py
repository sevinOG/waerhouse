"""GPU detection. Never raises. Torch is imported only inside this module's functions."""

from __future__ import annotations

import os
import subprocess

# Longer names first. A trailing token boundary keeps "7900 XT" from matching "7900 XTX".
AMD_CARDS = (
    ("7900 xtx", 24, "gfx1100"),
    ("7900 xt", 20, "gfx1100"),
    ("7900 gre", 16, "gfx1100"),
    ("7800 xt", 16, "gfx1101"),
    ("7700 xt", 12, "gfx1101"),
    ("7600 xt", 8, "gfx1102"),
    ("7600", 8, "gfx1102"),
    ("9070 xt", 16, "gfx1201"),
    ("9070", 16, "gfx1201"),
    ("9060 xt", 16, "gfx1200"),
    ("9060", 16, "gfx1200"),
)


def _empty() -> dict:
    return {
        "vendor": "none",
        "name": "",
        "vram_gb": 0,
        "gfx": "",
        "torch_ok": False,
        "device": "cpu",
    }


from waerhouse.winproc import hidden_kwargs


def _run(cmd: list[str], timeout: float = 3) -> str:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            **hidden_kwargs(),
        )
        return ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    except Exception:
        return ""


def _norm(name: str) -> str:
    return " ".join((name or "").lower().replace("-", " ").replace("_", " ").split())


def _contains_card(low: str, needle: str) -> bool:
    start = 0
    while True:
        index = low.find(needle, start)
        if index < 0:
            return False
        end = index + len(needle)
        if end >= len(low) or not low[end].isalnum():
            return True
        start = index + 1


def amd_lookup(name: str) -> tuple[str, float]:
    """(gfx, vram_gb) for a known Radeon name. ('', 0) otherwise."""
    low = _norm(name)
    for needle, vram, gfx in AMD_CARDS:
        if _contains_card(low, needle):
            return gfx, float(vram)
    return "", 0.0


def _vendor_from_name(name: str) -> str:
    low = _norm(name)
    if any(word in low for word in ("nvidia", "geforce", "quadro", "rtx", "gtx", "tesla")):
        return "nvidia"
    if any(word in low for word in ("amd", "radeon", "rx ")):
        return "amd"
    gfx, _vram = amd_lookup(name)
    if gfx:
        return "amd"
    return "none"


def _parse_mib(text: str) -> float:
    token = (text or "").strip().split()
    if not token:
        return 0.0
    try:
        value = float(token[0].replace(",", ""))
    except ValueError:
        return 0.0
    low = text.lower()
    if "gib" in low or "gb" in low:
        return value
    if "mib" in low or "mb" in low:
        return value / 1024.0
    if value > 64:
        return value / 1024.0
    return value


def _from_nvidia_smi(text: str) -> dict | None:
    for line in (text or "").splitlines():
        if "," not in line:
            continue
        left, right = line.split(",", 1)
        name = left.strip()
        if not name or name.lower().startswith("name"):
            continue
        vram = _parse_mib(right)
        if not name:
            continue
        return {"name": name, "vram_gb": round(vram, 2), "vendor": "nvidia"}
    return None


def _from_cim_csv(text: str) -> dict | None:
    rows = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.lower().startswith("name"):
            continue
        if "," not in line:
            continue
        name, ram = line.split(",", 1)
        name = name.strip().strip('"')
        ram = ram.strip().strip('"')
        if name:
            rows.append((name, ram))
    if not rows:
        return None
    # Prefer a known discrete card over a basic display adapter.
    chosen = rows[0]
    for name, ram in rows:
        if _vendor_from_name(name) in {"nvidia", "amd"}:
            chosen = (name, ram)
            break
    name, ram = chosen
    try:
        ram_bytes = float(ram)
    except ValueError:
        ram_bytes = 0.0
    vram_gb = ram_bytes / float(1024 ** 3) if ram_bytes else 0.0
    vendor = _vendor_from_name(name)
    gfx, table = amd_lookup(name)
    # Win32_VideoController.AdapterRAM is capped at 4 GB.
    if vendor == "amd" and table and vram_gb <= 4.5:
        vram_gb = table
    elif vendor == "amd" and table and vram_gb <= 0:
        vram_gb = table
    return {
        "name": name,
        "vram_gb": round(vram_gb, 2),
        "vendor": vendor,
        "gfx": gfx,
    }


def _on_windows() -> bool:
    return os.name == "nt"


def _probe_commands() -> dict:
    smi = _from_nvidia_smi(_run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]))
    if smi:
        gfx, table = amd_lookup(smi["name"])
        smi["gfx"] = gfx
        if table and smi["vendor"] == "amd" and smi["vram_gb"] <= 4.5:
            smi["vram_gb"] = table
        return smi
    if _on_windows():
        text = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Csv -NoTypeInformation",
            ]
        )
        found = _from_cim_csv(text)
        if found:
            return found
    return {}


def _torch_probe() -> dict | None:
    try:
        import torch
    except Exception:
        return None
    info = {"torch_ok": True, "device": "cpu", "name": "", "vram_gb": 0}
    try:
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["name"] = str(torch.cuda.get_device_name(0) or "")
            props = torch.cuda.get_device_properties(0)
            total = getattr(props, "total_memory", 0) or getattr(props, "total_mem", 0) or 0
            info["vram_gb"] = round(float(total) / float(1024 ** 3), 2)
    except Exception:
        info["device"] = "cpu"
    return info


def detect_gpu() -> dict:
    """vendor, name, vram_gb, gfx, torch_ok, device. Subprocess calls time out. Never raises."""
    try:
        found = _empty()
        probed = _probe_commands()
        if probed:
            found["name"] = probed.get("name") or ""
            found["vram_gb"] = probed.get("vram_gb") or 0
            found["vendor"] = probed.get("vendor") or _vendor_from_name(found["name"])
            found["gfx"] = probed.get("gfx") or ""
        torch_info = _torch_probe()
        if torch_info:
            found["torch_ok"] = True
            if torch_info.get("device") == "cuda":
                if torch_info.get("name"):
                    found["name"] = torch_info["name"]
                if torch_info.get("vram_gb"):
                    found["vram_gb"] = torch_info["vram_gb"]
                found["device"] = "cuda"
                vendor = _vendor_from_name(found["name"])
                if vendor != "none":
                    found["vendor"] = vendor
            else:
                found["device"] = "cpu"
        if found["vendor"] == "amd" or (found["vendor"] == "none" and found["name"]):
            gfx, table = amd_lookup(found["name"])
            if gfx:
                found["vendor"] = "amd"
                found["gfx"] = gfx
            if table and (not found["vram_gb"] or found["vram_gb"] <= 4.5):
                found["vram_gb"] = table
        if not found["torch_ok"] and found["vendor"] in {"nvidia", "amd"}:
            found["device"] = "cuda"
        if found["vendor"] not in {"nvidia", "amd"}:
            found["vendor"] = "none" if found["vendor"] not in {"nvidia", "amd"} else found["vendor"]
            if found["vendor"] == "none" and found["device"] != "cuda":
                found["device"] = "cpu"
        found["vram_gb"] = round(float(found["vram_gb"] or 0), 2)
        return found
    except Exception:
        return _empty()
