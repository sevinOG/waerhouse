"""Draw the PWA icons. Stdlib only. Run once and commit the PNGs."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

VIOLET = (124, 109, 242)
LIGHT = (244, 244, 248)
ROOT = Path(__file__).resolve().parents[1] / "icons"


def chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path: Path, width: int, height: int, pixels: bytes) -> None:
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * stride : (y + 1) * stride])
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def dist_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    length = vx * vx + vy * vy
    if length == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / length))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def sd_round(px: float, py: float, half: float, radius: float) -> float:
    qx = abs(px) - half + radius
    qy = abs(py) - half + radius
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - radius


def coverage(sdf: float) -> float:
    return max(0.0, min(1.0, 0.5 - sdf))


def paint(size: int, maskable: bool) -> bytes:
    segments = (
        (0.26, 0.32, 0.38, 0.68),
        (0.38, 0.68, 0.50, 0.44),
        (0.50, 0.44, 0.62, 0.68),
        (0.62, 0.68, 0.74, 0.32),
        (0.30, 0.76, 0.70, 0.76),
    )
    stroke = 0.055 * size
    sill = 0.045 * size
    radius = 0 if maskable else size * 0.18
    half = size / 2
    out = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            cx = x + 0.5 - half
            cy = y + 0.5 - half
            plate = 1.0 if maskable else coverage(sd_round(cx, cy, half, radius))
            px = (x + 0.5) / size
            py = (y + 0.5) / size
            mark = 0.0
            for index, seg in enumerate(segments):
                width = sill if index == 4 else stroke
                d = dist_seg(px, py, *seg) * size
                mark = max(mark, coverage(d - width / 2))
            mark *= plate
            back = plate * (1 - mark)
            alpha = mark + back
            i = (y * size + x) * 4
            if alpha <= 0:
                continue
            for channel, (light, violet) in enumerate(zip(LIGHT, VIOLET)):
                out[i + channel] = int(round((light * mark + violet * back) / alpha))
            out[i + 3] = int(round(alpha * 255))
    return bytes(out)


def main() -> None:
    write_png(ROOT / "icon-192.png", 192, 192, paint(192, False))
    write_png(ROOT / "icon-512.png", 512, 512, paint(512, False))
    write_png(ROOT / "icon-maskable-512.png", 512, 512, paint(512, True))
    write_png(ROOT / "apple-touch-icon.png", 180, 180, paint(180, False))
    print("wrote icons to", ROOT)


if __name__ == "__main__":
    main()
