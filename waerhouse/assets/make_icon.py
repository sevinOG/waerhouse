"""Draw the Waerhouse mark: a geometric W on the dark background."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

BG = (7, 9, 13, 255)
ACCENT = (139, 92, 246, 255)


def draw_icon(size: int = 256) -> Image.Image:
    image = Image.new("RGBA", (size, size), BG)
    draw = ImageDraw.Draw(image)
    margin = int(size * 0.18)
    top = int(size * 0.22)
    bottom = int(size * 0.78)
    mid_y = int(size * 0.58)
    left = margin
    right = size - margin
    mid = size // 2
    left_inner = int(size * 0.36)
    right_inner = int(size * 0.64)
    width = max(8, int(size * 0.075))
    points = [
        (left, top),
        (left_inner, bottom),
        (mid, mid_y),
        (right_inner, bottom),
        (right, top),
    ]
    draw.line(points, fill=ACCENT, width=width, joint="curve")
    return image


def main() -> None:
    path = Path(__file__).with_name("icon.png")
    draw_icon().save(path, "PNG")


if __name__ == "__main__":
    main()
