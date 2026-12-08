#!/usr/bin/env python3
"""Make the 1280x640 banner (README hero image + GitHub social preview image).

    python tools_docs/make_banner.py                       # default: frames of the sim GIFs
    python tools_docs/make_banner.py --tiles bounce_real.jpg balance_real.jpg return_real.jpg \
        --labels "Real robot · bounce" "Real robot · balance" "Rally (WIP)"

Writes docs/images/banner.png. Needs Pillow and the Noto Sans CJK font (fonts-noto-cjk), falls back to DejaVu Sans.
Swap in real-robot frames (e.g. posters made by tools_docs/make_readme_media.py) once you have videos.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "images"
W, H = 1280, 640
BG0, BG1 = (14, 17, 22), (28, 33, 41)
ORANGE = (255, 122, 26)
WHITE, GRAY, DIM = (245, 246, 248), (170, 176, 186), (110, 117, 128)
GREEN, YELLOW = (86, 200, 120), (240, 190, 60)

DEFAULT_TILES = [  # (image, GIF frame, crop box in pixels or None, label)
    (IMG / "demo_bounce_isaac.gif", 40, None, "Train · Isaac Lab 3.0"),
    (IMG / "demo_bounce_mujoco.gif", 30, (296, 30, 560, 205), "Sim2Sim · MuJoCo"),
    (IMG / "demo_return_mujoco.gif", 60, (0, 0, 360, 240), "Rally · MuJoCo (WIP)"),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["NotoSansCJK-Bold.ttc", "NotoSansCJK-Black.ttc"] if bold else ["NotoSansCJK-Regular.ttc"]
    for n in names:
        p = Path("/usr/share/fonts/opentype/noto") / n
        if p.exists():
            return ImageFont.truetype(str(p), size, index=2)  # index 2 = Simplified Chinese
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def load_frame(path: Path, frame: int = 0) -> Image.Image:
    im = Image.open(path)
    if getattr(im, "n_frames", 1) > 1:
        im.seek(min(frame, im.n_frames - 1))
    return im.convert("RGB")


def cover(im: Image.Image, w: int, h: int) -> Image.Image:
    """Scale to fill w x h, crop the middle."""
    s = max(w / im.width, h / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def rounded(im: Image.Image, r: int) -> Image.Image:
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width - 1, im.height - 1), r, fill=255)
    out = Image.new("RGBA", im.size)
    out.paste(im, (0, 0), mask)
    return out


def tile(canvas: Image.Image, im: Image.Image, box: tuple[int, int, int, int], label: str):
    x0, y0, x1, y1 = box
    t = cover(im, x1 - x0, y1 - y0).convert("RGBA")
    d = ImageDraw.Draw(t, "RGBA")
    f = font(20, bold=True)
    tw = d.textlength(label, font=f)
    d.rounded_rectangle((10, t.height - 42, 10 + tw + 24, t.height - 10), 8, fill=(0, 0, 0, 170))
    d.text((22, t.height - 39), label, font=f, fill=WHITE)
    canvas.alpha_composite(rounded(t, 14), (x0, y0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs=3, type=Path, default=None, help="3 images: big top, bottom-left, bottom-right")
    ap.add_argument("--labels", nargs=3, default=None)
    a = ap.parse_args()

    tiles = [(p, 0, None, lab) for p, lab in zip(a.tiles, a.labels or [""] * 3)] if a.tiles else DEFAULT_TILES

    c = Image.new("RGBA", (W, H))
    g = ImageDraw.Draw(c)
    for y in range(H):  # vertical gradient
        k = y / (H - 1)
        g.line([(0, y), (W, y)], fill=tuple(round(BG0[i] + (BG1[i] - BG0[i]) * k) for i in range(3)))

    # ---- left: text ----
    x = 64
    g.text((x, 70), "Seeed reBot Arm B601-RS  ·  Sim2Real", font=font(22), fill=GRAY)
    g.ellipse((x, 124, x + 38, 162), fill=ORANGE)  # the ball
    g.text((x + 54, 106), "reBot Ping-Pong", font=font(58, bold=True), fill=WHITE)
    g.text((x, 186), "Balance · Bounce · Rally", font=font(34, bold=True), fill=ORANGE)
    g.text((x, 236), "ball balancing · bouncing · lob rally", font=font(28), fill=GRAY)

    lines = ["6-DoF desktop arm + 3D-printed paddle", "RealSense D435i IR stereo @ 90 fps + EKF",
             "Isaac Lab PPO  →  MuJoCo  →  real robot"]
    for i, s in enumerate(lines):
        g.text((x, 300 + 38 * i), s, font=font(22), fill=(205, 210, 218))

    yy = 440
    for label, col in [("Balance", GREEN), ("Bounce", GREEN), ("Rally · WIP", YELLOW)]:
        f = font(20, bold=True)
        w = g.textlength(label, font=f) + 46
        g.rounded_rectangle((x, yy, x + w, yy + 38), 19, outline=col, width=2)
        g.ellipse((x + 14, yy + 13, x + 26, yy + 25), fill=col)
        g.text((x + 34, yy + 6), label, font=f, fill=WHITE)
        x += w + 12
    x = 64
    for label in ["Isaac Lab 3.0", "MuJoCo", "rsl-rl PPO", "RealSense"]:
        f = font(17)
        w = g.textlength(label, font=f) + 24
        g.rounded_rectangle((x, 500, x + w, 530), 8, fill=(40, 46, 56))
        g.text((x + 12, 503), label, font=f, fill=GRAY)
        x += w + 10
    g.text((64, 572), "open-source · code + trained policies + print files + docs", font=font(18), fill=DIM)

    # ---- right: 1 big + 2 small tiles ----
    X0, X1, Y0 = 660, 1240, 48
    big_h = round((X1 - X0) * 9 / 16)
    small_w = (X1 - X0 - 16) // 2
    boxes = [(X0, Y0, X1, Y0 + big_h),
             (X0, Y0 + big_h + 16, X0 + small_w, H - 48),
             (X0 + small_w + 16, Y0 + big_h + 16, X1, H - 48)]
    for (p, fr, crop, lab), box in zip(tiles, boxes):
        im = load_frame(p, fr)
        tile(c, im.crop(crop) if crop else im, box, lab)

    out = c.convert("RGB")
    IMG.mkdir(parents=True, exist_ok=True)
    out.save(IMG / "banner.png", optimize=True)
    print("wrote", IMG / "banner.png")


if __name__ == "__main__":
    main()
