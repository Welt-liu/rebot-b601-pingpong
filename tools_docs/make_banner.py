#!/usr/bin/env python3
"""Make the 1280x640 banner (README hero image + GitHub social preview image).

    python tools_docs/make_banner.py                       # default tiles, see below
    python tools_docs/make_banner.py --tiles bounce_real.jpg rs_real.jpg dm_real.jpg \
        --labels "Real robot · bounce" "B601-RS · real robot" "B601-DM · real robot"

Left: title and one card per arm version (B601-RS, B601-DM). Right: one big tile (a frame of the Isaac Lab
training GIF) and two small ones, the B601-RS and the B601-DM at the bounce pose. The small ones are rendered
with tools/mujoco_bounce_scene.py --render, once per REBOT_ARM, so this needs mujoco with an offscreen GL
(MUJOCO_GL=egl by default). Writes docs/images/banner.png. Needs Pillow and the Noto Sans CJK font
(fonts-noto-cjk), falls back to DejaVu Sans. Swap in real-robot frames with --tiles once you have videos.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "images"
W, H = 1280, 640
BG0, BG1 = (14, 17, 22), (28, 33, 41)
CARD = (34, 40, 50)
ORANGE = (255, 122, 26)
WHITE, GRAY, DIM, LIGHT = (245, 246, 248), (170, 176, 186), (110, 117, 128), (205, 210, 218)
GREEN, YELLOW = (86, 200, 120), (240, 190, 60)
X_TEXT, X_TEXT_END = 64, 620

SCENE_CROP = (270, 10, 890, 454)  # arm, paddle and ball in the 960x720 mujoco_bounce_scene.py render
ISAAC_TILE = (IMG / "demo_bounce_isaac.gif", 40, None, "Train · Isaac Lab 3.0")  # (image, GIF frame, crop, label)

VERSIONS = [  # (title, subtitle, chips as (label, colour), note)
    ("B601-RS", "RobStride motors · SocketCAN",
     [("Balance", GREEN), ("Bounce", GREEN), ("Rally · WIP", YELLOW)], None),
    ("B601-DM", "Damiao motors · Scratch 120 policy",
     [("Continuous bounce", GREEN)], "real arm: 106 s · 295 hits"),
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


def tile(canvas: Image.Image, im: Image.Image, box: tuple[int, int, int, int], label: str, top: bool = False):
    """Paste a rounded image tile with its label in the bottom-left corner (or top-left with top=True)."""
    x0, y0, x1, y1 = box
    t = cover(im, x1 - x0, y1 - y0).convert("RGBA")
    d = ImageDraw.Draw(t, "RGBA")
    f = font(20, bold=True)
    tw = d.textlength(label, font=f)
    ly = 10 if top else t.height - 42
    d.rounded_rectangle((10, ly, 10 + tw + 24, ly + 32), 8, fill=(0, 0, 0, 170))
    d.text((22, ly + 3), label, font=f, fill=WHITE)
    canvas.alpha_composite(rounded(t, 14), (x0, y0))


def render_arm(arm: str, out: Path) -> Path:
    """Render the bounce scene of one arm (arm, paddle, ball) with tools/mujoco_bounce_scene.py."""
    env = {**os.environ, "REBOT_ARM": arm, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
    cmd = [sys.executable, "-B", str(ROOT / "tools" / "mujoco_bounce_scene.py"), "--render", str(out)]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if not out.exists():  # the GL context can fail on exit after the image is saved, so check the file
        raise SystemExit(f"rendering the {arm} scene failed:\n{result.stdout}{result.stderr}")
    return out


def default_tiles(workdir: Path) -> list[tuple]:
    return [ISAAC_TILE] + [(render_arm(arm, workdir / f"scene_{arm}.png"), 0, SCENE_CROP, f"{arm.upper()} · MuJoCo")
                           for arm in ("rs", "dm")]


def chip(g: ImageDraw.ImageDraw, x: int, y: int, label: str, col: tuple) -> int:
    """Outlined pill with a dot; returns its width."""
    f = font(19, bold=True)
    w = round(g.textlength(label, font=f)) + 44
    g.rounded_rectangle((x, y, x + w, y + 34), 17, outline=col, width=2)
    g.ellipse((x + 14, y + 11, x + 26, y + 23), fill=col)
    g.text((x + 33, y + 4), label, font=f, fill=WHITE)
    return w


def version_card(g: ImageDraw.ImageDraw, y: int, version: tuple) -> None:
    title, subtitle, chips, note = version
    g.rounded_rectangle((X_TEXT, y, X_TEXT_END, y + 108), 14, fill=CARD)
    g.rectangle((X_TEXT, y + 18, X_TEXT + 4, y + 90), fill=ORANGE)
    f_title = font(26, bold=True)
    g.text((X_TEXT + 22, y + 10), title, font=f_title, fill=WHITE)
    g.text((X_TEXT + 34 + g.textlength(title, font=f_title), y + 17), subtitle, font=font(18), fill=GRAY)
    x = X_TEXT + 22
    for label, col in chips:
        x += chip(g, x, y + 60, label, col) + 10
    if note:
        g.text((x + 4, y + 64), note, font=font(18, bold=True), fill=ORANGE)


def draw_text(g: ImageDraw.ImageDraw) -> None:
    x = X_TEXT
    g.text((x, 46), "Seeed reBot Arm B601  ·  Sim2Real", font=font(22), fill=GRAY)
    g.ellipse((x, 98, x + 38, 136), fill=ORANGE)  # the ball
    g.text((x + 54, 78), "reBot Arm B601", font=font(50, bold=True), fill=WHITE)
    g.text((x + 54, 136), "Ping-Pong", font=font(50, bold=True), fill=ORANGE)
    for i, version in enumerate(VERSIONS):
        version_card(g, 228 + 124 * i, version)
    for label in ["Isaac Lab 3.0", "PPO", "MuJoCo", "RealSense D435i", "EKF"]:
        f = font(17)
        w = g.textlength(label, font=f) + 24
        g.rounded_rectangle((x, 498, x + w, 528), 8, fill=(40, 46, 56))
        g.text((x + 12, 501), label, font=f, fill=GRAY)
        x += w + 10
    g.text((X_TEXT, 572), "open-source · code + trained policies + print files + docs", font=font(18), fill=DIM)


def draw_tiles(c: Image.Image, tiles: list[tuple]) -> None:
    """1 big tile on top, 2 small ones below."""
    X0, X1, Y0 = 660, 1240, 48
    big_h = round((X1 - X0) * 9 / 16)
    small_w = (X1 - X0 - 16) // 2
    boxes = [(X0, Y0, X1, Y0 + big_h),
             (X0, Y0 + big_h + 16, X0 + small_w, H - 48),
             (X0 + small_w + 16, Y0 + big_h + 16, X1, H - 48)]
    for i, ((p, fr, crop, lab), box) in enumerate(zip(tiles, boxes)):
        im = load_frame(p, fr)
        tile(c, im.crop(crop) if crop else im, box, lab, top=i > 0)  # small tiles: label above the arm base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs=3, type=Path, default=None, help="3 images: big top, bottom-left, bottom-right")
    ap.add_argument("--labels", nargs=3, default=None)
    a = ap.parse_args()

    c = Image.new("RGBA", (W, H))
    g = ImageDraw.Draw(c)
    for y in range(H):  # vertical gradient
        k = y / (H - 1)
        g.line([(0, y), (W, y)], fill=tuple(round(BG0[i] + (BG1[i] - BG0[i]) * k) for i in range(3)))
    draw_text(g)
    with tempfile.TemporaryDirectory() as tmp:
        tiles = ([(p, 0, None, lab) for p, lab in zip(a.tiles, a.labels or [""] * 3)] if a.tiles
                 else default_tiles(Path(tmp)))
        draw_tiles(c, tiles)

    IMG.mkdir(parents=True, exist_ok=True)
    c.convert("RGB").save(IMG / "banner.png", optimize=True)
    print("wrote", IMG / "banner.png")


if __name__ == "__main__":
    main()
