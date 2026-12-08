#!/usr/bin/env python3
"""Turn a raw video (phone, camera, screen capture) into media for the README.

    python tools_docs/make_readme_media.py raw/IMG_1234.MOV --name bounce_real --start 3 --end 18
    python tools_docs/make_readme_media.py raw/calib.mp4 --name calib_arm --speed 6          # 6x time-lapse
    python tools_docs/make_readme_media.py raw/screen.mkv --name bounce_isaac --crop 1600:900:160:90

Writes
    docs/images/<name>.gif     small looping GIF, committed and shown in the README / docs
    media_upload/<name>.mp4    H.264, no audio, <= 10 MB: drag it into the README in GitHub's web editor and
                               GitHub turns it into an inline video player (media_upload/ is not committed)
    media_upload/<name>.jpg    a still frame (e.g. for tools_docs/make_banner.py --tiles)

Needs ffmpeg (system ffmpeg or `pip install imageio-ffmpeg`).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found: install it (apt install ffmpeg) or `pip install imageio-ffmpeg`")


def run(cmd: list[str]):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{' '.join(cmd)}\n{r.stderr[-2000:]}")


def duration(ff: str, path: Path) -> float:
    r = subprocess.run([ff, "-i", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            h, m, s = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--name", required=True, help="output name, e.g. bounce_real")
    ap.add_argument("--start", type=float, default=None, help="s, cut start")
    ap.add_argument("--end", type=float, default=None, help="s, cut end (in the original video's time)")
    ap.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast, 0.5 = slow motion")
    ap.add_argument("--crop", default=None, help="ffmpeg crop w:h:x:y in input pixels, applied before scaling")
    ap.add_argument("--width", type=int, default=1280, help="output width (px); 1920 for the hero video")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=26, help="quality: lower = better and bigger (20-30)")
    ap.add_argument("--poster-at", type=float, default=None, help="s in the output video (default: 1/3 in)")
    ap.add_argument("--no-gif", action="store_true", help="only write the MP4")
    ap.add_argument("--gif-width", type=int, default=480)
    ap.add_argument("--gif-seconds", type=float, default=8.0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "media_upload")
    a = ap.parse_args()

    ff = ffmpeg_exe()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    mp4, jpg = a.out_dir / f"{a.name}.mp4", a.out_dir / f"{a.name}.jpg"

    vf = []
    if a.crop:
        vf.append(f"crop={a.crop}")
    vf.append(f"scale='min({a.width},iw)':-2:flags=lanczos")
    if a.speed != 1.0:
        vf.append(f"setpts=PTS/{a.speed}")
    vf.append(f"fps={a.fps}")

    cmd = [ff, "-y", "-hide_banner"]
    if a.start is not None:
        cmd += ["-ss", str(a.start)]
    if a.end is not None:
        cmd += ["-to", str(a.end)]
    # -map_metadata -1: drop the source metadata (phone videos carry GPS location and device info)
    cmd += ["-i", str(a.input), "-map_metadata", "-1", "-map_chapters", "-1", "-vf", ",".join(vf), "-an",
            "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-movflags", "+faststart", str(mp4)]
    run(cmd)

    dur = duration(ff, mp4)
    t_poster = a.poster_at if a.poster_at is not None else dur / 3
    run([ff, "-y", "-hide_banner", "-ss", f"{t_poster:.2f}", "-i", str(mp4), "-frames:v", "1", "-q:v", "3", str(jpg)])

    print(f"{mp4.relative_to(ROOT) if mp4.is_relative_to(ROOT) else mp4}: {dur:.1f} s, {mp4.stat().st_size / 1e6:.1f} MB")
    print(f"{jpg.name}: poster at {t_poster:.1f} s")
    if mp4.stat().st_size > 10e6:
        print("  ! over 10 MB (GitHub's limit for videos dragged into a README on free accounts): cut it shorter,\n"
              "    raise --crf (e.g. 28) or lower --width; put long videos on bilibili / YouTube and link them")

    if not a.no_gif:
        gif = ROOT / "docs" / "images" / f"{a.name}.gif"
        g = (f"fps=12,scale={a.gif_width}:-1:flags=lanczos,split[x][y];"
             f"[x]palettegen=max_colors=128:stats_mode=diff[p];[y][p]paletteuse=dither=bayer:bayer_scale=4")
        run([ff, "-y", "-hide_banner", "-t", str(a.gif_seconds), "-i", str(mp4), "-filter_complex", g, str(gif)])
        print(f"{gif.relative_to(ROOT)}: {gif.stat().st_size / 1e6:.1f} MB")
        if gif.stat().st_size > 8e6:
            print("  ! GIF over 8 MB: lower --gif-seconds or --gif-width")

    print("\nREADME: use the GIF as ![...](docs/images/NAME.gif), or drag the MP4 into GitHub's README editor".replace("NAME", a.name))


if __name__ == "__main__":
    main()
