#!/usr/bin/env python3
"""Astral Age Sprint entry program (Python standard library only).

Copies keyframes.jpg — the 8-still sheet of video.mp4, made with the exact
commands in the competition rules — to $MAKEFUN_OUTPUT_DIR/entry.png
(default /output/entry.png) and prints that path.

The video itself is made by generate_video.py (numpy + PIL + ffmpeg,
fully procedural, no borrowed assets); this file only hands in its sheet.
"""
import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(src):
        raise SystemExit(
            f"error: keyframes.jpg not found next to this program ({src}); "
            "it must sit at the repository root beside main.py"
        )
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    print(out)


if __name__ == "__main__":
    main()
