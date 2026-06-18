#!/usr/bin/env python3
"""Stitch N rollout videos side by side into one labeled comparison strip.

Generalizes make_comparison_video.py to any number of panels (e.g. original demo
vs baseline PPO rollout vs IRPO+SimBa rollout). Panels are concatenated left->right
in the order given; frame count is truncated to the shortest input.
"""
from __future__ import annotations

import argparse

from path_utils import project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="N-panel side-by-side comparison video.")
    parser.add_argument("--videos", nargs="+", required=True, help="Input mp4 paths, left to right.")
    parser.add_argument("--labels", nargs="+", required=True, help="One label per input video.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--fps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.videos) != len(args.labels):
        raise SystemExit("--videos and --labels must have the same count.")
    try:
        import imageio.v2 as imageio
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
    except ModuleNotFoundError as exc:
        raise SystemExit("Requires imageio, numpy, and pillow.") from exc

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        except OSError:
            font = ImageFont.load_default()

    out_path = project_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    readers = [imageio.get_reader(str(project_path(v))) for v in args.videos]
    writer = imageio.get_writer(str(out_path), fps=args.fps)
    frames = 0
    # color baseline label red-ish, improved blue-ish, original black
    colors = [(0, 0, 0), (160, 30, 30), (20, 20, 160), (20, 120, 20)]
    try:
        for group in zip(*readers):
            img = Image.fromarray(np.concatenate(list(group), axis=1))
            draw = ImageDraw.Draw(img)
            panel_w = group[0].shape[1]
            for i, label in enumerate(args.labels):
                x = i * panel_w + 8
                color = colors[i % len(colors)]
                box = draw.textbbox((x + 8, 12), label, font=font)
                draw.rectangle([x, 8, box[2] + 8, box[3] + 6], fill=(255, 255, 255))
                draw.text((x + 8, 12), label, fill=color, font=font)
            writer.append_data(np.asarray(img))
            frames += 1
    finally:
        writer.close()
        for r in readers:
            r.close()
    print(f"Saved {frames} frames -> {out_path}")


if __name__ == "__main__":
    main()
