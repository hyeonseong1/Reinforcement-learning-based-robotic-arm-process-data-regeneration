#!/usr/bin/env python3
"""Stitch two rollout videos side by side (original demo vs policy rollout)."""
from __future__ import annotations

import argparse

from path_utils import project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Side-by-side comparison video of two rollouts.")
    parser.add_argument("--left", default="outputs/videos/original_demo.mp4")
    parser.add_argument("--right", default="outputs/videos/irpo_rl_rollout.mp4")
    parser.add_argument("--left-label", default="Original demonstration")
    parser.add_argument("--right-label", default="IRPO+SimBa rollout (RL)")
    parser.add_argument("--out", default="outputs/videos/irpo_vs_original.mp4")
    parser.add_argument("--fps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import imageio.v2 as imageio
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
    except ModuleNotFoundError as exc:
        raise SystemExit("Requires imageio, numpy, and pillow: pip install imageio imageio-ffmpeg pillow") from exc

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 26)
    except OSError:
        font = ImageFont.load_default()

    out_path = project_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left = imageio.get_reader(str(project_path(args.left)))
    right = imageio.get_reader(str(project_path(args.right)))
    writer = imageio.get_writer(str(out_path), fps=args.fps)
    frames = 0
    try:
        for a, b in zip(left, right):
            img = Image.fromarray(np.concatenate([a, b], axis=1))
            draw = ImageDraw.Draw(img)
            half = a.shape[1]
            for x, label, color in ((8, args.left_label, (0, 0, 0)), (half + 8, args.right_label, (20, 20, 160))):
                box = draw.textbbox((x + 8, 12), label, font=font)
                draw.rectangle([x, 8, box[2] + 8, box[3] + 6], fill=(255, 255, 255))
                draw.text((x + 8, 12), label, fill=color, font=font)
            writer.append_data(np.asarray(img))
            frames += 1
    finally:
        writer.close()
        left.close()
        right.close()
    print(f"Saved {frames} frames -> {out_path}")


if __name__ == "__main__":
    main()
