#!/usr/bin/env python
"""Contact sheet of the image perturbation: one row per input frame, columns = clean and each
severity level in perturb_config.yaml. For the team to look at before agreeing on a level.

  python collect/preview_perturb.py --frames <dir of head-camera PNGs> --out preview.png
  python collect/preview_perturb.py --npz <ep_*.npz> --out preview.png   # frames from a recorded episode

CPU only.
"""
import argparse
import glob
import os

import numpy as np
import yaml
from PIL import Image, ImageDraw

import perturb as P

HERE = os.path.dirname(os.path.abspath(__file__))


def load_frames(a):
    if a.npz:
        imgs = np.load(a.npz)["img"]
        idx = np.linspace(0, len(imgs) - 1, min(a.max_frames, len(imgs))).round().astype(int)
        return [imgs[i] for i in idx]
    paths = sorted(glob.glob(os.path.join(a.frames, "*.png")))[:a.max_frames]
    if not paths:
        raise SystemExit(f"no PNG frames in {a.frames}")
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames")
    src.add_argument("--npz")
    ap.add_argument("--pert_config", default=os.path.join(HERE, "perturb_config.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_frames", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100000)
    a = ap.parse_args()

    frames = load_frames(a)
    with open(a.pert_config, encoding="utf-8") as f:
        levels = {int(k): P.ImageParams(**v) for k, v in yaml.safe_load(f)["image_levels"].items()}
    cols = [("clean", None)] + [(f"L{k}", levels[k]) for k in sorted(levels)]

    h, w = frames[0].shape[:2]
    pad, head = 4, 30
    sheet = Image.new("RGB", (len(cols) * (w + pad) + pad, head + len(frames) * (h + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for c, (name, p) in enumerate(cols):
        x = pad + c * (w + pad)
        label = name if p is None else (f"{name}  t={p.color_temp:g} b={p.brightness:g} "
                                        f"blur={p.blur_sigma:g} n={p.noise_std:g}")
        draw.text((x + 2, 9), label, fill="black")
        for r, frame in enumerate(frames):
            rng = np.random.default_rng([a.seed, r])
            out = frame if p is None else P.apply_image(np.ascontiguousarray(frame), p, rng)
            sheet.paste(Image.fromarray(out), (x, head + r * (h + pad)))
    sheet.save(a.out)
    print(f"wrote {a.out}  ({len(frames)} frames x {len(cols)} columns)")


if __name__ == "__main__":
    main()
