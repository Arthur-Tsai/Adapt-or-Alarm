#!/usr/bin/env python
"""Descriptive summary of a collect_lewm.py output directory. CPU only.

  python summarize_lewm.py <out_root>/<env>

Prints the success rate (Wilson 95% interval), episode lengths, the per-step residuals and
two candidate episode scores (max and mean of r_mse over the episode) split by outcome.
Exploratory description only: no detection metric is computed here on purpose.
"""
import glob
import json
import math
import sys

import numpy as np


def wilson(k, n, z=1.96):
    p, den = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def q(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "n=0"
    a, b, c = np.quantile(x, [0.1, 0.5, 0.9])
    return f"n={len(x)} p10={a:.4g} median={b:.4g} p90={c:.4g} max={x.max():.4g}"


def main():
    eps = []
    for f in sorted(glob.glob(f"{sys.argv[1]}/ep_*.npz")):
        d = np.load(f)
        eps.append((json.loads(str(d["meta"])), {k: d[k] for k in d.files if k not in ("frames", "goal_frame", "meta")}))
    n, k = len(eps), sum(m["success"] for m, _ in eps)
    lo, hi = wilson(k, n)
    print(f"episodes {n}  success {k}  rate {k / n:.3f}  wilson95 [{lo:.3f}, {hi:.3f}]")
    for name, sel in (("success", True), ("failure", False)):
        g = [(m, d) for m, d in eps if m["success"] == sel]
        if not g:
            print(f"\n[{name}] none")
            continue
        print(f"\n[{name}] n={len(g)}")
        print("  env steps        ", q([m["steps"] for m, _ in g]))
        for key in ("r_mse", "r_cos", "novelty_mse"):
            print(f"  {key:<12} per step", q(np.concatenate([d[key] for _, d in g])))
        scored = [d["r_mse"] for _, d in g if len(d["r_mse"])]
        print("  episode max r_mse ", q([r.max() for r in scored]))
        print("  episode mean r_mse", q([r.mean() for r in scored]))
        ol = np.concatenate([d["r_ol_mse"] for _, d in g])
        if len(ol):
            print("  open-loop r_mse by horizon (median):", np.round(np.nanmedian(ol, axis=0), 4).tolist())
        print("  final goal_cost   ", q([d["goal_cost"][-1] for _, d in g]))
    r = np.concatenate([d["r_mse"] for _, d in eps])
    c = np.concatenate([d["r_cos"] for _, d in eps])
    if len(r) > 2:
        print(f"\nall steps: corr(r_mse, r_cos) = {np.corrcoef(r, c)[0, 1]:.3f}  (n={len(r)})")


if __name__ == "__main__":
    main()
