#!/usr/bin/env python
"""Sanity checks of the replay predictor against what the recording stored.

Checks 1-2 compare features only (no success label, no AUROC), so they may be run on any scenario
(--scenario mixed: before computing G2-Mixed, PR #26 review).

  1. DINOv3 layer -4 patch features recomputed from the stored image == stored `feat`
  2. prediction with the recorded plan (chunk_raw, t = 1) == stored `pred_t1`
  3. how much the residual changes when the executed actions replace the plan
  4. one Naive-TTT step changes the adapter and lowers the residual of that chunk;
     restoring the original weights restores the residual exactly
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rules import Update  # noqa: E402


def cos(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="move_stapler_pad")
    ap.add_argument("--rollouts", default=os.path.join(os.environ.get("WAM_DATA", f"/scratch2/users/{os.environ.get('USER', '')}/wam/data"), "rollouts"))
    ap.add_argument("--n_episodes", type=int, default=3)
    ap.add_argument("--scenario", default="clean")
    a = ap.parse_args()
    src = os.path.join(a.rollouts, a.scenario, a.task)
    paths = {os.path.basename(p)[3:-4]: p for p in sorted(glob.glob(os.path.join(src, "ep_*.npz")))}
    keys = sorted(paths)[:a.n_episodes]

    from model import LilaPredictor
    pred = LilaPredictor({k: paths[k] for k in keys}, a.task, trainable="query", lr=1e-4)
    print(f"trainable params: {pred.n_trainable}")
    for key in keys:
        ep = pred.load(key)
        n = ep["n"]
        f4 = np.stack([f[-1][0, pred.skip:].float().cpu().numpy() for f in ep["feats"]])
        c_feat = cos(f4, ep["feat_stored"])
        with torch.no_grad():
            c_pred, r_plan, r_exec, r_stored = [], [], [], []
            for k in range(n - 2):
                p = pred.predict(ep, k, "plan")[None].float().cpu().numpy()[0]
                c_pred.append(cos(p, ep["pred_t1_stored"][k]).mean())
                r_plan.append(pred.residual(key, k, source="plan").mean())
                r_exec.append(pred.residual(key, k).mean())
                r_stored.append(1 - cos(ep["pred_t1_stored"][k], ep["feat_stored"][k + 2]).mean())
        r_plan, r_exec, r_stored = map(np.array, (r_plan, r_exec, r_stored))
        print(f"\n[{a.scenario}/{a.task} {key}] n_chunks={n}")
        print(f"  1. feat recomputed vs stored: cos min {c_feat.min():.5f} mean {c_feat.mean():.5f}")
        print(f"  2. pred(plan) vs stored pred_t1: cos min {min(c_pred):.5f} mean {np.mean(c_pred):.5f}; "
              f"|r_plan - r_stored| max {np.abs(r_plan - r_stored).max():.2e}")
        print(f"  3. r_exec - r_plan: mean {np.mean(r_exec - r_plan):+.2e} max|.| "
              f"{np.abs(r_exec - r_plan).max():.2e}; corr(r_exec, r_plan) {np.corrcoef(r_exec, r_plan)[0, 1]:.4f}")

    key = keys[0]
    r0 = pred.residual(key, 0).mean()
    losses = pred.train([Update(key, 0)], n_steps=5)
    r1 = pred.residual(key, 0).mean()
    rf = pred.residual(key, 0, frozen=True).mean()
    print(f"\n  4. 5 Adam steps on chunk 0 of {key}: r {r0:.5f} -> {r1:.5f}, losses {np.round(losses, 5)}, "
          f"drift {pred.drift():.3e}; frozen residual {rf:.5f} (should equal {r0:.5f})")


if __name__ == "__main__":
    main()
