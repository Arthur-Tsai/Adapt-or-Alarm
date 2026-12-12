#!/usr/bin/env python
"""Exploratory (CPU): is the G0-Mixed observation "max_t1 - novelty = 0.755" explained by episode length?

Per chunk k (same quantities as g0.py):
  r_k   = 1 - mean_patch cos(pred_t1[k], feat[k+2])     foresight residual
  nov_k = 1 - mean_patch cos(feat[k],    feat[k+2])     how much the image changes (no model)
  d_k   = r_k - nov_k

Length confound in g0.py: the episode score is a max over k = 0..min(10, n-3), and successful
episodes end earlier, so they contribute fewer chunks (and their last chunks, while the task is
being completed). Checks:
  A. g0.py window (k <= 10, as many chunks as the episode has)          -> reproduces 0.755-type numbers
  B. fixed window, still running: only episodes with >= W residuals, score over k < W (W = W_g of
     g0_same_task.py), so every episode is scored on the same chunks
  C. per-k AUROC over episodes still running at k (no max at all)
  D. alternative explanation "the robot stops moving": AUROC of -novelty alone
Each score: max and mean over the window. Failure = positive class. 95% CI: 2000 bootstrap (seed 0).

Data: only scenarios given with --scenario; shift / onset are refused unless --allow_heldout,
because member B's move_stapler_pad Shift / Onset are kept unseen as held-out data.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g0 import auroc, boot_ci, cos  # noqa: E402
from g0_same_task import DEFAULT_WINDOWS  # noqa: E402


def load(path):
    d = np.load(path)
    m = json.loads(str(d["meta"]))
    feat = d["feat"]
    n = len(feat)
    if n < 3:
        return m, None
    r = 1 - cos(d["pred_t1"][:n - 2], feat[2:]).mean(-1)
    nov = 1 - cos(feat[:n - 2], feat[2:]).mean(-1)
    return m, {"r": r, "nov": nov, "d": r - nov}


def line(name, y, s):
    y, s = np.asarray(y), np.asarray(s)
    lo, hi = boot_ci(y, s)
    return f"  {name:28s} AUROC={auroc(y, s):.3f} [{lo:.3f},{hi:.3f}]  n={len(y)} fail={int(y.sum())}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default=os.path.join(os.environ.get("WAM_DATA", f"/scratch2/users/{os.environ.get('USER', '')}/wam/data"), "rollouts"))
    ap.add_argument("--scenario", nargs="+", default=["clean", "mixed"])
    ap.add_argument("--task", default="move_stapler_pad")
    ap.add_argument("--allow_heldout", action="store_true")
    a = ap.parse_args()
    out = []
    for scen in a.scenario:
        if scen in ("shift", "onset") and not a.allow_heldout:
            raise SystemExit(f"refusing {scen}: kept as held-out data (pass --allow_heldout only for the "
                             "pre-registered confirmatory test)")
        eps = []
        for p in sorted(glob.glob(os.path.join(a.rollouts, scen, a.task, "ep_*.npz"))):
            m, s = load(p)
            if s is not None:
                eps.append((not m["success"], m["end_step"], s))
        W = DEFAULT_WINDOWS[a.task]
        y_all = np.array([e[0] for e in eps])
        L = np.array([len(e[2]["r"]) for e in eps])
        out.append(f"\n== {a.task} / {scen}: {len(eps)} episodes, {int(y_all.sum())} failures; "
                   f"#residuals per episode: fail median {np.median(L[y_all]):.0f}, "
                   f"success median {np.median(L[~y_all]):.0f}; W = {W}")
        out.append(line("length only (#residuals)", y_all, L))

        out.append(" A. g0.py window (k <= 10, as available)")
        for key in ("r", "nov", "d"):
            for agg in ("max", "mean"):
                s = [getattr(np, agg)(e[2][key][:11]) for e in eps]
                out.append(line(f"{agg} {key}", y_all, s))

        keep = [e for e in eps if len(e[2]["r"]) >= W]
        y = np.array([e[0] for e in keep])
        out.append(f" B. fixed window k < {W}, still running ({len(keep)}/{len(eps)} episodes)")
        for key in ("r", "nov", "d"):
            for agg in ("max", "mean"):
                s = [getattr(np, agg)(e[2][key][:W]) for e in keep]
                out.append(line(f"{agg} {key}", y, s))
        out.append(line("D. -mean nov (robot stops?)", y, [-np.mean(e[2]["nov"][:W]) for e in keep]))
        # r vs nov within window: does r add information beyond nov?
        R = np.array([np.mean(e[2]["r"][:W]) for e in keep])
        N = np.array([np.mean(e[2]["nov"][:W]) for e in keep])
        out.append(f"   corr(mean r, mean nov) = {np.corrcoef(R, N)[0, 1]:.3f}; "
                   f"mean r fail/succ {R[y].mean():.4f}/{R[~y].mean():.4f}; "
                   f"mean nov fail/succ {N[y].mean():.4f}/{N[~y].mean():.4f}")

        out.append(" C. per-k AUROC (episodes still running at k; no max)")
        for k in range(11):
            ek = [e for e in eps if len(e[2]["r"]) > k]
            yk = np.array([e[0] for e in ek])
            if yk.all() or not yk.any():
                break
            vals = " ".join(f"{key}={auroc(yk, [e[2][key][k] for e in ek]):.2f}" for key in ("r", "nov", "d"))
            out.append(f"   k={k:2d} n={len(ek):3d} fail={int(yk.sum()):2d}  {vals}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
