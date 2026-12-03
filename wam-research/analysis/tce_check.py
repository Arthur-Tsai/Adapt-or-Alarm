"""EXPLORATORY: does an action-space monitor (ActProbe-style TCE / ACM) detect failures on the same Clean data?

TCE_k = mean over the 16 overlapping steps and 14 action dims of (chunk_raw[k-1][16+i] - chunk_raw[k][i])^2
ACM_k = || chunk_raw[k] ||_2  (flattened)
Also a z-scored variant: each action dim divided by its std over all recorded chunks.
Episode score = max over k in the window; windows: k = 1..10 (like G0) and k = 1..4 restricted to
episodes that have all of them (rules out episode-length effects). CPU only.
"""
import glob
import json
import os

import numpy as np

root = os.path.expanduser("~/wam/data/rollouts/clean")


def auroc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


def ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or (~y[i]).all():
            continue
        v.append(auroc(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


eps = []
for task in sorted(os.listdir(root)):
    succ = {json.loads(l)["seed"]: json.loads(l)["success"] for l in open(f"{root}/{task}/episodes.jsonl")}
    for f in sorted(glob.glob(f"{root}/{task}/ep_*.npz")):
        seed = int(os.path.basename(f)[3:-4])
        if seed in succ:
            eps.append((task, not succ[seed], np.load(f)["chunk_raw"].astype(np.float64)))

allc = np.concatenate([c.reshape(-1, c.shape[-1]) for _, _, c in eps])
std = allc.std(0) + 1e-6


def series(c, z):
    x = c / std if z else c
    tce = [((x[k - 1][16:32] - x[k][0:16]) ** 2).mean() for k in range(1, len(x))]
    acm = [np.linalg.norm(x[k]) for k in range(1, len(x))]
    return np.array(tce), np.array(acm)


y = np.array([e[1] for e in eps])
print(f"EXPLORATORY — {len(eps)} episodes, {y.sum()} failures\n")
for win, need in [(10, False), (4, True)]:
    print(f"-- window k=1..{win}" + (" (only episodes with all of them)" if need else " (same as G0)"))
    for z in (False, True):
        for which in ("TCE", "ACM"):
            ys, ss, tasks = [], [], []
            for t, fail, c in eps:
                tce, acm = series(c, z)
                s = tce if which == "TCE" else acm
                if need and len(s) < win:
                    continue
                ys.append(fail)
                ss.append(s[:win].max())
                tasks.append(t)
            ys, ss, tasks = np.array(ys), np.array(ss), np.array(tasks)
            lo, hi = ci(ys, ss)
            per = "  ".join(f"{t[:14]} {auroc(ys[tasks == t], ss[tasks == t]):.2f}" for t in sorted(set(tasks)))
            name = f"{which}{' (z)' if z else ''}"
            print(f"  {name:8s} n={len(ys)} fail={ys.sum():2d} AUROC={auroc(ys, ss):.3f} 95%CI=[{lo:.3f},{hi:.3f}]   {per}")
