"""EXPLORATORY (not pre-registered) alternatives to the G0 residual aggregation. CPU only.

Same data, same window (k = 0..10), same episode score (max over k) and bootstrap as analysis/g0.py.
Per-patch residual r_k^p = 1 - cos(pred_t1[k,p], feat[k+2,p]).
Task region H (principle D, proposal 3.6): A^p = sum_q dit(action->q) * adapter(q->p),
  dit averaged over 12 layers (cond index 4..67 = 64 adapter queries; 0 proprio, 1-2 registers, 3 task_cond),
  adapter averaged over 4 layers (keys 5..304 = 300 patches; 0 CLS, 1-4 registers);
  H = top-32 patches + one-ring dilation on the 15 x 20 grid, L = the rest.
"""
import glob
import json
import os

import numpy as np

root = os.path.expanduser("~/wam/data/rollouts/clean")
W, K_TOP, ROWS, COLS = 11, 32, 15, 20


def patch_cosd(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return 1 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)


def region(dit, ada):
    w = dit.astype(np.float32).mean(0)[4:68]                  # (64,)
    a = ada.astype(np.float32).mean(0)[:, 5:]                 # (64, 300)
    rel = w @ a                                               # (300,)
    top = np.zeros(300, bool)
    top[np.argsort(rel)[-K_TOP:]] = True
    g = top.reshape(ROWS, COLS)
    d = g.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            d |= np.roll(np.roll(g, dr, 0), dc, 1) & _valid(dr, dc)
    return d.reshape(-1)


_masks = {}


def _valid(dr, dc):
    key = (dr, dc)
    if key not in _masks:
        m = np.ones((ROWS, COLS), bool)
        if dr == 1: m[0, :] = False
        if dr == -1: m[-1, :] = False
        if dc == 1: m[:, 0] = False
        if dc == -1: m[:, -1] = False
        _masks[key] = m
    return _masks[key]


def auroc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


def ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or (~y[i]).all():
            continue
        vals.append(auroc(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


NAMES = ["mean_all (G0 primary)", "H_mean (D alarm score)", "L_mean", "H_minus_L", "patch_max",
         "top10pct_mean", "H_minus_H_novelty"]
rows = []
for task in sorted(os.listdir(root)):
    succ = {json.loads(l)["seed"]: json.loads(l)["success"] for l in open(f"{root}/{task}/episodes.jsonl")}
    for f in sorted(glob.glob(f"{root}/{task}/ep_*.npz")):
        seed = int(os.path.basename(f)[3:-4])
        if seed not in succ:
            continue
        d = np.load(f)
        n = min(len(d["feat"]) - 2, W)
        per = {k: [] for k in NAMES}
        for k in range(n):
            r = patch_cosd(d["pred_t1"][k], d["feat"][k + 2])
            nov = patch_cosd(d["feat"][k], d["feat"][k + 2])
            H = region(d["dit_attn"][k], d["adapter_attn"][k])
            per["mean_all (G0 primary)"].append(r.mean())
            per["H_mean (D alarm score)"].append(r[H].mean())
            per["L_mean"].append(r[~H].mean())
            per["H_minus_L"].append(r[H].mean() - r[~H].mean())
            per["patch_max"].append(r.max())
            per["top10pct_mean"].append(np.sort(r)[-30:].mean())
            per["H_minus_H_novelty"].append(r[H].mean() - nov[H].mean())
        rows.append((task, not succ[seed], {k: max(v) for k, v in per.items()}))

y = np.array([r[1] for r in rows])
print(f"EXPLORATORY — {len(rows)} episodes, {y.sum()} failures, window k=0..{W - 1}, episode score = max over k\n")
for name in NAMES:
    s = np.array([r[2][name] for r in rows])
    lo, hi = ci(y, s)
    per_task = []
    for t in sorted(set(r[0] for r in rows)):
        m = np.array([r[0] == t for r in rows])
        per_task.append(f"{t[:14]} {auroc(y[m], s[m]):.2f}")
    print(f"{name:26s} AUROC={auroc(y, s):.3f} 95%CI=[{lo:.3f},{hi:.3f}]   " + "  ".join(per_task))
