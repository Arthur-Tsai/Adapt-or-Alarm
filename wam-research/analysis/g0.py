#!/usr/bin/env python
"""Stop-loss G0 (CPU only): does the No-TTT foresight residual detect failures in Clean?

Primary metric (fixed before looking at results, 2026-11-22):
  r_k   = 1 - mean_patch cos(pred_t1[k], feat[k+2])      (Δ = 32 steps = 2 chunks)
  score = max_{k=0..10} r_k                               (same window for every episode,
                                                           avoids the length confound: failures run 600 steps)
  AUROC(failure = positive), 95% CI from 2000 episode-level bootstrap resamples.
  G0 passes iff AUROC >= 0.65 and CI lower bound > 0.5.
Secondary (reported, not used for the decision): pred_last instead of pred_t1; mean instead of max;
"novelty" baseline 1 - cos(feat[k], feat[k+2]) (no model); residual minus novelty.
"""
import argparse
import glob
import json
import os

import numpy as np

W = 11  # k = 0..10


def cos(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)


def auroc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


def boot_ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v = auroc(y[i], s[i])
        if not np.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5])


def episode_scores(path):
    d = np.load(path)
    m = json.loads(str(d["meta"]))
    feat = d["feat"]
    n = len(feat)
    if n < 3:
        return m, None
    K = min(W, n - 2)
    r1 = 1 - cos(d["pred_t1"][:K], feat[2:K + 2]).mean(-1)
    rl = 1 - cos(d["pred_last"][:K], feat[2:K + 2]).mean(-1)
    nov = 1 - cos(feat[:K], feat[2:K + 2]).mean(-1)
    return m, {"max_t1": r1.max(), "mean_t1": r1.mean(), "max_last": rl.max(),
               "max_novelty": nov.max(), "max_t1_minus_nov": (r1 - nov).max(), "K": K}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=f"/tmp2/{os.environ.get('USER', '')}/data/rollouts/clean")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.root, "*", "ep_*.npz"))):
        m, s = episode_scores(f)
        if s is None:
            continue
        rows.append({"task": m["task"], "seed": m["seed"], "fail": not m["success"], **s})
    tasks = sorted({r["task"] for r in rows})
    lines = [f"G0 (Clean, No-TTT, 1 policy seed): {len(rows)} episodes, "
             f"{sum(r['fail'] for r in rows)} failures, tasks={tasks}"]
    for key in ["max_t1", "mean_t1", "max_last", "max_novelty", "max_t1_minus_nov"]:
        y = [r["fail"] for r in rows]
        s = [r[key] for r in rows]
        lo, hi = boot_ci(y, s)
        tag = "PRIMARY" if key == "max_t1" else "secondary"
        lines.append(f"  {key:18s} AUROC={auroc(y, s):.3f}  95%CI=[{lo:.3f},{hi:.3f}]  ({tag})")
    for t in tasks:
        sub = [r for r in rows if r["task"] == t]
        y = [r["fail"] for r in sub]
        lines.append(f"  per-task {t}: n={len(sub)} fail={sum(y)} AUROC(max_t1)={auroc(y, [r['max_t1'] for r in sub]):.3f}")
    y = [r["fail"] for r in rows]
    s = [r["max_t1"] for r in rows]
    a_, (lo, _) = auroc(y, s), boot_ci(y, s)
    lines.append(f"G0 decision: {'PASS' if (a_ >= 0.65 and lo > 0.5) else 'FAIL'} (needs AUROC>=0.65 and CI low>0.5)")
    print("\n".join(lines))
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(lines) + "\n")
            for r in rows:
                f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}) + "\n")


if __name__ == "__main__":
    main()
