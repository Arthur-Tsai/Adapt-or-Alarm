#!/usr/bin/env python
"""Same-task, still-running AUROC for G0-Mixed (CPU only). Companion to analysis/g0.py.

Why: a pooled AUROC compares failures and successes of different tasks, so it rewards a score
that only knows which task is harder (task prior). It also lets an episode that runs longer take
its maximum over more residuals (clock). Under Mixed the tasks differ a lot in failure rate, so
both effects can lift the pooled number without any within-episode failure information.

Metric (adapted from the pooled / within-task evaluation in gclinian/actprobe-revisited,
audit/scripts/cv_lib.py and cv_metrics.py):
  r_k    = 1 - mean_patch cos(pred_t1[k], feat[k+2])            (identical to g0.py)
  W_g    = number of residuals in the window of task g, fixed before any Mixed data is seen
  still running: an episode enters only if it has at least W_g residuals (n_chunks >= W_g + 2),
           so every episode of a task is scored over the same W_g residuals
  score  = max_{k < W_g} r_k
  AUROC  = sum_g U_g / sum_g (n_fail_g * n_succ_g), failure-success pairs within one task only
           (U_g = pairs where the failure scores higher, ties count 0.5)
  95% CI = percentile interval of 2000 resamples; episodes are resampled with replacement
           within each task, the still-running filter is applied after resampling (seed 0)
A score that depends only on the task gives exactly 0.5.

Also printed, for reference only: the pooled primary metric exactly as g0.py computes it, the
share of its pairs that compare different tasks, the pooled AUROC of a per-task failure-rate
lookup (computed on the same episodes, so it is an upper bound for a task prior), and the
same-task AUROC without the still-running filter.

Default windows: W_g = min(11, ceil(Q1_g / 16) - 2), Q1_g = lower quartile of end_step over the
successful Clean episodes of task g (189 / 207 / 127 for open_microwave / place_dual_shoes /
stamp_seal), i.e. at least three quarters of the Clean successes are still running.

--score (exploratory, added 2026-12-08 after G0-Mixed was judged): the same evaluation for the
secondary scores of g0.py (mean_t1, max_last, max_novelty, max_t1_minus_nov), each aggregated over
the same fixed W_g chunks. Use it to check whether a pooled number survives equal windows, e.g.
max_t1_minus_nov, which takes a maximum and therefore grows with episode length under g0.py's
window. Only max_t1 is part of the registered G0-Mixed decision; the default output is unchanged.
"""
import argparse
import glob
import json
import os

import numpy as np

from g0 import W as G0_WINDOW, auroc, cos

DEFAULT_WINDOWS = {"open_microwave": 10, "place_dual_shoes": 11, "stamp_seal": 6,
                   "move_stapler_pad": 7}  # Q1 = 135, member B's 1 x 80 Clean (2026-12-07)


def episode_residuals(path):
    """(meta, r) with r[k] = 1 - mean_patch cos(pred_t1[k], feat[k+2]); r is empty if n_chunks < 3."""
    d = np.load(path)
    m = json.loads(str(d["meta"]))
    feat = d["feat"]
    n = len(feat)
    if n < 3:
        return m, np.zeros(0, np.float32)
    return m, 1 - cos(d["pred_t1"][:n - 2], feat[2:]).mean(-1)


def episode_series(path):
    """(meta, series): per-chunk arrays over k = 0..n-3, defined exactly as in g0.py.
    r = residual of pred_t1, rl = residual of pred_last, nov = 1 - cos(feat[k], feat[k+2])."""
    d = np.load(path)
    m = json.loads(str(d["meta"]))
    feat = d["feat"]
    n = len(feat)
    if n < 3:
        return m, None
    return m, {"r": 1 - cos(d["pred_t1"][:n - 2], feat[2:]).mean(-1),
               "rl": 1 - cos(d["pred_last"][:n - 2], feat[2:]).mean(-1),
               "nov": 1 - cos(feat[:n - 2], feat[2:]).mean(-1)}


# name -> (per-chunk series of an episode row, aggregation over the window); names follow g0.py
SCORES = {
    "max_t1": (lambda e: e["r"], np.max),
    "mean_t1": (lambda e: e["r"], np.mean),
    "max_last": (lambda e: e["rl"], np.max),
    "max_novelty": (lambda e: e["nov"], np.max),
    "max_t1_minus_nov": (lambda e: e["r"] - e["nov"], np.max),
}
REGISTERED = "max_t1"  # the only score in the G0-Mixed decision


def u_pairs(score, fail, weight=None):
    """(U, pairs): U = weighted count of failure-success pairs with the failure higher (ties 0.5)."""
    score, fail = np.asarray(score, float), np.asarray(fail, bool)
    w = np.ones(len(score)) if weight is None else np.asarray(weight, float)
    sf, ss, wf, ws = score[fail], score[~fail], w[fail], w[~fail]
    if len(sf) == 0 or len(ss) == 0:
        return 0.0, 0.0
    d = sf[:, None] - ss[None, :]
    m = (d > 0) + 0.5 * (d == 0)
    return float(wf @ m @ ws), float(wf.sum() * ws.sum())


def within_task(score, fail, task, weight=None):
    """Same-task AUROC = sum of U over tasks / sum of pairs over tasks; nan if there are no pairs."""
    score, fail, task = np.asarray(score, float), np.asarray(fail, bool), np.asarray(task)
    u = p = 0.0
    for t in np.unique(task):
        m = task == t
        ut, pt = u_pairs(score[m], fail[m], None if weight is None else np.asarray(weight)[m])
        u, p = u + ut, p + pt
    return (u / p if p else float("nan")), p


def boot_within(score, fail, task, keep, n=2000, seed=0):
    """Percentile CI; episodes resampled within task, `keep` (still-running mask) applied afterwards."""
    score, fail, task, keep = map(np.asarray, (score, fail, task, keep))
    rng = np.random.default_rng(seed)
    idx_by_task = [np.where(task == t)[0] for t in np.unique(task)]
    vals = []
    for _ in range(n):
        w = np.zeros(len(score))
        for idx in idx_by_task:
            np.add.at(w, rng.choice(idx, size=len(idx), replace=True), 1.0)
        v, pairs = within_task(score[keep], fail[keep], task[keep], w[keep])
        if pairs:
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), len(vals)


def parse_windows(text):
    out = dict(DEFAULT_WINDOWS)
    for item in filter(None, (text or "").split(",")):
        k, v = item.split("=")
        out[k.strip()] = int(v)
    return out


def analyse(rows, windows, score_name=REGISTERED):
    """rows: dicts with task, fail, r (residual array; rl and nov too for the other scores).
    Returns the report lines and a result dict."""
    get, agg = SCORES[score_name]
    series = [np.asarray(get(r), float) for r in rows]
    task = np.array([r["task"] for r in rows])
    fail = np.array([r["fail"] for r in rows], bool)
    missing = sorted(set(task) - set(windows))
    if missing:
        raise SystemExit(f"no window defined for task(s) {missing}; pass --windows task=W,...")
    lines = [f"{len(rows)} episodes, {int(fail.sum())} failures, tasks={sorted(set(task))}"]

    # ---- reference: pooled primary metric, exactly as g0.py
    primary = np.array([agg(s[:min(G0_WINDOW, len(s))]) for s in series])
    _, pooled_pairs = u_pairs(primary, fail)
    _, same_pairs = within_task(primary, fail, task)
    rate = {t: fail[task == t].mean() for t in np.unique(task)}
    prior = np.array([rate[t] for t in task])
    head = ("reference  pooled primary (g0.py max_t1)      " if score_name == REGISTERED
            else f"reference  pooled, g0.py window ({score_name})")
    lines += [
        f"{head} AUROC={auroc(fail, primary):.3f}",
        f"reference  pairs comparing different tasks     {100 * (1 - same_pairs / pooled_pairs):.1f}% of {int(pooled_pairs)}",
        f"reference  pooled task-prior lookup (in-sample) AUROC={auroc(fail, prior):.3f}",
        f"reference  same-task, g0.py window, all episodes AUROC={within_task(primary, fail, task)[0]:.3f}",
    ]

    # ---- the metric: same task, still running
    w_ep = np.array([windows[t] for t in task])
    keep = np.array([len(s) >= w for s, w in zip(series, w_ep)])
    score = np.array([agg(s[:w]) if k else np.nan for s, w, k in zip(series, w_ep, keep)])
    for t in np.unique(task):
        m = (task == t) & keep
        lines.append(f"  {t}: W={windows[t]}  still running {int(m.sum())}/{int((task == t).sum())} "
                     f"(fail {int(fail[m].sum())}, success {int((~fail[m]).sum())})  "
                     f"AUROC={auroc(fail[m], score[m]):.3f}")
    value, pairs = within_task(score[keep], fail[keep], task[keep])
    lo, hi, n_ok = boot_within(score, fail, task, keep)
    lines.append(f"SAME-TASK STILL-RUNNING  AUROC={value:.3f}  95%CI=[{lo:.3f},{hi:.3f}]  "
                 f"pairs={int(pairs)}  ({n_ok} resamples)")
    if score_name == REGISTERED:
        lines.append(f"same-task condition: {'MET' if lo > 0.5 else 'NOT MET'} (needs CI lower bound > 0.5)")
    else:
        lines.append(f"exploratory score {score_name}: not part of the G0-Mixed decision")
    return lines, {"auroc": value, "ci": (lo, hi), "pairs": pairs, "pooled_primary": float(auroc(fail, primary))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="scenario directory holding <task>/ep_*.npz")
    ap.add_argument("--windows", default="", help="override W per task, e.g. stamp_seal=6,open_microwave=10")
    ap.add_argument("--score", default=REGISTERED, choices=list(SCORES) + ["all"],
                    help="score to evaluate; anything but max_t1 is exploratory (all = every score in turn)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.root, "*", "ep_*.npz"))):
        m, s = episode_series(f)
        if s is not None:
            rows.append({"task": m["task"], "seed": m["seed"], "fail": not m["success"], **s})
    windows = parse_windows(a.windows)
    lines = []
    for name in (list(SCORES) if a.score == "all" else [a.score]):
        if a.score == "all":
            lines.append(f"===== score: {name}")
        lines += analyse(rows, windows, name)[0]
    print("\n".join(lines))
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
