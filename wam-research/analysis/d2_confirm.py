#!/usr/bin/env python
"""D2 confirmation check (CPU only). Criteria: docs/d2_confirm_criteria.md.

`late_mean`, the mean residual over the second half of the fixed window, reached a same-task
AUROC of 0.711 [0.653, 0.766] on the registered Mixed data, against 0.580 for the registered
maximum. It was defined after those data had been looked at. This script asks whether it holds
on Mixed episodes with new seeds.

    python analysis/d2_confirm.py --root <dir holding <task>/ep_*.npz> --confirm_registered [--out <txt>]

  score    late_mean of eval_pitfalls.time_aware_scores, unchanged since commit 9b35c46:
           mean of r_k over k = W_g // 2 .. W_g - 1, with the windows W_g registered for G0-Mixed;
           an episode enters only if it has at least W_g residuals (still running)
  AUROC    failure-success pairs within one task, failure = positive, ties 0.5
  95% CI   2000 resamples of the episodes within each task (seed 0), as in g0_same_task.py
  judged   only with at least 40 failures and 40 successes in the window, all tasks together
    CONFIRMED          AUROC >= 0.65 and CI lower bound > 0.5
    ABOVE CHANCE ONLY  CI lower bound > 0.5 and AUROC < 0.65
    NOT CONFIRMED      CI lower bound <= 0.5
  better than the registered maximum: late_mean - max_t1 on the same episodes and the same
           resamples has a CI lower bound > 0

Also printed, not part of the decision: both scores per task, and the late-half mean of the
novelty baseline (frame change) with its difference from late_mean.

Episode seeds below 200000 belong to the registered recordings, on which the score was defined;
they are refused. AUROC is refused without --confirm_registered: pass it only after the criteria
are recorded in docs/decisions.md.
"""
import argparse
import json
import os

import numpy as np

import eval_pitfalls as E
from g0_same_task import DEFAULT_WINDOWS, parse_windows

AUROC_MIN, N_MIN, SEED_MIN = 0.65, 40, 200000


def episode_scores(rows, windows):
    """(task, fail, keep, {name: (N,) scores}); keep = episodes that late_mean is defined for."""
    task = np.array([r["task"] for r in rows])
    fail = np.array([r["fail"] for r in rows], bool)
    w_task = np.array([int(windows[t]) for t in task])
    late = E.time_aware_scores(rows, task, fail, windows)["late_mean"]
    keep = ~np.isnan(late)
    top = E.windowed([np.asarray(r["r"], float) for r in rows], np.max, "fixed", w_task)[0]
    nov = np.array([np.asarray(r["nov"], float)[w // 2:w].mean() if k else np.nan
                    for r, w, k in zip(rows, w_task, keep)])
    return task, fail, keep, {"late_mean": late, "max_t1": top, "late_novelty": nov}


def auroc_boot(score, fail, task, keep, weights):
    """(AUROC, per-resample AUROC, pairs) over same-task pairs of the kept episodes."""
    f, s, m, pairs = E.pair_matrices(score, fail, task, keep, True)
    return E.auroc_pairs(m, pairs), E.auroc_pairs(m, pairs, weights[:, f], weights[:, s]), int(pairs.sum())


def interval(v):
    v = v[~np.isnan(v)]
    return tuple(float(x) for x in np.percentile(v, [2.5, 97.5])) if len(v) else (float("nan"), float("nan"))


def check(rows, windows, n_boot=2000, seed=0):
    """(lines, result)."""
    missing = sorted({r["task"] for r in rows} - set(windows))
    if missing:
        raise SystemExit(f"no registered window for task(s) {missing}")
    task, fail, keep, sc = episode_scores(rows, windows)
    n_fail, n_succ = int((fail & keep).sum()), int((~fail & keep).sum())
    lines = [f"D2 confirmation: {len(rows)} episodes ({int(fail.sum())} failures), in the window {int(keep.sum())} "
             f"(failures {n_fail}, successes {n_succ})"]
    res = {"n": len(rows), "n_fail": n_fail, "n_succ": n_succ, "by_task": {}}
    lines.append("| task | W_g | late half | failures / successes in the window | late_mean | max_t1 |")
    lines.append("|---|---|---|---|---|---|")
    for t in sorted(set(task)):
        m = keep & (task == t)
        w = int(windows[t])
        cell = {}
        for name in ("late_mean", "max_t1"):
            _, _, mm, pairs = E.pair_matrices(sc[name], fail, task, m, True)
            cell[name] = E.auroc_pairs(mm, pairs)
        res["by_task"][t] = {"n_fail": int((fail & m).sum()), "n_succ": int((~fail & m).sum()), **cell}
        fmt = lambda x: "-" if np.isnan(x) else f"{x:.3f}"
        lines.append(f"| {t} | {w} | k = {w // 2}..{w - 1} | {int((fail & m).sum())} / {int((~fail & m).sum())} | "
                     f"{fmt(cell['late_mean'])} | {fmt(cell['max_t1'])} |")
    if n_fail < N_MIN or n_succ < N_MIN:
        lines.append(f"DECISION: INCONCLUSIVE (needs >= {N_MIN} failures and >= {N_MIN} successes in the window)")
        res["decision"] = "inconclusive"
        return lines, res
    weights = E.boot_weights(task, n_boot, seed, True)
    out = {name: auroc_boot(sc[name], fail, task, keep, weights) for name in sc}
    value, v, pairs = out["late_mean"]
    lo, hi = interval(v)
    lines.append(f"PRIMARY  late_mean: AUROC = {value:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  ({pairs} same-task pairs)")
    decision = ("confirmed" if value >= AUROC_MIN and lo > 0.5 else
                "above chance only" if lo > 0.5 else "not confirmed")
    lines.append(f"DECISION: {decision.upper()} (confirmed iff AUROC >= {AUROC_MIN} and CI lower bound > 0.5; "
                 "above chance only iff CI lower bound > 0.5)")
    top, vt, _ = out["max_t1"]
    tlo, thi = interval(vt)
    dlo, dhi = interval(v - vt)
    better = bool(dlo > 0)
    lines.append(f"registered max_t1 on the same episodes: AUROC = {top:.3f}  95% CI [{tlo:.3f}, {thi:.3f}]")
    lines.append(f"late_mean - max_t1: {value - top:+.3f}  95% CI [{dlo:+.3f}, {dhi:+.3f}]  -> better than the maximum: "
                 f"{'YES' if better else 'NO'} (iff CI lower bound > 0)")
    nov, vn, _ = out["late_novelty"]
    nlo, nhi = interval(vn)
    elo, ehi = interval(v - vn)
    lines.append("reported, not part of the decision:")
    lines.append(f"  late-half mean of novelty: AUROC = {nov:.3f}  95% CI [{nlo:.3f}, {nhi:.3f}]")
    lines.append(f"  late_mean - late-half novelty: {value - nov:+.3f}  95% CI [{elo:+.3f}, {ehi:+.3f}]")
    res.update(decision=decision, auroc=value, ci=(lo, hi), pairs=pairs, max_t1=top, max_t1_ci=(tlo, thi),
               diff=value - top, diff_ci=(dlo, dhi), better_than_max=better, late_novelty=nov,
               late_novelty_ci=(nlo, nhi), diff_novelty_ci=(elo, ehi))
    return lines, res


def load_rows(root, allow_registered_seeds=False):
    rows = E.load_rows(root)
    old = sorted({r["seed"] for r in rows if int(r["seed"]) < SEED_MIN})
    if old and not allow_registered_seeds:
        raise SystemExit(f"{root}: {len(old)} episode seed(s) below {SEED_MIN} (e.g. {old[0]}) belong to the registered "
                         "recordings; the confirmation check takes new seeds only")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Mixed directory with new seeds, holding <task>/ep_*.npz")
    ap.add_argument("--windows", default="", help="testing only: override W per task (the check uses the registered ones)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--confirm_registered", action="store_true",
                    help="the criteria are recorded in docs/decisions.md (required to compute any AUROC)")
    ap.add_argument("--allow_registered_seeds", action="store_true", help="testing only")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.confirm_registered:
        raise SystemExit("[d2-confirm] refusing to compute AUROC: docs/d2_confirm_criteria.md must be agreed and recorded "
                         "in docs/decisions.md first. Pass --confirm_registered after that.")
    windows = parse_windows(a.windows) if a.windows else dict(DEFAULT_WINDOWS)
    lines, res = check(load_rows(a.root, a.allow_registered_seeds), windows, a.n_boot)
    print("\n".join(lines))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
