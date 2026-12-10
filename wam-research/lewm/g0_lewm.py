#!/usr/bin/env python
"""D5: G0-style check on LeWorldModel (CPU only). Criteria: docs/d5_lewm_criteria.md.

    python lewm/g0_lewm.py --root <collect_lewm.py out_root> [--root <another run>] \
        --pilot_root <the seed-42 out_root> --confirm_registered

Does the No-TTT foresight residual of LeWorldModel tell failed episodes from successful ones,
measured the way the LiLa-WAM residual was measured in G0-Mixed (same environment, fixed window,
only episodes that are still running)?

Per environment (never pooled across environments; typical residuals differ by about 10x):
  r[j]   = r_mse[j] of collect_lewm.py: one-block prediction from the executed actions against
           the actual embedding at block boundary j + 1; frozen model, eval mode
  W_env  = fixed window in residuals, set from the 50-episode pilot (seed 42) before any other
           episode was recorded: floor(Q1 of the successes' steps / 5) -> pusht 4, tworoom 1
  score  = max of the first W_env residuals; episodes with fewer residuals are left out
  AUROC  = failure-success pairs within the environment, failure = positive, ties 0.5
  95% CI = 2000 resamples of all episodes of the environment (seed 0), filter applied afterwards
  detects = AUROC >= 0.65 and CI lower bound > 0.5; judged only if at least 30 failures and
            30 successes are in the window, otherwise the environment is inconclusive
  beyond frame change = AUROC(max r_mse) - AUROC(max novelty_mse) >= 0.05 with the CI lower
            bound of the difference > 0 (same resamples for both scores)
AUROC and resampling are the functions of analysis/g0_same_task.py, unchanged. Episodes sampled
twice (same dataset episode and start step) count once; pilot episodes are refused or dropped.

Also printed, not part of the decision: max r_cos, mean r_mse, max (r_mse - novelty_mse), the
primary score for every window length, and the number of residuals of failures and successes.

AUROC is refused without --confirm_registered: pass it only after the criteria are recorded in
docs/decisions.md.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
import g0_same_task as S  # noqa: E402

WINDOWS = {"pusht": 4, "tworoom": 1}
PILOT_SEED = 42
AUROC_MIN, N_MIN, DELTA_MIN = 0.65, 30, 0.05
SERIES = {"r_mse": lambda e: e["r"], "r_cos": lambda e: e["rl"], "novelty_mse": lambda e: e["nov"],
          "r_mse - novelty_mse": lambda e: e["r"] - e["nov"]}


def _files(root):
    return sorted(glob.glob(os.path.join(root, "*", "ep_*.npz"))) or sorted(glob.glob(os.path.join(root, "ep_*.npz")))


def _key(m):
    return m["env"], m["dataset_episode"], m["start_step"]


def load_rows(roots, pilot_roots=(), allow_pilot=False):
    """(rows, n_duplicates, n_pilot_overlap). One row per distinct episode: task (= environment),
    fail, r (r_mse), rl (r_cos), nov (novelty_mse). Start points listed under pilot_roots are dropped."""
    pilot = {_key(json.loads(str(np.load(f)["meta"]))) for root in pilot_roots for f in _files(root)}
    rows, seen, dup, overlap = [], set(), 0, 0
    for root in roots:
        for f in _files(root):
            d = np.load(f)
            m = json.loads(str(d["meta"]))
            if m["seed"] == PILOT_SEED and not allow_pilot:
                raise SystemExit(f"{f}: seed {PILOT_SEED} is the pilot that fixed the windows; it is not part of the check")
            key = _key(m)
            if key in pilot:
                overlap += 1
                continue
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            rows.append({"task": m["env"], "seed": m["seed"], "fail": not m["success"],
                         "r": d["r_mse"].astype(float), "rl": d["r_cos"].astype(float),
                         "nov": d["novelty_mse"].astype(float)})
    return rows, dup, overlap


def window_scores(sub, w, series="r_mse", agg=np.max):
    """(score, keep, fail, task): score = agg of the first w values, nan where the episode has fewer."""
    s = [np.asarray(SERIES[series](r), float) for r in sub]
    keep = np.array([len(x) >= w for x in s])
    score = np.array([agg(x[:w]) if k else np.nan for x, k in zip(s, keep)])
    return score, keep, np.array([r["fail"] for r in sub], bool), np.array([r["task"] for r in sub])


def boot_values(score, fail, task, keep, n=2000, seed=0):
    """AUROC of each resample (nan without a pair). For one environment this draws exactly the
    resamples of g0_same_task.boot_within, so two scores can be compared resample by resample."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(score))
    vals = np.full(n, np.nan)
    for b in range(n):
        w = np.zeros(len(score))
        np.add.at(w, rng.choice(idx, size=len(idx), replace=True), 1.0)
        v, pairs = S.within_task(score[keep], fail[keep], task[keep], w[keep])
        if pairs:
            vals[b] = v
    return vals


def evaluate(sub, w, series="r_mse", agg=np.max):
    """(AUROC, (lo, hi), pairs, per-resample values) of one score in one environment."""
    score, keep, fail, task = window_scores(sub, w, series, agg)
    value, pairs = S.within_task(score[keep], fail[keep], task[keep])
    lo, hi, _ = S.boot_within(score, fail, task, keep)
    return value, (lo, hi), pairs, boot_values(score, fail, task, keep)


def check_env(rows, env):
    """(lines, result) for one environment."""
    w = WINDOWS[env]
    sub = [r for r in rows if r["task"] == env]
    n_res = np.array([len(r["r"]) for r in sub])
    fail = np.array([r["fail"] for r in sub], bool)
    keep = n_res >= w
    n_fail, n_succ = int((fail & keep).sum()), int((~fail & keep).sum())
    lines = [f"== {env}: {len(sub)} episodes ({int(fail.sum())} failures), W = {w}, "
             f"still running {int(keep.sum())} (failures {n_fail}, successes {n_succ})"]
    med = lambda x: f"{np.median(x):.0f}" if len(x) else "-"
    lines.append(f"   residuals per episode, median: failures {med(n_res[fail])}, successes {med(n_res[~fail])}")
    if n_fail == 0 or n_succ == 0:
        return lines + ["   DECISION: INCONCLUSIVE (no failure-success pair in the window)"], \
            {"env": env, "decision": "inconclusive", "n_fail": n_fail, "n_succ": n_succ}
    value, (lo, hi), pairs, vals = evaluate(sub, w)
    lines.append(f"   PRIMARY  max r_mse over the window: AUROC = {value:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  ({int(pairs)} pairs)")
    nov, (nlo, nhi), _, nvals = evaluate(sub, w, "novelty_mse")
    diff = vals - nvals
    dlo, dhi = np.percentile(diff[~np.isnan(diff)], [2.5, 97.5])
    lines.append(f"   novelty  max novelty_mse:           AUROC = {nov:.3f}  95% CI [{nlo:.3f}, {nhi:.3f}]")
    lines.append(f"   residual - novelty:                 {value - nov:+.3f}  95% CI [{dlo:+.3f}, {dhi:+.3f}]")
    if n_fail < N_MIN or n_succ < N_MIN:
        decision, beyond = "inconclusive", None
        lines.append(f"   DECISION: INCONCLUSIVE (needs >= {N_MIN} failures and >= {N_MIN} successes in the window)")
    else:
        decision = "detects" if (value >= AUROC_MIN and lo > 0.5) else "does not detect"
        beyond = bool(value - nov >= DELTA_MIN and dlo > 0)
        lines.append(f"   DECISION: {decision.upper()} (detects iff AUROC >= {AUROC_MIN} and CI lower bound > 0.5)")
        lines.append(f"   beyond frame change: {'YES' if beyond else 'NO'} (iff difference >= {DELTA_MIN} and its CI lower bound > 0)")
    lines.append("   reported, not part of the decision:")
    for series, agg, label in (("r_cos", np.max, "max r_cos"), ("r_mse", np.mean, "mean r_mse"),
                               ("r_mse - novelty_mse", np.max, "max (r_mse - novelty_mse)")):
        v, (a, b), _, _ = evaluate(sub, w, series, agg)
        lines.append(f"     {label:28s} AUROC = {v:.3f}  95% CI [{a:.3f}, {b:.3f}]")
    lines.append("     max r_mse by window length (failures / successes in the window):")
    for wi in range(1, int(n_res.max()) + 1):
        score, k, f, t = window_scores(sub, wi)
        v, pairs = S.within_task(score[k], f[k], t[k])
        lines.append(f"       W = {wi:2d}  AUROC = {v:.3f}  ({int((f & k).sum())} / {int((~f & k).sum())})"
                     + ("   <- registered" if wi == w else ""))
    return lines, {"env": env, "decision": decision, "beyond_frame_change": beyond, "auroc": value, "ci": (lo, hi),
                   "novelty": nov, "diff": value - nov, "diff_ci": (float(dlo), float(dhi)),
                   "n_fail": n_fail, "n_succ": n_succ}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True, help="collect_lewm.py --out_root (repeat for several runs)")
    ap.add_argument("--pilot_root", action="append", default=[],
                    help="out_root of the seed-42 pilot; start points that also occur there are dropped")
    ap.add_argument("--confirm_registered", action="store_true",
                    help="the criteria are recorded in docs/decisions.md (required to compute any AUROC)")
    ap.add_argument("--allow_pilot", action="store_true", help="testing only: accept seed-42 episodes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.confirm_registered:
        raise SystemExit("[d5] refusing to compute AUROC: docs/d5_lewm_criteria.md must be agreed and recorded in "
                         "docs/decisions.md first. Pass --confirm_registered after that.")
    rows, dup, overlap = load_rows(a.root, a.pilot_root, a.allow_pilot)
    envs = sorted({r["task"] for r in rows})
    unknown = [e for e in envs if e not in WINDOWS]
    if unknown:
        raise SystemExit(f"no registered window for {unknown}")
    lines = [f"D5, LeWorldModel, No-TTT: {len(rows)} distinct episodes ({dup} duplicates and {overlap} pilot start points "
             f"dropped), environments = {envs}"]
    results = []
    for env in envs:
        sec, res = check_env(rows, env)
        lines += sec
        results.append(res)
    lines.append("SUMMARY: " + "; ".join(f"{r['env']} {r['decision']}" for r in results))
    print("\n".join(lines))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
