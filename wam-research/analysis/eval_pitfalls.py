#!/usr/bin/env python
"""D2, evaluation pitfalls (docs/plan_revision_2026-12-10.md, part 1). EXPLORATORY, CPU only.

Question: how much of an episode-level failure-detection AUROC can come from things that are not
a reaction of the residual to the failure? Three known sources on these data:
  task prior : a pooled AUROC also compares failures of one task with successes of another, so a
               score that only knows which task fails more often is rewarded;
  length     : failed episodes run to the step limit, successful ones stop early. An episode score
               that aggregates over all its residuals (a max, a sum, a count) grows with the
               number of residuals, whatever their values;
  window     : g0.py's window (k = 0..10) is "the same for every episode" only for episodes with
               at least 11 residuals; shorter (successful) episodes still take fewer draws.

Every score is evaluated under five protocols:
  pooled_all   all failure-success pairs,   aggregate over all residuals of the episode
  same_all     pairs within one task only,  aggregate over all residuals
  pooled_w11   all pairs,                   first 11 residuals          (= analysis/g0.py)
  same_w11     pairs within one task,       first 11 residuals
  same_fixed   pairs within one task, fixed W_g residuals, episodes with fewer are left out
               (= analysis/g0_same_task.py, the same-task still-running metric)
and next to the five scores of g0.py there are scores that contain no information about the
failure by construction (nulls):
  null_task_prior  the failure rate of the episode's task (in-sample lookup)
  null_length      the number of residuals inside the window
  null_noise_max   max of i.i.d. N(0, 1) noise, one draw per residual
  null_noise_mean  mean of the same noise
A protocol is trustworthy for a score type if the matching null sits at 0.5 under it. For the
noise nulls the value is the mean over --n_noise independent noise samples, with the 2.5 / 97.5
percentiles over those samples in brackets (not a bootstrap CI).

Bootstrap CIs use the same resampling streams as the registered analyses: pooled protocols as
g0.boot_ci (episodes over all tasks), same-task protocols as g0_same_task.boot_within (episodes
within each task, filter applied afterwards), 2000 resamples, seed 0. pooled_w11 / max_t1 and
same_fixed / max_t1 therefore reproduce the G0 / G0-Mixed numbers exactly; everything else in the
table is exploratory and was not registered.

Also printed: per task, how many residuals failures and successes have; for each chunk k, how
many failures / successes still have a residual r_k and the same-task AUROC of r_k alone; the same
per task together with the mean r_k of failures and successes (the time profile of the residual);
and where inside the fixed window the maximum falls (a max over the window is decided by the
chunks where the residual is high for every episode, which need not be the informative ones).

Last table, added 2026-12-11 AFTER the per-chunk tables of the registered Mixed data had been
seen (post hoc, exploratory): scores inside the same fixed window that take the chunk index into
account, evaluated like same_fixed.
  max_z / mean_z    z_k = (r_k - mu_k) / sd_k, where mu_k and sd_k are the mean and standard
                    deviation of r_k over the successful still-running episodes of the same task
                    in the same data (for a successful episode: over the other ones, leave-one-out)
  late_mean         mean of r_k over the second half of the window (k >= W_g // 2)
  late_minus_early  late_mean minus the mean over the first half (the episode's own baseline)
The bootstrap CI of these rows keeps mu_k and sd_k fixed at their full-sample values.

Usage:
  python analysis/eval_pitfalls.py --root mixed=<dir with <task>/ep_*.npz> [--root clean=<dir>] --out <md>
"""
import argparse
import glob
import json
import os

import numpy as np

from g0 import W as G0_WINDOW
from g0_same_task import SCORES, episode_series, parse_windows

PROTOCOLS = {  # name -> (pairs within one task only, window)
    "pooled_all": (False, "all"), "same_all": (True, "all"),
    "pooled_w11": (False, "w11"), "same_w11": (True, "w11"),
    "same_fixed": (True, "fixed"),
}
NULLS = ("null_task_prior", "null_length", "null_noise_max", "null_noise_mean")
TIME_AWARE = ("max_z", "mean_z", "late_mean", "late_minus_early")
REGISTERED_CELLS = {("max_t1", "pooled_w11"), ("max_t1", "same_fixed")}


# ----------------------------------------------------------------------------- scoring
def windowed(series, agg, window, w_task):
    """Episode scores and the mask of episodes that enter. series: list of 1-D arrays."""
    if window == "all":
        return np.array([agg(s) for s in series], float), np.ones(len(series), bool)
    if window == "w11":
        return np.array([agg(s[:G0_WINDOW]) for s in series], float), np.ones(len(series), bool)
    keep = np.array([len(s) >= w for s, w in zip(series, w_task)])
    return np.array([agg(s[:w]) if k else np.nan for s, w, k in zip(series, w_task, keep)], float), keep


def pair_matrices(score, fail, task, keep, same):
    """(idx_fail, idx_succ, M, S): M[i, j] = 1 / 0.5 / 0 if failure i scores above / equal / below
    success j; S[i, j] = 1 if the pair counts (same task when `same`)."""
    f, s = np.where(fail & keep)[0], np.where(~fail & keep)[0]
    d = score[f][:, None] - score[s][None, :]
    m = (d > 0) + 0.5 * (d == 0)
    pairs = (task[f][:, None] == task[s][None, :]) if same else np.ones_like(m, bool)
    return f, s, m * pairs, pairs.astype(float)


def auroc_pairs(m, pairs, wf=None, ws=None):
    """AUROC from the pair matrices; wf / ws are (B, n) bootstrap weights (then a (B,) array)."""
    if wf is None:
        return float(m.sum() / pairs.sum()) if pairs.sum() else float("nan")
    den = ((wf @ pairs) * ws).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, ((wf @ m) * ws).sum(1) / den, np.nan)


def boot_weights(task, n, seed, within):
    """(n, N) resampling counts, drawn exactly like g0.boot_ci (within=False) or
    g0_same_task.boot_within (within=True)."""
    rng = np.random.default_rng(seed)
    big = len(task)
    out = np.zeros((n, big))
    groups = [np.where(task == t)[0] for t in np.unique(task)]
    for b in range(n):
        if within:
            for idx in groups:
                np.add.at(out[b], rng.choice(idx, size=len(idx), replace=True), 1.0)
        else:
            np.add.at(out[b], rng.integers(0, big, big), 1.0)
    return out


def evaluate(series, agg, fail, task, w_task, weights):
    """{protocol: (auroc, lo, hi, n_pairs)}; weights = {False: pooled, True: within} or None."""
    out = {}
    for name, (same, window) in PROTOCOLS.items():
        score, keep = windowed(series, agg, window, w_task)
        f, s, m, pairs = pair_matrices(score, fail, task, keep, same)
        lo = hi = float("nan")
        if weights is not None and pairs.sum():
            v = auroc_pairs(m, pairs, weights[same][:, f], weights[same][:, s])
            v = v[~np.isnan(v)]
            if len(v):
                lo, hi = (float(x) for x in np.percentile(v, [2.5, 97.5]))
        out[name] = (auroc_pairs(m, pairs), lo, hi, int(pairs.sum()))
    return out


def noise_null(lengths, fail, task, w_task, agg, n_noise, seed):
    """{protocol: (mean, p2.5, p97.5, n_pairs)} over n_noise independent noise samples."""
    rng = np.random.default_rng(seed)
    vals = {p: [] for p in PROTOCOLS}
    pairs_n = {}
    for _ in range(n_noise):
        series = [rng.standard_normal(n) for n in lengths]
        for p, r in evaluate(series, agg, fail, task, w_task, None).items():
            vals[p].append(r[0])
            pairs_n[p] = r[3]
    return {p: (float(np.nanmean(v)), *(float(x) for x in np.nanpercentile(v, [2.5, 97.5])), pairs_n[p])
            for p, v in vals.items()}


def time_aware_scores(rows, task, fail, windows):
    """{name: (N,) episode scores} inside the fixed window; nan for an episode that is not still
    running or whose task has fewer than 3 still-running successes."""
    out = {name: np.full(len(rows), np.nan) for name in TIME_AWARE}
    lengths = np.array([len(r["r"]) for r in rows])
    for t in np.unique(task):
        w = int(windows[t])
        idx = np.where((task == t) & (lengths >= w))[0]
        succ = ~fail[idx]
        ns = int(succ.sum())
        if ns < 3 or w < 2:
            continue
        r = np.stack([np.asarray(rows[i]["r"][:w], float) for i in idx])       # (episodes, w)
        s_ok = r[succ]
        z = np.empty_like(r)
        z[~succ] = (r[~succ] - s_ok.mean(0)) / (s_ok.std(0, ddof=1) + 1e-12)
        mu = (s_ok.sum(0) - s_ok) / (ns - 1)                                   # leave-one-out
        var = ((s_ok ** 2).sum(0) - s_ok ** 2 - (ns - 1) * mu ** 2) / (ns - 2)
        z[succ] = (s_ok - mu) / (np.sqrt(np.maximum(var, 0.0)) + 1e-12)
        h = w // 2
        out["max_z"][idx], out["mean_z"][idx] = z.max(1), z.mean(1)
        out["late_mean"][idx] = r[:, h:].mean(1)
        out["late_minus_early"][idx] = r[:, h:].mean(1) - r[:, :h].mean(1)
    return out


# ----------------------------------------------------------------------------- report
def analyse(rows, windows, n_boot=2000, n_noise=200, seed=0, kmax=24):
    """rows: dicts with task, fail, r, rl, nov (per-chunk arrays). Returns (markdown lines, result dict)."""
    task = np.array([r["task"] for r in rows])
    fail = np.array([r["fail"] for r in rows], bool)
    missing = sorted(set(task) - set(windows))
    if missing:
        raise SystemExit(f"no window defined for task(s) {missing}; pass --windows task=W,...")
    w_task = np.array([windows[t] for t in task])
    lengths = np.array([len(r["r"]) for r in rows])
    weights = None if not n_boot else {False: boot_weights(task, n_boot, seed, False),
                                       True: boot_weights(task, n_boot, seed, True)}
    res = {"n": len(rows), "failures": int(fail.sum()), "scores": {}, "lengths": {}, "per_k": [],
           "profile": {}, "argmax": {}}

    for name, (get, agg) in SCORES.items():
        res["scores"][name] = evaluate([np.asarray(get(r), float) for r in rows], agg, fail, task, w_task, weights)
    rate = {t: fail[task == t].mean() for t in np.unique(task)}
    res["scores"]["null_task_prior"] = evaluate([np.full(n, rate[t]) for n, t in zip(lengths, task)],
                                                np.max, fail, task, w_task, weights)
    res["scores"]["null_length"] = evaluate([np.ones(n) for n in lengths], np.sum, fail, task, w_task, weights)
    res["scores"]["null_noise_max"] = noise_null(lengths, fail, task, w_task, np.max, n_noise, seed)
    res["scores"]["null_noise_mean"] = noise_null(lengths, fail, task, w_task, np.mean, n_noise, seed)

    lines = [f"{len(rows)} episodes, {int(fail.sum())} failures, tasks = {', '.join(sorted(set(task)))}", "",
             "| score | " + " | ".join(PROTOCOLS) + " |", "|---|" + "---|" * len(PROTOCOLS)]
    for name, by_p in res["scores"].items():
        cells = []
        for p, (v, lo, hi, _) in by_p.items():
            cell = f"{v:.3f}" + ("" if np.isnan(lo) else f" [{lo:.3f}, {hi:.3f}]")
            cells.append(f"**{cell}**" if (name, p) in REGISTERED_CELLS else cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    n_pairs = {p: r[3] for p, r in res["scores"]["max_t1"].items()}
    lines += ["", "pairs: " + ", ".join(f"{p} {n}" for p, n in n_pairs.items())
              + f"; pairs comparing different tasks: {100 * (1 - n_pairs['same_all'] / max(n_pairs['pooled_all'], 1)):.1f}% of pooled",
              "bold = registered cells (G0 / G0-Mixed primary and same-task still-running); all other cells are exploratory",
              "", "| task | W_g | failures | successes | residuals per failure (median, min-max) | residuals per success (median, min-max) | successes with >= 11 residuals | successes with >= W_g |",
              "|---|---|---|---|---|---|---|---|"]
    for t in sorted(set(task)):
        lf, ls = lengths[(task == t) & fail], lengths[(task == t) & ~fail]
        res["lengths"][t] = {"W": int(windows[t]), "fail": lf.tolist(), "success": ls.tolist()}
        desc = lambda a: f"{int(np.median(a))}, {a.min()}-{a.max()}" if len(a) else "-"  # noqa: E731
        lines.append(f"| {t} | {windows[t]} | {len(lf)} | {len(ls)} | {desc(lf)} | {desc(ls)} | "
                     f"{int((ls >= G0_WINDOW).sum())}/{len(ls)} | {int((ls >= windows[t]).sum())}/{len(ls)} |")

    lines += ["", "| k | failures with r_k | successes with r_k | same-task pairs | AUROC of r_k | AUROC of novelty_k |", "|---|---|---|---|---|---|"]
    for k in range(min(kmax, int(lengths.max()))):
        has = lengths > k
        row = {"k": k, "fail": int((has & fail).sum()), "success": int((has & ~fail).sum())}
        for key in ("r", "nov"):
            score = np.array([r[key][k] if h else np.nan for r, h in zip(rows, has)], float)
            _, _, m, pairs = pair_matrices(score, fail, task, has, True)
            row[key], row["pairs"] = auroc_pairs(m, pairs), int(pairs.sum())
        res["per_k"].append(row)
        fmt = lambda v: "-" if np.isnan(v) else f"{v:.3f}"  # noqa: E731
        lines.append(f"| {k} | {row['fail']} | {row['success']} | {row['pairs']} | {fmt(row['r'])} | {fmt(row['nov'])} |")

    # ---- per task: time profile of the residual, and where the window maximum falls
    lines += ["", "| task | k | failures with r_k | successes with r_k | mean r_k, failures | mean r_k, successes | AUROC of r_k |",
              "|---|---|---|---|---|---|---|"]
    for t in sorted(set(task)):
        idx = np.where(task == t)[0]
        res["profile"][t] = []
        for k in range(min(windows[t] + 2, int(lengths[idx].max()))):
            rf = np.array([rows[i]["r"][k] for i in idx if fail[i] and lengths[i] > k], float)
            rs = np.array([rows[i]["r"][k] for i in idx if not fail[i] and lengths[i] > k], float)
            d = rf[:, None] - rs[None, :]
            auc = float(((d > 0) + 0.5 * (d == 0)).mean()) if d.size else float("nan")
            mf, ms = (float(a.mean()) if len(a) else float("nan") for a in (rf, rs))
            res["profile"][t].append({"k": k, "fail": len(rf), "success": len(rs), "mean_fail": mf,
                                      "mean_success": ms, "auroc": auc})
            fmt4 = lambda v: "-" if np.isnan(v) else f"{v:.4f}"  # noqa: E731
            lines.append(f"| {t} | {k}{' (outside W_g)' if k >= windows[t] else ''} | {len(rf)} | {len(rs)} | "
                         f"{fmt4(mf)} | {fmt4(ms)} | {'-' if np.isnan(auc) else f'{auc:.3f}'} |")
    lines += ["", "| task | W_g | chunk of the window maximum: failures (counts for k = 0, 1, ...) | successes (counts) |", "|---|---|---|---|"]
    for t in sorted(set(task)):
        w = windows[t]
        counts = {}
        for name, sel in (("fail", fail), ("success", ~fail)):
            am = [int(np.argmax(rows[i]["r"][:w])) for i in np.where((task == t) & sel & (lengths >= w))[0]]
            counts[name] = np.bincount(am, minlength=w).tolist()
        res["argmax"][t] = counts
        lines.append(f"| {t} | {w} | {' '.join(map(str, counts['fail']))} | {' '.join(map(str, counts['success']))} |")

    # ---- post hoc: scores inside the fixed window that take the chunk index into account
    tasks = sorted(set(task))
    extra = {"max_t1": windowed([np.asarray(r["r"], float) for r in rows], np.max, "fixed", w_task)[0],
             "mean_t1": windowed([np.asarray(r["r"], float) for r in rows], np.mean, "fixed", w_task)[0],
             **time_aware_scores(rows, task, fail, windows)}
    res["time_aware"] = {}
    lines += ["", "post hoc (defined after the per-chunk tables of the registered Mixed data were seen); same-task, fixed W_g:", "",
              "| score | " + " | ".join(tasks) + " | all tasks (same-task pairs) |", "|---|" + "---|" * (len(tasks) + 1)]
    for name, score in extra.items():
        keep = ~np.isnan(score)
        cells, by_task = [], {}
        for t in tasks:
            _, _, m, pairs = pair_matrices(score, fail, task, keep & (task == t), True)
            by_task[t] = auroc_pairs(m, pairs)
            cells.append("-" if np.isnan(by_task[t]) else f"{by_task[t]:.3f}")
        f, s_, m, pairs = pair_matrices(score, fail, task, keep, True)
        value, lo, hi = auroc_pairs(m, pairs), float("nan"), float("nan")
        if weights is not None and pairs.sum():
            v = auroc_pairs(m, pairs, weights[True][:, f], weights[True][:, s_])
            v = v[~np.isnan(v)]
            if len(v):
                lo, hi = (float(x) for x in np.percentile(v, [2.5, 97.5]))
        res["time_aware"][name] = {"auroc": value, "ci": (lo, hi), "pairs": int(pairs.sum()), "by_task": by_task}
        total = "-" if np.isnan(value) else f"{value:.3f}" + ("" if np.isnan(lo) else f" [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {name}{' (reference)' if name in SCORES else ''} | " + " | ".join(cells) + f" | {total} |")
    return lines, res


def load_rows(root):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*", "ep_*.npz"))):
        m, s = episode_series(f)
        if s is not None:
            rows.append({"task": m["task"], "seed": m["seed"], "fail": not m["success"], **s})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True, metavar="LABEL=DIR",
                    help="scenario directory holding <task>/ep_*.npz; repeat for several scenarios")
    ap.add_argument("--windows", default="", help="override W per task, e.g. stamp_seal=6,open_microwave=10")
    ap.add_argument("--n_boot", type=int, default=2000, help="0 = no bootstrap CI")
    ap.add_argument("--n_noise", type=int, default=200)
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--out", default=None, help="write the tables (markdown) here; a .json with all numbers goes next to it")
    a = ap.parse_args()
    windows = parse_windows(a.windows)
    lines, results = ["# Evaluation pitfalls (D2, exploratory)", ""], {}
    for item in a.root:
        label, _, root = item.partition("=")
        if not root:
            label, root = os.path.basename(os.path.normpath(item)), item
        rows = load_rows(root)
        if not rows:
            raise SystemExit(f"no episodes with at least 3 chunks under {root}")
        sec, results[label] = analyse(rows, windows, a.n_boot, a.n_noise, kmax=a.kmax)
        lines += [f"## {label}", ""] + sec + [""]
    print("\n".join(lines))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump({"windows": {k: int(v) for k, v in windows.items()}, "results": results}, f)


if __name__ == "__main__":
    main()
