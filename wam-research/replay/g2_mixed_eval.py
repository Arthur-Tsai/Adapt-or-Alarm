#!/usr/bin/env python
"""G2-Mixed: No-TTT vs Naive-TTT on replay results (CPU only). Criteria: docs/g2_mixed_criteria.md.

    python replay/g2_mixed_eval.py --root $WAM_DATA/replay --scenario mixed --confirm_registered

Reads res_<key>.npz written by run_replay.py:
  <root>/no_ttt/<scenario>/<task>/order0/
  <root>/<naive_tag>/<scenario>/<task>/order<s>/   for s in --order_seeds
The alarm score of a chunk is the residual before any update on it (`score`).

Primary metric (section 5): same-task still-running AUROC, windows of g0_mixed_criteria.md 4.1,
episode score = max of the first W_g residuals, only episodes with >= W_g residuals.
Naive-TTT AUROC = mean over order seeds. Delta = Naive - No-TTT. 95% CI from 2000 paired resamples
(episodes resampled within task; one resample shared by No-TTT and every seed; numpy seed 0;
still-running filter applied after resampling). Decision (section 6): pass iff Delta <= -0.05 and
the CI upper bound < 0, and only when all four tasks are present.

Everything else printed (pooled AUROC, per task, per seed, residual means of successes and
failures, drift, first vs second half of each stream, per-chunk AUROC) is reported but not part of
the decision (section 7). --scores_out writes every episode's window score with its stream position (section 7.6).

AUROC on perturbed scenarios is refused without --confirm_registered: pass it only after A and C
have agreed to docs/g2_mixed_criteria.md (its header rule).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
from g0 import W as G0_WINDOW, auroc  # noqa: E402
from g0_same_task import DEFAULT_WINDOWS, within_task  # noqa: E402

ALL_TASKS = ["place_dual_shoes", "stamp_seal", "open_microwave", "move_stapler_pad"]
NAIVE_TAG = "naive_ttt_query_adam0.03_s1"   # lr 3e-2, query, Adam, 1 step (lr_selection.md)
DELTA_MAX = -0.05
N_BOOT = 2000


def load_run(d):
    """{key: {"score", "r", "success", "task", "pos"}} plus the final drift; pos = place in the stream."""
    prog = json.load(open(os.path.join(d, "progress.json")))
    keys = prog["order"][:prog["done"]]
    if prog["done"] != len(prog["order"]):
        raise SystemExit(f"{d}: unfinished ({prog['done']}/{len(prog['order'])})")
    out = {}
    for k in keys:
        z = np.load(os.path.join(d, f"res_{k}.npz"))
        meta = json.loads(str(z["meta"]))
        out[k] = {"score": z["score"].astype(float), "r": z["r"].astype(float),
                  "success": bool(meta["success"]), "task": meta.get("task"), "pos": keys.index(k)}
    drift = [json.loads(l)["drift"] for l in open(os.path.join(d, "episodes.jsonl")) if l.strip()]
    return out, (drift[-1] if drift else float("nan"))


def collect(root, scenario, tasks, seeds, naive_tag=NAIVE_TAG):
    """Aligned arrays over all episodes of all tasks: task, fail, No-TTT series, Naive series per seed."""
    task, fail, base, naive, keys = [], [], [], {s: [] for s in seeds}, []
    drift = {}
    for t in tasks:
        b, _ = load_run(os.path.join(root, "no_ttt", scenario, t, "order0"))
        runs = {}
        for s in seeds:
            runs[s], drift[(t, s)] = load_run(os.path.join(root, naive_tag, scenario, t, f"order{s}"))
            if set(runs[s]) != set(b):
                raise SystemExit(f"{t} order{s}: episodes differ from No-TTT")
        for k in sorted(b):
            for s in seeds:
                if len(runs[s][k]["score"]) != len(b[k]["score"]) or runs[s][k]["success"] != b[k]["success"]:
                    raise SystemExit(f"{t} {k} order{s}: length or label differs from No-TTT")
            task.append(t)
            fail.append(not b[k]["success"])
            keys.append(k)
            base.append(b[k])
            for s in seeds:
                naive[s].append(runs[s][k])
    return np.array(task), np.array(fail, bool), keys, base, naive, drift


def window_scores(eps, task, windows):
    """(score, keep): max of the first W_g scores; keep = still running (>= W_g residuals)."""
    w = np.array([windows[t] for t in task])
    keep = np.array([len(e["score"]) >= wi for e, wi in zip(eps, w)])
    score = np.array([np.max(e["score"][:wi]) if k else np.nan for e, wi, k in zip(eps, w, keep)])
    return score, keep


def pooled_scores(eps):
    """g0.py's episode score: max over k = 0..10 (fewer if the episode is shorter); nan if empty."""
    return np.array([np.max(e["score"][:G0_WINDOW]) if len(e["score"]) else np.nan for e in eps])


def paired_boot(task, fail, keep, s_base, s_naive, n=N_BOOT, seed=0):
    """Resampled (AUROC No-TTT, mean-over-seeds AUROC Naive, Delta), one resample shared by all."""
    rng = np.random.default_rng(seed)
    idx_by_task = [np.where(task == t)[0] for t in np.unique(task)]
    out = []
    for _ in range(n):
        w = np.zeros(len(task))
        for idx in idx_by_task:
            np.add.at(w, rng.choice(idx, size=len(idx), replace=True), 1.0)
        a0, p0 = within_task(s_base[keep], fail[keep], task[keep], w[keep])
        a1 = [within_task(s[keep], fail[keep], task[keep], w[keep])[0] for s in s_naive]
        if p0 and not np.any(np.isnan(a1)):
            out.append((a0, float(np.mean(a1)), float(np.mean(a1)) - a0))
    return np.array(out)


def halves(task, fail, keep, s0, s1, naive):
    """Section 7.6: per order seed, same-task still-running AUROC on the first and second half of
    each task's stream (positions < n/2 vs >= n/2 in that seed's order), No-TTT on the same episodes.
    Descriptive only: [(seed, half, n_kept, n_fail, AUROC No-TTT, AUROC Naive)]."""
    out = []
    for i, s in enumerate(sorted(naive)):
        pos = np.array([e["pos"] for e in naive[s]])
        n_t = {t: int((task == t).sum()) for t in np.unique(task)}
        first = np.array([p < n_t[t] // 2 for p, t in zip(pos, task)])
        for name, h in (("first", first), ("second", ~first)):
            m = keep & h
            a0 = within_task(s0[m], fail[m], task[m])[0]
            a1 = within_task(s1[i][m], fail[m], task[m])[0]
            out.append((s, name, int(m.sum()), int(fail[m].sum()), a0, a1))
    return out


def per_chunk(task, fail, base, naive, min_n=5):
    """Section 7.7: per task and chunk k, AUROC of the single residual score r_k among the episodes
    that still have r_k, No-TTT and Naive (mean over order seeds). Only chunks with >= min_n failures
    and >= min_n successes. Descriptive only: [(task, k, n_fail, n_succ, AUROC No-TTT, AUROC Naive)]."""
    seeds = sorted(naive)
    out = []
    for t in sorted(set(task)):
        idx = np.where(task == t)[0]
        K = max(len(base[i]["score"]) for i in idx)
        for k in range(K):
            m = np.array([i for i in idx if len(base[i]["score"]) > k])
            f = fail[m]
            if f.sum() < min_n or (~f).sum() < min_n:
                continue
            a0 = auroc(f, np.array([base[i]["score"][k] for i in m]))
            a1 = float(np.mean([auroc(f, np.array([naive[s][i]["score"][k] for i in m])) for s in seeds]))
            out.append((t, k, int(f.sum()), int((~f).sum()), a0, a1))
    return out


def evaluate(task, fail, base, naive, windows, n_boot=N_BOOT):
    seeds = sorted(naive)
    s0, keep = window_scores(base, task, windows)
    s1 = [window_scores(naive[s], task, windows)[0] for s in seeds]
    a0 = within_task(s0[keep], fail[keep], task[keep])[0]
    a1 = [within_task(s[keep], fail[keep], task[keep])[0] for s in s1]
    delta = float(np.mean(a1)) - a0
    bs = paired_boot(task, fail, keep, s0, s1, n=n_boot)
    ci = lambda col: tuple(np.percentile(bs[:, col], [2.5, 97.5]))  # noqa: E731
    return {"auroc_no_ttt": a0, "auroc_naive_by_seed": dict(zip(seeds, a1)), "auroc_naive": float(np.mean(a1)),
            "delta": delta, "ci_delta": ci(2), "ci_no_ttt": ci(0), "ci_naive": ci(1), "n_boot": len(bs),
            "keep": keep, "s0": s0, "s1": s1}


def decide(res, tasks):
    complete = sorted(tasks) == sorted(ALL_TASKS)
    passed = res["delta"] <= DELTA_MAX and res["ci_delta"][1] < 0
    if not complete:
        return "PRELIMINARY (not all four tasks): no G2-Mixed decision"
    return "G2-Mixed PASSED (blinding)" if passed else "G2-Mixed NOT PASSED (no blinding observed)"


def report(task, fail, keys, base, naive, drift, windows, tasks, res):
    seeds = sorted(naive)
    L = [f"{len(task)} episodes, {int(fail.sum())} failures, tasks={sorted(set(task))}, order seeds={seeds}"]
    keep = res["keep"]
    for t in sorted(set(task)):
        m = (task == t) & keep
        per = "  ".join(f"s{s}={auroc(fail[m], res['s1'][i][m]):.3f}" for i, s in enumerate(seeds))
        L.append(f"  {t}: W={windows[t]} still running {int(m.sum())}/{int((task == t).sum())} "
                 f"(fail {int(fail[m].sum())})  No-TTT={auroc(fail[m], res['s0'][m]):.3f}  Naive {per}")
    lo, hi = res["ci_no_ttt"]
    L.append(f"SAME-TASK STILL-RUNNING  No-TTT AUROC={res['auroc_no_ttt']:.3f} 95%CI=[{lo:.3f},{hi:.3f}]")
    lo, hi = res["ci_naive"]
    by = ", ".join(f"s{s}={v:.3f}" for s, v in res["auroc_naive_by_seed"].items())
    L.append(f"                         Naive AUROC={res['auroc_naive']:.3f} 95%CI=[{lo:.3f},{hi:.3f}] ({by})")
    lo, hi = res["ci_delta"]
    L.append(f"DELTA (Naive - No-TTT) = {res['delta']:+.3f}  95%CI=[{lo:+.3f},{hi:+.3f}]  ({res['n_boot']} paired resamples)")
    L.append(f"DECISION: {decide(res, tasks)}  (pass iff delta <= {DELTA_MAX} and CI upper < 0)")
    if res["ci_no_ttt"][0] <= 0.5:
        L.append("NOTE: No-TTT CI lower bound <= 0.5 -> baseline signal near chance; blinding is hard to measure")

    L.append("--- reported, not part of the decision")
    p0 = pooled_scores(base)
    ok = ~np.isnan(p0)
    p1 = [pooled_scores(naive[s]) for s in seeds]
    a1 = np.mean([auroc(fail[ok], p[ok]) for p in p1])
    L.append(f"pooled (g0.py window) No-TTT={auroc(fail[ok], p0[ok]):.3f}  Naive(mean of seeds)={a1:.3f}  "
             f"delta={a1 - auroc(fail[ok], p0[ok]):+.3f}")
    mr0 = np.array([np.mean(e["r"]) if len(e["r"]) else np.nan for e in base])
    mr1 = np.mean([[np.mean(e["r"]) if len(e["r"]) else np.nan for e in naive[s]] for s in seeds], axis=0)
    for name, m in (("success", ~fail), ("failure", fail)):
        L.append(f"mean residual {name:7s}: No-TTT={np.nanmean(mr0[m]):.4f}  Naive={np.nanmean(mr1[m]):.4f}  "
                 f"drop={np.nanmean(mr0[m] - mr1[m]):.4f}")
    L.append("  (drop on successes = SNR-gain side, drop on failures = failure-absorption side)")
    L.append("first vs second half of each stream (descriptive; Naive minus No-TTT on the same episodes):")
    for s, name, n, nf, a0, a1 in halves(task, fail, keep, res["s0"], res["s1"], naive):
        L.append(f"  s{s} {name:6s}: n={n} (fail {nf})  No-TTT={a0:.3f}  Naive={a1:.3f}  diff={a1 - a0:+.3f}")
    L.append("per-chunk AUROC of r_k (descriptive; episodes that still have r_k; >= 5 of each class):")
    for t, k, nf, ns, a0, a1 in per_chunk(task, fail, base, naive):
        L.append(f"  {t} k={k:2d}: fail {nf} succ {ns}  No-TTT={a0:.3f}  Naive={a1:.3f}  diff={a1 - a0:+.3f}")
    L.append("final drift (L2 of query change): " + ", ".join(f"{t} s{s}={d:.1f}" for (t, s), d in sorted(drift.items())))
    return L


def write_scores(path, task, fail, keys, naive, res):
    """One row per episode and order seed: stream position and window scores (for the figure, 7.6)."""
    with open(path, "w") as f:
        f.write("task\tkey\tfail\tstill_running\torder_seed\tpos\tscore_no_ttt\tscore_naive\n")
        for i, s in enumerate(sorted(naive)):
            for j in range(len(task)):
                f.write(f"{task[j]}\t{keys[j]}\t{int(fail[j])}\t{int(res['keep'][j])}\t{s}\t"
                        f"{naive[s][j]['pos']}\t{res['s0'][j]:.6f}\t{res['s1'][i][j]:.6f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="run_replay.py --out_root")
    ap.add_argument("--scenario", default="mixed")
    ap.add_argument("--tasks", default=",".join(ALL_TASKS))
    ap.add_argument("--order_seeds", default="0,1,2")
    ap.add_argument("--naive_tag", default=NAIVE_TAG)
    ap.add_argument("--confirm_registered", action="store_true",
                    help="A and C have agreed to docs/g2_mixed_criteria.md (required for perturbed scenarios)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scores_out", default=None, help="TSV of per-episode window scores and stream positions")
    a = ap.parse_args()
    if a.scenario != "clean" and not a.confirm_registered:
        raise SystemExit("[g2] refusing AUROC on a perturbed scenario: docs/g2_mixed_criteria.md says no AUROC "
                         "before A and C agree. Pass --confirm_registered after they have.")
    tasks = [t for t in a.tasks.split(",") if t]
    seeds = [int(s) for s in a.order_seeds.split(",")]
    task, fail, keys, base, naive, drift = collect(a.root, a.scenario, tasks, seeds, a.naive_tag)
    res = evaluate(task, fail, base, naive, DEFAULT_WINDOWS)
    lines = report(task, fail, keys, base, naive, drift, DEFAULT_WINDOWS, tasks, res)
    print("\n".join(lines))
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(lines) + "\n")
    if a.scores_out:
        write_scores(a.scores_out, task, fail, keys, naive, res)


if __name__ == "__main__":
    main()
