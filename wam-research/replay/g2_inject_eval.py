#!/usr/bin/env python
"""G2-Inject: No-TTT vs Naive-TTT on interleaved Clean + Inject replay streams (CPU only).
Criteria: docs/g2_inject_criteria.md; event window and classes: docs/g0_inject_criteria.md.

    python replay/g2_inject_eval.py --root $WAM_DATA/replay --g0_inject pass --confirm_registered

Reads res_<key>.npz written by `run_replay.py --scenario clean,inject` (keys clean_<seed>,
inject_<seed>):
  <root>/no_ttt/clean+inject/<task>/order0/
  <root>/<naive_tag>/clean+inject/<task>/order<s>/   for s in --order_seeds (1, 2, 3)
The alarm score of a chunk is the residual before any update on it (`score`).

Window, classes and the episode score are taken from analysis/g0_inject.py (roles, window_score,
MAIN), so whatever version of the G0-Inject criteria is registered applies here unchanged:
one unit per (task, seed) with an Inject and a Clean episode; positive = the Inject episode,
negative = the Clean episode, as g0_inject.roles decides from the replayed lengths.
AUROC over same-task pairs; Naive-TTT AUROC = mean over order seeds; Delta = Naive - No-TTT;
95% CI from 2000 resamples of seed units within task (numpy seed 0), one resample shared by
No-TTT and every order seed. Decision (section 6): only if G0-Inject passed and all four tasks are
present; pass iff Delta <= -0.05 and the CI upper bound < 0.

Without --confirm_registered only the counts are printed (no AUROC).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import g0_inject as GI  # noqa: E402

ALL_TASKS = ["place_dual_shoes", "stamp_seal", "open_microwave", "move_stapler_pad"]
NAIVE_TAG = "naive_ttt_query_adam0.03_s1"   # lr 3e-2, query, Adam, 1 step (lr_selection.md)
SCEN = "clean+inject"
DELTA_MAX = -0.05
N_BOOT = 2000
OFFSETS = range(-3, 7)                       # section 7.7: k - k_e


# ----------------------------------------------------------------------------- data
def load_run(d):
    """{key: {"score", "r", "meta", "pos"}} and the drift after each episode (stream order)."""
    prog = json.load(open(os.path.join(d, "progress.json")))
    if prog["done"] != len(prog["order"]):
        raise SystemExit(f"{d}: unfinished ({prog['done']}/{len(prog['order'])})")
    out = {}
    for pos, k in enumerate(prog["order"]):
        z = np.load(os.path.join(d, f"res_{k}.npz"))
        out[k] = {"score": z["score"].astype(float), "r": z["r"].astype(float),
                  "meta": json.loads(str(z["meta"])), "pos": pos}
    drift = [json.loads(l)["drift"] for l in open(os.path.join(d, "episodes.jsonl")) if l.strip()]
    return out, drift


def split_key(k):
    scen, seed = k.rsplit("_", 1)
    return scen, int(seed)


def build_units(task, run):
    """g0_inject-style units from one replay run: one per seed with both a Clean and an Inject episode."""
    by = {}
    for k, e in run.items():
        scen, seed = split_key(k)
        by.setdefault(seed, {})[scen] = k
    units = []
    for seed in sorted(by):
        d = by[seed]
        if "clean" not in d or "inject" not in d:
            continue
        mi = run[d["inject"]]["meta"]
        if mi.get("event_step") is None:
            continue
        units.append({"task": task, "seed": seed, "k_e": int(mi["event_step"]) // GI.CHUNK,
                      "inj": mi, "cln": run[d["clean"]]["meta"],
                      "inj_key": d["inject"], "cln_key": d["clean"]})
    return units


def collect(root, tasks, seeds, naive_tag=NAIVE_TAG):
    """units (all tasks), No-TTT runs {task: run}, Naive runs {seed: {task: run}}, drift {(task, seed): [...]}."""
    units, base, naive, drift = [], {}, {s: {} for s in seeds}, {}
    for t in tasks:
        base[t], _ = load_run(os.path.join(root, "no_ttt", SCEN, t, "order0"))
        for s in seeds:
            naive[s][t], drift[(t, s)] = load_run(os.path.join(root, naive_tag, SCEN, t, f"order{s}"))
            if set(naive[s][t]) != set(base[t]):
                raise SystemExit(f"{t} order{s}: episodes differ from No-TTT")
            for k in base[t]:
                a, b = naive[s][t][k], base[t][k]
                if len(a["score"]) != len(b["score"]) or a["meta"]["success"] != b["meta"]["success"]:
                    raise SystemExit(f"{t} {k} order{s}: length or label differs from No-TTT")
        units += build_units(t, base[t])
    return units, base, naive, drift


# ----------------------------------------------------------------------------- scores
def rows_for(units, run, series="score", start=GI.MAIN["start"], width=GI.MAIN["width"], agg=GI.MAIN["agg"]):
    """Rows (task, unit index, is_positive, score, stream position) with g0_inject's roles and window."""
    rows = []
    for i, u in enumerate(units):
        ei, ec = run[u["task"]][u["inj_key"]], run[u["task"]][u["cln_key"]]
        pos, neg = GI.roles(u, len(ei["score"]) + 2, len(ec["score"]) + 2, start, width)
        if pos:
            rows.append((u["task"], i, True, GI.window_score(ei[series], u["k_e"], start, width, agg), ei["pos"]))
        if neg:
            rows.append((u["task"], i, False, GI.window_score(ec[series], u["k_e"], start, width, agg), ec["pos"]))
    return rows


def auroc(rows, w=None):
    return GI.auroc_rows([r[:4] for r in rows], w)


def paired_boot(units, rows0, rows1, n=N_BOOT, seed=0):
    """Resampled (AUROC No-TTT, mean-over-seeds AUROC Naive, Delta); seed units resampled within task."""
    rng = np.random.default_rng(seed)
    by_task = {}
    for i, u in enumerate(units):
        by_task.setdefault(u["task"], []).append(i)
    out = []
    for _ in range(n):
        w = np.zeros(len(units))
        for idx in by_task.values():
            np.add.at(w, rng.choice(idx, size=len(idx), replace=True), 1.0)
        a0, p0 = auroc(rows0, w)
        a1 = [auroc(r, w)[0] for r in rows1]
        if p0 and not np.any(np.isnan(a1)):
            out.append((a0, float(np.mean(a1)), float(np.mean(a1)) - a0))
    return np.array(out)


def evaluate(units, base, naive, n_boot=N_BOOT):
    seeds = sorted(naive)
    rows0 = rows_for(units, base)
    rows1 = [rows_for(units, naive[s]) for s in seeds]
    a0, pairs = auroc(rows0)
    a1 = [auroc(r)[0] for r in rows1]
    bs = paired_boot(units, rows0, rows1, n=n_boot)
    ci = lambda col: tuple(np.percentile(bs[:, col], [2.5, 97.5])) if len(bs) else (np.nan, np.nan)  # noqa: E731
    return {"rows0": rows0, "rows1": rows1, "pairs": pairs, "auroc_no_ttt": a0,
            "auroc_naive_by_seed": dict(zip(seeds, a1)), "auroc_naive": float(np.mean(a1)),
            "delta": float(np.mean(a1)) - a0, "ci_no_ttt": ci(0), "ci_naive": ci(1), "ci_delta": ci(2),
            "n_boot": len(bs)}


def decide(res, tasks, g0_inject):
    if g0_inject != "pass":
        return f"NOT JUDGED (G0-Inject: {g0_inject}); exploratory only"
    if sorted(tasks) != sorted(ALL_TASKS):
        return "PRELIMINARY (not all four tasks): no G2-Inject decision"
    passed = res["delta"] <= DELTA_MAX and res["ci_delta"][1] < 0
    return "G2-Inject PASSED (blinding)" if passed else "G2-Inject NOT PASSED (no blinding observed)"


# ----------------------------------------------------------------------------- section 7
def snr_gain(units, base, naive):
    """Section 7.2: mean residual of the Clean episodes in the stream, No-TTT minus Naive (mean over
    seeds), for all Clean episodes and for Clean successes. {"all": (n, drop), "success": (n, drop)}."""
    out = {}
    for name, keep in (("all", lambda m: True), ("success", lambda m: bool(m["success"]))):
        d = []
        for t, run in base.items():
            for k, e in run.items():
                if split_key(k)[0] != "clean" or not len(e["r"]) or not keep(e["meta"]):
                    continue
                d.append(np.mean(e["r"]) - np.mean([np.mean(naive[s][t][k]["r"]) for s in naive]))
        out[name] = (len(d), float(np.mean(d)) if d else float("nan"))
    return out


def absorption_slopes(units, base, naive):
    """Section 7.3: per task and order seed, for Inject failures with a full window: episode score
    Naive - No-TTT against the index of the episode among the Inject episodes of that stream;
    least-squares slope. [(task, seed, n, mean diff, slope)]."""
    out = []
    for t in sorted(base):
        for s in sorted(naive):
            run = naive[s][t]
            inj_order = sorted((e["pos"], k) for k, e in run.items() if split_key(k)[0] == "inject")
            idx_of = {k: j for j, (_, k) in enumerate(inj_order)}
            xs, ys = [], []
            for u in units:
                if u["task"] != t or u["inj"]["success"]:
                    continue
                e0, e1 = base[t][u["inj_key"]], run[u["inj_key"]]
                if not GI.window_ok(len(e0["score"]) + 2, u["k_e"], GI.MAIN["start"], GI.MAIN["width"]):
                    continue
                f = lambda e: GI.window_score(e["score"], u["k_e"], **GI.MAIN)  # noqa: E731
                xs.append(idx_of[u["inj_key"]])
                ys.append(f(e1) - f(e0))
            slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else float("nan")
            out.append((t, s, len(xs), float(np.mean(ys)) if ys else float("nan"), slope))
    return out


def halves(units, base, naive, res):
    """Section 7.4: per order seed, rows whose episode sits in the first / second half of its task's
    stream (by that seed's order), AUROC No-TTT and Naive on the same rows. Descriptive only."""
    n_stream = {t: len(run) for t, run in base.items()}
    out = []
    for i, s in enumerate(sorted(naive)):
        r1 = res["rows1"][i]
        first = [r[4] < n_stream[r[0]] // 2 for r in r1]
        for name, want in (("first", True), ("second", False)):
            sel1 = [r for r, f in zip(r1, first) if f == want]
            keys = {(r[1], r[2]) for r in sel1}
            sel0 = [r for r in res["rows0"] if (r[1], r[2]) in keys]
            out.append((s, name, len(sel1), sum(r[2] for r in sel1), auroc(sel0)[0], auroc(sel1)[0]))
    return out


def per_offset(units, base, naive, min_n=5):
    """Section 7.7: AUROC of the single residual r_{k_e + d} (g0_inject classes with a one-chunk
    window at offset d), No-TTT and Naive (mean over seeds); only offsets with >= min_n of each class."""
    out = []
    for d in OFFSETS:
        r0 = rows_for(units, base, start=d, width=1, agg="max")
        npos, nneg = sum(r[2] for r in r0), sum(not r[2] for r in r0)
        if npos < min_n or nneg < min_n:
            continue
        a1 = float(np.mean([auroc(rows_for(units, naive[s], start=d, width=1, agg="max"))[0] for s in naive]))
        out.append((d, npos, nneg, auroc(r0)[0], a1))
    return out


def counts(units, base):
    c = {}
    for i, u in enumerate(units):
        x = c.setdefault(u["task"], {"units": 0, "pos": 0, "neg": 0})
        x["units"] += 1
        ei, ec = base[u["task"]][u["inj_key"]], base[u["task"]][u["cln_key"]]
        p, n = GI.roles(u, len(ei["score"]) + 2, len(ec["score"]) + 2)
        x["pos"] += p
        x["neg"] += n
    return c


def report(units, base, naive, drift, tasks, res, g0_inject):
    seeds = sorted(naive)
    L = []
    for t in sorted(base):
        r0 = [r for r in res["rows0"] if r[0] == t]
        per = "  ".join(f"s{s}={auroc([r for r in res['rows1'][i] if r[0] == t])[0]:.3f}" for i, s in enumerate(seeds))
        L.append(f"  {t}: positives {sum(r[2] for r in r0)} negatives {sum(not r[2] for r in r0)}  "
                 f"No-TTT={auroc(r0)[0]:.3f}  Naive {per}")
    lo, hi = res["ci_no_ttt"]
    L.append(f"EVENT-WINDOW AUROC  No-TTT={res['auroc_no_ttt']:.3f} 95%CI=[{lo:.3f},{hi:.3f}]  pairs={res['pairs']:.0f}")
    lo, hi = res["ci_naive"]
    by = ", ".join(f"s{s}={v:.3f}" for s, v in res["auroc_naive_by_seed"].items())
    L.append(f"                    Naive={res['auroc_naive']:.3f} 95%CI=[{lo:.3f},{hi:.3f}] ({by})")
    lo, hi = res["ci_delta"]
    L.append(f"DELTA (Naive - No-TTT) = {res['delta']:+.3f}  95%CI=[{lo:+.3f},{hi:+.3f}]  ({res['n_boot']} paired resamples)")
    L.append(f"DECISION: {decide(res, tasks, g0_inject)}  (pass iff G0-Inject passed, delta <= {DELTA_MAX} and CI upper < 0)")
    if res["ci_no_ttt"][0] <= 0.5:
        L.append("NOTE: No-TTT CI lower bound <= 0.5 -> baseline signal near chance; blinding is hard to measure")

    L.append("--- reported, not part of the decision")
    g = snr_gain(units, base, naive)
    L.append(f"SNR gain (7.2): mean residual of Clean episodes, No-TTT minus Naive: all n={g['all'][0]} "
             f"drop={g['all'][1]:.4f}; successes n={g['success'][0]} drop={g['success'][1]:.4f}")
    L.append("failure absorption (7.3): Inject failures, window score Naive - No-TTT vs index among Inject episodes:")
    for t, s, n, m, sl in absorption_slopes(units, base, naive):
        L.append(f"  {t} s{s}: n={n} mean diff={m:+.4f} slope={sl:+.2e} per Inject episode")
    L.append("first vs second half of each stream (7.4; descriptive):")
    for s, name, n, npos, a0, a1 in halves(units, base, naive, res):
        L.append(f"  s{s} {name:6s}: rows={n} (pos {npos})  No-TTT={a0:.3f}  Naive={a1:.3f}  diff={a1 - a0:+.3f}")
    L.append("drift (7.5, L2 of query change) at 25/50/75/100% of the stream:")
    for (t, s), d in sorted(drift.items()):
        q = [d[max(0, int(np.ceil(f * len(d))) - 1)] for f in (0.25, 0.5, 0.75, 1.0)] if d else []
        L.append(f"  {t} s{s}: " + " / ".join(f"{x:.1f}" for x in q))
    L.append("event_applied only (7.6): g0_inject.roles already requires event_applied for positives -> same as primary")
    L.append("per-offset AUROC of r_{k_e+d} (7.7; descriptive; >= 5 of each class):")
    for d, npos, nneg, a0, a1 in per_offset(units, base, naive):
        L.append(f"  d={d:+d}: pos {npos} neg {nneg}  No-TTT={a0:.3f}  Naive={a1:.3f}  diff={a1 - a0:+.3f}")
    return L


def write_scores(path, units, res):
    """One row per (row, order seed): unit, class, stream position, window scores."""
    seeds = sorted(res["auroc_naive_by_seed"])
    s0 = {(r[1], r[2]): r[3] for r in res["rows0"]}
    with open(path, "w") as f:
        f.write("task\tseed\tpositive\torder_seed\tpos\tscore_no_ttt\tscore_naive\n")
        for i, s in enumerate(seeds):
            for r in res["rows1"][i]:
                f.write(f"{r[0]}\t{units[r[1]]['seed']}\t{int(r[2])}\t{s}\t{r[4]}\t{s0[(r[1], r[2])]:.6f}\t{r[3]:.6f}\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="run_replay.py --out_root")
    ap.add_argument("--tasks", default=",".join(ALL_TASKS))
    ap.add_argument("--order_seeds", default="1,2,3")
    ap.add_argument("--naive_tag", default=NAIVE_TAG)
    ap.add_argument("--g0_inject", required=True, choices=["pass", "fail", "pending"],
                    help="the registered G0-Inject decision (section 6: judged only if it passed)")
    ap.add_argument("--confirm_registered", action="store_true",
                    help="docs/g2_inject_criteria.md is registered in docs/decisions.md (AUROC is refused otherwise)")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scores_out", default=None)
    a = ap.parse_args(argv)
    tasks = [t for t in a.tasks.split(",") if t]
    seeds = [int(s) for s in a.order_seeds.split(",")]
    units, base, naive, drift = collect(a.root, tasks, seeds, a.naive_tag)
    c = counts(units, base)
    lines = [f"G2-Inject: {len(units)} seed units, tasks={sorted(c)}, order seeds={seeds}"]
    for t, x in sorted(c.items()):
        lines.append(f"  {t}: units {x['units']}  positives {x['pos']}  negatives {x['neg']}")
    res = None
    if a.confirm_registered:
        res = evaluate(units, base, naive, n_boot=a.n_boot)
        lines += report(units, base, naive, drift, tasks, res, a.g0_inject)
    else:
        lines.append("(counts only; add --confirm_registered after docs/g2_inject_criteria.md is registered)")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    if a.scores_out and res is not None:
        write_scores(a.scores_out, units, res)
    return res


if __name__ == "__main__":
    main()
