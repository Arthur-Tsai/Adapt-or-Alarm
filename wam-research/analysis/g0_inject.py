#!/usr/bin/env python
"""G0-Inject (CPU only): does the No-TTT residual detect an injected physical event, beyond the
change of the image itself? Decision criteria: docs/g0_inject_criteria.md (pre-registered).

  r_k   = 1 - mean_patch cos(pred_t1[k], feat[k+2])          (as in g0.py)
  nov_k = 1 - mean_patch cos(feat[k], feat[k+2])             ("the image does not change")
  k_e   = floor(event_step / 16); a Clean episode uses the event_step of the Inject episode
          with the same seed
  window: r_{k_e-1}, r_{k_e}, r_{k_e+1}   (r_{k_e-1} is the first residual whose prediction was
          made before the event and whose target frame already shows it)
  score = max over the window (novelty: the same window of nov)
  positives = Inject episodes that failed, had the event applied, and whose same-seed Clean
              episode succeeded (the event turned a success into a failure; this also drops
              events without effect, where the Inject run equals the Clean run);
  negatives = Clean episodes of the same task that succeeded; both need the full window.
  AUROC over same-task pairs (g0_same_task.within_task); 95% CI from 2000 resamples of seeds
  within task (a seed brings its Inject and its Clean episode), the same resamples for residual,
  novelty and their difference.
  Pass iff AUROC(residual) >= 0.75 with CI low > 0.5 AND AUROC(residual) - AUROC(novelty) >= 0.05
  with CI low > 0.

Without --confirm_registered only the counts of section 4-5 are printed, from episodes.jsonl
(no feature file is opened, no residual is computed).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g0_same_task import episode_series, within_task  # noqa: E402

CHUNK = 16
MAIN = dict(start=-1, width=3, agg="max")  # window relative to k_e
AUROC_MIN, MARGIN_MIN = 0.75, 0.05
MIN_POS = MIN_NEG = 40


# ----------------------------------------------------------------------------- data
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_units(clean_root, inject_root):
    """One unit per (task, seed) present in both roots: the Inject and the Clean record."""
    units = []
    for task in sorted(os.listdir(inject_root)):
        ij = os.path.join(inject_root, task, "episodes.jsonl")
        cj = os.path.join(clean_root, task, "episodes.jsonl")
        if not (os.path.exists(ij) and os.path.exists(cj)):
            continue
        clean = {r["seed"]: r for r in read_jsonl(cj)}
        for r in read_jsonl(ij):
            c = clean.get(r["seed"])
            if c is None or r.get("event_step") is None:
                continue
            units.append({"task": task, "seed": r["seed"], "k_e": int(r["event_step"]) // CHUNK,
                          "inj": r, "cln": c,
                          "inj_path": os.path.join(inject_root, task, f"ep_{r['seed']}.npz"),
                          "cln_path": os.path.join(clean_root, task, f"ep_{r['seed']}.npz")})
    return units


def window_ok(n_frames, k_e, start, width):
    """True if r_{k_e+start} .. r_{k_e+start+width-1} all exist (r exists for k <= n_frames - 3)."""
    lo, hi = k_e + start, k_e + start + width - 1
    return lo >= 0 and hi <= n_frames - 3


def roles(u, n_inj=None, n_cln=None, start=MAIN["start"], width=MAIN["width"]):
    """(is_positive, is_negative) for a unit. n_* default to n_chunks from the records."""
    n_inj = u["inj"]["n_chunks"] if n_inj is None else n_inj
    n_cln = u["cln"]["n_chunks"] if n_cln is None else n_cln
    pos = (not u["inj"]["success"]) and bool(u["inj"].get("event_applied")) and \
        bool(u["cln"]["success"]) and window_ok(n_inj, u["k_e"], start, width)
    neg = bool(u["cln"]["success"]) and window_ok(n_cln, u["k_e"], start, width)
    return pos, neg


def counts(units):
    out = {}
    for u in units:
        c = out.setdefault(u["task"], dict(units=0, pos=0, neg=0, inj_success=0, cln_fail=0,
                                           not_applied=0, pos_cut=0, neg_cut=0, pos_cln_fail=0))
        c["units"] += 1
        pos, neg = roles(u)
        c["pos"] += pos
        c["neg"] += neg
        c["inj_success"] += bool(u["inj"]["success"])
        c["cln_fail"] += not u["cln"]["success"]
        c["not_applied"] += not u["inj"].get("event_applied")
        hit = (not u["inj"]["success"]) and bool(u["inj"].get("event_applied"))  # failed with the event applied
        c["pos_cln_fail"] += hit and not u["cln"]["success"]
        c["pos_cut"] += hit and bool(u["cln"]["success"]) and not pos
        c["neg_cut"] += bool(u["cln"]["success"]) and not neg
    return out


# ----------------------------------------------------------------------------- scores
def window_score(series, k_e, start, width, agg):
    lo = k_e + start
    w = np.asarray(series, float)[lo:lo + width]
    return float(np.max(w) if agg == "max" else np.mean(w))


def episode_rows(units, series_of, key, start, width, agg):
    """Rows (task, unit index, label, score) for one score; label True = positive (Inject failure)."""
    rows = []
    for i, u in enumerate(units):
        si, sc = series_of(u["inj_path"]), series_of(u["cln_path"])
        pos, neg = roles(u, None if si is None else len(si["r"]) + 2,
                         None if sc is None else len(sc["r"]) + 2, start, width)
        if pos and si is not None:
            rows.append((u["task"], i, True, window_score(key(si), u["k_e"], start, width, agg)))
        if neg and sc is not None:
            rows.append((u["task"], i, False, window_score(key(sc), u["k_e"], start, width, agg)))
    return rows


def auroc_rows(rows, unit_weight=None):
    if not rows:
        return float("nan"), 0.0
    task = np.array([r[0] for r in rows])
    lab = np.array([r[2] for r in rows], bool)
    s = np.array([r[3] for r in rows], float)
    w = None if unit_weight is None else np.array([unit_weight[r[1]] for r in rows], float)
    return within_task(s, lab, task, w)


def boot_paired(units, rows_a, rows_b, n=2000, seed=0):
    """Percentile CIs for A, B and A - B with seeds resampled within task (the same resamples)."""
    rng = np.random.default_rng(seed)
    by_task = {}
    for i, u in enumerate(units):
        by_task.setdefault(u["task"], []).append(i)
    va, vb, vd = [], [], []
    for _ in range(n):
        w = np.zeros(len(units))
        for idx in by_task.values():
            np.add.at(w, rng.choice(idx, size=len(idx), replace=True), 1.0)
        a, pa = auroc_rows(rows_a, w)
        b, pb = auroc_rows(rows_b, w)
        if pa and pb:
            va.append(a)
            vb.append(b)
            vd.append(a - b)
    ci = lambda v: tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))
    return ci(va), ci(vb), ci(vd), len(vd)


def paired_diff(rows):
    """{unit index: Inject window score - Clean window score} for the seeds whose Inject episode is
    a positive and whose Clean episode is a negative (reported only, section 7)."""
    pos = {r[1]: r[3] for r in rows if r[2]}
    neg = {r[1]: r[3] for r in rows if not r[2]}
    return {i: pos[i] - neg[i] for i in pos if i in neg}


def paired_summary(diff, tol=1e-6):
    """n, share of seeds where the Inject score is higher / the same (within tol), median difference."""
    v = np.array(list(diff.values()), float)
    if not len(v):
        return {"n": 0, "higher": float("nan"), "same": float("nan"), "median": float("nan")}
    return {"n": int(len(v)), "higher": float((v > tol).mean()), "same": float((np.abs(v) <= tol).mean()),
            "median": float(np.median(v))}


def decide(a_r, ci_r, diff, ci_d):
    c1 = a_r >= AUROC_MIN and ci_r[0] > 0.5
    c2 = diff >= MARGIN_MIN and ci_d[0] > 0
    return c1, c2, c1 and c2


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_root", required=True, help="Clean scenario dir holding <task>/")
    ap.add_argument("--inject_root", required=True, help="Inject scenario dir holding <task>/")
    ap.add_argument("--confirm_registered", action="store_true",
                    help="compute residuals and AUROC (only after docs/g0_inject_criteria.md is final)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    units = load_units(a.clean_root, a.inject_root)
    cnt = counts(units)
    lines = [f"G0-Inject: {len(units)} seed units, tasks={sorted(cnt)}"]
    for t, c in sorted(cnt.items()):
        lines.append(f"  {t}: units {c['units']}  positives {c['pos']} (window cut {c['pos_cut']}, "
                     f"same-seed Clean failed {c['pos_cln_fail']}, "
                     f"event not applied {c['not_applied']}, inject successes {c['inj_success']})  "
                     f"negatives {c['neg']} (window cut {c['neg_cut']}, clean failures {c['cln_fail']})")
    n_pos, n_neg = sum(c["pos"] for c in cnt.values()), sum(c["neg"] for c in cnt.values())
    prereq = n_pos >= MIN_POS and n_neg >= MIN_NEG
    lines.append(f"prerequisite (positives >= {MIN_POS}, negatives >= {MIN_NEG}): "
                 f"{n_pos} / {n_neg} -> {'MET' if prereq else 'NOT MET'}")
    if len(cnt) < 4:
        lines.append("fewer than 4 tasks: preliminary, no decision")

    result = {"counts": cnt, "prerequisite": prereq}
    if a.confirm_registered:
        cache = {}

        def series_of(path):
            if path not in cache:
                cache[path] = episode_series(path)[1] if os.path.exists(path) else None
            return cache[path]

        r_key, nov_key = (lambda e: e["r"]), (lambda e: e["nov"])
        rows_r = episode_rows(units, series_of, r_key, **MAIN)
        rows_n = episode_rows(units, series_of, nov_key, **MAIN)
        a_r, p_r = auroc_rows(rows_r)
        a_n, _ = auroc_rows(rows_n)
        ci_r, ci_n, ci_d, nb = boot_paired(units, rows_r, rows_n, n=a.n_boot)
        c1, c2, ok = decide(a_r, ci_r, a_r - a_n, ci_d)
        lines += [f"PRIMARY residual  AUROC={a_r:.3f}  95%CI=[{ci_r[0]:.3f},{ci_r[1]:.3f}]  pairs={p_r:.0f}",
                  f"        novelty   AUROC={a_n:.3f}  95%CI=[{ci_n[0]:.3f},{ci_n[1]:.3f}]",
                  f"        residual - novelty = {a_r - a_n:+.3f}  95%CI=[{ci_d[0]:+.3f},{ci_d[1]:+.3f}]  ({nb} resamples)",
                  f"condition 1 (AUROC >= {AUROC_MIN}, CI low > 0.5): {'MET' if c1 else 'NOT MET'}",
                  f"condition 2 (margin >= {MARGIN_MIN}, CI low > 0): {'MET' if c2 else 'NOT MET'}"]
        if not prereq:
            lines.append("G0-Inject: INCONCLUSIVE (prerequisite not met)")
        elif len(cnt) < 4:
            lines.append(f"G0-Inject (preliminary, not a decision): {'pass' if ok else 'fail'}")
        else:
            lines.append(f"G0-Inject decision: {'PASS' if ok else 'FAIL'}")

        # ---- reported, not part of the decision (section 7)
        lines.append("-- per task (residual / novelty)")
        for t in sorted(cnt):
            ar, _ = auroc_rows([r for r in rows_r if r[0] == t])
            an, _ = auroc_rows([r for r in rows_n if r[0] == t])
            lines.append(f"  {t}: {ar:.3f} / {an:.3f}")
        keep = [r for r in rows_r if r[0] != "open_microwave"], [r for r in rows_n if r[0] != "open_microwave"]
        lines.append(f"-- without open_microwave: residual {auroc_rows(keep[0])[0]:.3f}  "
                     f"novelty {auroc_rows(keep[1])[0]:.3f}")
        lines.append("-- window sensitivity (residual / novelty)")
        variants = [dict(start=-1, width=w, agg="max") for w in (1, 2, 4, 5)] + \
                   [dict(start=0, width=3, agg="max"), dict(start=-1, width=3, agg="mean"),
                    dict(start=-4, width=3, agg="max")]
        for v in variants:
            ar, pr = auroc_rows(episode_rows(units, series_of, r_key, **v))
            an, _ = auroc_rows(episode_rows(units, series_of, nov_key, **v))
            tag = " (pre-event control, expect ~0.5)" if v["start"] == -4 else ""
            lines.append(f"  start={v['start']:+d} W={v['width']} {v['agg']}: {ar:.3f} / {an:.3f}  pairs={pr:.0f}{tag}")
        al, _ = auroc_rows(episode_rows(units, series_of, lambda e: e["rl"], **MAIN))
        lines.append(f"-- pred_last residual (main window): {al:.3f}")
        lines.append("-- same-seed pairs: Inject positive minus its own Clean episode, same window")
        pre = dict(start=-4, width=3, agg="max")
        paired = {}
        for name, key in (("residual", r_key), ("novelty", nov_key)):
            m = paired_summary(paired_diff(rows_r if name == "residual" else rows_n))
            c = paired_summary(paired_diff(episode_rows(units, series_of, key, **pre)))
            paired[name] = {"main": m, "pre_event": c}
            lines.append(f"  {name}: main window n={m['n']}  higher in Inject {100 * m['higher']:.1f}%  "
                         f"median {m['median']:+.4f} | pre-event window n={c['n']}  identical "
                         f"{100 * c['same']:.1f}% (100% if the two runs agree before the event)")
        for t in sorted(cnt):
            m = paired_summary({i: v for i, v in paired_diff(rows_r).items() if units[i]["task"] == t})
            lines.append(f"  {t}: residual n={m['n']}  higher in Inject {100 * m['higher']:.1f}%  median {m['median']:+.4f}")
        result["paired"] = paired
        result.update(auroc_residual=a_r, ci_residual=ci_r, auroc_novelty=a_n, ci_novelty=ci_n,
                      diff=a_r - a_n, ci_diff=ci_d, cond1=c1, cond2=c2, passed=ok)
    else:
        lines.append("(counts only; add --confirm_registered after docs/g0_inject_criteria.md is final)")

    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return result


if __name__ == "__main__":
    main()
