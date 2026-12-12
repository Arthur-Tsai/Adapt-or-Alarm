"""Apply the pre-registered lr selection rule (replay/lr_selection.md) to finished runs.

    python replay/lr_select_eval.py --root $WAM_DATA/replay_lrsel

Reads res_<key>.npz of the No-TTT run and every naive_ttt_query_adam<lr>_s1 run on
move_stapler_pad Clean (the 40 validation episodes) and prints gain, divergence and the choice.
Residuals only; no AUROC or success label is used.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

CANDIDATES = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
MIN_GAIN = 0.005
WITHIN = 0.9


def load_run(d):
    order = json.load(open(os.path.join(d, "progress.json")))
    keys = order["order"][:order["done"]]
    out = {}
    for k in keys:
        z = np.load(os.path.join(d, f"res_{k}.npz"))
        out[k] = {"r": float(np.nanmean(z["r"])) if len(z["r"]) else np.nan,
                  "finite": bool(np.all(np.isfinite(z["losses"]))) and bool(np.all(np.isfinite(z["r"])))}
    return keys, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="move_stapler_pad")
    a = ap.parse_args()
    sub = os.path.join("clean", a.task, "order0")
    keys, base = load_run(os.path.join(a.root, "no_ttt", sub))
    assert len(keys) == 40, f"No-TTT run has {len(keys)} episodes, expected 40"

    rows = []
    for d in sorted(glob.glob(os.path.join(a.root, "naive_ttt_query_adam*_s1", sub))):
        lr = float(re.search(r"adam([0-9.e+-]+)_s1", d).group(1))
        ks, run = load_run(d)
        if ks != keys:
            print(f"skip lr={lr:g}: {len(ks)} episodes or different order")
            continue
        g = np.array([base[k]["r"] - run[k]["r"] for k in keys])
        finite = all(run[k]["finite"] for k in keys)
        last10 = float(np.nanmean(g[30:]))
        rows.append({"lr": lr, "gain": float(np.nanmean(g)), "gain_last10": last10,
                     "gain_first10": float(np.nanmean(g[:10])), "finite": finite,
                     "diverged": (not finite) or last10 <= 0})

    print(f"No-TTT mean residual (40 ep): {np.nanmean([base[k]['r'] for k in keys]):.4f}")
    print(f"{'lr':>7} {'gain':>8} {'first10':>8} {'last10':>8} finite diverged")
    for r in sorted(rows, key=lambda r: r["lr"]):
        print(f"{r['lr']:>7g} {r['gain']:>8.4f} {r['gain_first10']:>8.4f} {r['gain_last10']:>8.4f} "
              f"{str(r['finite']):>6} {r['diverged']}")
    missing = [c for c in CANDIDATES if not any(np.isclose(c, r["lr"]) for r in rows)]
    if missing:
        print(f"missing candidates: {missing}; no choice made")
        return
    ok = [r for r in rows if not r["diverged"]]
    gmax = max((r["gain"] for r in ok), default=None)
    if gmax is None or gmax < MIN_GAIN:
        print(f"no effect (g_max={gmax}); per section 7, return to the team")
        return
    pick = min((r for r in ok if r["gain"] >= WITHIN * gmax), key=lambda r: r["lr"])
    print(f"g_max={gmax:.4f}; chosen lr = {pick['lr']:g} (gain {pick['gain']:.4f})")


if __name__ == "__main__":
    main()
