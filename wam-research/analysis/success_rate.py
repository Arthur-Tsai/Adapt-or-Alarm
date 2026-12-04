#!/usr/bin/env python
"""Success rate per recording directory, from episodes.jsonl. CPU only.

  python analysis/success_rate.py <dir> [<dir> ...] [--baseline <clean dir>]

Each <dir> is searched recursively for episodes.jsonl (one row per directory that has one).
With --baseline, also reports the paired difference on the seeds both directories share
(every scenario uses the same seeds, so episodes are paired by seed).
"""
import argparse
import json
import math
import os
import random


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def load(dir_):
    """{seed: success} for one directory; the last line wins if a seed appears twice."""
    out = {}
    with open(os.path.join(dir_, "episodes.jsonl")) as f:
        for line in f:
            if line.strip():
                m = json.loads(line)
                out[int(m["seed"])] = bool(m["success"])
    return out


def find(roots):
    hits = []
    for root in roots:
        for d, _, files in os.walk(root):
            if "episodes.jsonl" in files:
                hits.append(d)
    return sorted(set(hits))


def paired_diff(a, b, n_boot=2000, seed=0):
    """Mean of (a - b) over shared seeds, with an episode-level bootstrap 95% CI."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    d = [int(a[s]) - int(b[s]) for s in seeds]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n_boot))
    return len(seeds), sum(d) / len(d), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--baseline", help="clean directory (or a root holding one per task) to compare against")
    a = ap.parse_args()

    base = {}
    if a.baseline:
        for d in find([a.baseline]):
            base[os.path.basename(d)] = load(d)  # keyed by task (the leaf directory name)

    print("dir\tn\tsuccess\trate\tci95_lo\tci95_hi\tpaired_n\tdiff_vs_baseline\tdiff_lo\tdiff_hi")
    for d in find(a.dirs):
        ep = load(d)
        n, k = len(ep), sum(ep.values())
        lo, hi = wilson(k, n)
        row = [d, str(n), str(k), f"{k / n:.3f}" if n else "nan", f"{lo:.3f}", f"{hi:.3f}"]
        pd = paired_diff(ep, base[os.path.basename(d)]) if os.path.basename(d) in base else None
        row += [str(pd[0]), f"{pd[1]:+.3f}", f"{pd[2]:+.3f}", f"{pd[3]:+.3f}"] if pd else ["", "", "", ""]
        print("\t".join(row))


if __name__ == "__main__":
    main()
