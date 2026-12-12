#!/usr/bin/env python
"""Determinism check (issue #3): compare re-recorded episodes with the originals, CPU only.

    python analysis/compare_rollouts.py <original task dir> <re-recorded task dir>

For every ep_*.npz in the second directory, compares every array (except meta) with the file of the
same name in the first: exact equality (NaN == NaN), reports the first differing chunk otherwise, and
checks that success matches. Record the re-run with the original progress.json copied into its
output directory so the same seeds are used.
"""
import glob
import json
import os
import sys

import numpy as np


def compare(pa, pb):
    a, b = np.load(pa), np.load(pb)
    diffs = []
    for k in sorted(set(a.files) | set(b.files)):
        if k == "meta":
            continue
        if k not in a.files or k not in b.files:
            diffs.append(f"{k}: missing")
            continue
        x, y = a[k], b[k]
        if x.shape != y.shape:
            diffs.append(f"{k}: shape {x.shape} vs {y.shape}")
            continue
        same = np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y)
        if not same:
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            first = int(np.argmax(np.nanmax(d.reshape(len(d), -1), axis=1) > 0)) if x.ndim else 0
            diffs.append(f"{k}: max|diff| {np.nanmax(d):.3g}, first chunk {first}")
    sa, sb = json.loads(str(a["meta"])).get("success"), json.loads(str(b["meta"])).get("success")
    if sa != sb:
        diffs.append(f"success {sa} vs {sb}")
    return diffs, sa, [k for k in a.files if k != "meta"]


def main():
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(os.path.join(b_dir, "ep_*.npz")))
    n_same = 0
    for p in files:
        diffs, succ, keys = compare(os.path.join(a_dir, os.path.basename(p)), p)
        n_same += not diffs
        print(f"{os.path.basename(p)} success={succ} " + ("identical" if not diffs else "; ".join(diffs)))
    print(f"arrays compared: {keys if files else []}")
    print(f"{n_same}/{len(files)} identical")


if __name__ == "__main__":
    main()
