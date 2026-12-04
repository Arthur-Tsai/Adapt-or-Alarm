"""Checks for analysis/g0_same_task.py on synthetic data. CPU only.

Run:  python wam-research/tests/test_g0_same_task.py     (or pytest)
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import g0  # noqa: E402
import g0_same_task as S  # noqa: E402


def _rows(spec, seed=0):
    """spec: list of (task, fail, n_residuals, level, noise)."""
    rng = np.random.default_rng(seed)
    return [{"task": t, "fail": f, "r": level + noise * rng.standard_normal(n)} for t, f, n, level, noise in spec]


def test_u_pairs_matches_auroc_and_handles_ties():
    rng = np.random.default_rng(0)
    y = rng.random(60) < 0.4
    s = np.round(rng.random(60), 1)  # many ties
    u, p = S.u_pairs(s, y)
    assert p == y.sum() * (~y).sum()
    assert abs(u / p - g0.auroc(y, s)) < 1e-12
    assert S.u_pairs(s[y], y[y]) == (0.0, 0.0)


def test_task_only_score_is_exactly_chance_within_task_but_not_pooled():
    # task A fails 80% with a high score, task B fails 20% with a low score; nothing else differs
    spec = [("A", i < 16, 12, 1.0, 0.0) for i in range(20)] + [("B", i < 4, 12, 0.0, 0.0) for i in range(20)]
    rows = _rows(spec)
    lines, res = S.analyse(rows, {"A": 5, "B": 5})
    assert res["auroc"] == 0.5
    assert abs(res["pooled_primary"] - 0.8) < 1e-9   # 0.8 * 0.8 + half of the ties
    assert res["ci"] == (0.5, 0.5)
    assert lines[-1].startswith("same-task condition: NOT MET")


def test_clock_only_score_is_removed_by_the_still_running_window():
    # same residual distribution for everyone; failures just run longer, so their max is over more draws
    spec = [("A", True, 30, 0.0, 1.0) for _ in range(150)] + [("A", False, 4, 0.0, 1.0) for _ in range(150)]
    rows = _rows(spec, seed=1)
    _, res = S.analyse(rows, {"A": 4})
    assert res["pooled_primary"] > 0.6          # g0.py window: max over 11 vs 4 draws, expected 11/15
    assert abs(res["auroc"] - 0.5) < 0.06       # equal windows: chance
    assert res["ci"][0] < 0.5 < res["ci"][1]


def test_real_signal_is_detected_and_short_episodes_are_excluded():
    spec = ([("A", True, 12, 1.0, 0.3) for _ in range(30)] + [("A", False, 12, 0.0, 0.3) for _ in range(30)]
            + [("A", False, 3, 5.0, 0.0) for _ in range(10)]      # ended before the window: must not count
            + [("B", True, 9, 0.6, 0.3) for _ in range(20)] + [("B", False, 9, 0.0, 0.3) for _ in range(40)])
    lines, res = S.analyse(_rows(spec, seed=2), {"A": 6, "B": 6})
    assert res["auroc"] > 0.95 and res["ci"][0] > 0.9
    assert res["pairs"] == 30 * 30 + 20 * 40
    assert any("still running 60/70" in l for l in lines)
    assert lines[-1].startswith("same-task condition: MET")


def test_bootstrap_is_reproducible_and_unknown_task_is_refused():
    spec = [("A", i % 2 == 0, 10, 0.2 * (i % 2 == 0), 1.0) for i in range(60)]
    rows = _rows(spec, seed=3)
    a = S.analyse(rows, {"A": 6})[1]
    b = S.analyse(rows, {"A": 6})[1]
    assert a == b and a["ci"][0] <= a["auroc"] <= a["ci"][1]
    try:
        S.analyse(rows, {"B": 6})
    except SystemExit:
        return
    raise AssertionError("a task without a window should be refused")


def test_residuals_from_npz_match_g0():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as d:
        n = 9
        feat = rng.standard_normal((n, 6, 16)).astype(np.float16)
        pred = rng.standard_normal((n, 6, 16)).astype(np.float16)
        path = os.path.join(d, "ep_1.npz")
        np.savez(path, feat=feat, pred_t1=pred, pred_last=pred,
                 meta=np.array(json.dumps({"task": "A", "seed": 1, "success": False})))
        m, r = S.episode_residuals(path)
        _, ref = g0.episode_scores(path)
        assert len(r) == n - 2 and m["task"] == "A"
        assert abs(r.max() - ref["max_t1"]) < 1e-6      # n - 2 = 7 < 11, so g0 uses all of them too
    assert S.parse_windows("stamp_seal=4")["stamp_seal"] == 4
    assert S.parse_windows("")["open_microwave"] == 10


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
