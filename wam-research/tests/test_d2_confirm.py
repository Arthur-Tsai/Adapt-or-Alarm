"""Checks for analysis/d2_confirm.py on synthetic data. CPU only.

Run:  python wam-research/tests/test_d2_confirm.py     (or pytest)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(HERE, "..", "analysis")
sys.path.insert(0, ANALYSIS)
import eval_pitfalls as E  # noqa: E402
import d2_confirm as C  # noqa: E402

WINDOWS = {"A": 6, "B": 8}


def _rows(n=60, late=1.0, peak=4.0, seed=0, nov_late=0.0, fail_every=2):
    """Every episode has a high residual at k = 1 (peak, noisy); failures are `late` higher in the
    second half of the window. Failures run 20 residuals, successes just over the window."""
    rng = np.random.default_rng(seed)
    rows = []
    for t, w in WINDOWS.items():
        for i in range(n):
            fail = i % fail_every == 0
            length = 20 if fail else w + i % 3
            r = 0.3 * rng.standard_normal(length)
            r[1] += peak + 2.0 * rng.standard_normal()
            nov = 0.3 * rng.standard_normal(length)
            if fail:
                r[w // 2:] += late
                nov[w // 2:] += nov_late
            rows.append({"task": t, "seed": 200000 + len(rows), "fail": fail, "r": r, "rl": r.copy(), "nov": nov})
    return rows


def test_registered_constants():
    assert (C.AUROC_MIN, C.N_MIN, C.SEED_MIN) == (0.65, 40, 200000)
    assert C.DEFAULT_WINDOWS == {"open_microwave": 10, "place_dual_shoes": 11, "stamp_seal": 6, "move_stapler_pad": 7}


def test_primary_number_is_the_cell_of_the_eval_pitfalls_table():
    rows = _rows(late=0.25, seed=1)
    lines, res = C.check(rows, WINDOWS, n_boot=400)
    ref = E.analyse(rows, WINDOWS, n_boot=400, n_noise=2)[1]["time_aware"]["late_mean"]
    assert abs(res["auroc"] - ref["auroc"]) < 1e-12 and res["pairs"] == ref["pairs"]
    assert np.allclose(res["ci"], ref["ci"], atol=1e-12)
    top = E.analyse(rows, WINDOWS, n_boot=400, n_noise=2)[1]["time_aware"]["max_t1"]
    assert abs(res["max_t1"] - top["auroc"]) < 1e-12 and np.allclose(res["max_t1_ci"], top["ci"], atol=1e-12)


def test_late_signal_hidden_by_an_early_peak_is_confirmed_and_better_than_the_maximum():
    lines, res = C.check(_rows(late=1.0, seed=2), WINDOWS, n_boot=400)
    assert res["decision"] == "confirmed" and res["auroc"] > 0.95
    assert res["max_t1"] < 0.75 and res["better_than_max"] is True and res["diff_ci"][0] > 0
    assert abs(res["late_novelty"] - 0.5) < 0.12
    assert any("k = 3..5" in x for x in lines) and any("k = 4..7" in x for x in lines)


def test_no_signal_is_not_confirmed_although_failures_run_longer():
    _, res = C.check(_rows(late=0.0, seed=3), WINDOWS, n_boot=400)
    assert res["decision"] == "not confirmed" and abs(res["auroc"] - 0.5) < 0.1 and res["better_than_max"] is False


def test_small_signal_is_above_chance_only():
    _, res = C.check(_rows(n=200, late=0.08, seed=4), WINDOWS, n_boot=400)
    assert 0.5 < res["ci"][0] and res["auroc"] < 0.65 and res["decision"] == "above chance only"


def test_too_few_failures_is_inconclusive_without_any_auroc_decision():
    lines, res = C.check(_rows(n=60, late=1.0, seed=5, fail_every=4), WINDOWS, n_boot=100)
    assert (res["n_fail"], res["n_succ"]) == (30, 90) and res["decision"] == "inconclusive" and "auroc" not in res
    assert "INCONCLUSIVE" in lines[-1]


def test_novelty_that_carries_the_same_signal_is_reported():
    _, res = C.check(_rows(late=1.0, nov_late=1.0, seed=6), WINDOWS, n_boot=200)
    assert res["decision"] == "confirmed" and res["late_novelty"] > 0.95 and res["diff_novelty_ci"][0] <= 0


def _write(d, task, seed, fail, n, rng):
    feat = rng.standard_normal((n, 6, 16)).astype(np.float16)
    os.makedirs(os.path.join(d, task), exist_ok=True)
    np.savez(os.path.join(d, task, f"ep_{seed}.npz"), feat=feat,
             pred_t1=np.roll(feat, -2, axis=0) + (2.0 if fail else 0.5) * rng.standard_normal(feat.shape).astype(np.float16),
             pred_last=feat, meta=np.array(json.dumps({"task": task, "seed": seed, "success": not fail})))


def test_command_line_needs_confirmation_and_refuses_registered_seeds():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as old:
        for i in range(100):
            _write(d, "stamp_seal", 200000 + i, i % 2 == 0, 26 if i % 2 == 0 else 9 + i % 4, rng)
        _write(old, "stamp_seal", 100003, True, 26, rng)
        cmd = [sys.executable, os.path.join(ANALYSIS, "d2_confirm.py"), "--root", d, "--n_boot", "100"]
        run = subprocess.run(cmd, capture_output=True, text=True)
        assert run.returncode != 0 and "confirm_registered" in run.stderr
        out = os.path.join(d, "confirm.txt")
        run = subprocess.run(cmd + ["--confirm_registered", "--out", out], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        assert "DECISION: CONFIRMED" in open(out).read()
        res = json.load(open(os.path.join(d, "confirm.json")))
        assert res["decision"] == "confirmed" and res["by_task"]["stamp_seal"]["n_fail"] == 50
        run = subprocess.run([sys.executable, os.path.join(ANALYSIS, "d2_confirm.py"), "--root", old,
                              "--confirm_registered"], capture_output=True, text=True)
        assert run.returncode != 0 and "registered" in run.stderr


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
