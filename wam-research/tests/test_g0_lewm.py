"""Checks for lewm/g0_lewm.py on synthetic episode files. CPU only.

Run:  python wam-research/tests/test_g0_lewm.py     (or pytest)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LEWM = os.path.join(HERE, "..", "lewm")
sys.path.insert(0, LEWM)
import g0_lewm as G  # noqa: E402
import g0_same_task as S  # noqa: E402  (path added by g0_lewm)


def _write(root, env, i, fail, n_res, level, rng, seed=0, nov=None):
    d = os.path.join(root, env)
    os.makedirs(d, exist_ok=True)
    r = np.abs(level + 0.2 * rng.standard_normal(n_res)).astype(np.float32)
    nov = np.full(n_res, 0.1, np.float32) if nov is None else np.abs(nov + 0.2 * rng.standard_normal(n_res)).astype(np.float32)
    meta = {"env": env, "seed": seed, "success": not fail, "steps": 5 * n_res, "blocks": n_res,
            "dataset_episode": i, "start_step": 7, "sample_index": i}
    np.savez(os.path.join(d, f"ep_{i:06d}_0007_s{seed}.npz"), r_mse=r, r_cos=r / 2, novelty_mse=nov,
             meta=np.array(json.dumps(meta)))


def _make(root, rng, signal=1.0, n=40, nov_signal=None):
    for i in range(n):                                   # pusht: failures run 10 blocks, successes 4-5
        _write(root, "pusht", i, True, 10, 0.5 + signal, rng, nov=None if nov_signal is None else 0.5 + nov_signal)
        _write(root, "pusht", 1000 + i, False, 4 + i % 2, 0.5, rng, nov=None if nov_signal is None else 0.5)
    for i in range(n):                                   # tworoom: some successes end before the first residual
        _write(root, "tworoom", i, True, 10, 0.5 + signal, rng)
        _write(root, "tworoom", 1000 + i, False, i % 4, 0.5, rng)


def test_registered_constants():
    assert G.WINDOWS == {"pusht": 4, "tworoom": 1}
    assert (G.AUROC_MIN, G.N_MIN, G.DELTA_MIN, G.PILOT_SEED) == (0.65, 30, 0.05, 42)


def test_a_clear_signal_is_detected_and_only_still_running_episodes_count():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        _make(d, rng)
        rows, dup, overlap = G.load_rows([d])
        assert len(rows) == 160 and dup == 0 and overlap == 0
        lines, res = G.check_env(rows, "pusht")
        assert res["decision"] == "detects" and res["auroc"] > 0.95 and (res["n_fail"], res["n_succ"]) == (40, 40)
        assert res["beyond_frame_change"] is True and abs(res["novelty"] - 0.5) < 1e-9      # constant novelty
        lines, res = G.check_env(rows, "tworoom")
        assert (res["n_fail"], res["n_succ"]) == (40, 30)              # 10 successes have no residual at all
        assert res["decision"] == "detects" and "still running 70" in lines[0]
        assert any("<- registered" in x and "W =  1" in x for x in lines)


def test_no_signal_is_not_detected_even_though_failures_run_longer():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        _make(d, rng, signal=0.0)
        rows = G.load_rows([d])[0]
        for env in ("pusht", "tworoom"):
            lines, res = G.check_env(rows, env)
            assert res["decision"] == "does not detect" and abs(res["auroc"] - 0.5) < 0.15, env
            assert res["beyond_frame_change"] is False
        # the whole-episode maximum would be fooled by length: failures take a maximum over 10 values
        score, keep, fail, task = G.window_scores([r for r in rows if r["task"] == "pusht"], 1)
        whole = np.array([r["r"].max() for r in rows if r["task"] == "pusht"])
        assert S.within_task(whole, fail, task)[0] > 0.7


def test_a_signal_that_frame_change_also_carries_is_not_beyond_frame_change():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as d:
        _make(d, rng, signal=1.0, nov_signal=1.0)
        rows = G.load_rows([d])[0]
        _, res = G.check_env(rows, "pusht")
        assert res["decision"] == "detects" and res["novelty"] > 0.95 and res["beyond_frame_change"] is False


def test_resamples_match_the_registered_bootstrap():
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as d:
        _make(d, rng, signal=0.15)
        sub = [r for r in G.load_rows([d])[0] if r["task"] == "tworoom"]
        score, keep, fail, task = G.window_scores(sub, 1)
        vals = G.boot_values(score, fail, task, keep)
        lo, hi, n_ok = S.boot_within(score, fail, task, keep)
        assert n_ok == 2000 and np.allclose(np.percentile(vals, [2.5, 97.5]), [lo, hi], atol=1e-12)
        value, ci, pairs, _ = G.evaluate(sub, 1)
        assert ci == (lo, hi) and pairs == 40 * 30 and 0.5 < value < 0.9


def test_too_few_failures_is_inconclusive_and_duplicates_and_pilot_are_handled():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as d2, tempfile.TemporaryDirectory() as p:
        _make(d, rng, n=12)
        rows = G.load_rows([d])[0]
        lines, res = G.check_env(rows, "pusht")
        assert res["decision"] == "inconclusive" and res["auroc"] > 0.9 and res["beyond_frame_change"] is None
        assert any("INCONCLUSIVE" in x for x in lines)
        _write(d2, "pusht", 3, True, 10, 9.0, rng, seed=1)             # same dataset episode and start as in d
        _write(d2, "pusht", 5000, True, 10, 9.0, rng, seed=1)
        rows2, dup, overlap = G.load_rows([d, d2])
        assert dup == 1 and overlap == 0 and len(rows2) == len(rows) + 1
        _write(p, "pusht", 5000, True, 10, 9.0, rng, seed=42)          # the pilot drew the same start point
        rows3, dup, overlap = G.load_rows([d, d2], pilot_roots=[p])
        assert dup == 1 and overlap == 1 and len(rows3) == len(rows)
        try:
            G.load_rows([p])
        except SystemExit:
            assert len(G.load_rows([p], allow_pilot=True)[0]) == 1
            return
    raise AssertionError("pilot episodes should be refused")


def test_command_line_needs_confirmation():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as d:
        _make(d, rng)
        cmd = [sys.executable, os.path.join(LEWM, "g0_lewm.py"), "--root", d]
        run = subprocess.run(cmd, capture_output=True, text=True)
        assert run.returncode != 0 and "confirm_registered" in run.stderr
        out = os.path.join(d, "d5.txt")
        run = subprocess.run(cmd + ["--confirm_registered", "--out", out], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        text = open(out).read()
        assert "SUMMARY: pusht detects; tworoom detects" in text and "max r_cos" in text
        res = json.load(open(os.path.join(d, "d5.json")))
        assert [r["env"] for r in res] == ["pusht", "tworoom"] and res[0]["decision"] == "detects"


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
