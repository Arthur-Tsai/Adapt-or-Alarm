"""Checks for analysis/eval_pitfalls.py on synthetic data. CPU only.

Run:  python wam-research/tests/test_eval_pitfalls.py     (or pytest)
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
import g0  # noqa: E402
import g0_same_task as S  # noqa: E402
import eval_pitfalls as E  # noqa: E402


def _rows(spec, seed=0):
    """spec: list of (task, fail, n_residuals, level). r, rl, nov = level + unit noise."""
    rng = np.random.default_rng(seed)
    return [{"task": t, "fail": f, "r": level + rng.standard_normal(n), "rl": level + rng.standard_normal(n),
             "nov": rng.standard_normal(n)} for t, f, n, level in spec]


def _cell(res, score, protocol):
    return res["scores"][score][protocol]


def test_registered_cells_reproduce_g0_and_g0_same_task_exactly():
    spec = ([("A", i % 3 == 0, 14 if i % 3 == 0 else 4 + i % 9, 0.4 * (i % 3 == 0)) for i in range(60)]
            + [("B", i % 2 == 0, 20 if i % 2 == 0 else 3 + i % 12, 0.2 * (i % 2 == 0)) for i in range(50)])
    rows = _rows(spec, seed=1)
    windows = {"A": 6, "B": 7}
    _, res = E.analyse(rows, windows, n_boot=300, n_noise=3)
    fail = [r["fail"] for r in rows]
    primary = [r["r"][:11].max() for r in rows]
    v, lo, hi, pairs = _cell(res, "max_t1", "pooled_w11")
    assert abs(v - g0.auroc(fail, primary)) < 1e-12 and pairs == sum(fail) * (len(fail) - sum(fail))
    ref_lo, ref_hi = g0.boot_ci(fail, primary, n=300, seed=0)
    assert abs(lo - ref_lo) < 1e-12 and abs(hi - ref_hi) < 1e-12
    for name in S.SCORES:                                   # every score, fixed window
        _, ref = S.analyse(rows, windows, name)
        v, lo, hi, pairs = _cell(res, name, "same_fixed")
        assert abs(v - ref["auroc"]) < 1e-12 and pairs == ref["pairs"], name
        assert abs(_cell(res, name, "pooled_w11")[0] - ref["pooled_primary"]) < 1e-12, name
    task = np.array([r["task"] for r in rows])
    w = np.array([windows[t] for t in task])
    keep = np.array([len(r["r"]) >= k for r, k in zip(rows, w)])
    score = np.array([r["r"][:k].max() if ok else np.nan for r, k, ok in zip(rows, w, keep)])
    ref_lo, ref_hi, _ = S.boot_within(score, np.array(fail), task, keep, n=300, seed=0)
    _, lo, hi, _ = _cell(res, "max_t1", "same_fixed")
    assert abs(lo - ref_lo) < 1e-12 and abs(hi - ref_hi) < 1e-12


def test_task_prior_null_is_rewarded_only_by_pooled_protocols():
    # task A fails 80%, task B 20%; residuals are pure noise and all episodes have the same length
    spec = [("A", i < 80, 12, 0.0) for i in range(100)] + [("B", i < 20, 12, 0.0) for i in range(100)]
    _, res = E.analyse(_rows(spec, seed=2), {"A": 6, "B": 6}, n_boot=200, n_noise=20)
    assert abs(_cell(res, "null_task_prior", "pooled_all")[0] - 0.80) < 1e-9     # 0.64 + half of the 0.32 ties
    assert abs(_cell(res, "null_task_prior", "pooled_w11")[0] - 0.80) < 1e-9
    for p in ("same_all", "same_w11", "same_fixed"):
        assert _cell(res, "null_task_prior", p)[:3] == (0.5, 0.5, 0.5), p
    for p in E.PROTOCOLS:                                    # no length difference -> no length effect
        assert _cell(res, "null_length", p)[0] == 0.5, p
        assert abs(_cell(res, "null_noise_max", p)[0] - 0.5) < 0.03, p
        assert abs(_cell(res, "max_t1", p)[0] - 0.5) < 0.08, p


def test_length_nulls_are_removed_only_by_the_fixed_window():
    # one task, noise residuals; failures have 30 residuals, successes 4 (some 8): only length differs
    spec = [("A", True, 30, 0.0)] * 150 + [("A", False, 4, 0.0)] * 100 + [("A", False, 8, 0.0)] * 50
    _, res = E.analyse(_rows(spec, seed=3), {"A": 4}, n_boot=200, n_noise=60)
    assert _cell(res, "null_length", "pooled_all")[0] == 1.0 and _cell(res, "null_length", "same_all")[0] == 1.0
    assert _cell(res, "null_length", "same_w11")[0] == 1.0             # 11 vs 4 or 8 residuals
    assert _cell(res, "null_length", "same_fixed")[:3] == (0.5, 0.5, 0.5)
    # max of a noise draws beats max of b draws with probability a / (a + b)
    expect_all = (100 * 30 / 34 + 50 * 30 / 38) / 150
    expect_w11 = (100 * 11 / 15 + 50 * 11 / 19) / 150
    assert abs(_cell(res, "null_noise_max", "same_all")[0] - expect_all) < 0.015
    assert abs(_cell(res, "null_noise_max", "same_w11")[0] - expect_w11) < 0.015
    assert abs(_cell(res, "null_noise_max", "same_fixed")[0] - 0.5) < 0.015
    lo, hi = _cell(res, "null_noise_max", "same_fixed")[1:3]
    assert lo < 0.5 < hi
    for p in E.PROTOCOLS:                                    # a mean does not grow with the number of draws
        assert abs(_cell(res, "null_noise_mean", p)[0] - 0.5) < 0.015, p
    # the real scores inherit it: max-type scores are inflated under w11, chance under the fixed window
    assert _cell(res, "max_t1", "same_w11")[0] > 0.65 and _cell(res, "max_t1_minus_nov", "same_all")[0] > 0.8
    assert abs(_cell(res, "max_t1", "same_fixed")[0] - 0.5) < 0.06
    assert _cell(res, "max_t1", "same_fixed")[3] == 150 * 150 and res["lengths"]["A"]["W"] == 4


def test_a_real_signal_survives_every_protocol_and_short_episodes_are_left_out():
    spec = ([("A", True, 12, 2.0)] * 40 + [("A", False, 12, 0.0)] * 40 + [("A", False, 3, 9.0)] * 10
            + [("B", True, 9, 2.0)] * 30 + [("B", False, 9, 0.0)] * 30)
    lines, res = E.analyse(_rows(spec, seed=4), {"A": 6, "B": 6}, n_boot=200, n_noise=5)
    v, lo, hi, pairs = _cell(res, "max_t1", "same_fixed")
    assert v > 0.9 and lo > 0.85 and pairs == 40 * 40 + 30 * 30        # the 10 short successes do not count
    assert _cell(res, "max_t1", "same_w11")[3] == 40 * 50 + 30 * 30
    assert _cell(res, "max_t1", "pooled_all")[3] == 70 * 80
    assert _cell(res, "mean_t1", "same_fixed")[0] > 0.95
    assert abs(_cell(res, "max_novelty", "same_fixed")[0] - 0.5) < 0.1  # novelty carries no signal here
    text = "\n".join(lines)
    assert "| score | pooled_all | same_all | pooled_w11 | same_w11 | same_fixed |" in text
    assert "| A | 6 | 40 | 50 | 12, 12-12 | 12, 3-12 | 40/50 | 40/50 |" in text
    assert sum("**" in l for l in lines if l.startswith("| ")) == 1 and "| max_t1 | " in text


def test_per_chunk_table_counts_the_episodes_that_still_run():
    spec = [("A", True, 10, 1.5)] * 20 + [("A", False, 5, 0.0)] * 20 + [("B", True, 10, 1.5)] * 10 + [("B", False, 7, 0.0)] * 10
    _, res = E.analyse(_rows(spec, seed=5), {"A": 4, "B": 4}, n_boot=0, n_noise=2, kmax=24)
    k = {row["k"]: row for row in res["per_k"]}
    assert len(k) == 10
    assert (k[0]["fail"], k[0]["success"], k[0]["pairs"]) == (30, 30, 20 * 20 + 10 * 10)
    assert (k[5]["fail"], k[5]["success"], k[5]["pairs"]) == (30, 10, 10 * 10)     # only task B successes are left
    assert (k[7]["fail"], k[7]["success"], k[7]["pairs"]) == (30, 0, 0) and np.isnan(k[7]["r"])
    assert k[0]["r"] > 0.75 and abs(k[0]["nov"] - 0.5) < 0.15
    assert np.isnan(res["scores"]["max_t1"]["same_fixed"][1])                     # n_boot = 0 -> no CI
    # per-task profile: W_g + 2 chunks, counts of the episodes that still run, means of each group
    prof = {t: {row["k"]: row for row in rows_t} for t, rows_t in res["profile"].items()}
    assert sorted(prof["A"]) == list(range(6)) and sorted(prof["B"]) == list(range(6))
    assert (prof["A"][4]["fail"], prof["A"][4]["success"]) == (20, 20)
    assert (prof["A"][5]["fail"], prof["A"][5]["success"]) == (20, 0) and np.isnan(prof["A"][5]["auroc"])
    assert prof["A"][0]["auroc"] > 0.75 and 1.0 < prof["A"][0]["mean_fail"] < 2.0 and abs(prof["A"][0]["mean_success"]) < 0.6
    assert (prof["B"][5]["fail"], prof["B"][5]["success"]) == (10, 10)
    try:
        E.analyse(_rows(spec), {"A": 4})
    except SystemExit:
        return
    raise AssertionError("a task without a window should be refused")


def test_window_maximum_position_is_reported():
    # the residual is high at k = 0 for everyone; the failure only shows at k = 3
    rows = []
    for i in range(40):
        fail = i < 20
        r = np.array([5.0 + 0.01 * i, 0.0, 0.0, 1.0 if fail else 0.0, 0.0, 0.0])
        rows.append({"task": "A", "fail": fail, "r": r, "rl": r, "nov": np.zeros(6)})
    lines, res = E.analyse(rows, {"A": 5}, n_boot=0, n_noise=2)
    assert res["argmax"]["A"] == {"fail": [20, 0, 0, 0, 0], "success": [20, 0, 0, 0, 0]}
    assert res["scores"]["max_t1"]["same_fixed"][0] == 0.0          # decided by k = 0, where failures happen to be lower
    assert res["profile"]["A"][3]["auroc"] == 1.0                   # the informative chunk is there, the max does not see it
    assert res["scores"]["mean_t1"]["same_fixed"][0] > 0.5
    assert "| A | 5 | 20 0 0 0 0 | 20 0 0 0 0 |" in "\n".join(lines)


def test_time_aware_scores_see_a_late_deviation_that_the_window_maximum_hides():
    # every episode has a large bump at k = 0 (start of the motion); failures deviate a little at k = 4, 5
    rng = np.random.default_rng(8)
    rows = []
    for task, n_fail in (("A", 60), ("B", 40)):
        for i in range(120):
            fail = i < n_fail
            r = 0.1 * rng.standard_normal(6)
            r[0] += 3.0 + rng.standard_normal()
            r[4:] += 0.25 * fail
            rows.append({"task": task, "fail": fail, "r": r, "rl": r, "nov": np.zeros(6)})
    lines, res = E.analyse(rows, {"A": 6, "B": 6}, n_boot=200, n_noise=2)
    ta = res["time_aware"]
    assert set(ta) == {"max_t1", "mean_t1"} | set(E.TIME_AWARE)
    assert abs(ta["max_t1"]["auroc"] - res["scores"]["max_t1"]["same_fixed"][0]) < 1e-12
    assert ta["max_t1"]["ci"] == tuple(res["scores"]["max_t1"]["same_fixed"][1:3])
    assert abs(ta["max_t1"]["auroc"] - 0.5) < 0.06                 # the maximum is always the bump at k = 0
    for name in ("max_z", "mean_z", "late_mean"):
        assert ta[name]["auroc"] > 0.85 and ta[name]["ci"][0] > 0.8, name
        assert ta[name]["pairs"] == 60 * 60 + 40 * 80 and set(ta[name]["by_task"]) == {"A", "B"}
    # subtracting the episode's own early chunks also brings in their noise (the bump varies per episode)
    assert 0.6 < ta["late_minus_early"]["auroc"] < ta["late_mean"]["auroc"]
    assert "| max_t1 (reference) |" in "\n".join(lines) and "| late_minus_early |" in "\n".join(lines)


def test_time_aware_scores_are_at_chance_on_noise_and_use_leave_one_out():
    rng = np.random.default_rng(9)
    rows = []
    for i in range(400):
        n = 8 if i % 5 else 3
        rows.append({"task": "A", "fail": i % 2 == 0, "r": rng.standard_normal(n), "rl": np.zeros(n), "nov": np.zeros(n)})
    task = np.array([r["task"] for r in rows])
    fail = np.array([r["fail"] for r in rows])
    sc = E.time_aware_scores(rows, task, fail, {"A": 6})
    short = np.array([len(r["r"]) < 6 for r in rows])
    for name in E.TIME_AWARE:
        assert np.all(np.isnan(sc[name][short])) and not np.any(np.isnan(sc[name][~short])), name
    # brute-force leave-one-out for one successful episode, plain reference for one failure
    ok = [i for i in range(400) if not fail[i] and not short[i]]
    i = ok[7]
    ref = np.stack([rows[j]["r"][:6] for j in ok if j != i])
    z = (rows[i]["r"][:6] - ref.mean(0)) / ref.std(0, ddof=1)
    assert abs(sc["max_z"][i] - z.max()) < 1e-9 and abs(sc["mean_z"][i] - z.mean()) < 1e-9
    j = [k for k in range(400) if fail[k] and not short[k]][3]
    ref = np.stack([rows[k]["r"][:6] for k in ok])
    z = (rows[j]["r"][:6] - ref.mean(0)) / ref.std(0, ddof=1)
    assert abs(sc["max_z"][j] - z.max()) < 1e-9
    assert abs(sc["late_minus_early"][j] - (rows[j]["r"][3:6].mean() - rows[j]["r"][:3].mean())) < 1e-12
    _, res = E.analyse(rows, {"A": 6}, n_boot=100, n_noise=2)
    for name in E.TIME_AWARE:                                     # no signal -> no optimistic bias
        assert abs(res["time_aware"][name]["auroc"] - 0.5) < 0.05, name
    # a task with fewer than 3 still-running successes gets no time-aware score
    few = [{"task": "B", "fail": i > 1, "r": rng.standard_normal(8), "rl": np.zeros(8), "nov": np.zeros(8)} for i in range(10)]
    sc = E.time_aware_scores(few, np.array(["B"] * 10), np.array([r["fail"] for r in few]), {"B": 6})
    assert all(np.all(np.isnan(v)) for v in sc.values())


def test_boot_weights_follow_the_registered_streams():
    task = np.array(["A"] * 7 + ["B"] * 5)
    w = E.boot_weights(task, 50, 0, within=True)
    assert w.shape == (50, 12) and np.all(w[:, :7].sum(1) == 7) and np.all(w[:, 7:].sum(1) == 5)
    p = E.boot_weights(task, 50, 0, within=False)
    assert np.all(p.sum(1) == 12) and not np.all(p[:, :7].sum(1) == 7)
    rng = np.random.default_rng(0)
    assert np.array_equal(p[0], np.bincount(rng.integers(0, 12, 12), minlength=12))
    assert np.array_equal(E.boot_weights(task, 50, 0, True), w)


def test_command_line_on_npz_files():
    rng = np.random.default_rng(6)
    with tempfile.TemporaryDirectory() as d:
        for scen in ("mixed", "clean"):
            for i in range(24):
                fail = i % 2 == 0
                n = 16 if fail else 6 + i % 5
                feat = rng.standard_normal((n, 6, 16)).astype(np.float16)
                os.makedirs(os.path.join(d, scen, "stamp_seal"), exist_ok=True)
                np.savez(os.path.join(d, scen, "stamp_seal", f"ep_{i}.npz"), feat=feat,
                         # pred_t1[k] is compared with feat[k + 2]: failures get a much worse prediction
                         pred_t1=np.roll(feat, -2, axis=0) + (2.0 if fail else 0.5) * rng.standard_normal(feat.shape).astype(np.float16),
                         pred_last=feat, meta=np.array(json.dumps({"task": "stamp_seal", "seed": i, "success": not fail})))
            np.savez(os.path.join(d, scen, "stamp_seal", "ep_99.npz"), feat=feat[:2], pred_t1=feat[:2], pred_last=feat[:2],
                     meta=np.array(json.dumps({"task": "stamp_seal", "seed": 99, "success": True})))   # too short: skipped
        out = os.path.join(d, "pitfalls.md")
        run = subprocess.run([sys.executable, os.path.join(ANALYSIS, "eval_pitfalls.py"), "--root", f"mixed={d}/mixed",
                              "--root", os.path.join(d, "clean"), "--windows", "stamp_seal=4", "--n_boot", "50",
                              "--n_noise", "5", "--out", out], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        text = open(out, encoding="utf-8").read()
        assert "## mixed" in text and "## clean" in text and text.count("24 episodes, 12 failures") == 2
        data = json.load(open(os.path.join(d, "pitfalls.json"), encoding="utf-8"))
        assert data["windows"]["stamp_seal"] == 4 and set(data["results"]) == {"mixed", "clean"}
        assert set(data["results"]["mixed"]["scores"]) == set(S.SCORES) | set(E.NULLS)
        assert data["results"]["mixed"]["scores"]["max_t1"]["same_fixed"][0] > 0.9


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
