"""Checks for analysis/g0_inject.py on synthetic episodes. CPU only.

Run:  python wam-research/tests/test_g0_inject.py     (or pytest)
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import g0_inject as G  # noqa: E402

P, D = 4, 6  # patches, feature dims
E0, E1, E2 = np.eye(D)[0], np.eye(D)[1], np.eye(D)[2]


def _arrays(n, r=None, angles=None, copy_pred=False):
    """feat[k] = cos(a_k) e0 + sin(a_k) e2; pred_t1[k] makes 1 - cos(pred, feat[k+2]) = r[k]
    (or pred = feat[k], i.e. 'the image does not change', if copy_pred)."""
    a = np.zeros(n) if angles is None else np.asarray(angles, float)
    feat = np.stack([np.tile(np.cos(x) * E0 + np.sin(x) * E2, (P, 1)) for x in a]).astype(np.float32)
    r = np.zeros(n) if r is None else np.asarray(r, float)
    pred = np.zeros_like(feat)
    for k in range(n):
        tgt = feat[min(k + 2, n - 1)]
        if copy_pred:
            pred[k] = feat[k]
        else:
            c = 1.0 - r[k]
            pred[k] = c * tgt + np.sqrt(max(0.0, 1 - c * c)) * E1
    return {"feat": feat, "pred_t1": pred, "pred_last": pred}


def _write(root, scen, task, recs, arrays=None):
    d = os.path.join(root, scen, task)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "episodes.jsonl"), "w") as f:
        for m in recs:
            f.write(json.dumps(m) + "\n")
            if arrays is not None:
                np.savez(os.path.join(d, f"ep_{m['seed']}.npz"), meta=np.array(json.dumps(m)), **arrays[m["seed"]])


def _rec(task, seed, success, n, event_step=None, applied=True):
    m = {"task": task, "seed": seed, "success": success, "n_chunks": n}
    if event_step is not None:
        m.update(event_step=event_step, event_applied=applied)
    return m


def _scenario(root, task="A", n_units=20, s=64, n_inj=20, n_cln=12, inj_spike_at=None, cln_spike_at=None,
              spike=0.3, base=0.05):
    """All Inject episodes fail, all Clean succeed. k_e = s // 16. Optional residual spike positions."""
    k_e = s // 16
    inj_recs, cln_recs, inj_arr, cln_arr = [], [], {}, {}
    for i in range(n_units):
        seed = 1000 + i
        inj_recs.append(_rec(task, seed, False, n_inj, s))
        cln_recs.append(_rec(task, seed, True, n_cln))
        ri, rc = np.full(n_inj, base), np.full(n_cln, base)
        if inj_spike_at is not None:
            ri[k_e + inj_spike_at] = spike
        if cln_spike_at is not None:
            rc[k_e + cln_spike_at] = spike
        inj_arr[seed], cln_arr[seed] = _arrays(n_inj, ri), _arrays(n_cln, rc)
    _write(root, "inject", task, inj_recs, inj_arr)
    _write(root, "clean", task, cln_recs, cln_arr)


def _run(root, *extra):
    return G.main(["--clean_root", os.path.join(root, "clean"), "--inject_root", os.path.join(root, "inject"),
                   "--n_boot", "200", *extra])


def test_counts_only_reads_jsonl_and_applies_inclusion_rules():
    with tempfile.TemporaryDirectory() as d:
        s = 64  # k_e = 4, window r_3..r_5, needs n >= 8
        inj = [_rec("A", 1, False, 20, s), _rec("A", 2, True, 20, s), _rec("A", 3, False, 20, s, applied=False),
               _rec("A", 4, False, 7, s), _rec("A", 5, False, 8, s)]
        cln = [_rec("A", 1, True, 12), _rec("A", 2, True, 7), _rec("A", 3, False, 30),
               _rec("A", 4, True, 8), _rec("A", 5, False, 30),
               _rec("A", 9, True, 12)]  # seed 9 has no Inject twin
        _write(d, "inject", "A", inj)  # no .npz files at all
        _write(d, "clean", "A", cln)
        res = _run(d)
        c = res["counts"]["A"]
        assert c["units"] == 5
        # seed 5 failed with the event applied, but its Clean twin failed too: not a positive
        assert c["pos"] == 1 and c["pos_cut"] == 1 and c["pos_cln_fail"] == 1
        assert c["not_applied"] == 1 and c["inj_success"] == 1
        assert c["neg"] == 2 and c["neg_cut"] == 1 and c["cln_fail"] == 2
        assert "auroc_residual" not in res and res["prerequisite"] is False


def test_a_seed_that_fails_without_the_event_is_not_a_positive():
    """Half of the seeds are hard scenes: Clean fails too, and the residual is high in the window of
    BOTH runs (a property of the scene, not of the event). The event itself changes nothing. Counting
    those Inject failures as positives would give 0.75 without any effect of the event."""
    with tempfile.TemporaryDirectory() as d:
        s, n = 64, 20
        k_e = s // 16
        inj_recs, cln_recs, ia, ca = [], [], {}, {}
        for i in range(20):
            seed, hard = 4000 + i, i % 2 == 0
            r = np.full(n, 0.05)
            if hard:
                r[k_e] = 0.3
            inj_recs.append(_rec("A", seed, False, n, s))
            cln_recs.append(_rec("A", seed, not hard, n))
            ia[seed], ca[seed] = _arrays(n, r), _arrays(n, r)   # the two runs are identical
        _write(d, "inject", "A", inj_recs, ia)
        _write(d, "clean", "A", cln_recs, ca)
        res = _run(d, "--confirm_registered")
        c = res["counts"]["A"]
        assert c["pos"] == 10 and c["neg"] == 10 and c["pos_cln_fail"] == 10
        assert res["auroc_residual"] == 0.5


def test_window_starts_at_k_e_minus_1():
    with tempfile.TemporaryDirectory() as d:
        _scenario(d, inj_spike_at=-1)
        assert _run(d, "--confirm_registered")["auroc_residual"] == 1.0
    with tempfile.TemporaryDirectory() as d:
        _scenario(d, inj_spike_at=+1)
        assert _run(d, "--confirm_registered")["auroc_residual"] == 1.0
    with tempfile.TemporaryDirectory() as d:  # r_{k_e-2}: target frame before the event, outside the window
        _scenario(d, inj_spike_at=-2)
        assert _run(d, "--confirm_registered")["auroc_residual"] == 0.5
    with tempfile.TemporaryDirectory() as d:  # r_{k_e+2}: outside the window
        _scenario(d, inj_spike_at=+2)
        assert _run(d, "--confirm_registered")["auroc_residual"] == 0.5


def test_clean_uses_event_step_of_inject_twin():
    with tempfile.TemporaryDirectory() as d:  # identical spikes at k_e - 1 in both -> all ties
        _scenario(d, inj_spike_at=-1, cln_spike_at=-1)
        assert _run(d, "--confirm_registered")["auroc_residual"] == 0.5


def test_copying_the_image_gives_no_margin_over_novelty():
    with tempfile.TemporaryDirectory() as d:
        s, n = 64, 20
        k_e = s // 16
        inj_recs, cln_recs, ia, ca = [], [], {}, {}
        for i in range(20):
            seed = 2000 + i
            ang = np.zeros(n)
            ang[k_e + 1:] = 0.8 + 0.01 * i  # the object moves: frames from k_e + 1 on differ
            inj_recs.append(_rec("A", seed, False, n, s))
            cln_recs.append(_rec("A", seed, True, 12))
            ia[seed] = _arrays(n, angles=ang, copy_pred=True)  # model predicts "no change"
            ca[seed] = _arrays(12, copy_pred=True)
        _write(d, "inject", "A", inj_recs, ia)
        _write(d, "clean", "A", cln_recs, ca)
        res = _run(d, "--confirm_registered")
        assert res["auroc_residual"] == 1.0 and res["auroc_novelty"] == 1.0
        assert res["cond1"] and not res["cond2"] and not res["passed"]


def test_bootstrap_is_deterministic_and_paired():
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(3)
        inj_recs, cln_recs, ia, ca = [], [], {}, {}
        for i in range(30):
            seed = 3000 + i
            inj_recs.append(_rec("A", seed, False, 20, 64))
            cln_recs.append(_rec("A", seed, True, 12))
            ia[seed] = _arrays(20, 0.05 + 0.1 * rng.random(20))
            ca[seed] = _arrays(12, 0.05 + 0.1 * rng.random(12))
        _write(d, "inject", "A", inj_recs, ia)
        _write(d, "clean", "A", cln_recs, ca)
        r1, r2 = _run(d, "--confirm_registered"), _run(d, "--confirm_registered")
        assert r1["ci_residual"] == r2["ci_residual"] and r1["ci_diff"] == r2["ci_diff"]
        assert r1["ci_residual"][0] <= r1["auroc_residual"] <= r1["ci_residual"][1]


def test_same_seed_pairs_are_reported():
    with tempfile.TemporaryDirectory() as d:   # the event raises the residual at k_e; before it the runs agree
        _scenario(d, inj_spike_at=0)
        p = _run(d, "--confirm_registered")["paired"]
        assert p["residual"]["main"] == {"n": 20, "higher": 1.0, "same": 0.0, "median": p["residual"]["main"]["median"]}
        assert abs(p["residual"]["main"]["median"] - 0.25) < 1e-3
        assert p["residual"]["pre_event"]["n"] == 20 and p["residual"]["pre_event"]["same"] == 1.0
        assert p["novelty"]["main"]["higher"] == 0.0 and p["novelty"]["main"]["same"] == 1.0
    with tempfile.TemporaryDirectory() as d:   # the runs already differ before the event: the check shows it
        _scenario(d, inj_spike_at=-3)
        p = _run(d, "--confirm_registered")["paired"]
        assert p["residual"]["pre_event"]["same"] == 0.0 and p["residual"]["main"]["higher"] == 0.0
    assert G.paired_summary({})["n"] == 0
    rows = [("A", 0, True, 0.4), ("A", 0, False, 0.1), ("A", 1, True, 0.2), ("A", 2, False, 0.3)]
    assert G.paired_diff(rows) == {0: 0.30000000000000004}


def test_decision_thresholds():
    assert G.decide(0.75, (0.51, 0.9), 0.05, (0.001, 0.1)) == (True, True, True)
    assert G.decide(0.749, (0.6, 0.9), 0.2, (0.1, 0.3))[2] is False
    assert G.decide(0.9, (0.5, 0.95), 0.2, (0.1, 0.3))[0] is False
    assert G.decide(0.9, (0.8, 0.95), 0.049, (0.01, 0.1))[1] is False
    assert G.decide(0.9, (0.8, 0.95), 0.1, (0.0, 0.2))[1] is False


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
