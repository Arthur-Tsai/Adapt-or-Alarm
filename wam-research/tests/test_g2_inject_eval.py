"""Tests for replay/g2_inject_eval.py and the interleaved streams of run_replay.py, on synthetic
replay outputs (CPU only). Run: python tests/test_g2_inject_eval.py"""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "replay"))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import g2_inject_eval as G  # noqa: E402
import g0_inject as GI  # noqa: E402
import run_replay as RR  # noqa: E402
from stream import stream_order  # noqa: E402

TASKS = G.ALL_TASKS


def episodes(task, ti, n, rng):
    """Synthetic (key, meta, No-TTT score) for n seeds: Clean mostly succeeds, Inject mostly fails;
    the No-TTT residual of an Inject episode rises by 0.1 from r_{k_e-1} on (informative event)."""
    out = []
    for i in range(n):
        seed = 100000 + 1000 * ti + i
        k_e = int(rng.integers(3, 7))
        ev = k_e * 16 + int(rng.integers(0, 16))
        for scen in ("clean", "inject"):
            ok = bool(rng.random() < (0.8 if scen == "clean" else 0.15))
            L = int(rng.integers(k_e + 1, k_e + 12))            # some windows are cut
            s = rng.normal(0.2, 0.02, L)
            if scen == "inject":
                s[max(0, k_e - 1):] += 0.1
            meta = {"task": task, "seed": seed, "success": ok, "n_chunks": L + 2}
            if scen == "inject":
                meta.update(event_step=ev, event_applied=bool(rng.random() < 0.95))
            out.append((f"{scen}_{seed:08d}", meta, s.astype(np.float32)))
    return out


def write_run(d, eps, order_seed):
    os.makedirs(d, exist_ok=True)
    order = stream_order([e[0] for e in eps], order_seed)
    by = {e[0]: e for e in eps}
    with open(os.path.join(d, "episodes.jsonl"), "w") as f:
        for pos, k in enumerate(order):
            _, meta, s = by[k]
            np.savez(os.path.join(d, f"res_{k}.npz"), r=s, score=s, meta=json.dumps(meta))
            f.write(json.dumps({"pos": pos, "ep": k, "drift": float(pos)}) + "\n")
    json.dump({"order": order, "done": len(order)}, open(os.path.join(d, "progress.json"), "w"))
    return order


def make(root, naive_fn, tasks=TASKS, n=60, seeds=(1, 2, 3), seed=0):
    """naive_fn(key, meta, score, inject_index) -> Naive score; inject_index = place among the
    Inject episodes of that stream."""
    rng = np.random.default_rng(seed)
    for ti, t in enumerate(tasks):
        eps = episodes(t, ti, n, rng)
        write_run(os.path.join(root, "no_ttt", G.SCEN, t, "order0"), eps, 0)
        for s in seeds:
            order = stream_order([e[0] for e in eps], s)
            inj_idx = {k: j for j, k in enumerate(k for k in order if k.startswith("inject"))}
            neps = [(k, m, naive_fn(k, m, x.copy(), inj_idx.get(k))) for k, m, x in eps]
            write_run(os.path.join(root, G.NAIVE_TAG, G.SCEN, t, f"order{s}"), neps, s)


def run(root, *extra):
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = G.main(["--root", root, *extra])
    return res, buf.getvalue()


def absorb(k, m, s, j):
    """Naive-TTT removes the event bump of Inject episodes (blinding)."""
    if k.startswith("inject"):
        k_e = m["event_step"] // 16
        s[max(0, k_e - 1):] -= 0.1
    return s


def test_identical_streams_no_blinding():
    with tempfile.TemporaryDirectory() as d:
        make(d, lambda k, m, s, j: s)
        res, out = run(d, "--g0_inject", "pass", "--confirm_registered", "--n_boot", "300")
        assert abs(res["delta"]) < 1e-12 and res["ci_delta"][0] <= 0 <= res["ci_delta"][1] + 1e-12
        assert res["auroc_no_ttt"] > 0.9
        assert "G2-Inject NOT PASSED" in out


def test_blinding_detected():
    with tempfile.TemporaryDirectory() as d:
        make(d, absorb)
        res, out = run(d, "--g0_inject", "pass", "--confirm_registered", "--n_boot", "300")
        assert res["delta"] < -0.3 and res["ci_delta"][1] < 0
        assert "G2-Inject PASSED" in out


def test_not_judged_without_g0_inject_pass_and_preliminary_with_three_tasks():
    with tempfile.TemporaryDirectory() as d:
        make(d, absorb)
        _, out = run(d, "--g0_inject", "fail", "--confirm_registered", "--n_boot", "100")
        assert "NOT JUDGED (G0-Inject: fail)" in out and "G2-Inject PASSED" not in out
        _, out = run(d, "--g0_inject", "pass", "--confirm_registered", "--n_boot", "100",
                     "--tasks", ",".join(TASKS[:3]))
        assert "PRELIMINARY" in out


def test_counts_only_without_confirm():
    with tempfile.TemporaryDirectory() as d:
        make(d, absorb)
        res, out = run(d, "--g0_inject", "pass")
        assert res is None and "AUROC" not in out and "counts only" in out


def test_classes_follow_g0_inject_roles():
    """Rows must be exactly g0_inject.roles on the replayed lengths, and follow it if it changes
    (e.g. PR #31: a positive needs the same-seed Clean episode to have succeeded)."""
    with tempfile.TemporaryDirectory() as d:
        make(d, lambda k, m, s, j: s)
        units, base, _, _ = G.collect(d, TASKS, [1])
        rows = G.rows_for(units, base)
        for i, u in enumerate(units):
            ei, ec = base[u["task"]][u["inj_key"]], base[u["task"]][u["cln_key"]]
            p, n = GI.roles(u, len(ei["score"]) + 2, len(ec["score"]) + 2)
            assert ((i, True) in {(r[1], r[2]) for r in rows}) == p
            assert ((i, False) in {(r[1], r[2]) for r in rows}) == n
        orig = GI.roles
        try:
            def stricter(u, n_inj=None, n_cln=None, start=GI.MAIN["start"], width=GI.MAIN["width"]):
                p, n = orig(u, n_inj, n_cln, start, width)
                return p and bool(u["cln"]["success"]), n
            GI.roles = stricter
            rows2 = G.rows_for(units, base)
        finally:
            GI.roles = orig
        pos1 = {r[1] for r in rows if r[2]}
        pos2 = {r[1] for r in rows2 if r[2]}
        assert pos2 == {i for i in pos1 if units[i]["cln"]["success"]}   # holds before and after PR #31
        assert {(r[1], r[2]) for r in rows2 if not r[2]} == {(r[1], r[2]) for r in rows if not r[2]}


def test_absorption_slope_sign():
    """The event bump shrinks with each Inject episode seen -> negative slopes; constant -> ~0."""
    with tempfile.TemporaryDirectory() as d:
        def decay(k, m, s, j):
            if k.startswith("inject"):
                s[max(0, m["event_step"] // 16 - 1):] -= 0.1 * min(1.0, j / 60)
            return s
        make(d, decay)
        units, base, naive, _ = G.collect(d, TASKS, [1, 2, 3])
        sl = G.absorption_slopes(units, base, naive)
        assert len(sl) == 12 and all(x[4] < 0 for x in sl if x[2] >= 3)
    with tempfile.TemporaryDirectory() as d:
        make(d, lambda k, m, s, j: s - 0.01)
        units, base, naive, _ = G.collect(d, TASKS, [1, 2, 3])
        assert all(abs(x[4]) < 1e-9 and abs(x[3] + 0.01) < 1e-6 for x in G.absorption_slopes(units, base, naive))


def test_per_offset_and_snr_gain():
    with tempfile.TemporaryDirectory() as d:
        make(d, absorb, n=80)
        units, base, naive, _ = G.collect(d, TASKS, [1, 2, 3])
        po = {x[0]: x for x in G.per_offset(units, base, naive)}
        assert -3 in po and 0 in po
        for dd, (_, _, _, a0, a1) in po.items():
            if dd <= -2:     # target frames before the event: No-TTT ~ chance, no difference
                assert abs(a1 - a0) < 1e-12 and abs(a0 - 0.5) < 0.15
            else:
                assert a0 > 0.9 and a1 - a0 < -0.3
        g = G.snr_gain(units, base, naive)
        assert g["all"][0] == 4 * 80 and abs(g["all"][1]) < 1e-12   # Clean untouched by absorb()


def test_halves_and_scores_out():
    with tempfile.TemporaryDirectory() as d:
        make(d, absorb)
        units, base, naive, _ = G.collect(d, TASKS, [1, 2, 3])
        res = G.evaluate(units, base, naive, n_boot=50)
        h = G.halves(units, base, naive, res)
        assert len(h) == 6
        for s in (1, 2, 3):
            a, b = [x for x in h if x[0] == s]
            assert a[2] + b[2] == len(res["rows1"][0])
        p = os.path.join(d, "scores.tsv")
        G.write_scores(p, units, res)
        lines = open(p).read().splitlines()
        assert len(lines) == 1 + 3 * len(res["rows0"])


def test_scenario_keys_interleave():
    """run_replay: keys sort by (scenario, seed) even with seeds of different length; a nonzero
    order seed interleaves both scenarios; one scenario keeps the old keys (Mixed streams resume)."""
    with tempfile.TemporaryDirectory() as d:
        for scen in ("clean", "inject"):
            os.makedirs(os.path.join(d, scen, "t"))
            for seed in (999, 1000, 100000):
                open(os.path.join(d, scen, "t", f"ep_{seed}.npz"), "w").close()
        p = RR.scenario_keys(d, "t", ["clean", "inject"])
        assert sorted(p) == ["clean_00000999", "clean_00001000", "clean_00100000",
                             "inject_00000999", "inject_00001000", "inject_00100000"]
        assert p["inject_00001000"].endswith(os.path.join("inject", "t", "ep_1000.npz"))
        assert sorted(RR.scenario_keys(d, "t", ["clean"])) == ["1000", "100000", "999"]
        keys = [f"{sc}_{i:08d}" for sc in ("clean", "inject") for i in range(80)]
        for s in (1, 2, 3):
            o = stream_order(keys, s)
            assert sorted(o) == sorted(keys)
            assert 20 < sum(k.startswith("inject") for k in o[:80]) < 60
        assert stream_order(keys, 0) == sorted(keys)


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
