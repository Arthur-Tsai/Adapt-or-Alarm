"""Tests for replay/g2_mixed_eval.py on synthetic replay outputs. Run: python tests/test_g2_mixed_eval.py"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "replay"))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import g2_mixed_eval as G  # noqa: E402
from g0_same_task import analyse  # noqa: E402

TAG = G.NAIVE_TAG


def write_run(d, eps):
    """eps: list of (key, task, success, score array)."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "episodes.jsonl"), "w") as f:
        for pos, (k, t, ok, s) in enumerate(eps):
            meta = {"task": t, "seed": int(k), "success": ok}
            np.savez(os.path.join(d, f"res_{k}.npz"), r=s, score=s, meta=json.dumps(meta))
            f.write(json.dumps({"pos": pos, "ep": k, "drift": 1.0 + pos}) + "\n")
    json.dump({"order": [e[0] for e in eps], "done": len(eps)}, open(os.path.join(d, "progress.json"), "w"))


def make(root, tasks, naive_fn, n=40, seed=0, scen="mixed"):
    """No-TTT: failures score higher (informative). Naive = naive_fn(no_ttt_series, fail)."""
    rng = np.random.default_rng(seed)
    for ti, t in enumerate(tasks):
        eps = []
        for i in range(n):
            ok = bool(i % 2)
            L = int(rng.integers(G.DEFAULT_WINDOWS[t] - 2, 20))  # some episodes are not still running
            s = rng.normal(0.2, 0.02, L) + (0 if ok else 0.03)
            eps.append((str(100000 + 1000 * ti + i), t, ok, s.astype(np.float32)))
        write_run(os.path.join(root, "no_ttt", scen, t, "order0"), eps)
        for o in (0, 1, 2):
            r2 = np.random.default_rng(100 + o)
            nv = [(k, tt, ok, naive_fn(s, not ok, r2).astype(np.float32)) for k, tt, ok, s in eps]
            write_run(os.path.join(root, TAG, scen, t, f"order{o}"), nv)


def run(root, tasks=G.ALL_TASKS, seeds=(0, 1, 2), scen="mixed"):
    task, fail, keys, base, naive, drift = G.collect(root, scen, tasks, list(seeds))
    res = G.evaluate(task, fail, base, naive, G.DEFAULT_WINDOWS, n_boot=300)
    return task, fail, base, res


def test_identical_rules_give_zero_delta():
    with tempfile.TemporaryDirectory() as root:
        make(root, G.ALL_TASKS, lambda s, f, r: s.copy())
        _, _, _, res = run(root)
        assert abs(res["delta"]) < 1e-12
        assert max(abs(res["ci_delta"][0]), abs(res["ci_delta"][1])) < 1e-12
        assert G.decide(res, G.ALL_TASKS).startswith("G2-Mixed NOT PASSED")


def test_blinding_passes():
    # Naive erases the failure offset: failures look like successes
    with tempfile.TemporaryDirectory() as root:
        make(root, G.ALL_TASKS, lambda s, f, r: r.normal(0.2, 0.02, len(s)))
        _, _, _, res = run(root)
        assert res["auroc_no_ttt"] > 0.8 and res["delta"] < -0.2 and res["ci_delta"][1] < 0
        assert G.decide(res, G.ALL_TASKS) == "G2-Mixed PASSED (blinding)"


def test_partial_tasks_are_preliminary():
    tasks = ["move_stapler_pad"]
    with tempfile.TemporaryDirectory() as root:
        make(root, tasks, lambda s, f, r: r.normal(0.2, 0.02, len(s)))
        _, _, _, res = run(root, tasks)
        assert G.decide(res, tasks).startswith("PRELIMINARY")


def test_no_ttt_matches_g0_same_task():
    # the registered metric must equal analysis/g0_same_task.py on the same residual series
    with tempfile.TemporaryDirectory() as root:
        make(root, G.ALL_TASKS, lambda s, f, r: s.copy())
        task, fail, base, res = run(root)
        rows = [{"task": t, "fail": bool(f), "r": e["score"]} for t, f, e in zip(task, fail, base)]
        _, ref = analyse(rows, G.DEFAULT_WINDOWS)
        assert abs(ref["auroc"] - res["auroc_no_ttt"]) < 1e-12
        # still-running filter actually drops episodes in this data
        assert 0 < res["keep"].sum() < len(task)


def test_mismatched_lengths_are_refused():
    with tempfile.TemporaryDirectory() as root:
        make(root, ["stamp_seal"], lambda s, f, r: s[:-1])
        try:
            run(root, ["stamp_seal"])
        except SystemExit as e:
            assert "length or label differs" in str(e)
        else:
            raise AssertionError("expected SystemExit")


def test_perturbed_scenario_needs_confirmation():
    with tempfile.TemporaryDirectory() as root:
        make(root, ["stamp_seal"], lambda s, f, r: s.copy())
        cmd = [sys.executable, os.path.join(HERE, "..", "replay", "g2_mixed_eval.py"), "--root", root,
               "--tasks", "stamp_seal"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode != 0 and "refusing AUROC" in p.stderr
        p = subprocess.run(cmd + ["--confirm_registered"], capture_output=True, text=True)
        assert p.returncode == 0 and "PRELIMINARY" in p.stdout, p.stderr


def test_halves_follow_stream_position():
    # each Naive stream has its own order; blinding only in the second half of that order
    tasks = G.ALL_TASKS
    with tempfile.TemporaryDirectory() as root:
        make(root, tasks, lambda s, f, r: s.copy())
        for t in tasks:
            for o in (0, 1, 2):
                d = os.path.join(root, TAG, "mixed", t, f"order{o}")
                order = json.load(open(os.path.join(d, "progress.json")))["order"]
                perm = list(np.random.default_rng(o).permutation(order))
                r2 = np.random.default_rng(7 + o)
                eps = []
                for pos, k in enumerate(perm):
                    z = np.load(os.path.join(d, f"res_{k}.npz"))
                    m = json.loads(str(z["meta"]))
                    sc = z["score"] if pos < len(perm) // 2 else r2.normal(0.2, 0.02, len(z["score"]))
                    eps.append((k, t, m["success"], np.asarray(sc, np.float32)))
                write_run(d, eps)
        task, fail, keys, base, naive, drift = G.collect(root, "mixed", tasks, [0, 1, 2])
        res = G.evaluate(task, fail, base, naive, G.DEFAULT_WINDOWS, n_boot=50)
        rows = G.halves(task, fail, res["keep"], res["s0"], res["s1"], naive)
        assert len(rows) == 6
        for s, name, n, nf, a0, a1 in rows:
            if name == "first":
                assert abs(a1 - a0) < 1e-12
            else:
                assert a1 - a0 < -0.2
        with tempfile.NamedTemporaryFile(suffix=".tsv") as f:
            G.write_scores(f.name, task, fail, keys, naive, res)
            lines = open(f.name).read().splitlines()
            assert len(lines) == 1 + 3 * len(task)
            pos = sorted(int(l.split("\t")[5]) for l in lines[1:] if l.split("\t")[4] == "0"
                         and l.split("\t")[0] == "stamp_seal")
            assert pos == list(range(40))


def test_per_chunk():
    # Naive erases the failure offset only from chunk 3 on: per-chunk diff ~0 before, negative after
    def fn(s, f, r):
        out = s.copy()
        out[3:] = r.normal(0.2, 0.02, max(0, len(s) - 3))
        return out
    with tempfile.TemporaryDirectory() as root:
        make(root, ["open_microwave"], fn, n=80)
        task, fail, keys, base, naive, drift = G.collect(root, "mixed", ["open_microwave"], [0, 1, 2])
        rows = G.per_chunk(task, fail, base, naive)
        assert rows and all(nf >= 5 and ns >= 5 for _, _, nf, ns, _, _ in rows)
        for t, k, nf, ns, a0, a1 in rows:
            if k < 3:
                assert abs(a1 - a0) < 1e-12
            elif ns >= 20:   # late chunks with few successes are too noisy to test
                assert a1 - a0 < -0.2, (k, a0, a1)
        assert any(k >= 3 and ns >= 20 for _, k, _, ns, _, _ in rows)


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
