"""CPU tests of the replay stream runner with a fake predictor (no model, no GPU).

Run:  python wam-research/tests/test_replay.py     (or pytest)
"""
import json
import os
import sys

import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "replay"))
from rules import NaiveTTT, NoTTT, Rule, Decision, Update  # noqa: E402
from stream import run_stream, stream_order  # noqa: E402


@contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


class FakePredictor:
    """theta is a scalar; residual of every patch = base(ep, k) + theta. A step moves theta by -lr."""

    def __init__(self, n_chunks, success, lr=0.01):
        self.n_chunks, self.success, self.lr = n_chunks, success, lr
        self.theta, self.calls, self.trained = 0.0, [], []

    def load(self, key):
        return {"meta": {"seed": int(key), "success": self.success[key]}, "n": self.n_chunks[key]}

    def residual(self, key, k, frozen=False):
        self.calls.append((key, k, frozen))
        return np.full(300, 0.1 * k + (0.0 if frozen else self.theta), np.float32)

    def train(self, updates, n_steps):
        self.trained.append([(u.ep_key, u.k) for u in updates])
        out = []
        for _ in range(n_steps):
            self.theta -= self.lr
            out.append(self.theta)
        return out

    def drift(self):
        return abs(self.theta)

    def state_dict(self):
        import torch
        return {"theta": torch.tensor(self.theta)}

    def load_state_dict(self, sd):
        self.theta = float(sd["theta"])


def make(n=4, chunks=5):
    keys = [str(100000 + i) for i in range(n)]
    return keys, FakePredictor({k: chunks for k in keys}, {k: i % 2 == 0 for i, k in enumerate(keys)})


def results(out):
    return [json.loads(l) for l in open(os.path.join(out, "episodes.jsonl"))]


def test_order_seed0_is_recording_order_and_others_permute():
    keys = [str(i) for i in range(10)]
    assert stream_order(keys[::-1], 0) == keys
    o = stream_order(keys, 1)
    assert sorted(o) == keys and o != keys and o == stream_order(keys, 1)


def test_no_ttt_never_trains_and_scores_every_available_chunk(tmp_path):
    keys, pred = make()
    run_stream(pred, NoTTT(), keys, str(tmp_path), 0, 1, {"c": 1}, log=lambda s: None)
    assert pred.trained == [] and pred.theta == 0.0
    # residual k exists for k = 0 .. n-3 (target is chunk k + 2)
    assert [c for c in pred.calls if c[0] == keys[0]] == [(keys[0], k, False) for k in range(3)]
    r = np.load(tmp_path / f"res_{keys[0]}.npz")
    assert np.allclose(r["score"], [0.0, 0.1, 0.2])


def test_naive_ttt_score_is_taken_before_its_own_update(tmp_path):
    keys, pred = make(n=1)
    run_stream(pred, NaiveTTT(), keys, str(tmp_path), 0, 1, {"c": 1}, log=lambda s: None)
    r = np.load(tmp_path / f"res_{keys[0]}.npz")
    # theta: 0 for k=0, -0.01 after first update, -0.02 after second
    assert np.allclose(r["score"], [0.0, 0.1 - 0.01, 0.2 - 0.02])
    assert pred.trained == [[(keys[0], 0)], [(keys[0], 1)], [(keys[0], 2)]]


def test_adapter_is_carried_across_episodes(tmp_path):
    keys, pred = make(n=2)
    run_stream(pred, NaiveTTT(), keys, str(tmp_path), 0, 1, {"c": 1}, log=lambda s: None)
    r2 = np.load(tmp_path / f"res_{keys[1]}.npz")
    assert np.isclose(r2["score"][0], -0.03)   # 3 updates in episode 1, no reset


def test_resume_gives_identical_results(tmp_path):
    keys, pred = make(n=4)
    full = tmp_path / "full"
    run_stream(pred, NaiveTTT(), keys, str(full), 2, 1, {"c": 1}, log=lambda s: None)

    keys, pred = make(n=4)
    part = tmp_path / "part"

    class Crash(Exception):
        pass

    orig = pred.load
    seen = []

    def crashing_load(key):
        if key not in seen:
            seen.append(key)
        if len(seen) == 3:
            raise Crash
        return orig(key)
    pred.load = crashing_load
    with raises(Crash):
        run_stream(pred, NaiveTTT(), keys, str(part), 2, 1, {"c": 1}, log=lambda s: None)
    assert len(results(part)) == 2

    keys, pred = make(n=4)             # fresh process: state must come from disk
    run_stream(pred, NaiveTTT(), keys, str(part), 2, 1, {"c": 1}, log=lambda s: None)
    assert [r["ep"] for r in results(part)] == [r["ep"] for r in results(full)]
    for k in keys:
        a, b = np.load(full / f"res_{k}.npz"), np.load(part / f"res_{k}.npz")
        assert np.allclose(a["score"], b["score"])


def test_config_change_is_refused(tmp_path):
    keys, pred = make(n=1)
    run_stream(pred, NoTTT(), keys, str(tmp_path), 0, 1, {"lr": 1}, log=lambda s: None)
    with raises(SystemExit):
        run_stream(pred, NoTTT(), keys, str(tmp_path), 0, 1, {"lr": 2}, log=lambda s: None)


def test_end_of_episode_updates_and_frozen_residual(tmp_path):
    class LearnFromSuccess(Rule):
        name, needs_frozen, trains = "t", True, True

        def on_residual(self, ep_key, k, r_patch, r_patch_frozen):
            assert np.allclose(r_patch_frozen, 0.1 * k)
            return Decision(score=float(r_patch_frozen.mean()))

        def end_episode(self, ep_key, success):
            return [Update(ep_key, 0)] if success else []

    keys, pred = make(n=2)
    run_stream(pred, LearnFromSuccess(), keys, str(tmp_path), 0, 1, {"c": 1}, log=lambda s: None)
    assert pred.trained == [[(keys[0], 0)]]      # episode 0 succeeded, episode 1 failed


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        if "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
            with tempfile.TemporaryDirectory() as d:
                fn(Path(d))
        else:
            fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
