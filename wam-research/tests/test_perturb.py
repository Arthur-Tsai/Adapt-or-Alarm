"""Checks for collect/perturb.py. CPU only, no simulator or model.

Run:  python wam-research/tests/test_perturb.py     (or pytest)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLLECT = os.path.join(HERE, "..", "collect")
sys.path.insert(0, COLLECT)
import perturb as P  # noqa: E402

CONFIG = os.path.join(COLLECT, "perturb_config.yaml")
STEP_LIM = 600


def _img(seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(240, 320, 3), dtype=np.uint8)


def _cfg(**kw):
    base = dict(image=P.ImageParams(color_temp=0.15, brightness=0.7, blur_sigma=1.5, noise_std=0.04),
                action_noise=P.ActionNoiseParams(sigma=0.02))
    base.update(kw)
    return P.PerturbConfig(**base)


def _act(step):
    return np.linspace(-1, 1, P.ACTION_DIM).astype(np.float32) * (1 + 0.01 * step)


def test_clean_is_identity():
    p = P.EpisodePerturber("clean", _cfg(), seed=100000, step_lim=STEP_LIM)
    img = _img()
    for step in (0, 16, 599):
        out, on = p.image(img, step)
        assert out is img and on is False
        assert np.array_equal(p.action(_act(step), step), _act(step))
    assert p.meta() == {"perturb": {"scenario": "clean"}}


def test_shift_starts_at_step_zero_and_has_no_action_noise():
    p = P.EpisodePerturber("shift", _cfg(), seed=100000, step_lim=STEP_LIM)
    img = _img()
    out, on = p.image(img, 0)
    assert on and out.dtype == np.uint8 and out.shape == img.shape
    assert not np.array_equal(out, img)
    assert np.array_equal(p.action(_act(0), 0), _act(0))


def test_image_components():
    flat = np.full((240, 320, 3), 100, dtype=np.uint8)
    warm = P.apply_image(flat, P.ImageParams(color_temp=0.2), None)
    assert tuple(warm[0, 0]) == (120, 100, 80)
    dark = P.apply_image(flat, P.ImageParams(brightness=0.5), None)
    assert tuple(dark[0, 0]) == (50, 50, 50)
    # blur keeps a flat image flat and spreads an impulse without changing its sum
    assert np.array_equal(P.apply_image(flat, P.ImageParams(blur_sigma=2.0), None), flat)
    imp = np.zeros((41, 41, 1), dtype=np.float32)
    imp[20, 20] = 1.0
    b = P.gaussian_blur(imp, 2.0)
    assert abs(b.sum() - 1.0) < 1e-4 and b[20, 20, 0] < 0.1 and b[20, 26, 0] > 0
    # noise has the requested std
    noisy = P.apply_image(flat, P.ImageParams(noise_std=0.04), np.random.default_rng(0))
    assert abs((noisy.astype(float) - 100).std() - 0.04 * 255) < 0.3
    # saturation: bright warm pixels clip at 255
    assert P.apply_image(np.full((8, 8, 3), 250, np.uint8), P.ImageParams(color_temp=0.3), None)[0, 0, 0] == 255


def test_image_noise_depends_only_on_seed_and_step():
    img = _img()
    a = P.EpisodePerturber("shift", _cfg(), seed=100000, step_lim=STEP_LIM)
    b = P.EpisodePerturber("shift", _cfg(), seed=100000, step_lim=STEP_LIM)
    a.image(img, 0)  # an extra render in one run must not change later frames
    assert np.array_equal(a.image(img, 32)[0], b.image(img, 32)[0])
    assert not np.array_equal(a.image(img, 32)[0], a.image(img, 48)[0])
    c = P.EpisodePerturber("shift", _cfg(), seed=100001, step_lim=STEP_LIM)
    assert not np.array_equal(a.image(img, 32)[0], c.image(img, 32)[0])


def test_mixed_is_shift_plus_action_noise():
    img = _img()
    s = P.EpisodePerturber("shift", _cfg(), seed=100007, step_lim=STEP_LIM)
    m = P.EpisodePerturber("mixed", _cfg(), seed=100007, step_lim=STEP_LIM)
    assert np.array_equal(s.image(img, 16)[0], m.image(img, 16)[0])
    acts = np.stack([m.action(_act(t), t) for t in range(400)])
    clean = np.stack([_act(t) for t in range(400)])
    d = acts - clean
    assert acts.dtype == np.float32
    assert np.all(d[:, P.GRIPPER_IDX] == 0)
    assert abs(d[:, P.ARM_IDX].std() - 0.02) < 0.002
    # reproducible, and different across seeds
    m2 = P.EpisodePerturber("mixed", _cfg(), seed=100007, step_lim=STEP_LIM)
    assert np.array_equal(acts[:10], np.stack([m2.action(_act(t), t) for t in range(10)]))
    m3 = P.EpisodePerturber("mixed", _cfg(), seed=100008, step_lim=STEP_LIM)
    assert not np.array_equal(acts[0], m3.action(_act(0), 0))


def test_action_noise_ar1_and_gripper():
    cfg = _cfg(action_noise=P.ActionNoiseParams(sigma=0.05, rho=0.9, gripper_sigma=0.5))
    m = P.EpisodePerturber("mixed", cfg, seed=3, step_lim=STEP_LIM)
    zero = np.zeros(P.ACTION_DIM, dtype=np.float32)
    zero[P.GRIPPER_IDX] = 0.5
    d = np.stack([m.action(zero, t) for t in range(5000)])
    arm = d[:, P.ARM_IDX]
    assert abs(arm.std() - 0.05) < 0.01                      # stationary std is sigma
    r = np.mean([np.corrcoef(arm[:-1, j], arm[1:, j])[0, 1] for j in range(arm.shape[1])])
    assert abs(r - 0.9) < 0.03                               # lag-1 correlation is rho
    g = d[:, P.GRIPPER_IDX]
    assert g.min() >= 0.0 and g.max() <= 1.0 and g.std() > 0.1


def test_action_noise_must_be_called_in_order():
    m = P.EpisodePerturber("mixed", _cfg(), seed=1, step_lim=STEP_LIM)
    m.action(_act(0), 0)
    try:
        m.action(_act(2), 2)
    except RuntimeError:
        return
    raise AssertionError("skipping a step should raise")


def test_onset_timing():
    cfg = _cfg(onset=P.OnsetParams(lo=0.3, hi=0.7, ref_steps={"stamp_seal": 200}))
    img = _img()
    steps = []
    for seed in range(100000, 100200):
        p = P.EpisodePerturber("onset", cfg, seed=seed, step_lim=STEP_LIM, task="stamp_seal")
        assert 60 <= p.onset_step <= 140 and p.onset_ref_steps == 200
        assert p.image(img, p.onset_step - 1)[1] is False
        assert p.image(img, p.onset_step)[1] is True
        assert np.array_equal(p.action(_act(0), 0), _act(0))
        steps.append(p.onset_step)
        assert p.meta()["onset_step"] == p.onset_step
    assert len(set(steps)) > 30 and min(steps) < 75 and max(steps) > 125
    # tasks without a reference length fall back to the step limit
    q = P.EpisodePerturber("onset", cfg, seed=100000, step_lim=STEP_LIM, task="open_microwave")
    assert q.onset_ref_steps == STEP_LIM and 180 <= q.onset_step <= 420
    # same seed -> same onset
    q2 = P.EpisodePerturber("onset", cfg, seed=100000, step_lim=STEP_LIM, task="open_microwave")
    assert q.onset_step == q2.onset_step


def test_global_rngs_are_untouched():
    np.random.seed(123)
    ref = np.random.rand(5)
    np.random.seed(123)
    for scen in P.SCENARIOS:
        p = P.EpisodePerturber(scen, _cfg(), seed=100000, step_lim=STEP_LIM)
        p.image(_img(), 300)
        p.action(_act(0), 0)
    assert np.array_equal(np.random.rand(5), ref)


def test_config_file_and_resolved():
    cfg = P.load_config(CONFIG)
    assert cfg.status in ("provisional", "frozen")
    assert not cfg.image.is_identity and not cfg.action_noise.is_identity
    for level in range(1, 6):
        P.load_config(CONFIG, image_level=level)
    lv5 = P.load_config(CONFIG, image_level=5, action_sigma=0.1)
    assert lv5.status == "provisional" and lv5.action_noise.sigma == 0.1
    r = {s: cfg.resolved(s) for s in P.SCENARIOS}
    assert r["clean"] == {"scenario": "clean"}
    assert set(r["shift"]) == {"scenario", "status", "image"}
    assert set(r["onset"]) == {"scenario", "status", "image", "onset"}
    assert set(r["mixed"]) == {"scenario", "status", "image", "action_noise"}
    assert P.config_digest(r["mixed"]) != P.config_digest(lv5.resolved("mixed"))
    for bad in (dict(color_temp=1.5), dict(brightness=0), dict(noise_std=-1)):
        try:
            P.ImageParams(**bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be rejected")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
