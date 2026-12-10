"""Checks for collect/inject.py. CPU only; the simulator is replaced by small stand-ins.

Run:  python wam-research/tests/test_inject.py     (or pytest)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLLECT = os.path.join(HERE, "..", "collect")
sys.path.insert(0, COLLECT)
import inject as I  # noqa: E402
import perturb as P  # noqa: E402

PERT_CONFIG = os.path.join(COLLECT, "perturb_config.yaml")
INJECT_CONFIG = os.path.join(COLLECT, "inject_config.yaml")
STEP_LIM = 400
REF = {"stamp_seal": 130, "place_dual_shoes": 218, "open_microwave": 205, "move_stapler_pad": 144}


# ----------------------------------------------------------------------------- stand-ins
class Pose:
    def __init__(self, p, q=(1, 0, 0, 0)):
        self.p, self.q = np.array(p, float), np.array(q, float)


class Dyn:
    def __init__(self):
        self.v, self.w = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])

    def set_linear_velocity(self, v):
        self.v = np.array(v, float)

    def set_angular_velocity(self, w):
        self.w = np.array(w, float)

    def get_linear_velocity(self):
        return self.v


class Box:
    """Physics component with collision shapes: a box of the given half sizes around the entity
    (or a fixed box when it stands for a robot link)."""

    def __init__(self, half, entity=None, centre=None, shapes=1):
        self.half, self.entity, self.centre, self.shapes = np.array(half, float), entity, centre, shapes

    def get_collision_shapes(self):
        return [object()] * self.shapes

    def compute_global_aabb_tight(self):
        c = np.array(self.centre, float) if self.entity is None else self.entity.get_pose().p
        return np.array([c - self.half, c + self.half])


class Entity:
    def __init__(self, p, q=(0.5, 0.5, -0.5, -0.5), dynamic=True, half=None):
        self._pose, self.dyn = Pose(p, q), (Dyn() if dynamic else None)
        self.box = Box(half, entity=self) if half is not None else None

    def get_pose(self):
        return self._pose

    def set_pose(self, pose):
        self._pose = pose

    def get_components(self):
        return [object()] + ([self.dyn] if self.dyn else []) + ([self.box] if self.box else [])


class Arm:  # sapien articulation: get_links() returns the link components
    def __init__(self, links):
        self.links = links

    def get_links(self):
        return self.links


class Wrapper:  # RoboTwin Actor: the sapien entity is in .actor
    def __init__(self, *a, **k):
        self.actor = Entity(*a, **k)


class Articulation:
    def __init__(self, q):
        self.q, self.qv = np.array(q, float), np.ones(len(q))

    def get_qpos(self):
        return self.q

    def set_qpos(self, q):
        self.q = np.array(q, float)

    def set_qvel(self, v):
        self.qv = np.array(v, float)


class Robot:
    def __init__(self, left=(-0.3, -0.2, 0.9), right=(0.3, -0.2, 0.9), grip=(1.0, 1.0)):
        self.left, self.right, self.grip = left, right, grip

    def get_left_tcp_pose(self):
        return list(self.left) + [1, 0, 0, 0]

    def get_right_tcp_pose(self):
        return list(self.right) + [1, 0, 0, 0]

    def get_left_gripper_val(self):
        return self.grip[0]

    def get_right_gripper_val(self):
        return self.grip[1]


class Env:
    table_xy_bias = [0.0, 0.0]

    def __init__(self, **objs):
        self.robot = Robot()
        for k, v in objs.items():
            setattr(self, k, v)


def _cfg(event="displace", **kw):
    return I.InjectConfig(event=event, ref_steps=dict(REF), **kw)


def _act(step):
    return np.linspace(0.1, 0.6, P.ACTION_DIM).astype(np.float32) * (1 + 0.001 * step)


def _run_until_event(inj, env):
    for step in range(inj.event_step + 1):
        hit = inj.apply(env, step)
        assert hit == (step == inj.event_step and inj.applied)
    return inj


# ----------------------------------------------------------------------------- tests
def test_event_step_equals_the_onset_step_of_the_same_seed():
    pcfg = P.PerturbConfig(onset=P.OnsetParams(lo=0.3, hi=0.7, ref_steps=dict(REF)))
    steps = []
    for seed in range(100000, 100100):
        for task in REF:
            inj = I.EpisodeInjector(_cfg(), seed=seed, step_lim=STEP_LIM, task=task)
            ons = P.EpisodePerturber("onset", pcfg, seed=seed, step_lim=STEP_LIM, task=task)
            assert inj.event_step == ons.onset_step and inj.ref_steps == REF[task]
            assert round(0.3 * REF[task]) <= inj.event_step <= round(0.7 * REF[task])
        steps.append(inj.event_step)
    assert len(set(steps)) > 20
    # the event type does not change the timing; an unknown task falls back to the step limit
    a = I.EpisodeInjector(_cfg("release"), seed=100003, step_lim=STEP_LIM, task="stamp_seal")
    b = I.EpisodeInjector(_cfg("displace"), seed=100003, step_lim=STEP_LIM, task="stamp_seal")
    assert a.event_step == b.event_step
    assert I.EpisodeInjector(_cfg(), seed=1, step_lim=STEP_LIM, task="other").ref_steps == STEP_LIM


def test_displace_moves_the_object_once_keeps_height_and_orientation_and_stops_it():
    for seed in range(100000, 100060):
        env = Env(seal=Wrapper([0.1, 0.0, 0.76]))
        inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=seed, step_lim=STEP_LIM, task="stamp_seal"), env)
        ent = env.seal.actor
        d = ent.get_pose().p - np.array([0.1, 0.0, 0.76])
        assert inj.applied and inj.info["object"] == "seal" and inj.info["variant"] == "object"
        assert 0.05 - 1e-9 <= np.hypot(d[0], d[1]) <= 0.10 + 1e-9 and d[2] == 0
        assert abs(np.hypot(d[0], d[1]) - inj.info["dist"]) < 1e-3
        assert np.array_equal(ent.get_pose().q, [0.5, 0.5, -0.5, -0.5])
        assert not ent.dyn.v.any() and not ent.dyn.w.any()
        # nothing happens on later steps, and the action is never touched
        before = ent.get_pose().p.copy()
        assert inj.apply(env, inj.event_step + 1) is False
        assert np.array_equal(ent.get_pose().p, before)
        a = _act(inj.event_step)
        assert inj.action(a, inj.event_step) is a
        assert inj.meta()["event_applied"] is True and inj.meta()["event_step"] == inj.event_step


def test_displace_is_reproducible_and_does_not_touch_global_rngs():
    np.random.seed(7)
    ref = np.random.rand(4)
    np.random.seed(7)
    out = []
    for _ in range(2):
        env = Env(stapler=Wrapper([0.0, -0.1, 0.75]))
        inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=100005, step_lim=STEP_LIM, task="move_stapler_pad"), env)
        out.append(env.stapler.actor.get_pose().p.copy())
    assert np.array_equal(out[0], out[1])
    assert np.array_equal(np.random.rand(4), ref)
    env = Env(stapler=Wrapper([0.0, -0.1, 0.75]))
    _run_until_event(I.EpisodeInjector(_cfg(), seed=100006, step_lim=STEP_LIM, task="move_stapler_pad"), env)
    assert not np.array_equal(env.stapler.actor.get_pose().p, out[0])


def test_displace_respects_table_limits_and_clearance():
    # object near the +x edge of the allowed area, right gripper just beside it
    for seed in range(100000, 100080):
        env = Env(seal=Wrapper([0.42, 0.0, 0.76]))
        env.robot = Robot(right=(0.42, -0.09, 0.9))
        inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=seed, step_lim=STEP_LIM, task="stamp_seal"), env)
        assert inj.applied
        x, y, _ = env.seal.actor.get_pose().p
        assert -0.45 <= x <= 0.45 and -0.28 <= y <= 0.25
        assert np.hypot(x - 0.42, y + 0.09) >= 0.06
    # two shoes: one is picked per seed, and it lands away from the other shoe and the shoe box
    picked = set()
    for seed in range(100000, 100080):
        env = Env(left_shoe=Wrapper([-0.25, 0.0, 0.741]), right_shoe=Wrapper([0.25, 0.0, 0.741]),
                  shoe_box=Wrapper([0.0, -0.13, 0.74], dynamic=False))
        inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=seed, step_lim=STEP_LIM, task="place_dual_shoes"), env)
        name = inj.info["object"]
        picked.add(name)
        other = "right_shoe" if name == "left_shoe" else "left_shoe"
        moved = getattr(env, name).actor.get_pose().p
        assert np.array_equal(getattr(env, other).actor.get_pose().p[:2], [0.25 if other == "right_shoe" else -0.25, 0.0])
        for o in (other, "shoe_box"):
            assert np.linalg.norm(moved[:2] - getattr(env, o).actor.get_pose().p[:2]) >= 0.06
    assert picked == {"left_shoe", "right_shoe"}
    # no free spot at all -> the event is skipped and reported, nothing moves
    tight = I.DisplaceParams(xlim=(0.0, 0.001), ylim=(0.0, 0.001), max_tries=5)
    env = Env(seal=Wrapper([0.3, 0.0, 0.76]))
    inj = _run_until_event(I.EpisodeInjector(_cfg(displace=tight), seed=1, step_lim=STEP_LIM, task="stamp_seal"), env)
    assert not inj.applied and "skipped" in inj.info and inj.meta()["event_applied"] is False
    assert np.array_equal(env.seal.actor.get_pose().p, [0.3, 0.0, 0.76])


def test_displace_leaves_the_bounding_boxes_of_robot_links_and_obstacles():
    """A shoe held in a closed gripper: the fingers are inside its bounding box, so a short
    displacement would leave the two overlapping (in the simulator the shoe is then shot away)."""
    shoe_half, finger_half = [0.05, 0.13, 0.04], [0.02, 0.02, 0.06]
    extended = 0
    for seed in range(100000, 100080):
        env = Env(left_shoe=Wrapper([-0.25, 0.0, 0.78], half=shoe_half),
                  right_shoe=Wrapper([0.25, 0.0, 0.78], half=shoe_half),
                  shoe_box=Wrapper([0.0, -0.13, 0.78], dynamic=False, half=[0.12, 0.08, 0.05]))
        env.robot = Robot(left=(-0.25, 0.0, 0.85), right=(0.25, 0.0, 0.85), grip=(0.0, 0.0))
        fingers = [Box(finger_half, centre=[x, 0.0, 0.80]) for x in (-0.25, 0.25)]
        no_shape = Box([9, 9, 9], centre=[0, 0, 0.8], shapes=0)      # a link without collision shapes
        far_up = Box([0.5, 0.5, 0.05], centre=[0.0, 0.0, 1.2])       # an arm link high above the table
        env.robot.left_entity = Arm([fingers[0], no_shape, far_up])
        env.robot.right_entity = Arm([fingers[1]])
        inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=seed, step_lim=STEP_LIM, task="place_dual_shoes"), env)
        assert inj.applied and inj.info["boxes_checked"] == 5       # 3 link boxes + other shoe + shoe box
        name = inj.info["object"]
        moved = getattr(env, name).actor
        own = moved.box.compute_global_aabb_tight()
        others = [f.compute_global_aabb_tight() for f in fingers] + [
            getattr(env, o).actor.box.compute_global_aabb_tight()
            for o in ("left_shoe", "right_shoe", "shoe_box") if o != name]
        assert not any(I._overlap(own, b, 0.01 - 1e-9) for b in others)
        d = float(np.linalg.norm(moved.get_pose().p[:2] - [(-0.25 if name == "left_shoe" else 0.25), 0.0]))
        assert abs(d - inj.info["dist"]) < 1e-3 and 0.05 <= inj.info["dist_drawn"] <= 0.10
        assert inj.info["dist_drawn"] - 1e-9 <= inj.info["dist"] <= 0.20 + 1e-9
        k = (inj.info["dist"] - inj.info["dist_drawn"]) / 0.01
        assert abs(k - round(k)) < 1e-2                              # whole steps of dist_step
        extended += inj.info["dist"] > inj.info["dist_drawn"] + 1e-6
        assert moved.get_pose().p[2] == 0.78
    assert extended > 40          # in most directions 5-10 cm is not enough to clear the fingers
    # one articulation for both arms is not counted twice; no boxes -> the old behaviour
    arm = Arm([Box(finger_half, centre=[0.1, 0.0, 0.8])])
    env = Env(seal=Wrapper([0.1, 0.0, 0.76], half=[0.02, 0.02, 0.03]))
    env.robot.left_entity = env.robot.right_entity = arm
    inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=100001, step_lim=STEP_LIM, task="stamp_seal"), env)
    assert inj.applied and inj.info["boxes_checked"] == 1
    env = Env(seal=Wrapper([0.1, 0.0, 0.76]))
    env.robot.left_entity = env.robot.right_entity = arm
    inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=100001, step_lim=STEP_LIM, task="stamp_seal"), env)
    assert inj.applied and inj.info["boxes_checked"] == 0 and inj.info["dist"] == inj.info["dist_drawn"]
    assert I._overlap(np.array([[0, 0, 0], [1, 1, 1]]), np.array([[1.005, 0, 0], [2, 1, 1]]), 0.01)
    assert not I._overlap(np.array([[0, 0, 0], [1, 1, 1]]), np.array([[1.02, 0, 0], [2, 1, 1]]), 0.01)


def test_articulated_task_joint_reset_or_skip():
    env = Env(microwave=Wrapper([0, 0.2, 0.8]))
    env.microwave.actor = Articulation([0.0])
    inj = I.EpisodeInjector(_cfg(displace=I.DisplaceParams(articulated="joint_reset")), seed=100002,
                            step_lim=STEP_LIM, task="open_microwave")
    for step in range(inj.event_step + 1):
        if step == 5:
            env.microwave.actor.q = np.array([0.9])   # the policy has opened the door meanwhile
        inj.apply(env, step)
    assert inj.applied and inj.info["variant"] == "joint_reset"
    assert env.microwave.actor.q.tolist() == [0.0] and not env.microwave.actor.qv.any()
    assert inj.info["qpos_before"] == [0.9] and inj.info["qpos_after"] == [0.0]
    # default: skip, and say so
    env.microwave.actor = Articulation([0.9])
    inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=100002, step_lim=STEP_LIM, task="open_microwave"), env)
    assert not inj.applied and "skipped" in inj.info and env.microwave.actor.q.tolist() == [0.9]


def test_release_forces_both_grippers_open_for_k_steps_only():
    cfg = _cfg("release", release=I.ReleaseParams(steps=16, value=1.0))
    env = Env(seal=Wrapper([0.1, 0.0, 0.76]))
    env.robot = Robot(grip=(0.05, 1.0))
    inj = I.EpisodeInjector(cfg, seed=100009, step_lim=STEP_LIM, task="stamp_seal")
    s = inj.event_step
    forced = []
    for step in range(s + 40):
        inj.apply(env, step)
        a = _act(step)
        out = inj.action(a, step)
        if s <= step < s + 16:
            assert out.dtype == np.float32 and np.all(out[P.GRIPPER_IDX] == 1.0)
            assert np.array_equal(out[P.ARM_IDX], a[P.ARM_IDX]) and out is not a
            forced.append(step)
        else:
            assert out is a
        inj.observe(env, step)
    assert forced == list(range(s, s + 16))
    assert inj.applied and inj.info["gripper_val"] == [0.05, 1.0]
    assert np.array_equal(env.seal.actor.get_pose().p, [0.1, 0.0, 0.76])   # no object is moved
    try:
        inj.action(np.zeros(7, np.float32), s)
    except ValueError:
        return
    raise AssertionError("a wrong action shape should be rejected during the release")


def test_observe_reports_a_blow_up():
    env = Env(seal=Wrapper([0.1, 0.0, 0.76]))
    inj = _run_until_event(I.EpisodeInjector(_cfg(), seed=100000, step_lim=STEP_LIM, task="stamp_seal"), env)
    ent = env.seal.actor
    for i, step in enumerate(range(inj.event_step, inj.event_step + inj.WATCH_STEPS + 5)):
        if i == 3:
            ent.dyn.v = np.array([0.0, 9.0, 0.0])
            ent.set_pose(Pose([0.1, 0.5, 0.2], ent.get_pose().q))
        inj.observe(env, step)
    assert inj.info["max_speed"] == 9.0 and inj.info["z_min"] == 0.2 and inj.info["z_max"] == 0.76
    assert inj.info["pos_last"] == [0.1, 0.5, 0.2]


def test_config_files_and_resolved():
    cfg = I.load_config(INJECT_CONFIG, PERT_CONFIG)
    pcfg = P.load_config(PERT_CONFIG)
    assert cfg.event in I.EVENTS and cfg.status in ("provisional", "frozen")
    assert (cfg.lo, cfg.hi, cfg.ref_steps) == (pcfg.onset.lo, pcfg.onset.hi, pcfg.onset.ref_steps)
    assert set(REF) <= set(cfg.ref_steps)
    r = cfg.resolved()
    assert r["scenario"] == "inject" and r["event"] == cfg.event and set(r) == {
        "scenario", "status", "event", cfg.event, "timing"}
    other = "release" if cfg.event == "displace" else "displace"
    o = I.load_config(INJECT_CONFIG, PERT_CONFIG, event=other)
    assert o.event == other and o.status == "provisional" and other in o.resolved()
    assert P.config_digest(r) != P.config_digest(o.resolved())
    import json
    json.dumps(r), json.dumps(o.resolved())          # must be serialisable for perturb.json
    for bad in (dict(event="explode"), dict(lo=0.8, hi=0.2)):
        try:
            I.InjectConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be rejected")
    for bad in (dict(dist_lo=0.2, dist_hi=0.1), dict(dist_hi=0.3), dict(dist_step=0), dict(articulated="teleport")):
        try:
            I.DisplaceParams(**bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be rejected")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
