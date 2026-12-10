"""Controlled failure injection for the Inject scenario (docs/plan_revision_2026-12-10.md, part 2).

A Clean episode in which one physical event happens at control step s:

  displace : the task object is moved horizontally by a random distance in a random direction
             (its height and orientation are kept, its velocity is set to zero). The new place
             must be free: the object's bounding box may not overlap a robot link or another
             task object there. If it does (typically the object is in a closed gripper and the
             drawn distance is shorter than the object), the distance is increased in steps of
             `dist_step` along the same direction, up to `dist_max`. On a task whose
             object is an articulation with a fixed base (open_microwave) there is nothing to
             move; with `displace.articulated: joint_reset` the joint is put back to the angle
             it had at the start of the episode instead, and the meta says so.
  release  : both gripper commands are forced open for `release.steps` control steps. This is an
             action-level event: the executed action (act_exec) records it, the policy's plan
             does not change.

Timing: s = round(u * ref_steps[task]), u ~ U(lo, hi), read from the `onset` block of
perturb_config.yaml and drawn from the same random stream as the Onset scenario. For a given
seed and task, the injected event therefore happens at the step where Onset would switch on.

The event is applied right before env.take_action() of step s, i.e. after the policy has seen
the observation of that step. With one camera frame per replan (every 16 steps), the first
frame that can show the event is the one of the next replan.

Nothing here touches the global numpy / torch RNGs. Streams are keyed by (episode seed, stream
id), like collect/perturb.py. The module needs numpy only; the simulator objects are used
through the few methods listed in `_Body`, so tests can pass stand-ins (tests/test_inject.py).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

import perturb as P

EVENTS = ("displace", "release")
_STREAM_INJECT = 4  # object choice, direction, distance (timing uses perturb._STREAM_ONSET)

# attribute names of the task objects on the RoboTwin task env
TASK_OBJECTS = {
    "stamp_seal": ("seal",),
    "move_stapler_pad": ("stapler",),
    "place_dual_shoes": ("left_shoe", "right_shoe"),
}
TASK_ARTICULATIONS = {"open_microwave": "microwave"}
# other bodies the displaced object must keep `clearance` away from (besides the two grippers)
TASK_OBSTACLES = {
    "place_dual_shoes": ("left_shoe", "right_shoe", "shoe_box"),
}


# ----------------------------------------------------------------------------- params
@dataclass(frozen=True)
class DisplaceParams:
    dist_lo: float = 0.05     # m
    dist_hi: float = 0.10     # m
    dist_max: float = 0.20    # m, a blocked draw is extended along its direction up to this
    dist_step: float = 0.01   # m
    clearance: float = 0.06   # m, horizontal distance kept from the grippers and the obstacles
    margin: float = 0.01      # m, gap kept between the object's bounding box and other boxes
    xlim: Tuple[float, float] = (-0.45, 0.45)   # m, allowed area on the table (table is 1.2 x 0.7)
    ylim: Tuple[float, float] = (-0.28, 0.25)
    max_tries: int = 32
    articulated: str = "skip"  # what to do on a task without a free object: "skip" | "joint_reset"

    def __post_init__(self):
        if (not 0 < self.dist_lo <= self.dist_hi <= self.dist_max or self.dist_step <= 0
                or self.clearance < 0 or self.margin < 0 or self.max_tries < 1):
            raise ValueError(f"invalid displace params: {self}")
        if self.articulated not in ("skip", "joint_reset"):
            raise ValueError(f"displace.articulated must be skip or joint_reset, got {self.articulated!r}")


@dataclass(frozen=True)
class ReleaseParams:
    steps: int = 16      # control steps the grippers are forced open (16 = one replan interval)
    value: float = 1.0   # gripper command while forced (1 = fully open; RoboTwin calls > 0.8 open)

    def __post_init__(self):
        if self.steps < 1 or not 0.0 <= self.value <= 1.0:
            raise ValueError(f"invalid release params: {self}")


@dataclass(frozen=True)
class InjectConfig:
    event: str = "displace"
    displace: DisplaceParams = DisplaceParams()
    release: ReleaseParams = ReleaseParams()
    lo: float = 0.3
    hi: float = 0.7
    ref_steps: Dict[str, int] = field(default_factory=dict)
    status: str = "provisional"  # "frozen" once the design is recorded in docs/decisions.md

    def __post_init__(self):
        if self.event not in EVENTS:
            raise ValueError(f"unknown event {self.event!r}; expected one of {EVENTS}")
        if not 0.0 <= self.lo <= self.hi <= 1.0:
            raise ValueError(f"invalid timing range: [{self.lo}, {self.hi}]")

    def resolved(self) -> dict:
        """The settings that take effect, for the episode meta and the per-directory guard."""
        params = asdict(self.displace if self.event == "displace" else self.release)
        params = {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
        return {"scenario": "inject", "status": self.status, "event": self.event, self.event: params,
                "timing": {"lo": self.lo, "hi": self.hi, "ref_steps": dict(self.ref_steps)}}


def load_config(path: str, pert_config_path: str, event: Optional[str] = None) -> InjectConfig:
    """Read inject_config.yaml; the timing (lo, hi, ref_steps) always comes from the `onset` block
    of perturb_config.yaml so that the two cannot drift apart. `event` overrides the file's event
    (feasibility runs) and marks the config provisional."""
    import yaml

    with open(path, encoding="utf-8") as f:
        raw = copy.deepcopy(yaml.safe_load(f)) or {}
    with open(pert_config_path, encoding="utf-8") as f:
        onset = dict((yaml.safe_load(f) or {}).get("onset") or {})
    status = str(raw.get("status", "provisional"))
    ev = str(raw.get("event", "displace"))
    if event is not None and event != ev:
        ev, status = event, "provisional"
    d = dict(raw.get("displace") or {})
    for k in ("xlim", "ylim"):
        if k in d:
            d[k] = tuple(float(v) for v in d[k])
    return InjectConfig(event=ev, displace=DisplaceParams(**d), release=ReleaseParams(**(raw.get("release") or {})),
                        lo=float(onset.get("lo", 0.3)), hi=float(onset.get("hi", 0.7)),
                        ref_steps={str(k): int(v) for k, v in (onset.get("ref_steps") or {}).items()},
                        status=status)


# ----------------------------------------------------------------------------- simulator access
class _Body:
    """The few things needed from a RoboTwin Actor (wrapper with `.actor` = sapien Entity)."""

    def __init__(self, wrapper):
        self.entity = getattr(wrapper, "actor", wrapper)

    def pose(self):
        return self.entity.get_pose()

    def xyz(self) -> np.ndarray:
        return np.asarray(self.pose().p, dtype=np.float64)

    def _dynamic(self):
        for c in getattr(self.entity, "get_components", lambda: [])():
            if hasattr(c, "set_linear_velocity"):
                return c
        return None

    def teleport(self, xyz):
        old = self.pose()
        self.entity.set_pose(type(old)(p=[float(v) for v in xyz], q=[float(v) for v in old.q]))
        c = self._dynamic()
        if c is not None:
            c.set_linear_velocity([0.0, 0.0, 0.0])
            c.set_angular_velocity([0.0, 0.0, 0.0])

    def speed(self) -> float:
        c = self._dynamic()
        return float(np.linalg.norm(c.get_linear_velocity())) if c is not None else 0.0

    def aabb(self) -> Optional[np.ndarray]:
        return _aabb(self.entity)


def _aabb(obj) -> Optional[np.ndarray]:
    """World-frame bounding box, shape (2, 3), of the collision shapes of a physics component
    (e.g. an articulation link) or of an entity; None if it has none."""
    comps = [obj] if hasattr(obj, "compute_global_aabb_tight") else list(getattr(obj, "get_components", lambda: [])())
    for c in comps:
        if not hasattr(c, "compute_global_aabb_tight"):
            continue
        if hasattr(c, "get_collision_shapes") and not c.get_collision_shapes():
            continue
        box = np.asarray(c.compute_global_aabb_tight(), dtype=np.float64).reshape(2, 3)
        if np.all(np.isfinite(box)) and np.all(box[1] >= box[0]):
            return box
    return None


def _robot_boxes(env) -> list:
    """Bounding boxes of all links of both arms (one articulation for a dual-arm embodiment)."""
    boxes, seen = [], set()
    for name in ("left_entity", "right_entity"):
        art = getattr(env.robot, name, None)
        if art is None or id(art) in seen:
            continue
        seen.add(id(art))
        boxes += [b for b in map(_aabb, art.get_links()) if b is not None]
    return boxes


def _overlap(a: np.ndarray, b: np.ndarray, margin: float) -> bool:
    return bool(np.all(a[0] - margin < b[1]) and np.all(b[0] - margin < a[1]))


def _gripper_xy(env) -> list:
    return [np.asarray(f(), dtype=np.float64)[:2]
            for f in (env.robot.get_left_tcp_pose, env.robot.get_right_tcp_pose)]


def _gripper_vals(env) -> list:
    return [round(float(env.robot.get_left_gripper_val()), 4), round(float(env.robot.get_right_gripper_val()), 4)]


# ----------------------------------------------------------------------------- episode
class EpisodeInjector:
    """One injected event for one episode. `step` is the control step about to be executed
    (env.take_action_cnt before take_action), starting at 0. Per step, call in this order:
    apply(env, step) -> action(action, step) -> env.take_action(...) -> observe(env, step)."""

    WATCH_STEPS = 48  # control steps after the event during which the object is monitored

    def __init__(self, cfg: InjectConfig, seed: int, step_lim: int, task: str):
        self.cfg, self.seed, self.task = cfg, int(seed), str(task)
        self.ref_steps = int(cfg.ref_steps.get(task, step_lim))
        u = self._rng(P._STREAM_ONSET).uniform(cfg.lo, cfg.hi)  # same draw as Onset's onset step
        self.event_step = int(round(u * self.ref_steps))
        self.applied = False
        self.info: dict = {}
        self._rng_event = self._rng(_STREAM_INJECT)
        self._q0 = None       # articulation joint positions at step 0 (for joint_reset)
        self._watch = None    # _Body monitored after a displacement

    def _rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, *key]))

    # ---- physical event -------------------------------------------------------------------
    def apply(self, env, step: int) -> bool:
        """Call before take_action of every step. Returns True on the step the event happens."""
        art = TASK_ARTICULATIONS.get(self.task)
        if step == 0 and art and self.cfg.event == "displace" and self.cfg.displace.articulated == "joint_reset":
            self._q0 = np.array(getattr(env, art).actor.get_qpos(), dtype=np.float64)
        if step != self.event_step:
            return False
        self.info = {"gripper_val": _gripper_vals(env)}
        if self.cfg.event == "release":
            self.applied = True
        elif self.task in TASK_OBJECTS:
            self._displace(env)
        elif art and self._q0 is not None:
            a = getattr(env, art).actor
            self.info.update(variant="joint_reset", articulation=art,
                             qpos_before=np.round(np.asarray(a.get_qpos(), float), 4).tolist(),
                             qpos_after=np.round(self._q0, 4).tolist())
            a.set_qpos(self._q0)
            a.set_qvel(np.zeros_like(self._q0))
            self.applied = True
        else:
            self.info["skipped"] = f"no free object to displace in task {self.task}"
        return self.applied

    def _displace(self, env):
        p = self.cfg.displace
        names = TASK_OBJECTS[self.task]
        name = names[int(self._rng_event.integers(len(names)))]
        body = _Body(getattr(env, name))
        start = body.xyz()
        bias = np.asarray(getattr(env, "table_xy_bias", [0.0, 0.0]), dtype=np.float64)
        others = [_Body(getattr(env, o)) for o in TASK_OBSTACLES.get(self.task, ()) if o != name]
        keep_off = _gripper_xy(env) + [o.xyz()[:2] for o in others]
        own = body.aabb()
        boxes = [] if own is None else _robot_boxes(env) + [b for b in (o.aabb() for o in others) if b is not None]
        self.info.update(variant="object", object=name, pos_before=np.round(start, 4).tolist(),
                         boxes_checked=len(boxes))

        def free(xy) -> bool:
            rel = xy - bias
            if not (p.xlim[0] <= rel[0] <= p.xlim[1] and p.ylim[0] <= rel[1] <= p.ylim[1]):
                return False
            if any(np.linalg.norm(xy - k) < p.clearance for k in keep_off):
                return False
            shift = np.array([xy[0] - start[0], xy[1] - start[1], 0.0])
            return not any(_overlap(own + shift, b, p.margin) for b in boxes)

        for n_try in range(1, p.max_tries + 1):
            ang = self._rng_event.uniform(0.0, 2.0 * np.pi)
            drawn = self._rng_event.uniform(p.dist_lo, p.dist_hi)
            unit = np.array([np.cos(ang), np.sin(ang)])
            n_ext = int(np.floor((p.dist_max - drawn) / p.dist_step + 1e-9))
            dist = next((d for d in (drawn + i * p.dist_step for i in range(n_ext + 1))
                         if free(start[:2] + d * unit)), None)
            if dist is None:
                continue
            target = np.array([*(start[:2] + dist * unit), start[2]])
            body.teleport(target)
            self._watch = body
            self.applied = True
            self.info.update(pos_after=np.round(target, 4).tolist(), dist=round(float(dist), 4),
                             dist_drawn=round(float(drawn), 4), angle=round(float(ang), 4), tries=n_try,
                             max_speed=0.0, z_min=float(target[2]), z_max=float(target[2]))
            return
        self.info["skipped"] = f"no free spot for {name} in {p.max_tries} tries"

    # ---- action-level event ---------------------------------------------------------------
    def release_on(self, step: int) -> bool:
        return (self.cfg.event == "release"
                and self.event_step <= step < self.event_step + self.cfg.release.steps)

    def action(self, action: np.ndarray, step: int) -> np.ndarray:
        """Returns the action to execute (the gripper commands are forced open during a release)."""
        action = np.asarray(action)
        if not self.release_on(step):
            return action
        if action.shape != (P.ACTION_DIM,):
            raise ValueError(f"expected a ({P.ACTION_DIM},) qpos action, got {action.shape}")
        out = action.astype(action.dtype if action.dtype.kind == "f" else np.float32, copy=True)
        out[P.GRIPPER_IDX] = self.cfg.release.value
        return out

    # ---- sanity monitor -------------------------------------------------------------------
    def observe(self, env, step: int):
        """Call after take_action. Tracks the displaced object for WATCH_STEPS steps so that a
        physics blow-up (object shot away or fallen through the table) shows up in the meta."""
        if self._watch is None or not (self.event_step <= step < self.event_step + self.WATCH_STEPS):
            return
        z = float(self._watch.xyz()[2])
        self.info["max_speed"] = round(max(self.info["max_speed"], self._watch.speed()), 4)
        self.info["z_min"] = round(min(self.info["z_min"], z), 4)
        self.info["z_max"] = round(max(self.info["z_max"], z), 4)
        self.info["pos_last"] = np.round(self._watch.xyz(), 4).tolist()

    def meta(self) -> dict:
        return {"inject": self.cfg.resolved(), "event_step": self.event_step,
                "event_ref_steps": self.ref_steps, "event_applied": bool(self.applied),
                "event_info": self.info}
