"""Scenario perturbations for Adapt-or-Alarm rollouts (docs/proposal.md §4.3).

  clean : nothing
  shift : image perturbation from the first step
  onset : the same image perturbation, switched on at a random step in
          [onset.lo, onset.hi] x reference episode length
  mixed : shift + action noise

Image perturbation is applied to the rendered head-camera RGB right before it is
fed to the policy. It is NOT RoboTwin's built-in domain randomization, which
LiLa-WAM was trained on and is therefore in-distribution. One fixed setting is
used for a whole recording batch; only the Gaussian pixel noise is re-sampled
per frame. Order: colour temperature and brightness -> clip (sensor saturation)
-> Gaussian blur -> additive Gaussian noise -> clip.

Action noise is added to the arm joint targets after the policy has produced
them, so the policy's own plan is unchanged and only the executed motion
differs.

Randomness never touches the global numpy / torch RNGs (RoboTwin and the
collector rely on them for the scene and the instruction), so a given seed
gives the same scene and instruction in every scenario. Streams are keyed by
(episode seed, stream id[, control step]) and do not depend on the scenario:
for the same seed, mixed sees exactly the pixel noise that shift sees.

Pure numpy; no simulator or model needed (see tests/test_perturb.py).
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

SCENARIOS = ("clean", "shift", "onset", "mixed")
IMAGE_SCENARIOS = ("shift", "onset", "mixed")

# aloha-agilex qpos action: [left arm 6, left gripper, right arm 6, right gripper]
ACTION_DIM = 14
ARM_IDX = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
GRIPPER_IDX = np.array([6, 13])

_STREAM_IMAGE, _STREAM_ACTION, _STREAM_ONSET = 1, 2, 3


# ----------------------------------------------------------------------------- params
@dataclass(frozen=True)
class ImageParams:
    color_temp: float = 0.0  # R gain = 1 + t, B gain = 1 - t (t > 0 is warmer)
    brightness: float = 1.0  # gain on all channels, applied to sRGB values
    blur_sigma: float = 0.0  # Gaussian blur sigma, pixels at camera resolution
    noise_std: float = 0.0   # additive Gaussian noise std, fraction of full scale (255)

    def __post_init__(self):
        if not -1.0 < self.color_temp < 1.0:
            raise ValueError(f"color_temp must be in (-1, 1), got {self.color_temp}")
        if self.brightness <= 0 or self.blur_sigma < 0 or self.noise_std < 0:
            raise ValueError(f"invalid image params: {self}")

    @property
    def is_identity(self) -> bool:
        return (self.color_temp == 0 and self.brightness == 1
                and self.blur_sigma == 0 and self.noise_std == 0)


@dataclass(frozen=True)
class ActionNoiseParams:
    sigma: float = 0.0          # rad, stationary std of the noise on each arm joint target
    rho: float = 0.0            # AR(1) coefficient per control step (0 = independent steps)
    gripper_sigma: float = 0.0  # std on the gripper command (range [0, 1]); 0 = untouched

    def __post_init__(self):
        if self.sigma < 0 or self.gripper_sigma < 0 or not 0.0 <= self.rho < 1.0:
            raise ValueError(f"invalid action noise params: {self}")

    @property
    def is_identity(self) -> bool:
        return self.sigma == 0 and self.gripper_sigma == 0


@dataclass(frozen=True)
class OnsetParams:
    lo: float = 0.3
    hi: float = 0.7
    # reference episode length per task, in control steps; tasks not listed use step_lim
    ref_steps: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if not 0.0 <= self.lo <= self.hi <= 1.0:
            raise ValueError(f"invalid onset range: [{self.lo}, {self.hi}]")


@dataclass(frozen=True)
class PerturbConfig:
    image: ImageParams = ImageParams()
    action_noise: ActionNoiseParams = ActionNoiseParams()
    onset: OnsetParams = OnsetParams()
    status: str = "provisional"  # "frozen" once the values are recorded in docs/decisions.md

    def resolved(self, scenario: str) -> dict:
        """The parameters that actually take effect in `scenario`, for meta and the batch guard."""
        _check_scenario(scenario)
        out = {"scenario": scenario}
        if scenario in IMAGE_SCENARIOS:
            out["status"] = self.status
            out["image"] = asdict(self.image)
        if scenario == "onset":
            out["onset"] = asdict(self.onset)
        if scenario == "mixed":
            out["action_noise"] = asdict(self.action_noise)
        return out


def _check_scenario(scenario: str):
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")


def load_config(path: str, image_level: Optional[int] = None,
                action_sigma: Optional[float] = None) -> PerturbConfig:
    """Read perturb_config.yaml. The two overrides are for tuning runs only: `image_level`
    picks a row of `image_levels` instead of `image`, `action_sigma` replaces
    `action_noise.sigma`. Any override marks the config as provisional."""
    import yaml

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw = copy.deepcopy(raw)
    status = str(raw.get("status", "provisional"))
    image = raw.get("image") or {}
    if image_level is not None:
        levels = {int(k): v for k, v in (raw.get("image_levels") or {}).items()}
        if image_level not in levels:
            raise ValueError(f"image level {image_level} not in {sorted(levels)} ({path})")
        image, status = levels[image_level], "provisional"
    action = dict(raw.get("action_noise") or {})
    if action_sigma is not None:
        action["sigma"], status = float(action_sigma), "provisional"
    onset = dict(raw.get("onset") or {})
    onset["ref_steps"] = {str(k): int(v) for k, v in (onset.get("ref_steps") or {}).items()}
    return PerturbConfig(image=ImageParams(**image), action_noise=ActionNoiseParams(**action),
                         onset=OnsetParams(**onset), status=status)


def config_digest(resolved: dict) -> str:
    return hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- image
def gaussian_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur over the first two axes (H, W), reflect padding, radius 3 sigma."""
    if sigma <= 0:
        return x
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for axis in (0, 1):
        n = x.shape[axis]
        pad = [(0, 0)] * x.ndim
        pad[axis] = (r, r)
        xp = np.pad(x, pad, mode="reflect")
        out = np.zeros_like(x)
        for i, w in enumerate(k):
            sl = [slice(None)] * x.ndim
            sl[axis] = slice(i, i + n)
            out += w * xp[tuple(sl)]
        x = out
    return x


def apply_image(rgb: np.ndarray, p: ImageParams, rng: Optional[np.random.Generator]) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> perturbed (H, W, 3) uint8. `rng` is only used when noise_std > 0."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8 RGB, got {rgb.shape} {rgb.dtype}")
    if p.is_identity:
        return rgb.copy()
    gains = np.array([1 + p.color_temp, 1.0, 1 - p.color_temp], dtype=np.float32) * p.brightness
    x = np.clip(rgb.astype(np.float32) * gains, 0, 255)
    x = gaussian_blur(x, p.blur_sigma)
    if p.noise_std > 0:
        x = x + rng.normal(0.0, p.noise_std * 255.0, size=x.shape).astype(np.float32)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- episode
class EpisodePerturber:
    """Perturbations for one episode. `step` is the control step about to be executed
    (env.take_action_cnt before take_action), starting at 0."""

    def __init__(self, scenario: str, cfg: PerturbConfig, seed: int, step_lim: int,
                 task: Optional[str] = None):
        _check_scenario(scenario)
        self.scenario, self.cfg, self.seed = scenario, cfg, int(seed)
        self.image_params = cfg.image if scenario in IMAGE_SCENARIOS else None
        self.action_params = cfg.action_noise if scenario == "mixed" else None

        self.onset_step: Optional[int] = None  # first step whose image is perturbed
        self.onset_ref_steps: Optional[int] = None
        if scenario == "onset":
            self.onset_ref_steps = int(cfg.onset.ref_steps.get(task, step_lim))
            u = self._rng(_STREAM_ONSET).uniform(cfg.onset.lo, cfg.onset.hi)
            self.onset_step = int(round(u * self.onset_ref_steps))
        elif self.image_params is not None:
            self.onset_step = 0

        self._act_rng = self._rng(_STREAM_ACTION)
        self._act_noise = None  # AR(1) state, (ACTION_DIM,)
        self._act_next_step = 0

    def _rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, *key]))

    def image_on(self, step: int) -> bool:
        return self.onset_step is not None and step >= self.onset_step

    def image(self, rgb: np.ndarray, step: int) -> Tuple[np.ndarray, bool]:
        """Returns (image to feed the policy, whether it was perturbed). The pixel noise depends
        on (seed, step) only, so it does not matter how many other frames were rendered."""
        if not self.image_on(step):
            return rgb, False
        return apply_image(rgb, self.image_params, self._rng(_STREAM_IMAGE, int(step))), True

    def action(self, action: np.ndarray, step: int) -> np.ndarray:
        """Returns the action to execute. Must be called once per control step, in order."""
        action = np.asarray(action)
        p = self.action_params
        if p is None or p.is_identity:
            return action
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"expected a ({ACTION_DIM},) qpos action, got {action.shape}")
        if step != self._act_next_step:
            raise RuntimeError(f"action noise called for step {step}, expected {self._act_next_step}")
        self._act_next_step += 1

        eps = self._act_rng.standard_normal(ACTION_DIM)
        if self._act_noise is None:
            self._act_noise = eps
        else:
            self._act_noise = p.rho * self._act_noise + np.sqrt(1 - p.rho ** 2) * eps
        out = action.astype(np.float64, copy=True)
        out[ARM_IDX] += p.sigma * self._act_noise[ARM_IDX]
        if p.gripper_sigma > 0:
            out[GRIPPER_IDX] = np.clip(out[GRIPPER_IDX] + p.gripper_sigma * self._act_noise[GRIPPER_IDX],
                                       0.0, 1.0)
        return out.astype(action.dtype if action.dtype.kind == "f" else np.float32)

    def meta(self) -> dict:
        m = {"perturb": self.cfg.resolved(self.scenario)}
        if self.scenario == "onset":
            m["onset_step"] = self.onset_step
            m["onset_ref_steps"] = self.onset_ref_steps
        return m
