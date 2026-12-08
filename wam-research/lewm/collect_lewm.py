#!/usr/bin/env python
"""Closed-loop rollouts of a pretrained LeWorldModel with its CEM planner, dumping what the
foresight residual and offline replay need (Adapt-or-Alarm, second platform).

The rollout itself is the official evaluation (le-wm eval.py + stable-worldmodel
World.evaluate): start state and goal come from a dataset trajectory (goal = the state
`goal_offset_steps` later), the planner replans every `receding_horizon` action blocks, and an
episode succeeds if the environment reports `terminated` within `eval_budget` steps. We only
record around it; evaluation settings are read from the official config/eval/<env>.yaml.

Time base. One model step = one action block = `action_block` (5) environment steps. Block
boundary j is environment step 5j; o_j is the frame there and A_j the 5 normalised environment
actions executed from it, concatenated (what the action encoder takes).

Residual at boundary j+1 (j = 0..J-1), all with the frozen model in eval mode:
    z_j      = projector(encoder(o_j))                         actual embedding (192-d)
    zhat_j+1 = pred_proj(predictor(z_{j-2..j}, A_{j-2..j}))[-1]  teacher-forced, executed actions,
                                                              context = last min(j+1, 3) boundaries
    r_mse[j] = mean_d (zhat_j+1 - z_j+1)^2                     the training loss's own distance
    r_cos[j] = 1 - cos(zhat_j+1, z_j+1)                        same form as the LiLa-WAM residual
    novelty_mse[j] = mean_d (z_j - z_j+1)^2                    "copy the current frame" baseline
Open-loop variant (the planner's own foresight): from each replanning boundary p, roll the
predictor forward on its own predictions with the executed blocks, exactly as the planner does
(1 real frame of context), and compare with the actual embeddings h = 1..horizon blocks later:
    r_ol_mse[p_idx, h-1], r_ol_cos[p_idx, h-1]   (NaN where the episode ended first)

One .npz per episode (resumable), plus a line in episodes.jsonl:
    frames (J+1,H,W,3) u8 | actions_env (T,A) f32 | actions_norm (T,A) f32 | z (J+1,D) f32
    zhat (J,D) f32 | r_mse, r_cos, novelty_mse (J,) | r_ol_mse, r_ol_cos (P,horizon)
    goal_frame (H,W,3) u8 | z_goal (D,) | goal_cost (J+1,) = sum_d (z_j - z_goal)^2
    plan_cost (P,) = CEM elite cost at each replan | meta (json)
T = executed environment steps, J = T // action_block (a partial last block is dropped).

Roots come from the environment: STABLEWM_HOME (datasets/, checkpoints/) and LEWM_CODE (the
le-wm checkout, for its eval configs).
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import tv_tensors
from torchvision.transforms import v2 as transforms


def img_transform(img_size):  # identical to le-wm eval.py
    import stable_pretraining as spt
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=img_size),
    ])


def load_cfg(env, overrides):
    from hydra import compose, initialize_config_dir
    cfg_dir = str(Path(os.environ["LEWM_CODE"]) / "config" / "eval")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        return compose(config_name=env, overrides=overrides)


def sample_episodes(dataset, cfg, n, seed):
    """Start points, sampled exactly as le-wm eval.py does (n and seed play num_eval and seed)."""
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_all = dataset.get_col_data(col)
    step_all = dataset.get_col_data("step_idx")
    ep_ids = np.unique(ep_all)
    lengths = np.array([np.max(step_all[ep_all == e]) + 1 for e in ep_ids]) if len(ep_ids) < 5000 else None
    if lengths is None:  # same result, vectorised for large datasets
        order = np.argsort(ep_all, kind="stable")
        bounds = np.r_[np.nonzero(np.diff(ep_all[order]))[0], len(order) - 1]
        lengths = np.maximum.reduceat(step_all[order], np.r_[0, bounds[:-1] + 1]) + 1
    max_start = dict(zip(ep_ids.tolist(), (lengths - cfg.eval.goal_offset_steps - 1).tolist()))
    max_start_per_row = np.array([max_start[e] for e in ep_all.tolist()])
    valid = np.nonzero(step_all <= max_start_per_row)[0]
    g = np.random.default_rng(seed)
    rows = np.sort(valid[g.choice(len(valid) - 1, size=n, replace=False)])
    data = dataset.get_row_data(rows)
    return np.asarray(data[col]).reshape(-1), np.asarray(data["step_idx"]).reshape(-1)


class Recorder:
    """Wraps world._get_actions / world.envs.step / policy.solver to record one batch of envs."""

    def __init__(self, world, policy, block):
        self.world, self.policy, self.block = world, policy, block
        n = world.num_envs
        self.frames = [[] for _ in range(n)]     # frame at every block boundary seen by the policy
        self.actions = [[] for _ in range(n)]    # env-space action per executed step
        self.alive = np.ones(n, dtype=bool)
        self.success = np.zeros(n, dtype=bool)
        self.plan_cost = [[] for _ in range(n)]
        self.t = 0
        self._orig_get, self._orig_step, self._orig_solve = world._get_actions, world.envs.step, policy.solver.solve
        world._get_actions, world.envs.step, policy.solver.solve = self._get_actions, self._step, self._solve
        self._replan_idx = []

    def restore(self):
        self.world._get_actions, self.world.envs.step, self.policy.solver.solve = \
            self._orig_get, self._orig_step, self._orig_solve

    def _grab(self, i):
        f = np.asarray(self.world.infos["pixels"][i])
        return (f[-1] if f.ndim > 3 else f).copy()

    def _solve(self, info_dict, init_action=None):
        out = self._orig_solve(info_dict, init_action=init_action)
        for row, i in enumerate(self._replan_idx):
            self.plan_cost[i].append(float(out["costs"][row]))
        return out

    def _get_actions(self):
        if self.t % self.block == 0:
            for i in np.nonzero(self.alive)[0]:
                self.frames[i].append(self._grab(i))
        self._replan_idx = [i for i in range(self.world.num_envs)
                            if len(self.policy._action_buffer[i]) == 0 and self.alive[i]]
        act = self._orig_get()
        for i in np.nonzero(self.alive)[0]:
            self.actions[i].append(np.asarray(act[i], dtype=np.float32).reshape(-1).copy())
        return act

    def _step(self, actions, mask=None):
        out = self._orig_step(actions, mask=mask)
        self.t += 1
        term, trunc = np.asarray(out[2], dtype=bool), np.asarray(out[3], dtype=bool)
        self.success |= self.alive & term
        self.alive &= ~(term | trunc)
        return out

    def finish(self):
        """Last boundary frame of episodes that ended exactly on a block boundary (finished
        environments are frozen by World in 'wait' mode, so their last frame is still there)."""
        for i in range(self.world.num_envs):
            n = len(self.actions[i])
            if n % self.block == 0 and len(self.frames[i]) == n // self.block:
                self.frames[i].append(self._grab(i))


@torch.no_grad()
def residuals(model, tf, frames, goal_frame, actions_norm, block, horizon, replan_every, device):
    """All per-episode quantities defined in the module docstring."""
    hs = getattr(model.predictor, "num_frames", 3)
    px = torch.stack([tf(tv_tensors.Image(torch.from_numpy(f).permute(2, 0, 1))) for f in list(frames) + [goal_frame]])
    emb = model.encode({"pixels": px.unsqueeze(0).to(device)})["emb"][0].float()  # (J+2, D)
    z, zg = emb[:-1], emb[-1]
    J = z.shape[0] - 1
    D = z.shape[1]
    out = {"z": z.cpu().numpy(), "z_goal": zg.cpu().numpy(),
           "goal_cost": (z - zg).pow(2).sum(-1).cpu().numpy()}
    if J == 0:
        e = np.zeros((0,), np.float32)
        out.update(zhat=np.zeros((0, D), np.float32), r_mse=e, r_cos=e, novelty_mse=e,
                   r_ol_mse=np.zeros((0, horizon), np.float32), r_ol_cos=np.zeros((0, horizon), np.float32))
        return out
    A = torch.from_numpy(actions_norm[:J * block]).reshape(1, J, -1).to(device)  # (1, J, block*act_dim)
    act_emb = model.action_encoder(A)                                             # (1, J, D)
    zhat = []
    for j in range(J):
        lo = max(0, j + 1 - hs)
        zhat.append(model.predict(z[None, lo:j + 1], act_emb[:, lo:j + 1])[0, -1])
    zhat = torch.stack(zhat)
    tgt = z[1:]
    out["zhat"] = zhat.cpu().numpy()
    out["r_mse"] = (zhat - tgt).pow(2).mean(-1).cpu().numpy()
    out["r_cos"] = (1 - F.cosine_similarity(zhat, tgt, dim=-1)).cpu().numpy()
    out["novelty_mse"] = (z[:-1] - tgt).pow(2).mean(-1).cpu().numpy()
    starts = list(range(0, J, replan_every))
    ol_mse = np.full((len(starts), horizon), np.nan, np.float32)
    ol_cos = np.full((len(starts), horizon), np.nan, np.float32)
    for pi, p in enumerate(starts):
        embs = [z[p]]
        for h in range(1, horizon + 1):
            if p + h > J:
                break
            lo = max(0, len(embs) - hs)
            ctx = torch.stack(embs[lo:])[None]
            pred = model.predict(ctx, act_emb[:, p + lo:p + len(embs)])[0, -1]
            embs.append(pred)
            ol_mse[pi, h - 1] = float((pred - z[p + h]).pow(2).mean())
            ol_cos[pi, h - 1] = float(1 - F.cosine_similarity(pred, z[p + h], dim=-1))
    out["r_ol_mse"], out["r_ol_cos"] = ol_mse, ol_cos
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=["pusht", "cube", "tworoom", "reacher"])
    ap.add_argument("--policy", required=True, help="checkpoint name as for le-wm eval.py, e.g. quentinll/lewm-pusht")
    ap.add_argument("--n_episodes", type=int, default=50, help="size of the sampled episode set (official num_eval = 50)")
    ap.add_argument("--seed", type=int, default=42, help="sampling and solver seed (official = 42)")
    ap.add_argument("--batch", type=int, default=10, help="environments run in parallel")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    import hydra
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from sklearn import preprocessing
    from stable_worldmodel.world.world import _apply_callables, _extract_init_goal

    cfg = load_cfg(a.env, [f"policy={a.policy}", f"seed={a.seed}", f"solver.device={a.device}"])
    block, horizon, replan_every = cfg.plan_config.action_block, cfg.plan_config.horizon, cfg.plan_config.receding_horizon
    out_dir = Path(a.out_root) / a.env
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = swm.data.HDF5Dataset(cfg.eval.dataset_name, keys_to_cache=list(cfg.dataset.keys_to_cache),
                                   cache_dir=swm.data.utils.get_cache_dir())
    process = {}
    for col in cfg.dataset.keys_to_cache:  # as in eval.py
        if col == "pixels":
            continue
        d = dataset.get_col_data(col)
        process[col] = preprocessing.StandardScaler().fit(d[~np.isnan(d).any(axis=1)])
        if col != "action":
            process[f"goal_{col}"] = process[col]
    ep_ids, starts = sample_episodes(dataset, cfg, a.n_episodes, a.seed)
    name = lambda e, s: f"ep_{int(e):06d}_{int(s):04d}"
    todo = [k for k in range(a.n_episodes) if not (out_dir / f"{name(ep_ids[k], starts[k])}.npz").exists()]
    print(f"[lewm] {a.env}: {a.n_episodes - len(todo)}/{a.n_episodes} done", flush=True)
    if not todo:
        return

    model = swm.wm.utils.load_pretrained(cfg.policy).to(a.device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    tf = img_transform(cfg.eval.img_size)
    callables = OmegaConf.to_container(cfg.eval.get("callables"), resolve=True)
    world_kwargs = OmegaConf.to_container(cfg.world, resolve=False)
    world_kwargs.pop("num_envs"), world_kwargs.pop("max_episode_steps")

    for b0 in range(0, len(todo), a.batch):
        idx = todo[b0:b0 + a.batch]
        n = len(idx)
        t0 = time.time()
        world = swm.World(**world_kwargs, num_envs=n, max_episode_steps=2 * cfg.eval.eval_budget, image_shape=(224, 224))
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(**cfg.plan_config),
                                             process=process, transform={"pixels": tf, "goal": tf})
        world.set_policy(policy)
        rec = Recorder(world, policy, block)
        # ---- the body of World._evaluate_from_dataset, with our recorder around it ----
        init_state, goal_state, _ = _extract_init_goal(dataset, ep_ids[idx].tolist(), starts[idx].tolist(),
                                                       cfg.eval.goal_offset_steps)
        world.reset(seed=init_state.get("seed"))
        merged = {**init_state, **goal_state}
        for i in range(n):
            _apply_callables(world.envs.envs[i].unwrapped, callables, {k: v[i] for k, v in merged.items()})
        prefix = world.infos["pixels"].shape[:2]
        for src in (init_state, goal_state):
            for k, v in src.items():
                if k in world.infos or k in goal_state:
                    world.infos[k] = np.broadcast_to(v[:, None, ...], prefix + v.shape[1:]).copy()
        goal_snapshot = {k: world.infos[k].copy() for k in goal_state}
        from copy import deepcopy
        world._run(max_steps=cfg.eval.eval_budget, mode="wait",
                   on_step=lambda w: w.infos.update(deepcopy(goal_snapshot)))
        rec.finish()
        rec.restore()
        t_roll = time.time() - t0
        goal_frames = np.asarray(goal_snapshot["goal"])
        for i, k in enumerate(idx):
            acts = np.stack(rec.actions[i]) if rec.actions[i] else np.zeros((0, 1), np.float32)
            T = len(acts)
            J = T // block
            frames = np.stack(rec.frames[i][:J + 1])
            acts_norm = process["action"].transform(acts).astype(np.float32)
            gf = goal_frames[i]
            gf = (gf[-1] if gf.ndim > 3 else gf).copy()
            res = residuals(model, tf, frames, gf, acts_norm, block, horizon, replan_every, a.device)
            meta = {"env": a.env, "policy": a.policy, "dataset_episode": int(ep_ids[k]), "start_step": int(starts[k]),
                    "sample_index": int(k), "n_episodes": a.n_episodes, "seed": a.seed,
                    "success": bool(rec.success[i]), "steps": int(T), "blocks": int(J),
                    "eval_budget": int(cfg.eval.eval_budget), "goal_offset_steps": int(cfg.eval.goal_offset_steps),
                    "action_block": int(block), "horizon": int(horizon), "receding_horizon": int(replan_every),
                    "history_size": int(getattr(model.predictor, "num_frames", 3)), "device": a.device,
                    "batch_envs": n, "batch_wall_sec": round(t_roll, 1)}
            path = out_dir / f"{name(ep_ids[k], starts[k])}.npz"
            tmp = str(path) + ".tmp.npz"
            np.savez(tmp, frames=frames, goal_frame=gf, actions_env=acts, actions_norm=acts_norm,
                     plan_cost=np.asarray(rec.plan_cost[i], np.float32), meta=np.array(json.dumps(meta)), **res)
            os.replace(tmp, path)
            with open(out_dir / "episodes.jsonl", "a") as f:
                f.write(json.dumps(meta) + "\n")
        world.close()
        print(f"[lewm] batch of {n}: {int(rec.success.sum())}/{n} success, rollout {t_roll:.1f}s "
              f"({t_roll / n:.1f}s/episode), total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
