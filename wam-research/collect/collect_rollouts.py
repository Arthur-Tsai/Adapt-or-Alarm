#!/usr/bin/env python
"""Phase A rollout collection for LiLa-WAM on RoboTwin (Adapt-or-Alarm).

Runs the frozen LiLa-WAM policy closed-loop, exactly like the official
eval_vla_bridge.py (same seeds, same expert pre-check, same model inputs),
and dumps per-chunk features needed for offline replay (one .npz per episode,
resumable).

Differences from the official eval (efficiency only, model inputs unchanged):
  * fast observations: the head camera (the only camera LiLa-WAM uses) is
    rendered only at steps where the policy predicts a new chunk; other steps
    only read the end-effector pose, which needs no rendering.
  * eval video logging is disabled (the dumped per-chunk images replace it).

Per chunk k (prediction at control step q_k, every 16 steps) we store:
  img          (H,W,3) uint8   head camera RGB fed to the model
  state        (L,16)  f32     proprio history fed to the model
  chunk_raw    (32,14) f32     denormalized action chunk before B-spline smoothing
  chunk        (32,14) f32     executed/smoothed chunk (first 16 are executed)
  feat         (300,1024) f16  DINOv3 layer -4 patch features of img
                               (= foresight target; actual future of chunk k is feat of chunk k+2, Δ=32)
  pred_last    (300,1024) f16  future_feat_decoder(cond_tokens) at the last ODE step
  pred_t1      (300,1024) f16  same, from one extra forward at t=1 with the final actions
  cond         (68,768) f16    cond_tokens of the t=1 pass
  dit_attn     (12,68) f16     DiT self-attn, action queries -> cond tokens (mean over heads & action queries), t=1 pass
  adapter_attn (4,64,305) f16  adapter cross-attn, queries -> DINO tokens (1 CLS + 4 reg + 300 patches), t=1 pass
  act_exec     (16,14) f32     actions actually sent to the simulator while this chunk was active
                               (= chunk[:16] plus action noise in mixed); NaN rows = not executed
  pert_on      ()      bool    whether img is the perturbed image (always False in clean)

Scenarios (--scenario, see collect/perturb.py and collect/perturb_config.yaml):
  clean / shift / onset / mixed. In the perturbed scenarios img, feat and everything the model
  computes come from the perturbed head-camera image, i.e. what the policy actually saw.
"""
import argparse
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))  # before eval_vla_bridge changes the cwd
sys.path.insert(0, HERE)
import inject as I  # noqa: E402
import perturb as P  # noqa: E402

ROBOTWIN_ROOT = os.environ.get("ROBOTWIN_ROOT", f"/tmp2/{os.environ['USER']}/RoboTwin_lila")
VLA_ROOT = os.environ.get("VLA_ROOT", f"/tmp2/{os.environ['USER']}/LiLa-WAM")
sys.path.insert(0, ROBOTWIN_ROOT)
sys.path.append(VLA_ROOT)

import eval_vla_bridge as B  # noqa: E402  (chdirs to ROBOTWIN_ROOT, sets up RoboTwin imports)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from envs import CONFIGS_PATH  # noqa: E402
from envs.utils.create_actor import UnStableError  # noqa: E402
from description.utils.generate_episode_instructions import generate_episode_descriptions  # noqa: E402
from robotwin_infer import RobotWinInference, bspline_smooth  # noqa: E402
from models.vla_model_fm import modulate  # noqa: E402


# ----------------------------------------------------------------------------- model
class DumpingInference(RobotWinInference):
    """RobotWinInference that records per-chunk features. Action outputs are identical."""

    def reset(self):
        super().reset()
        self.records = []
        self.cur_step = -1

    def _capture_pass(self, x_final, qpos_cond, feats):
        am = self.model.action_model
        A = am.action_len
        dit_w, ada_w = [], []
        saved = []

        for blk in am.blocks:
            def fwd(x, emb_t, attn_mask=None, _b=blk):
                (sh1, sc1, g1, sh2, sc2, g2) = _b.adaLN_modulation(emb_t).chunk(6, dim=1)
                xn = modulate(_b.norm1(x), sh1, sc1)
                out, w = _b.attn1(xn, xn, xn, attn_mask=attn_mask, need_weights=True,
                                  average_attn_weights=True)
                dit_w.append(w[0, :A, A:].float().mean(0))
                x = x + g1.unsqueeze(1) * out
                xn = modulate(_b.norm2(x), sh2, sc2)
                return x + g2.unsqueeze(1) * _b.mlp(xn)
            saved.append((blk, None))
            blk.forward = fwd

        for adapter in am.dino_adapters:
            for layer in adapter.transformer_decoder.layers:
                def mha(x, mem, attn_mask, key_padding_mask, is_causal=False, _l=layer):
                    out, w = _l.multihead_attn(x, mem, mem, attn_mask=attn_mask,
                                               key_padding_mask=key_padding_mask,
                                               need_weights=True, average_attn_weights=True)
                    ada_w.append(w[0].float())
                    return _l.dropout2(out)
                saved.append((layer, "_mha_block"))
                layer._mha_block = mha
        try:
            t1 = torch.ones(1, device=self.device, dtype=self.dtype)
            preds = am(t=t1, noisy_actions=x_final, qpos_history=qpos_cond,
                       dino_features_list=feats, task_cond=self.task_cond)
            cond = preds["cond_tokens"]
            pred = am.future_feat_decoder(cond)
        finally:
            for mod, attr in saved:
                if attr is None:
                    del mod.forward
                else:
                    delattr(mod, attr)
        return pred, cond, torch.stack(dit_w), torch.stack(ada_w)

    @torch.no_grad()
    def _predict_chunk(self, observation, instruction=""):
        batch = self.processor.process(observation)
        qpos_cond = self.model.normalize_state(batch['state'])
        feats = self.model.get_vision_features(batch['pixel_values'])

        action_len = self.config.common.action_chunk_size
        action_dim = self.config.common.action_dim
        x_t = torch.randn((1, action_len, action_dim), device=self.device, dtype=self.dtype)
        steps = torch.linspace(0, 1, self.num_inference_steps + 1, device=self.device, dtype=self.dtype)
        for i in range(self.num_inference_steps):
            t_curr = steps[i]
            dt = steps[i + 1] - t_curr
            preds = self.model.action_model(t=t_curr.unsqueeze(0), noisy_actions=x_t,
                                            qpos_history=qpos_cond, dino_features_list=feats,
                                            task_cond=self.task_cond)
            x_t = x_t + preds["final_pred"] * dt
        cond_last = preds["cond_tokens"]

        action_np_raw = self.model.denormalize_action(x_t)[0].float().cpu().numpy()
        action_np = bspline_smooth(action_np_raw, degree=3, num_ctrl_pts=8) if self.smooth_actions else action_np_raw

        # ---- extra recording (does not affect the returned actions) ----
        am = self.model.action_model
        skip = 1 + self.model.num_register_tokens
        pred_last = am.future_feat_decoder(cond_last)
        pred_t1, cond_t1, dit_w, ada_w = self._capture_pass(x_t, qpos_cond, feats)
        def f16(t):
            return t.float().cpu().numpy().astype(np.float16)
        self.records.append({
            "q_step": self.cur_step,
            "img": observation['observation'][self.processor.camera_name]['rgb'].copy(),
            "state": batch['state'][0].float().cpu().numpy(),
            "chunk_raw": action_np_raw.astype(np.float32),
            "chunk": np.asarray(action_np, dtype=np.float32),
            "feat": f16(feats[-1][0, skip:, :]),
            "pred_last": f16(pred_last[0]),
            "pred_t1": f16(pred_t1[0]),
            "cond": f16(cond_t1[0]),
            "dit_attn": f16(dit_w),
            "adapter_attn": f16(ada_w),
        })
        return action_np


# ----------------------------------------------------------------------------- env
def build_env_args(task_name, task_config):
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = "official"
    embodiment_type = args.get("embodiment")
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        emb = yaml.load(f.read(), Loader=yaml.FullLoader)
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        cam = yaml.load(f.read(), Loader=yaml.FullLoader)
    hct = args["camera"]["head_camera_type"]
    args["head_camera_h"] = cam[hct]["h"]
    args["head_camera_w"] = cam[hct]["w"]
    assert len(embodiment_type) == 1, "only single embodiment supported (aloha-agilex)"
    args["left_robot_file"] = args["right_robot_file"] = emb[embodiment_type[0]]["file_path"]
    args["dual_arm_embodied"] = True
    args["left_embodiment_config"] = B.get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = B.get_embodiment_config(args["right_robot_file"])
    args["eval_video_log"] = False
    args["policy_name"] = "test_policy"
    args["save_dir"] = "/tmp/_unused"
    return args


def fast_obs(env, need_image):
    obs = {"observation": {}, "endpose": {
        "left_endpose": env.get_arm_pose("left"),
        "left_gripper": env.robot.get_left_gripper_val(),
        "right_endpose": env.get_arm_pose("right"),
        "right_gripper": env.robot.get_right_gripper_val(),
    }}
    if need_image:
        env._update_render()
        cams = env.cameras
        cam = cams.static_camera_list[cams.static_camera_name.index("head_camera")]
        cam.take_picture()
        rgba = (cam.get_picture("Color") * 255).clip(0, 255).astype("uint8")
        obs["observation"]["head_camera"] = {"rgb": rgba[:, :, :3]}
    return obs


# ----------------------------------------------------------------------------- io
def load_progress(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"checked": {}}


def save_json_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=str)
    os.replace(tmp, path)


def save_episode(path, recs, meta):
    keys = recs[0].keys() if recs else []
    arrays = {k: np.stack([r[k] for r in recs]) for k in keys}
    arrays["meta"] = np.array(json.dumps(meta))
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--scenario", default="clean", choices=list(P.SCENARIOS) + ["inject"])
    ap.add_argument("--pert_config", default=os.path.join(HERE, "perturb_config.yaml"))
    ap.add_argument("--image_level", type=int, default=None,
                    help="tuning only: use this row of image_levels instead of the config's image block")
    ap.add_argument("--action_sigma", type=float, default=None,
                    help="tuning only: override action_noise.sigma (rad)")
    ap.add_argument("--inject_config", default=os.path.join(HERE, "inject_config.yaml"))
    ap.add_argument("--inject_event", default=None, choices=list(I.EVENTS),
                    help="feasibility runs only: override the event of the inject config")
    ap.add_argument("--task_config", default="demo_clean")
    ap.add_argument("--n_episodes", type=int, required=True)
    ap.add_argument("--out_root", default=f"/tmp2/{os.environ['USER']}/data/rollouts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=38.0,
                    help="do not start a new episode after this many minutes (clean exit before timeout)")
    ap.add_argument("--official_obs", action="store_true",
                    help="use env.get_obs() every step like the official eval (slow; for A/B checks)")
    ap.add_argument("--verify_obs", action="store_true",
                    help="at the first prediction, compare fast head image with get_obs() and print the diff")
    a = ap.parse_args()

    t_start = time.time()
    out_dir = os.path.join(a.out_root, a.scenario, a.task)
    os.makedirs(out_dir, exist_ok=True)
    prog_path = os.path.join(out_dir, "progress.json")
    prog = load_progress(prog_path)
    done = {f[3:-4] for f in os.listdir(out_dir) if f.startswith("ep_") and f.endswith(".npz")}
    print(f"[collect] {a.task}/{a.scenario}: {len(done)} done, target {a.n_episodes}", flush=True)

    # ---- perturbation settings: one fixed setting per output directory ----
    pcfg = P.load_config(a.pert_config, image_level=a.image_level, action_sigma=a.action_sigma)
    icfg = None
    if a.scenario == "inject":  # a Clean rollout plus one injected event (collect/inject.py)
        icfg = I.load_config(a.inject_config, a.pert_config, event=a.inject_event)
        resolved, status = icfg.resolved(), icfg.status
    else:
        resolved, status = pcfg.resolved(a.scenario), pcfg.status
    guard_path = os.path.join(out_dir, "perturb.json")
    if os.path.exists(guard_path):
        with open(guard_path) as f:
            prev = json.load(f)
        if prev != resolved:
            sys.exit(f"[collect] {out_dir} was started with different perturbation settings:\n"
                     f"  existing: {json.dumps(prev, sort_keys=True)}\n"
                     f"  now:      {json.dumps(resolved, sort_keys=True)}\n"
                     "Use another --out_root, or restore the settings.")
    elif done and a.scenario != "clean":
        sys.exit(f"[collect] {out_dir} has episodes but no perturb.json; refusing to mix settings.")
    else:
        save_json_atomic(resolved, guard_path)
    print(f"[collect] perturbation {P.config_digest(resolved)}: {json.dumps(resolved, sort_keys=True)}",
          flush=True)
    if a.scenario != "clean" and status != "frozen":
        print("[collect] WARNING: perturbation settings are provisional (not recorded in "
              "docs/decisions.md); do not use this data for any gate.", flush=True)

    if len(done) >= a.n_episodes:
        return

    args = build_env_args(a.task, a.task_config)
    env = B.class_decorator(a.task)
    ckpt = os.path.join(VLA_ROOT, "checkpoints_vla/official/checkpoint_epoch_4.pt")
    model = DumpingInference(config_path=os.path.join(os.path.dirname(ckpt), "config.yaml"),
                             checkpoint_path=ckpt,
                             norm_stats_path=os.path.join(VLA_ROOT, "utils/stat-500-all.json"))
    model.set_task(a.task)
    print(f"[collect] model loaded in {time.time() - t_start:.0f}s", flush=True)

    args["eval_mode"] = True
    clear_cache_freq = args["clear_cache_freq"]
    seed = 100000 * (1 + a.seed)
    n_valid = 0  # index among seeds passing the expert check (official episode order)
    ep_times = []
    verified = False

    while len(done) < a.n_episodes:
        elapsed = (time.time() - t_start) / 60
        est = (np.mean(ep_times) / 60) if ep_times else 3.0
        if elapsed + est > a.max_minutes:
            print(f"[collect] stopping: {elapsed:.1f} min elapsed, next ep est {est:.1f} min", flush=True)
            break
        s = str(seed)
        # ---- expert pre-check (cached) ----
        if s not in prog["checked"]:
            args["render_freq"] = 0
            ok, info = False, None
            try:
                env.setup_demo(now_ep_num=n_valid, seed=seed, is_test=True, **args)
                info = env.play_once()
                ok = bool(env.plan_success and env.check_success())
                env.close_env()
            except Exception as e:  # UnStableError and others, as in the official eval
                print(f"[collect] seed {seed} expert error: {e}", flush=True)
                env.close_env()
            prog["checked"][s] = {"ok": ok, "info": info["info"] if ok else None}
            save_json_atomic(prog, prog_path)
        if not prog["checked"][s]["ok"]:
            seed += 1
            continue
        if s in done:
            n_valid += 1
            seed += 1
            continue

        # ---- policy rollout ----
        t_ep = time.time()
        env.setup_demo(now_ep_num=n_valid, seed=seed, is_test=True, **args)
        instr = np.random.choice(generate_episode_descriptions(a.task, [prog["checked"][s]["info"]], 1)[0]["unseen"])
        env.set_instruction(instruction=instr)
        torch.manual_seed(seed)
        model.reset()
        pert = P.EpisodePerturber("clean" if icfg else a.scenario, pcfg, seed=seed,
                                  step_lim=env.step_lim, task=a.task)
        inj = I.EpisodeInjector(icfg, seed=seed, step_lim=env.step_lim, task=a.task) if icfg else None
        cam_name = model.processor.camera_name
        exec_by_chunk, pert_on_by_chunk = [], []
        n_render = 0
        while env.take_action_cnt < env.step_lim:
            step = env.take_action_cnt
            need = len(model.action_queue) == 0
            if a.official_obs:
                obs = env.get_obs()
            else:
                obs = fast_obs(env, need)
                if need and a.verify_obs and not verified:
                    ref = env.get_obs()["observation"]["head_camera"]["rgb"]
                    d = np.abs(ref.astype(int) - obs["observation"]["head_camera"]["rgb"].astype(int))
                    print(f"[verify_obs] shape {ref.shape} mean|diff| {d.mean():.3f} max {d.max()}", flush=True)
                    verified = True
            n_render += int(need or a.official_obs)
            img_on = False
            if cam_name in obs["observation"]:
                cam_obs = dict(obs["observation"][cam_name])  # do not modify the env's own obs dict
                cam_obs["rgb"], img_on = pert.image(cam_obs["rgb"], step)
                obs = {**obs, "observation": {**obs["observation"], cam_name: cam_obs}}
            model.cur_step = step
            action = model.step(obs, instr)
            if need:  # model.step() just predicted a new chunk from this image
                exec_by_chunk.append([])
                pert_on_by_chunk.append(img_on)
            action_exec = pert.action(action, step)
            if inj is not None:  # after the policy has seen this step's observation
                inj.apply(env, step)
                action_exec = inj.action(action_exec, step)
            exec_by_chunk[-1].append(np.asarray(action_exec, dtype=np.float32))
            env.take_action(action_exec, action_type='qpos')
            if inj is not None:
                inj.observe(env, step)
            if env.eval_success:
                break
        succ = bool(env.eval_success)
        assert len(exec_by_chunk) == len(model.records), (len(exec_by_chunk), len(model.records))
        for rec, acts, on in zip(model.records, exec_by_chunk, pert_on_by_chunk):
            act_exec = np.full((model.action_execution_horizon, P.ACTION_DIM), np.nan, dtype=np.float32)
            act_exec[:len(acts)] = np.stack(acts)
            rec["act_exec"] = act_exec
            rec["pert_on"] = np.bool_(on)
        meta = {"task": a.task, "scenario": a.scenario, "seed": seed, "episode_index": n_valid,
                "success": succ, "end_step": int(env.take_action_cnt), "step_lim": int(env.step_lim),
                "instruction": str(instr), "n_chunks": len(model.records), "n_render": n_render,
                "official_obs": a.official_obs, "wall_sec": round(time.time() - t_ep, 1),
                **(inj.meta() if inj is not None else pert.meta())}
        env.close_env(clear_cache=((n_valid + 1) % clear_cache_freq == 0))
        save_episode(os.path.join(out_dir, f"ep_{seed}.npz"), model.records, meta)
        with open(os.path.join(out_dir, "episodes.jsonl"), "a") as f:
            f.write(json.dumps(meta) + "\n")
        done.add(s)
        ep_times.append(time.time() - t_ep)
        print(f"[collect] ep {len(done)}/{a.n_episodes} seed {seed} succ={succ} "
              f"steps={meta['end_step']} wall={meta['wall_sec']}s renders={n_render}", flush=True)
        n_valid += 1
        seed += 1

    n_succ = sum(json.loads(l)["success"] for l in open(os.path.join(out_dir, "episodes.jsonl"))) \
        if os.path.exists(os.path.join(out_dir, "episodes.jsonl")) else 0
    print(f"[collect] finished session: {len(done)}/{a.n_episodes} done, successes so far {n_succ}, "
          f"total {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
