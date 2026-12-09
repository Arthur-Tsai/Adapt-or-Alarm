"""LiLa-WAM predictor for offline replay: foresight residual with executed actions, TTT on the adapter.

Residual (CLAUDE.md, decisions 2026-11-25): for chunk k, the actions actually executed
(act_exec[k] followed by act_exec[k+1], 32 steps) are normalized and fed at flow time t = 1;
the decoded future patch features are compared with the stored DINOv3 layer -4 features of
chunk k + 2:   r_k^p = 1 - cos(pred_k^p, feat[k+2]^p).
DINOv3 is frozen, so its features are computed once per episode (no gradient). Only the
adapter parameters selected by `trainable` get gradients; the DiT, decoder and DINOv3 stay frozen.

Precision: the model runs in bf16 as in the recording. The trainable parameters keep an fp32
master copy that the optimizer updates (bf16 Adam steps of lr 1e-4 would mostly round away).
"""
import json
import os
import sys
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

VLA_ROOT = os.environ.get("VLA_ROOT", f"/scratch2/users/{os.environ.get('USER', '')}/wam/LiLa-WAM")
if VLA_ROOT not in sys.path:
    sys.path.append(VLA_ROOT)


def load_episode_npz(path):
    d = np.load(path)
    return {k: d[k] for k in ("img", "state", "chunk_raw", "act_exec", "feat", "pred_t1")} | \
        {"meta": json.loads(str(d["meta"]))}


class LilaPredictor:
    def __init__(self, ep_paths, task, trainable="query", lr=1e-4, optimizer="adam",
                 grad_clip=None, device="cuda", cache_size=2):
        import cv2  # noqa: F401  (fail early if missing)
        from robotwin_infer import RobotWinInference, normalize_image_np
        self._norm_img = normalize_image_np
        ckpt = os.path.join(VLA_ROOT, "checkpoints_vla/official/checkpoint_epoch_4.pt")
        self.inf = RobotWinInference(config_path=os.path.join(os.path.dirname(ckpt), "config.yaml"),
                                     checkpoint_path=ckpt,
                                     norm_stats_path=os.path.join(VLA_ROOT, "utils/stat-500-all.json"),
                                     device=device)
        self.inf.set_task(task)
        self.model = self.inf.model
        self.am = self.model.action_model
        self.device, self.dtype = device, self.inf.dtype
        self.skip = 1 + self.model.num_register_tokens
        self.ep_paths = ep_paths                     # ep_key -> npz path
        self.cache = OrderedDict()
        self.cache_size = cache_size

        for p in self.model.parameters():
            p.requires_grad_(False)
        if trainable == "query":     # the 64 learnable queries of each DINO adapter
            self.params = [a.query_embed for a in self.am.dino_adapters]
        elif trainable == "adapter":  # whole Perceiver adapter(s): queries, input proj, decoder layers
            self.params = [p for a in self.am.dino_adapters for p in a.parameters()]
        else:
            raise ValueError(trainable)
        for p in self.params:
            p.requires_grad_(True)
        self.theta0 = [p.detach().clone() for p in self.params]
        self.master = [p.detach().float().clone().requires_grad_(True) for p in self.params]
        opt = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[optimizer]
        self.opt = opt(self.master, lr=lr)
        self.grad_clip = grad_clip
        self.n_trainable = sum(p.numel() for p in self.params)

    # ------------------------------------------------------------------ inputs
    def load(self, ep_key):
        if ep_key in self.cache:
            self.cache.move_to_end(ep_key)
            return self.cache[ep_key]
        import cv2
        d = load_episode_npz(self.ep_paths[ep_key])
        W, H = self.inf.image_size
        feats = []
        with torch.no_grad():
            for img in d["img"]:
                if (img.shape[1], img.shape[0]) != (W, H):
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
                pv = torch.from_numpy(self._norm_img(img)).to(self.device, self.dtype).unsqueeze(0)
                feats.append([f.detach() for f in self.model.get_vision_features(pv)])
        n = len(d["img"])
        ep = {"meta": d["meta"], "n": n, "feats": feats,
              "qpos": [self.model.normalize_state(torch.from_numpy(s).to(self.device, self.dtype).unsqueeze(0))
                       for s in d["state"]],
              "act_exec": d["act_exec"], "chunk_raw": d["chunk_raw"],
              "target": torch.from_numpy(d["feat"]).to(self.device),       # f16 (n,300,1024)
              "feat_stored": d["feat"], "pred_t1_stored": d["pred_t1"]}
        self.cache[ep_key] = ep
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return ep

    def actions(self, ep, k, source="executed"):
        """Normalized (1,32,14) action input for chunk k."""
        if source == "executed":
            a = np.concatenate([ep["act_exec"][k], ep["act_exec"][k + 1]], 0)
            if np.isnan(a).any():
                raise ValueError(f"chunk {k}: executed actions contain NaN (episode ended inside chunk {k + 1})")
        elif source == "plan":      # what the recorded pred_t1 used (denormalized ODE output)
            a = ep["chunk_raw"][k]
        else:
            raise ValueError(source)
        a = torch.from_numpy(np.ascontiguousarray(a)).to(self.device, self.dtype).unsqueeze(0)
        return self.model.normalize_action(a)

    # ------------------------------------------------------------------ model
    def predict(self, ep, k, source="executed"):
        t1 = torch.ones(1, device=self.device, dtype=self.dtype)
        out = self.am(t=t1, noisy_actions=self.actions(ep, k, source), qpos_history=ep["qpos"][k],
                      dino_features_list=ep["feats"][k], task_cond=self.inf.task_cond)
        return self.am.future_feat_decoder(out["cond_tokens"])[0]          # (300,1024)

    def _residual_t(self, ep, k, source="executed"):
        pred = self.predict(ep, k, source)
        return 1 - F.cosine_similarity(pred.float(), ep["target"][k + 2].float(), dim=-1)   # (300,)

    @contextmanager
    def _frozen(self):
        cur = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, p0 in zip(self.params, self.theta0):
                p.copy_(p0)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, c in zip(self.params, cur):
                    p.copy_(c)

    def residual(self, ep_key, k, frozen=False, source="executed"):
        ep = self.load(ep_key)
        with torch.no_grad():
            if frozen:
                with self._frozen():
                    r = self._residual_t(ep, k, source)
            else:
                r = self._residual_t(ep, k, source)
        return r.cpu().numpy()

    def train(self, updates, n_steps):
        """n_steps optimizer steps on the mean residual over the requested segments."""
        losses = []
        for _ in range(n_steps):
            loss = 0.0
            for u in updates:
                r = self._residual_t(self.load(u.ep_key), u.k)
                if u.patch_mask is not None:
                    r = r[torch.from_numpy(np.asarray(u.patch_mask, bool)).to(r.device)]
                loss = loss + r.mean()
            loss = loss / len(updates)
            for p in self.params:
                p.grad = None
            loss.backward()
            for p, m in zip(self.params, self.master):
                m.grad = p.grad.float()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.master, self.grad_clip)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p, m in zip(self.params, self.master):
                    p.copy_(m)
                    p.grad = None
            losses.append(float(loss.detach()))
        return losses

    def drift(self):
        with torch.no_grad():
            return float(torch.sqrt(sum(((m - p0.float()) ** 2).sum()
                                        for m, p0 in zip(self.master, self.theta0))))

    def state_dict(self):
        return {"master": [m.detach().cpu() for m in self.master], "opt": self.opt.state_dict()}

    def load_state_dict(self, sd):
        with torch.no_grad():
            for m, p, s in zip(self.master, self.params, sd["master"]):
                m.copy_(s.to(m.device))
                p.copy_(m)
        self.opt.load_state_dict(sd["opt"])
