#!/usr/bin/env python
"""Parameter counts per LeWM module and the cost of one test-time gradient step, per update scope.

  python ttt_cost.py --policy quentinll/lewm-pusht --device cuda [--batch 1 8] [--reps 30]

The step is the training prediction loss (le-wm train.py: mean squared error between
pred_proj(predictor(z_{0:3}, a_{0:3})) and z_{1:4}) on windows of history_size + 1 block
boundaries, with AdamW. Scopes:
    predictor      predictor + pred_proj; encoder, projector, action encoder frozen.
                   Embeddings are computed once without gradient (what replay from stored z does).
    +action_enc    as above plus the action encoder.
    all            every module, pixels through the encoder (needs frames, not stored z).
Inputs are random tensors of the right shape: this measures cost and which parameters receive
gradient, not learning. BatchNorm layers are left in eval mode (running statistics); the
modules being updated are otherwise in train mode (dropout on), as in training.
"""
import argparse
import time

import torch


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def set_mode(model, trainable):
    model.eval()
    for name in trainable:
        getattr(model, name).train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    import stable_worldmodel as swm

    model = swm.wm.utils.load_pretrained(a.policy).to(a.device)
    mods = ["encoder", "projector", "action_encoder", "predictor", "pred_proj"]
    print("module\tparams\tnorm_layers\tdropout")
    for name in mods:
        m = getattr(model, name)
        kinds = sorted({type(x).__name__ for x in m.modules() if "Norm" in type(x).__name__})
        drops = sorted({x.p for x in m.modules() if isinstance(x, torch.nn.Dropout)})
        print(f"{name}\t{n_params(m)}\t{','.join(kinds) or '-'}\t{drops or '-'}")
    print(f"total\t{n_params(model)}")

    hs = getattr(model.predictor, "num_frames", 3)
    act_in = next(p for p in model.action_encoder.parameters()).shape[1]
    scopes = {"predictor": ["predictor", "pred_proj"],
              "+action_enc": ["predictor", "pred_proj", "action_encoder"],
              "all": mods}
    sync = (lambda: torch.cuda.synchronize()) if a.device.startswith("cuda") else (lambda: None)
    state0 = {k: v.clone() for k, v in model.state_dict().items()}
    print("\nscope\tbatch\ttrainable_params\tms_per_step\tpeak_mem_MiB\tmodules_with_grad")
    for scope, names in scopes.items():
        for B in a.batch:
            model.load_state_dict(state0)
            model.requires_grad_(False)
            for n in names:
                getattr(model, n).requires_grad_(True)
            set_mode(model, names)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=1e-3)
            px = torch.randn(B, hs + 1, 3, a.img_size, a.img_size, device=a.device)
            act = torch.randn(B, hs + 1, act_in, device=a.device)
            with torch.no_grad():
                z_fixed = model.encode({"pixels": px})["emb"]
                a_fixed = model.action_encoder(act)
            if a.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            times = []
            for r in range(a.reps + 3):
                sync(); t0 = time.perf_counter()
                z = model.encode({"pixels": px})["emb"] if scope == "all" else z_fixed
                ae = a_fixed if scope == "predictor" else model.action_encoder(act)
                loss = (model.predict(z[:, :hs], ae[:, :hs]) - z[:, 1:]).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sync(); times.append(time.perf_counter() - t0)
            touched = [n for n in mods if any(p.grad is not None and p.grad.abs().sum() > 0
                                              for p in getattr(model, n).parameters())]
            mem = torch.cuda.max_memory_allocated() / 2**20 if a.device.startswith("cuda") else float("nan")
            ms = 1e3 * sorted(times[3:])[len(times[3:]) // 2]
            print(f"{scope}\t{B}\t{sum(p.numel() for p in params)}\t{ms:.1f}\t{mem:.0f}\t{','.join(touched)}")


if __name__ == "__main__":
    main()
