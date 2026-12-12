"""Episode-stream runner for offline replay (model-agnostic, so it can be tested on CPU).

For each episode in a fixed order, for each replan j = k + 2 (proposal 4.1, steps 1-5):
  1. read the recording of chunk k (image, state, executed actions) and the observation at k + 2
  2. recompute the foresight prediction with the *current* adapter, actions = executed actions
  3. residual r_k (per patch) -> rule -> alarm score
  4. apply the updates the rule asks for (gradient steps on the adapter)
  5. later residuals use the updated adapter
The adapter is carried across episodes and reset only at the start of the stream.

The predictor must provide:
  load(ep_key) -> dict(meta=..., n=<#chunks>)            (episode inputs, cached by the predictor)
  residual(ep_key, k, frozen=False) -> np.ndarray (300,)  per-patch 1 - cos, no gradient
  train(updates, n_steps) -> list[float]                  gradient steps, returns the losses
  drift() -> float                                        ||theta - theta_0|| of the trainable params
  state_dict() / load_state_dict(sd)                      trainable params + optimizer (resume)
"""
import json
import os

import numpy as np

from rules import Decision


def stream_order(ep_keys, order_seed):
    """Order of the episodes in one replay stream. Seed 0 keeps the recording order."""
    keys = sorted(ep_keys)
    if order_seed == 0:
        return keys
    rng = np.random.default_rng(order_seed)
    return [keys[i] for i in rng.permutation(len(keys))]


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run_episode(pred, rule, ep_key, n_steps):
    ep = pred.load(ep_key)
    meta, n = ep["meta"], ep["n"]
    rule.begin_episode(ep_key, meta)
    K = max(0, n - 2)
    r = np.full(K, np.nan, np.float32)
    r_frozen = np.full(K, np.nan, np.float32)
    score = np.full(K, np.nan, np.float32)
    r_patch = np.zeros((K, 300), np.float16)
    n_upd = np.zeros(K, np.int16)
    losses = []
    for k in range(K):
        rp = pred.residual(ep_key, k)
        rpf = pred.residual(ep_key, k, frozen=True) if rule.needs_frozen else None
        d: Decision = rule.on_residual(ep_key, k, rp, rpf)
        r[k], score[k], r_patch[k] = rp.mean(), d.score, rp
        if rpf is not None:
            r_frozen[k] = rpf.mean()
        if d.updates:
            losses += pred.train(d.updates, n_steps)
            n_upd[k] = len(d.updates)
    end_updates = rule.end_episode(ep_key, bool(meta["success"]))
    if end_updates:
        losses += pred.train(end_updates, n_steps)
    return {"r": r, "r_frozen": r_frozen, "score": score, "r_patch": r_patch, "n_upd": n_upd,
            "n_end_upd": len(end_updates), "losses": np.asarray(losses, np.float32), "meta": meta}


def run_stream(pred, rule, ep_keys, out_dir, order_seed, n_steps, config, log=print):
    """Replay one stream; one result file per episode, resumable after any episode."""
    os.makedirs(out_dir, exist_ok=True)
    cfg_path = os.path.join(out_dir, "config.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if old != config:
            raise SystemExit(f"[replay] {out_dir} was started with a different config:\n{old}\nvs\n{config}")
    else:
        _atomic_json(config, cfg_path)

    order = stream_order(ep_keys, order_seed)
    prog_path = os.path.join(out_dir, "progress.json")
    state_path = os.path.join(out_dir, "state.pt")
    done = 0
    rule.begin_stream()
    if os.path.exists(prog_path):
        prog = json.load(open(prog_path))
        if prog["order"] != order:
            raise SystemExit(f"[replay] {out_dir}: episode order changed since the last run")
        done = prog["done"]
        if done:
            import torch
            st = torch.load(state_path, map_location="cpu", weights_only=False)
            pred.load_state_dict(st["pred"])
            rule.load_state_dict(st["rule"])
        jl = os.path.join(out_dir, "episodes.jsonl")
        if os.path.exists(jl):  # drop lines of an episode that crashed before progress.json was written
            keep = [l for l in open(jl) if l.strip() and json.loads(l)["pos"] < done]
            with open(jl, "w") as f:
                f.writelines(keep)
        log(f"[replay] resume {out_dir} at {done}/{len(order)}")

    for pos in range(done, len(order)):
        key = order[pos]
        res = run_episode(pred, rule, key, n_steps)
        meta = res.pop("meta")
        np.savez(os.path.join(out_dir, f"res_{key}.npz"), **res, meta=json.dumps(meta))
        line = {"pos": pos, "ep": key, "seed": meta["seed"], "success": meta["success"],
                "n_res": int(len(res["r"])), "max_score_k0_10": float(np.nanmax(res["score"][:11]))
                if len(res["score"]) else None, "n_upd": int(res["n_upd"].sum()) + res["n_end_upd"],
                "drift": float(pred.drift())}
        with open(os.path.join(out_dir, "episodes.jsonl"), "a") as f:
            f.write(json.dumps(line) + "\n")
        if rule.trains or rule.state_dict():
            import torch
            tmp = state_path + ".tmp"
            torch.save({"pred": pred.state_dict(), "rule": rule.state_dict()}, tmp)
            os.replace(tmp, state_path)
        _atomic_json({"order": order, "done": pos + 1}, prog_path)
        log(f"[replay] {pos + 1}/{len(order)} {key} succ={meta['success']} "
            f"n_upd={line['n_upd']} drift={line['drift']:.4g}")
