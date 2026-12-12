#!/usr/bin/env python
"""Offline replay of one episode stream (issue #7).

  python replay/run_replay.py --task move_stapler_pad --scenario clean --rule naive_ttt --order_seed 0

Reads   <rollouts>/<scenario>/<task>/ep_*.npz   (collect/collect_rollouts.py output)
Writes  <out_root>/<rule>/<scenario>/<task>/order<seed>/res_<ep>.npz + episodes.jsonl (resumable)

TTT hyperparameters (--trainable, --lr, --optimizer, --n_steps) are PROVISIONAL until they are
recorded in docs/decisions.md; the run config is stored next to the results.
"""
import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rules import RULES  # noqa: E402
from stream import run_stream  # noqa: E402

GUARDED = {"mixed", "shift", "onset"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--scenario", default="clean")
    ap.add_argument("--rule", required=True, choices=sorted(RULES))
    ap.add_argument("--order_seed", type=int, default=0)
    ap.add_argument("--trainable", default="query", choices=["query", "adapter"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None,
                    help="required for rules that train; not decided yet (issue #7); lr 1e-4 on the queries barely moves the residual")
    ap.add_argument("--n_steps", type=int, default=1, help="optimizer steps per update request")
    ap.add_argument("--grad_clip", type=float, default=None)
    ap.add_argument("--max_episodes", type=int, default=None, help="only the first N of the stream (testing)")
    ap.add_argument("--rollouts", default=os.path.join(os.environ.get("WAM_DATA", f"/scratch2/users/{os.environ.get('USER', '')}/wam/data"), "rollouts"))
    ap.add_argument("--out_root", default=os.path.join(os.environ.get("WAM_DATA", f"/scratch2/users/{os.environ.get('USER', '')}/wam/data"), "replay"))
    ap.add_argument("--allow_perturbed", action="store_true",
                    help="required for shift/onset/mixed: residuals on these must wait for the G0-Mixed decision")
    a = ap.parse_args()

    if a.scenario in GUARDED and not a.allow_perturbed:
        raise SystemExit(f"[replay] refusing scenario={a.scenario}: residuals on perturbed data are not "
                         "computed before the G0-Mixed decision (issue #4). Pass --allow_perturbed after it.")

    src = os.path.join(a.rollouts, a.scenario, a.task)
    paths = {os.path.basename(p)[3:-4]: p for p in glob.glob(os.path.join(src, "ep_*.npz"))}
    if not paths:
        raise SystemExit(f"[replay] no episodes in {src}")
    keys = sorted(paths)
    if a.max_episodes:
        keys = keys[:a.max_episodes]

    rule = RULES[a.rule]()
    if rule.trains and a.lr is None:
        raise SystemExit("[replay] --lr is required for rules that train (not decided yet, issue #7)")
    lr = a.lr if a.lr is not None else 0.0  # unused by rules that do not train
    config = {"task": a.task, "scenario": a.scenario, "rule": a.rule, "order_seed": a.order_seed,
              "trainable": a.trainable, "optimizer": a.optimizer, "lr": a.lr, "n_steps": a.n_steps,
              "grad_clip": a.grad_clip, "n_episodes": len(keys), "residual": "executed actions, t=1",
              "hyperparameters": "provisional"}
    tag = a.rule if not rule.trains else f"{a.rule}_{a.trainable}_{a.optimizer}{lr:g}_s{a.n_steps}"
    out_dir = os.path.join(a.out_root, tag, a.scenario, a.task, f"order{a.order_seed}")

    from model import LilaPredictor
    t0 = time.time()
    pred = LilaPredictor({k: paths[k] for k in keys}, a.task, trainable=a.trainable, lr=lr,
                         optimizer=a.optimizer, grad_clip=a.grad_clip)
    print(f"[replay] model loaded in {time.time() - t0:.0f}s; trainable={a.trainable} "
          f"({pred.n_trainable} params); out={out_dir}", flush=True)
    run_stream(pred, rule, keys, out_dir, a.order_seed, a.n_steps, config,
               log=lambda s: print(s, flush=True))
    print(f"[replay] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
