# LeWorldModel as the second platform (issue #2)

Exploratory. Nothing here is formal data and no detection metric has been computed.

Official code: `lucas-maes/le-wm` at commit `8edfeb3`, with `stable-worldmodel` 0.1.1 and
`stable-pretraining` 0.1.8. Checkpoints: the public `quentinll/lewm-{pusht,cube,tworooms,reacher}`.

## Files

| file | what it does |
|---|---|
| `collect_lewm.py` | closed-loop rollouts with the official planner and evaluation settings; one `.npz` per episode with frames, actions, embeddings and residuals; resumable |
| `summarize_lewm.py` | descriptive summary of one output directory |
| `ttt_cost.py` | parameters per module and time of one gradient step per update scope |

## Setup

Environment variables: `STABLEWM_HOME` (holds `datasets/` and `checkpoints/`, put it on a
machine-local disk) and `LEWM_CODE` (the `le-wm` checkout).

Things that differ from the le-wm README, all needed to make the released checkpoints run:

- Install `torch` first with the CUDA build your driver supports and pin it; a plain
  `pip install stable-worldmodel[train,env]` pulls a newer CUDA build.
- `transformers<5` (4.57.6 used): the checkpoints use the older ViT parameter names. This in
  turn needs `datasets==4.0.0`. Also `hdf5plugin`, otherwise `swm.data.HDF5Dataset` is missing.
- Checkpoints: put `weights.pt` and `config.json` in
  `$STABLEWM_HOME/checkpoints/models--quentinll--lewm-<env>/` and pass
  `policy=quentinll/lewm-<env>`. The README's conversion snippet to `_object.ckpt` no longer
  matches the files on the Hub.
- Datasets go in `$STABLEWM_HOME/datasets/` as `.h5` (Push-T 46 GB, Two-Room 13 GB, Cube 102 GB
  uncompressed). The training config names a `.lance` dataset; override with
  `data.dataset.name=pusht_expert_train.h5`.
- `train.py` also writes Lightning checkpoints (about 200 MB each) under
  `~/.cache/stable-pretraining/runs/`, outside `STABLEWM_HOME`.

```bash
python collect_lewm.py --env pusht --policy quentinll/lewm-pusht --n_episodes 50 --batch 50 \
    --out_root <local disk>/lewm_out/pusht_s42          # add --device cpu --threads 16 without a GPU
python summarize_lewm.py <local disk>/lewm_out/pusht_s42/pusht
python ttt_cost.py --policy quentinll/lewm-pusht --device cuda
```

## What the official evaluation does (from the code)

- An episode is cut out of an expert trajectory in the dataset: the start state is a sampled
  row, the goal is the state `goal_offset_steps` = 25 environment steps later in the same
  trajectory. So the goal is always reachable in 25 expert steps.
- Budget `eval_budget` = 50 environment steps. Success = the environment reports `terminated`
  within the budget. For Push-T that is block position within 20 px and angle within 20 degrees
  of the goal state (`envs/pusht/env.py: eval_state`). The episode stops at success.
- One model step is one action block of 5 environment steps (`frameskip` 5). The planner (CEM,
  300 samples, 30 iterations, top 30) plans 5 blocks and executes all 5 before replanning
  (`horizon` 5, `receding_horizon` 5), so it plans at most twice per episode, at steps 0 and 25.
- The planner conditions on one frame (`PlanConfig.history_len` defaults to 1) although the
  model was trained with 3 frames of history. The cost is the squared distance between the
  last predicted embedding and the goal embedding.
- 50 episodes, seed 42. Actions are z-scored with dataset statistics before the model.

## Model and training loss (from the code)

`emb = projector(encoder(pixels).cls)`, `pred = pred_proj(predictor(emb[:, :3], act_emb[:, :3]))`,
`pred_loss = mean((pred - emb[:, 1:])^2)`, `loss = pred_loss + 0.09 * SIGReg(emb)`.
There is no EMA target encoder and no stop-gradient: the target is the same encoder's output.
SIGReg only sees `emb`, so with the encoder and projector frozen it has no gradient at all and
the test-time loss reduces to `pred_loss`.

| module | parameters | normalisation | dropout |
|---|---|---|---|
| encoder (ViT-tiny, patch 14) | 5,501,376 | LayerNorm | 0 |
| projector (MLP) | 792,768 | BatchNorm1d | - |
| action_encoder (Conv1d + MLP) | 156,206 | - | - |
| predictor (6-layer causal transformer, AdaLN-zero on actions) | 10,791,360 | LayerNorm | 0.1 |
| pred_proj (MLP) | 792,768 | BatchNorm1d | - |
| total | 18,034,478 | | |

(Push-T checkpoint; counted by `ttt_cost.py`.)

## Foresight residual

Defined in the docstring of `collect_lewm.py`. In short, at block boundary j+1:

- actual: `z_{j+1} = projector(encoder(o_{5(j+1)}))`
- predicted: last output of `pred_proj(predictor(z_{j-2..j}, A_{j-2..j}))`, where `A_j` is the
  executed, normalised action block; the context is the last `min(j+1, 3)` boundaries
- `r_mse` = mean over the 192 dimensions of the squared difference (the training loss's own
  distance, on one prediction); `r_cos` = 1 - cosine similarity is stored next to it

All with the model in eval mode (BatchNorm running statistics, dropout off). An episode gives at
most 10 residual values, and an episode that succeeds after n steps gives `n // 5`. The script
also stores `novelty_mse` (distance between consecutive actual embeddings, a "predict no change"
reference) and the open-loop residual of the planner's own 5-block rollout at each replan.

Not decided here: normalisation and the episode score. The two environments below differ by
about a factor of 10 in typical `r_mse`, so a raw threshold cannot be shared across environments.

## Measurements so far

All on CPU (16 threads), because the GPU was in use. CEM sampling is seeded per device, so GPU
numbers may differ slightly. Sample set = the official one (50 episodes, seed 42).

| environment | success | Wilson 95% | paper | wall time for 50 |
|---|---|---|---|---|
| Push-T | 48/50 = 96% | 87-99% | 96% | 247 s |
| Two-Room | 44/50 = 88% | 76-94% | 87% | 254 s |

Not run: Cube, Reacher, anything on GPU, the unmodified `eval.py` (it hard-codes `cuda`).
`collect_lewm.py` re-implements the body of `World.evaluate_from_dataset` with a recorder
around it; the agreement with the paper above is the check that it matches.

Residuals (per step, pooled over episodes; descriptive only):

| environment | outcome | episodes | steps to end (median) | r_mse median | r_mse p90 | episode max r_mse median |
|---|---|---|---|---|---|---|
| Push-T | success | 48 | 24 | 0.0097 | 0.028 | 0.026 |
| Push-T | failure | 2 | 50 | 0.011 | 0.049 | 0.10 |
| Two-Room | success | 44 | 17 | 0.078 | 0.95 | 0.15 |
| Two-Room | failure | 6 | 50 | 0.11 | 1.05 | 1.16 |

`r_mse` and `r_cos` are nearly the same signal (correlation 0.99 on Push-T, 0.95 on Two-Room).
Failures run the full budget and successes stop early, so any episode score that grows with
length (max, sum) partly measures length. Five Two-Room successes ended in under 5 steps and
have no residual value at all.

One gradient step, CPU, 8 threads, median of 8 (`ttt_cost.py`):

| scope | trainable parameters | batch 1 | batch 8 |
|---|---|---|---|
| predictor + pred_proj | 11,584,128 | 22 ms | 28 ms |
| + action_encoder | 11,740,334 | 23 ms | 27 ms |
| all modules (pixels through the encoder) | 18,034,478 | 126 ms | 607 ms |

Training smoke test: `train.py` ran 20 steps on CPU (batch 16, 32-bit) on the Push-T h5 file
without code changes; a longer run on GPU with the official batch size has not been done.
