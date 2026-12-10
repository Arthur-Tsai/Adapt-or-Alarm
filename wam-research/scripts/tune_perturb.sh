#!/usr/bin/env bash
# Tuning runs for the perturbation settings (issue #1): every condition uses the same seeds,
# so success rates are compared episode by episode against Clean on the same machine.
#
#   OUT=/local/disk/tuning TASKS="stamp_seal" N=20 bash scripts/tune_perturb.sh
#
# Conditions (CONDS, space separated):  clean | shift:<level> | onset:<level> | mixed:<level>:<sigma>
#                                       | inject:<displace|release>
# Run inside tmux with the wam environment active and ROBOTWIN_ROOT, VLA_ROOT and
# CUDA_VISIBLE_DEVICES (exactly one GPU) set. Runs are sequential and resumable: rerunning
# the same command continues where it stopped. These are provisional settings, not formal data.
set -uo pipefail

: "${OUT:?set OUT to a directory on the machine-local disk}"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the one GPU to use}"
: "${ROBOTWIN_ROOT:?}" "${VLA_ROOT:?}"
TASKS=${TASKS:-stamp_seal}
N=${N:-20}
CONDS=${CONDS:-"clean shift:2 shift:3 shift:4 mixed:3:0.01 mixed:3:0.02 mixed:3:0.05"}
GPU_BUSY_MIB=${GPU_BUSY_MIB:-3000}   # do not start if the GPU already holds more than this
RETRIES=${RETRIES:-2}

cd "$(dirname "$0")/.."
mkdir -p "$OUT/logs"

for task in $TASKS; do
  for cond in $CONDS; do
    IFS=: read -r scen level sigma <<<"$cond"
    tag=$scen; extra=()
    if [ "$scen" = inject ]; then   # inject:<event>, e.g. inject:displace
      tag+="_$level"; extra+=(--inject_event "$level"); level=""
    fi
    if [ -n "${level:-}" ]; then tag+="_L$level"; extra+=(--image_level "$level"); fi
    if [ -n "${sigma:-}" ]; then tag+="_s$sigma"; extra+=(--action_sigma "$sigma"); fi
    log="$OUT/logs/${tag}__${task}.log"

    # The expert pre-check is not deterministic for some tasks, so reuse Clean's cached result;
    # otherwise each condition ends up with a different set of seeds.
    dst="$OUT/$tag/$scen/$task"
    if [ "$scen" != clean ] && [ -f "$OUT/clean/clean/$task/progress.json" ] && [ ! -f "$dst/progress.json" ]; then
      mkdir -p "$dst" && cp "$OUT/clean/clean/$task/progress.json" "$dst/progress.json"
    fi

    for attempt in $(seq 0 "$RETRIES"); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES")
      if [ "$used" -gt "$GPU_BUSY_MIB" ]; then
        echo "[tune] GPU $CUDA_VISIBLE_DEVICES already has ${used} MiB in use; stopping." | tee -a "$log"
        exit 1
      fi
      echo "[tune] $(date '+%F %T') $tag / $task (attempt $attempt)" | tee -a "$log"
      python collect/collect_rollouts.py --task "$task" --scenario "$scen" --n_episodes "$N" \
        --out_root "$OUT/$tag" --max_minutes 100000 "${extra[@]}" >>"$log" 2>&1
      rc=$?
      n_done=$(find "$OUT/$tag/$scen/$task" -name 'ep_*.npz' 2>/dev/null | wc -l)
      echo "[tune] exit $rc, $n_done/$N episodes" | tee -a "$log"
      if [ "$rc" -eq 0 ] && [ "$n_done" -ge "$N" ]; then break; fi
      sleep 60
    done
  done
done

python analysis/success_rate.py "$OUT" --baseline "$OUT/clean" | tee "$OUT/success_rate.tsv"
