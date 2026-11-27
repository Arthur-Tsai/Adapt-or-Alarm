#!/usr/bin/env bash
# Sequential collection queue. Usage: SCEN=clean N=50 bash scripts/run_queue.sh task1 task2 ...
# Each segment is one run_gpu.sh call (0.7 h cap, resumable). Stops when the daily plan cap
# (16 GPU-hr used today) would be exceeded or ws-status remaining < 3 h.
cd /tmp2/$USER/wam-research
source /tmp2/$USER/wam_env.sh && conda activate wam
set -u
export CUDA_HOME=/tmp2/$USER/miniforge3/envs/wam
SCEN=${SCEN:-clean}; N=${N:-50}; SEG_GPUH=${SEG_GPUH:-2.5}; DAILY_CAP=${DAILY_CAP:-16}
q() { ws-status 2>&1 | grep -o "remaining: [0-9]*" | grep -o "[0-9]*"; }
LOG=runs/queue_${SCEN}.log
for task in "$@"; do
  for seg in 1 2 3 4 5; do
    D=/tmp2/$USER/data/rollouts/$SCEN/$task
    have=$(ls $D/ep_*.npz 2>/dev/null | wc -l)
    [ "$have" -ge "$N" ] && break
    R=$(q); used=$(( 86400 - R ))
    if [ "$R" -lt 10800 ] || [ $(( used + ${SEG_GPUH%.*}*3600 + 1800 )) -gt $(( DAILY_CAP*3600 )) ]; then
      echo "$(date +%T) STOP quota: remaining=$R used_today=$used ($task has $have/$N)" | tee -a $LOG; exit 0
    fi
    name=pA_${SCEN}_${task}_$(date +%H%M)
    T0=$(date +%s)
    bash scripts/run_gpu.sh $name 0.7 -- python collect/collect_rollouts.py --task $task --scenario $SCEN --n_episodes $N --max_minutes 38 >/dev/null
    R2=$(q)
    now=$(ls $D/ep_*.npz 2>/dev/null | wc -l)
    echo "$(date +%T) $name wall=$(( $(date +%s)-T0 )) quota=$(( R-R2 )) eps $have->$now succ=$(grep -c '"success": true' $D/episodes.jsonl)" | tee -a $LOG
    if grep -q "Traceback" runs/$name/stdout.log; then
      CRASHES=$(( ${CRASHES:-0} + 1 ))
      echo "CRASH in $name ($(grep -a "Error" runs/$name/stdout.log | tail -1 | cut -c1-120)) crashes=$CRASHES" | tee -a $LOG
      [ "$CRASHES" -ge 3 ] && { echo "too many crashes, stopping" | tee -a $LOG; exit 1; }
      sleep 60
    fi
  done
done
echo "$(date +%T) QUEUE DONE" | tee -a $LOG
