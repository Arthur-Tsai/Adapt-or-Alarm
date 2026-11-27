#!/usr/bin/env bash
# GPU 實驗唯一入口：自動挑 GPU、限時、限資源、寫 log。
# 用法：bash scripts/run_gpu.sh <實驗名> <小時數> -- <指令...>
# 例：  bash scripts/run_gpu.sh lila_foresight_err_v1 2 -- python eval/rollout_libero.py --suite object
set -uo pipefail

if [ $# -lt 4 ] || [ "$3" != "--" ]; then
  echo "usage: $0 <exp_name> <hours> -- <command...>" >&2; exit 2
fi
NAME=$1; HOURS=$2; shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOGDIR="$ROOT/runs/$NAME"
mkdir -p "$LOGDIR"

# 不准同時跑兩個 GPU 實驗
LOCK="$ROOT/runs/.gpu.lock"
exec 9>"$LOCK"
if ! flock -n 9; then echo "另一個 GPU 實驗還在跑，拒絕啟動" >&2; exit 3; fi

# 挑 GPU：先排除剩餘記憶體 < 8 GiB 的卡，再選「使用率最低」的（取樣 5 次平均，避開別人的短暫空檔）
for i in 1 2 3 4 5; do
  nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits
  sleep 1
done | tr -d ' ' | awk -F, '{u[$1]+=$2; f[$1]=$3; n[$1]++} END{for(k in u) if(f[k]>=8192) print k, u[k]/n[k], f[k]}' \
  | sort -k2,2n -k3,3nr | head -1 > /tmp/run_gpu_pick.$$
read -r GPU UTIL FREE < /tmp/run_gpu_pick.$$; rm -f /tmp/run_gpu_pick.$$
if [ -z "${GPU:-}" ]; then
  echo "沒有任何 GPU 剩 8 GiB 以上，放棄（避免觸發工作站的記憶體保護機制）" >&2; exit 4
fi
echo "選用 GPU $GPU（平均使用率 ${UTIL}%，剩 ${FREE} MiB）"

{
  echo "name=$NAME gpu=$GPU util_pct=$UTIL free_mib=$FREE hours=$HOURS"
  echo "start=$(date -Iseconds)"
  echo "cmd=$*"
  echo "git=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)"
} > "$LOGDIR/meta.txt"

START=$(date +%s)
CUDA_VISIBLE_DEVICES=$GPU timeout --signal=INT --kill-after=120 "${HOURS}h" \
  systemd-run --user --scope --quiet -p MemoryMax=28G -p CPUQuota=1200% \
  "$@" > "$LOGDIR/stdout.log" 2>&1
CODE=$?
END=$(date +%s)

STATUS=ok
[ $CODE -eq 124 ] && STATUS=timeout
[ $CODE -ne 0 ] && [ $CODE -ne 124 ] && STATUS=crash
{
  echo "end=$(date -Iseconds)"
  echo "exit=$CODE status=$STATUS gpu_hours=$(awk "BEGIN{printf \"%.2f\", ($END-$START)/3600}")"
} >> "$LOGDIR/meta.txt"

echo "[$STATUS] $NAME 完成，log: $LOGDIR/stdout.log（最後 30 行如下）"
tail -n 30 "$LOGDIR/stdout.log"
exit $CODE
