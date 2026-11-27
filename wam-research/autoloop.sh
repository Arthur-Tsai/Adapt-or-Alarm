#!/usr/bin/env bash
# 自動研究迴圈：每一輪啟動一個全新的 claude -p，做一個實驗就結束。
# 用法（在 tmux 裡）：MAX_ITERS=8 bash autoloop.sh
# 停止：在專案根目錄建立 STOP 檔（touch STOP），本輪結束後就不會再開下一輪。
set -u
cd "$(dirname "$0")"
mkdir -p logs runs
MAX_ITERS=${MAX_ITERS:-5}
MAX_TURNS=${MAX_TURNS:-80}

for i in $(seq 1 "$MAX_ITERS"); do
  if [ -f STOP ]; then echo "發現 STOP：$(cat STOP)"; break; fi
  TAG=$(date +%m%d_%H%M)_$(printf %02d "$i")
  echo "=== iteration $i / $MAX_ITERS  ($TAG) ==="

  claude -p "$(cat prompts/iterate.md)" \
    --permission-mode acceptEdits \
    --max-turns "$MAX_TURNS" \
    --allowedTools "Read" "Edit" "Write" "Glob" "Grep" \
      "Bash(bash scripts/run_gpu.sh:*)" "Bash(python:*)" "Bash(pip:*)" \
      "Bash(ws-status:*)" "Bash(nvidia-smi:*)" "Bash(git:*)" \
      "Bash(ls:*)" "Bash(cat:*)" "Bash(head:*)" "Bash(tail:*)" "Bash(wc:*)" \
      "Bash(df:*)" "Bash(du:*)" "Bash(mkdir:*)" "Bash(touch:*)" \
    --output-format json > "logs/iter_${TAG}.json" 2> "logs/iter_${TAG}.err"

  # 印出這一輪的結論與花費
  python3 - "logs/iter_${TAG}.json" <<'EOF' || true
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print("result:", (d.get("result") or "")[-800:])
    print("turns:", d.get("num_turns"), " cost_usd:", d.get("total_cost_usd"))
except Exception as e:
    print("無法解析輸出：", e)
EOF
  tail -n 3 results.tsv
done
echo "迴圈結束 $(date)"
