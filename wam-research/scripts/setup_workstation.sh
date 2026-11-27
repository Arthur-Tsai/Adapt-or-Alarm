#!/usr/bin/env bash
# 在 meow 工作站上執行一次：把 Node、Claude Code、Python venv 全部裝到 /tmp2，避開 500M 家目錄限制。
# 注意：/tmp2 是各台機器本機空間，之後都要固定在「同一台」meow 上工作。
set -euo pipefail
BASE=/tmp2/$USER
mkdir -p "$BASE" && chmod 700 "$BASE"
mkdir -p "$BASE"/{data,ckpt,cache}

# 1) Node（工作站若已有 node >= 18 就跳過）
if ! command -v node >/dev/null || [ "$(node -p 'process.versions.node.split(".")[0]')" -lt 18 ]; then
  export NVM_DIR=$BASE/nvm
  mkdir -p "$NVM_DIR"
  curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | PROFILE=/dev/null bash
  . "$NVM_DIR/nvm.sh"
  nvm install 22
fi

# 2) Claude Code 裝到 /tmp2
npm install -g @anthropic-ai/claude-code --prefix "$BASE/npm"

# 3) Python venv
python3 -m venv "$BASE/venv"

# 4) 環境變數（只寫幾行進 ~/.bashrc，很小）
cat >> ~/.bashrc <<EOF

# --- wam-research ---
export NVM_DIR=$BASE/nvm; [ -s "\$NVM_DIR/nvm.sh" ] && . "\$NVM_DIR/nvm.sh"
export PATH=$BASE/npm/bin:\$PATH
export CLAUDE_CONFIG_DIR=$BASE/.claude
export HF_HOME=$BASE/cache/hf
export TORCH_HOME=$BASE/cache/torch
export PIP_CACHE_DIR=$BASE/cache/pip
export XDG_CACHE_HOME=$BASE/cache
EOF
echo "完成。執行 source ~/.bashrc 後輸入 claude 登入（會顯示一個網址，用瀏覽器開啟）。"
