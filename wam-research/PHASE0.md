# 階段 0：在 meow 上打通環境並量測

目標：**把環境打通，並量到四個數字**（T_ep、m、峰值 VRAM、F_ep），後面所有預算都靠這四個數字換算。
- 全部手動做，**不要開自動迴圈**。遇到錯誤時可以在工作站上開 `claude` 互動模式協助除錯。
- 預算上限：15 GPU-hr。
- 以下指令都在 meow 上執行。RoboTwin 的安裝指令以它的 README 為準。

---

## 0. 登入與準備

先到 monitor.csie.ntu.edu.tw 看哪台 meow 比較空，**之後固定用那一台**（`/tmp2` 是各台機器的本機空間，不會同步）。

```bash
ssh <學號>@meow1.csie.ntu.edu.tw
tmux new -s p0                      # 斷線也不會中斷；回來用 tmux attach -t p0
nvidia-smi                          # 看哪張 GPU 空、驅動版本（應為 580 / CUDA 13）
ws-status                           # 看今天剩多少 GPU 配額
df -h /tmp2                         # 看 /tmp2 剩多少空間
```

如果還沒裝 Claude Code，先執行 `scripts/setup_workstation.sh`。

## 1. 安裝 Miniconda 到 /tmp2

家目錄只有 500M，所以 conda 整個裝到 `/tmp2`：

```bash
cd /tmp2/$USER
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /tmp2/$USER/miniconda3
echo 'export PATH=/tmp2/$USER/miniconda3/bin:$PATH' >> ~/.bashrc
echo 'export CONDA_PKGS_DIRS=/tmp2/$USER/conda_pkgs' >> ~/.bashrc
source ~/.bashrc && conda init bash && source ~/.bashrc
```

## 2. 打通 RoboTwin 2.0（最容易卡關）

SAPIEN 模擬器需要 **Vulkan** 才能在沒有螢幕的機器上渲染。先確認：

```bash
ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>/dev/null   # 要看到 nvidia_icd.json
```

- **找不到 nvidia_icd.json**：先寫信給 ta217@csie.ntu.edu.tw，問 meow 能不能跑 Vulkan headless 渲染，再往下做。這是整個計畫最大的前提；真的不行，就改用 LeWM 當主要平台。

照 RoboTwin 2.0 的 README 安裝（指令以 repo 為準）：

```bash
cd /tmp2/$USER
git clone https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin
conda create -n RoboTwin python=3.10 -y && conda activate RoboTwin
bash script/_install.sh             # 安裝相依套件
bash script/_download_assets.sh     # 下載資產；下載前先用 df 確認空間夠
```

## 3. 安裝 LiLa-WAM 並下載模型

```bash
cd /tmp2/$USER
git clone https://github.com/teee000/LiLa-WAM.git
conda create -n LiLaWAM python=3.10 -y && conda activate LiLaWAM
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.0.0rc0 omegaconf accelerate h5py modelscope
```

兩組權重：
- **LiLa-WAM checkpoint**（ModelScope）：
  ```bash
  modelscope download --model yangfan97/LiLa-WAM_RoboTwin2_0 --local_dir /tmp2/$USER/ckpt/lila_robotwin
  ```
- **DINOv3 ViT-L/16**（`facebook/dinov3-vitl16-pretrain-lvd1689m`）：需要申請的模型。請**自己**在 Hugging Face 網站上同意授權條款，用 `huggingface-cli login` 登入你的帳號，再下載到本機路徑。LiLa-WAM 用 `local_files_only=True` 讀取，要照它 config 裡寫的路徑放。

## 4. 確認 decoder 權重存在（最重要的一項檢查）

```bash
conda activate LiLaWAM
python - <<'EOF'
import os, glob, torch
path = glob.glob(f"/tmp2/{os.environ['USER']}/ckpt/lila_robotwin/**/*.pt", recursive=True)[0]
sd = torch.load(path, map_location='cpu')
sd = sd.get('model', sd) if isinstance(sd, dict) else sd
keys = [k for k in sd if 'future' in k]
print(path, '\n找到', len(keys), '個 future 相關權重', keys[:8])
EOF
```

- **有 `future_feat_decoder.*`**：照原計畫進行。
- **找不到**：先看是不是 `.safetensors`，改用 `safetensors.torch.load_file` 讀。真的沒有 decoder 權重，就走備案「主幹凍結、只補訓 4 層 decoder」，這一步需要在 `program.md` 改成允許。

## 5. 冒煙測試：1 個任務跑官方評測

```bash
cd /tmp2/$USER/LiLa-WAM
cp eval_vla_bridge.py /tmp2/$USER/RoboTwin/
# 打開 eval.sh：NUM_WORKERS 改成 1、任務只留 1 個、episode 數改成 5
conda activate RoboTwin
bash /tmp2/$USER/wam-research/scripts/run_gpu.sh p0_smoke 1 -- bash eval.sh
```

如果 `eval.sh` 自己設定了 `CUDA_VISIBLE_DEVICES`，先拿掉，讓 `run_gpu.sh` 決定用哪張 GPU。

## 6. 量測四個數字

冒煙測試成功後，用 1 個任務跑 20 個 episode，同時量測：

| 數字 | 怎麼量 | 結果 |
|---|---|---|
| **T_ep**（每個 episode 幾秒） | 總牆鐘時間 ÷ episode 數；`runs/<名稱>/meta.txt` 有開始與結束時間 | |
| **m**（配額倍數） | 跑前跑後各記一次 `ws-status` 剩餘配額；配額減少量 ÷ 實際經過時間 = m。若 1 個 worker 時 m 明顯 > 1，代表渲染 context 另外計費 | |
| **峰值 VRAM** | 另開 tmux 視窗執行 `nvidia-smi --query-compute-apps=pid,used_memory --format=csv -l 5`，記下自己 process 的最大值（必須 ≤ 10 GB） | |
| **F_ep**（每個 episode 的特徵檔大小） | 要等階段 A 的特徵存檔程式寫好才量得到；先估算：每個 chunk 的 patch 特徵 × chunk 數 × 2 bytes（fp16） | |

## 7. 挑任務（盡量不花 GPU）

不要把 50 個任務全部跑一遍：
1. 從 LiLa-WAM 論文附錄 Table 8 的逐任務 success rate，挑 5–6 個 Clean success rate 50–80% 的任務。
2. 每個只跑 20 個 episode，確認數字差不多。
3. 最後留 3–4 個。

失敗數量估算：每個 scenario 至少要 40 個失敗 episode。success rate 70% 時，約需 130 個 episode。

## 8. 回填並提交

把 T_ep、m、VRAM、選定的任務、decoder 檢查結果填進 `program.md` 的 TODO：

```bash
cd /tmp2/$USER/wam-research && git add -A && git commit -m "phase 0: measurements and task selection"
```

這些全部完成後才進入階段 A，那時才開始用自動迴圈。

---

## 預算分配參考

| 項目 | 預估 GPU-hr |
|---|---|
| 冒煙測試與除錯 | 2–4 |
| 量測（20 個 episode） | 1 |
| 驗證 5–6 個候選任務 | 4–6 |
| 緩衝 | 剩下的部分 |

最常浪費配額的情況：**在 Python 互動環境載入模型後放著不管**。只要 GPU context 開著，配額就一直被扣，用完一定要關掉。

## 完成檢查清單

- [ ] 固定使用的 meow 主機：______
- [ ] Vulkan headless 渲染可用
- [ ] RoboTwin、LiLa-WAM 兩個 conda 環境裝好
- [ ] checkpoint 與 DINOv3 下載完成
- [ ] decoder 權重確認存在（或已決定走備案）
- [ ] 冒煙測試成功
- [ ] T_ep、m、峰值 VRAM 量測完成
- [ ] 3–4 個任務選定
- [ ] `program.md` TODO 回填並 commit
