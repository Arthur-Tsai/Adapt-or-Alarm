# WAM 研究專案：給 Claude 的工作規則

這是在 NTU CSIE 共用工作站（meow*，GPU 機）上跑的期末專題。其他同學也在用這台機器，**違反規則會導致所有 process 被砍或帳號停權**，以下規則優先於任何研究目標。

## 工作站硬性規則
- **GPU 程式一律透過 `bash scripts/run_gpu.sh` 執行**，不要直接 `python train.py`。這個 wrapper 會：自動挑一張最空的 GPU、設 `CUDA_VISIBLE_DEVICES`、加 `timeout`、用 `systemd-run` 限制記憶體與 CPU、寫 log。
- 只用 **一張 GPU**。不准同時跑兩個 GPU 實驗。
- **GPU 配額**：每人每天 24 GPU-hr（以「持有 GPU context 的時間」計算，00:00 UTC+8 重置）。每次開 GPU 實驗前先執行 `ws-status` 看剩餘配額；**剩餘 < 3 小時就不要開新實驗**，在 notes.md 記錄原因後結束這一輪。
- 程式結束要釋放 GPU。不要在 Python REPL / notebook 裡開著 CUDA context 閒置。
- 記憶體上限：meow 每人 30G、CPU 1600%。wrapper 設 28G / 1200%，不要繞過。
- **VRAM 目標 ≤ 10 GB**：meow 的 6 張 GPU 是全系共用，而且所有 GPU 都快滿時，用量最大的人會被砍。超過 10 GB 就降低 batch 或 worker 數。
- **模擬器渲染也算 GPU context**：模型只載入一次；模擬 worker 數量不可超過 program.md 階段 0 決定的值（官方 `eval.sh` 預設 `NUM_WORKERS=4`，一律要改掉）。
- **能在 CPU 上算的就不要用 GPU**：殘差分解、監控分數、AUROC、conformal 都只需要存下來的特徵，一律在 CPU 上計算。
- **輸出必須能續跑**：一個 episode 一個檔案，程序被砍掉之後可以從斷點接著跑。
- 每一輪結束前，在 notes.md 記錄本輪實際用掉的 GPU-hr，以及 program.md 各預算項目的累計用量。
- **家目錄只有 500M**：資料集、checkpoint、pip/conda 套件、HF cache 全部放 `/tmp2/$USER/`。不要寫入 `~`（除了極小的設定檔）。
- `/tmp2` 是 RAID 0 且會被清空：重要結果（results.tsv、notes.md、程式碼）要 `git commit`；大檔案不要 commit。
- 不准 `kill` / `pkill` 不是自己這一輪啟動的 process；不准動別人的檔案；不准 `sudo`。
- 不准安裝系統套件；Python 套件裝在專案的 venv（`/tmp2/$USER/venv`）。

## 研究規則
- 研究目標、指標、預算寫在 `program.md`，**不要自己修改 program.md 的目標與指標**（可以在 notes.md 提議修改）。
- 每一輪只測 **一個** 假設，改動要小而可歸因。
- 每個實驗都要寫一行到 `results.tsv`（失敗、崩潰、超時也要記，status 填 crash/timeout）。
- 不要因為結果不好就改評估程式或測試集；評估程式（`eval/` 底下）視為唯讀，除非 program.md 允許。
- 報告數字時附上 seed 數與 episode 數；只跑 1 個 seed 的結果要標註「初步」。
- 不確定的事情寫進 notes.md 的「需要人類決定」區，不要自己猜。

## 目錄
- `program.md`：研究目標（人類寫）
- `results.tsv`：實驗紀錄（tab 分隔，欄位見首行）
- `notes.md`：給下一輪的筆記
- `scripts/run_gpu.sh`：GPU 實驗唯一入口
- `runs/<實驗名>/`：每次實驗的 log 與輸出（不 commit）
- `/tmp2/$USER/data`、`/tmp2/$USER/ckpt`：資料與權重（不 commit）
