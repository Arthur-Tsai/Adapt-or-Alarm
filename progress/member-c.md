# 成員 C 進度

**負責**：offline replay 流程、episode 層級校準、原則 A1、A2、B、D、統計分析；stop-loss 判定。
**機器**：RTX 3090 / 4090。

## 第一週 issues（11/28–12/4）
- [#5 重建環境（RTX 3090 / 4090）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/5)
- [#6 G0 判定（12/1）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/6)
- [#7 Offline replay 框架：No-TTT 與 Naive-TTT（G2）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/7)
- [#8 更新 wam-research/program.md 為 ABCD 版本](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/8)

## 下一步（依優先順序）
1. 與 A、B 確認 G0 未通過後的方向，以及 `docs/g0_mixed_criteria.md`（必須在看到 Mixed 資料前確認）。
2. 確認 Mixed 由誰、在哪台機器錄製（見 `docs/decisions.md` 待決定區）。
3. 建 offline replay（No-TTT、Naive-TTT，issue #7），先用已錄的 Clean 資料測通；Mixed 資料到位後判定 G0-Mixed 與 G2。
4. 每天把 Clean 特徵檔備份到第二個地方。

## 紀錄
### 2026-12-13｜交接：成員 C 之後改用 Codex
- 新增 `AGENTS.md`（Codex 讀這個檔；規則仍以 `CLAUDE.md` 為準）；`CLAUDE.md` 的時程、目前進度、檔案地圖改為依 12/10 修訂計畫。
- 12/10–12/12 做的事：研究計畫修訂（PR #22，A、B 同意並合併）；前三個任務的 Mixed 經 HF 傳給 B（已核對、HF repo 已刪）；同意 Inject 設計（PR #24 合併）、G2-Mixed（PR #26）、D2 確認（PR #27）、D5（PR #28）；G0-Inject 判定標準與 `analysis/g0_inject.py`（PR #29 合併）；自主權規則生效。
- **待 C 處理（依急迫程度）**：
  1. **PR #31**：A 對 G0-Inject 標準的兩點修改建議（正類需同 seed 的 Clean 成功；報告同 seed 配對差值）。**錄 Inject 之前**要決定採不採納，因為標準定案後不能改；回覆前不要合併。
  2. **錄前三個任務的 Inject**（C 的機器，各 80 個）：每個任務先把 `clean/<task>/progress.json` 複製到 `inject/<task>/`，再跑 `collect/collect_rollouts.py --task <task> --scenario inject --n_episodes 80 --out_root ~/wam/data/rollouts --max_minutes 600`（不加 `--inject_event`）。先在伺服器上 `git pull` 到最新 main；挑空的 GPU；在 tmux 裡跑；錄的期間可用 `analysis/g0_inject.py`（不加 `--confirm_registered`）只檢查數量。失敗的 episode 會跑到步數上限，時間比 Clean 長。
  3. **PR #32**（B）：G2-Mixed 標準登錄、7.7 逐 chunk AUROC、**G2-Inject 判定標準草稿待 A、C 同意**。
  4. **PR #33**（A）：D2 確認實驗結果（`late_mean` 在新 seed 上 0.675 [0.618, 0.734]，重現且優於最大值；G0-Mixed 判定不變）。要看一下，報告第一部分的寫法會跟著改。
  5. 計畫中 C 負責的診斷：D1（動作依賴性，用 B 的 replay）、D3（失敗事件對齊）、D4（任務差異、`g0_mixed_criteria.md` 第 5 節的其餘項目）。之後還有 G0-Inject 判定（目標 12/15）與 RQ2 的原則 A1、A2、B、D。
- **伺服器上的資料與腳本**（不在 repo；連線用自己電腦 SSH 設定中的 `lab`）：資料在 `~/wam/data/rollouts/{clean,mixed}/<task>/`（前三個任務），C 另錄的 move_stapler_pad 在 `~/wam/data/rollouts_c_msp/`，B 的 move_stapler_pad Mixed 在 `~/wam/data/b_msp/`；登錄資料的組合 symlink 在 `~/wam/data/g0mixed_reg/`。錄製腳本範例：`~/wam/run_mixed.sh`；環境：`source ~/miniconda3/etc/profile.d/conda.sh; conda activate wam`，並設 `ROBOTWIN_ROOT=~/wam/RoboTwin_lila`、`VLA_ROOT=~/wam/LiLa-WAM`。

### 2026-12-09｜G0-Mixed 以登錄的資料重算；補上資料來源（#20）
- 12/8 第一版判定用的是我在自己機器上另錄的 move_stapler_pad，結果檔沒寫明來源（A 在 PR #18、#20 指出）。已在 #20 說明，並在 `decisions.md` 新增 12/9 修訂紀錄。
- 從 Hugging Face 下載 B 的 move_stapler_pad Mixed（80 個，大小與 B 回報一致），以登錄的資料重算：pooled 0.602 [0.540, 0.660]、same-task 0.580 [0.511, 0.647]、TCE 0.520；前提條件低 23.8 點。**結論不變：未通過。**兩份並列於結果檔。
- 固定 window 檢查（PR #19）：max_t1 − novelty 從 0.723 降到 0.526，原本的 0.745 主要是 episode 長度；mean_t1 仍為 0.631 [0.569, 0.693]（exploratory）。
- 下一步：告訴 B 可以刪掉 HF 上的 repo；補做第 5 節其餘項目；在 #9 討論負面結果報告的範圍。

### 2026-12-08｜Mixed 錄製完成；G0-Mixed 判定未通過
- 前三個任務的 Mixed 各 80 個（凍結設定，seed 與 Clean 相同，無 OIDN 錯誤）：38 / 37 / 30 成功；move_stapler_pad Clean 46/80、Mixed 36/80，`W_g` 為 7。
- G0-Mixed（4 任務 × 80，179 個失敗）：pooled 0.609 [0.545, 0.670] 未達 0.65；same-task still-running 0.580 [0.514, 0.648] 通過；TCE 0.548。**判定未通過**，依第 6 節轉為方向 (1)。細節見 `wam-research/results/g0_mixed_2026-12-08.md`。
- exploratory：max_t1 − novelty 0.755，待做 episode 長度檢查。
- review 並合併 PR #12（A 的 same-task 指標）、#14、#15（B 的重現與第四個任務；解掉 decisions.md 衝突）。
- 下一步：在 #9 公布結果，討論負面結果報告的範圍與分工；補做第 5 節的其他項目與長度檢查。

### 2026-12-08｜修訂 G0-Mixed 判定標準；核對 W_g；開始錄前三個任務的 Mixed
- 依 #9 的共識，修訂 `g0_mixed_criteria.md`（PR #16）：pooled 與 same-task still-running 兩項都要通過；方向 (4) 與錄製機器移到已定案區。
- 用 Clean 原始資料核對 Q1 與 W_g，數字不變（10 / 11 / 6），記於 `decisions.md`。
- 12/8 10:02 起在 C 的機器上錄前三個任務的 Mixed（凍結設定 L3 + σ0.01，各 80 個，沿用 Clean 的 `progress.json`）。錄完後與 B 的 move_stapler_pad Mixed 一起判定 G0-Mixed。
- 回覆 B（#3、#4）：同意第四個任務與 #4 範圍調整；請 B 接手 #7 的 replay 框架（先用 Clean 測通）。提出 Claude 自主權規則（PR #17，待三人同意）。

### 2026-12-03｜Clean 重錄完成；G0 未通過；pre-registered G0-Mixed decision criteria
- Clean：3 任務 × 80 episode（畫面已經過 denoising），success rate place_dual_shoes 62.5%、stamp_seal 77.5%、open_microwave 66.3%（論文 60 / 72 / 66），共 75 個失敗。資料在 C 的機器上（約 14 GB，不 commit）。
- G0：主要指標 AUROC 0.481 [0.400, 0.561]，未通過。exploratory 檢查：空間彙整（含原則 D 的 H 區）與 ActProbe 式 TCE / ACM 都在隨機水準；失敗多是「差一點就成功」。細節見 `wam-research/results/g0_2026-12-03.md`。
- 起草 `docs/g0_mixed_criteria.md`：在 Mixed 上重測 G0 的 pre-registered decision criteria，待 A、B 確認。

### 2026-12-03｜發現並修正模擬器 denoising（OIDN）失效
- 現象：sapien 3.0.0b1 內建 OIDN 2.0.1，其 CUDA 模組不支援這台機器的 GPU 架構，日誌出現 `OIDN Error: unsupported device type: CUDA` 與大量 `invalid handle`，所有畫面都沒有經過 denoising。
- 影響：同一 seed 下，修正前後的 DINOv3 特徵 cosine 只有 0.81，與 foresight prediction error 同量級，會污染 residual 與 G0。下方「冒煙測試與 success rate 重現」的數字因此作廢；已錄的 12 個 Clean episode 移到伺服器的 `~/wam/invalid/`，不使用。
- 修正：從 OIDN 官方 GitHub releases 取得 2.5.1 版，替換 `site-packages/sapien/oidn_library/` 中的 core、CUDA / CPU device 與 tbb 函式庫，並以 symlink 保留 sapien 讀取的 2.0.1 檔名；原檔備份在 `oidn_library.bak_2.0.1/`。修正後無 OIDN 錯誤，畫面高頻雜訊 15.8 → 3.6。
- 給組員：3090 / 4090 可使用 OIDN 2.0.1 內建的 sm_80 版本，應不受影響；但錄製前仍要檢查日誌沒有 `OIDN Error`。
- 下一步：重新錄 Clean（3 任務 × 80），同時作為修正後的 success rate 重現。

### 2026-12-03｜環境重建完成，冒煙測試與 success rate 重現通過
- 環境：conda 環境 `wam`（RoboTwin commit 264b426 + LiLa-WAM，torch 2.7.1 cu128，cuRobo v0.7.8）；模型用 ModelScope 的 `checkpoint.pt`（epoch 4，含 79 個 foresight decoder tensor），以 `checkpoint_epoch_4.pt` 連結指向它；DINOv3 與 task condition 路徑改成絕對路徑。
- 冒煙測試：beat_block_hammer 4/5。
- 重現（各 20 個 episode，初步）：open_microwave 85%（論文 66%）、place_dual_shoes 75%（論文 60%）、stamp_seal 70%（論文 72%）。前兩個高於 ±10 點，但 n = 20 時二項分布的 95% CI 仍涵蓋論文數字；之前在 meow 上是 70% / 60% / 82%。
- 對 G0 的影響：success rate 偏高代表失敗樣本較少；每任務錄 50 個只會有約 8–15 個失敗，因此 Clean 改為每任務 80 個（與 proposal 的正式錄製數量一致）。

### 2026-11-28｜meow 環境與資料遺失，改在 RTX 3090 / 4090 上重建
- meow 上的環境、Clean 錄製（place_dual_shoes、stamp_seal 各 50 個）、G0 初判資料全部遺失。階段 0 的量測數字仍保留在 `wam-research/notes.md`、`results.tsv`。
- 需要重建環境並重錄 Clean，G0 仍以 12/1 為目標。

### 2026-11-27｜建立共用 repo 時的狀態
- 階段 0 完成（meow）：環境重現成功（place_dual_shoes 60%、open_microwave 70%、stamp_seal 82% 初步），量到渲染配額倍數約 4.3。
- 口頭 proposal 完成：`proposal files/Group9_Adapt-or-Alarm_Proposal.pptx`。
