# 成員 C 進度

**負責**：offline replay 流程、episode 層級校準、原則 A1、A2、B、D、統計分析；停損判定。
**機器**：RTX 3090 / 4090。

## 第一週 issues（11/28–12/4）
- [#5 重建環境（RTX 3090 / 4090）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/5)
- [#6 G0 判定（12/1）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/6)
- [#7 Offline replay 框架：No-TTT 與 Naive-TTT（G2）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/7)
- [#8 更新 wam-research/program.md 為 ABCD 版本](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/8)

## 下一步（依優先順序）
1. 重建環境：Miniconda → RoboTwin（`RoboTwin_lila` worktree，commit 264b426）→ LiLa-WAM 與權重 → 依顯卡架構編譯 cuRobo（3090 = sm_86、4090 = sm_89）。
2. 冒煙測試與重現：beat_block_hammer 5 個 episode；place_dual_shoes、open_microwave、stamp_seal 各 20 個，成功率與論文差 ±10 點內。
3. 錄 Clean → 跑 `wam-research/analysis/g0.py` → **12/1 判定 G0**。
4. 建 offline replay（No-TTT、Naive-TTT），先用 Clean 資料測通；Mixed 資料到位後判定 G2。

## 紀錄
### 2026-12-03｜環境重建完成，冒煙測試與成功率重現通過
- 環境：conda 環境 `wam`（RoboTwin commit 264b426 + LiLa-WAM，torch 2.7.1 cu128，cuRobo v0.7.8）；模型用 ModelScope 的 `checkpoint.pt`（epoch 4，含 79 個 foresight decoder tensor），以 `checkpoint_epoch_4.pt` 連結指向它；DINOv3 與 task condition 路徑改成絕對路徑。
- 冒煙測試：beat_block_hammer 4/5。
- 重現（各 20 個 episode，初步）：open_microwave 85%（論文 66%）、place_dual_shoes 75%（論文 60%）、stamp_seal 70%（論文 72%）。前兩個高於 ±10 點，但 n = 20 時二項分布的 95% CI 仍涵蓋論文數字；之前在 meow 上是 70% / 60% / 82%。
- 對 G0 的影響：成功率偏高代表失敗樣本較少；每任務錄 50 個只會有約 8–15 個失敗，因此 Clean 改為每任務 80 個（與 proposal 的正式錄製數量一致）。

### 2026-11-28｜meow 環境與資料遺失，改在 RTX 3090 / 4090 上重建
- meow 上的環境、Clean 錄製（place_dual_shoes、stamp_seal 各 50 個）、G0 初判資料全部遺失。階段 0 的量測數字仍保留在 `wam-research/notes.md`、`results.tsv`。
- 需要重建環境並重錄 Clean，G0 仍以 12/1 為目標。

### 2026-11-27｜建立共用 repo 時的狀態
- 階段 0 完成（meow）：環境重現成功（place_dual_shoes 60%、open_microwave 70%、stamp_seal 82% 初步），量到渲染配額倍數約 4.3。
- 口頭 proposal 完成：`proposal files/Group9_Adapt-or-Alarm_Proposal.pptx`。
