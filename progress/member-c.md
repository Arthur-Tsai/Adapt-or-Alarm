# 成員 C 進度

**負責**：offline replay 流程、episode 層級校準、原則 A1、A2、B、D、統計分析；停損判定。
**機器**：meow 工作站 3090 / 4090（每日 24 GPU-hr，同時段 1–2 張）。

## 目前狀態（2026-11-27 建立 repo 時）
- 階段 0 完成：環境在 meow 上重現成功（place_dual_shoes 60%、open_microwave 70%、stamp_seal 82% 初步），量到渲染的配額倍數約 4.3。
- meow 上已錄 Clean：place_dual_shoes 50 個（35 成功）、stamp_seal 50 個（37 成功），只用於 G0 初判。
- G0 分析程式：`wam-research/analysis/g0.py`（CPU 執行）。
- 口頭 proposal 完成：`Group9_Adapt-or-Alarm_Proposal.pptx`、逐字稿 `Adapt-or-Alarm_口頭報告逐字稿與備答_final.docx`。
- 細節見 `wam-research/notes.md`、`wam-research/results.tsv`。

## 下一步
- 用 meow 上的 Clean 資料跑 G0 初判。
- 建立 offline replay 流程（No-TTT、Naive-TTT），等 Mixed 資料錄好後判定 G2（12/1）。
- 更新 `wam-research/program.md` 為 ABCD 版本（人類負責）。

## 紀錄
（新的寫在最上面）
