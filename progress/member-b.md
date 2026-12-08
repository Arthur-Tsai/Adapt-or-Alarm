# 成員 B 進度

**負責**：所有正式錄製（4 任務 × 4 scenario × 80 episode）、T³VF-style 與 ActProbe baseline、closed-loop 主實驗。
**機器**：RTX 3090（保證可用）、A6000（不保證）。

## 第一週 issues（11/28–12/4）
- [#3 3090 環境重現與第四個任務](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/3)
- [#4 正式錄製：Clean 與 Mixed（G0、G2 用）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/4)

## 下一步（交接時的初始狀態）
- 在 3090 上重現環境與官方 success rate（4 個任務 × 20 episode，誤差 ±10 點內）；步驟參考 `wam-research/notes.md` 的「環境問題與解法」與 `wam-research/scripts/setup_workstation.sh`。
- 錄製程式：`wam-research/collect/collect_rollouts.py`。同一任務的所有 scenario 在同一台機器上錄製，並記錄 GPU 型號與驅動版本。

## 紀錄
（新的寫在最上面）

### 2026-12-07｜3090 環境建好並重現；第四個任務 move_stapler_pad 的 4 個 scenario × 80 錄完
- **表態**（#1、#9）：同意 12/4 的 perturbation 強度；同意 G0 後採方向 (4)、在錄 Mixed 前加上 same-task（still-running）條件（#12 的定義）、前三個任務的 Mixed 在 C 的機器上錄。在 #9 提出「前三個任務的 Shift / Onset 由誰錄」，A 傾向 C 的機器，待 C。
- **環境**（#3）：RTX 3090（driver 595.71.05），conda 環境 `wam`，版本與 A、C 相同（RoboTwin 264b426、LiLa-WAM 339860f、torch 2.7.1 cu128、sapien 3.0.0b1、scipy 1.15.3、cuRobo v0.7.8 以 sm_86 編譯）。CUDA 12.8 編譯工具用 conda 裝在環境內（系統只有 11.7）；沒裝 pytorch3d（只用於點雲）。權重：ModelScope `checkpoint.pt`（epoch 4，`checkpoint_epoch_4.pt` 連結）、DINOv3 vitl16；`config.yaml` 的 task_cond 與 DINOv3 路徑改為絕對路徑。環境、資料、log 都放在本機 `/scratch2`，不在 repo。
- **冒煙測試**（`results.tsv` 的 `b_smoke`）：stamp_seal 2/2；無 OIDN 錯誤（3090 用 sapien 內建 OIDN 即可）；快速擷取畫面與 `get_obs()` 差值 0；`pred_t1` vs 兩個 chunk 後 `feat` 的 cos 0.80（複製目前畫面 0.60）。
- **重現**（`b_clean_repro`，各 20 個，初步）：place_dual_shoes 55%、stamp_seal 80%、open_microwave 70%（論文 60 / 72 / 66，皆在 ±10 點內；C 的前 20 個 seed 為 14 / 17 / 14）。
- **第四個任務**（`b_task4_select`）：place_a2b_left 80%、move_stapler_pad 55%（各 20 個）；提議 move_stapler_pad，A 同意，待 C。
- **move_stapler_pad 正式錄製**（`b_clean_msp`、`b_shift_msp`、`b_onset_msp`、`b_mixed_msp`；各 80 個，seed 與 Clean 相同）：Clean 65.0%、Shift 51.2%、Onset 63.8%、Mixed 45.0%。Onset `ref_steps` 144（IQR 135–148）、`W_g` 7，已加進 `perturb_config.yaml` 與 `decisions.md` 待決定區（PR #15）。Onset 的 onset step 44–101，`pert_on` 正確。**只看成敗、end_step、onset 時間點，未計算任何 residual / AUROC**，G0-Mixed 判定標準定案前不算。
- **觀察**：同一台機器、同一個 seed，重跑的成敗不一定相同（move_stapler_pad 前 20 個 seed：試跑 11/20、正式 10/20）；Shift / Mixed 中有 10–12 個 seed 是 Clean 失敗但加 perturbation 後成功。分析 perturbation 的影響時要考慮 policy 本身的隨機性。
- **PR**：#14（重現結果）、#15（第四個任務；接在 #14 之後，先合併 #14）。
- **卡住**：等 C 確認第四個任務、#4 的範圍調整（B 只錄第四個任務）、前三個任務的 Mixed / Shift / Onset 由誰錄，以及第四個任務資料（約 11 GB）的傳輸方式。C 自 12/4 後在 issue 上沒有回覆。
- **下一步**：和 C 約資料傳輸；開始 T³VF-style gate 與 ActProbe-TCE baseline；準備 closed-loop（Naive-TTT、B、C、D 會改變 policy）；C 若需要，幫忙跑 offline replay。
